import { delay, messageOf, type Api } from './api.ts';
import { normalizeSearchVideos, videoId } from './domain.ts';
import type { Mode, Prediction, Video, VideoType } from './types';

export type Phase = 'idle' | 'searching' | 'classifying';
type Events = {
  videos: (videos: Video[]) => void;
  prediction: (id: string, prediction: Prediction) => void;
  phase: (phase: Phase) => void;
  error: (message: string) => void;
};
export type Session = {
  api: Pick<Api, 'search' | 'searchResult' | 'prediction' | 'batch'>;
  mode: Mode; signal: AbortSignal; events: Events;
  wait?: typeof delay; isActive?: () => boolean;
  maxSearchPolls?: number; maxPredictionPolls?: number;
};
function check(signal: AbortSignal) {
  if (signal.aborted) { const error = new Error('Đã hủy theo dõi'); error.name = 'AbortError'; throw error; }
}
export function isCompleted(result: Prediction | undefined): boolean {
  return result?.status === 'completed' && ['Safe', 'Aggressive', 'Sexual', 'Superstition'].includes(result.prediction || '');
}
async function mapConcurrent<T>(items: T[], action: (item: T) => Promise<void>, limit = 4) {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) await action(items[next++]);
  }));
}

/** Publish cache hits before starting slow download/preprocessing work. */
export async function classifyVideos(videos: Video[], session: Session) {
  const { api, signal, mode, events } = session;
  const wait = session.wait || delay;
  const latest = new Map<string, Prediction>();
  const emit = (id: string, result: Prediction) => {
    check(signal); latest.set(id, result); events.prediction(id, result);
  };
  const aliases = new Map<string, string>();
  for (const video of videos) {
    const id = videoId(video);
    for (const alias of [id, video.videoUrl, video.video_id, video.videoId]) if (alias) aliases.set(alias, id);
    emit(id, { status: 'checking_cache', message: 'Đang kiểm tra kết quả đã lưu.' });
  }
  await mapConcurrent(videos, async video => {
    check(signal);
    if (!video.videoUrl) { emit(videoId(video), { status: 'error', message: 'Video thiếu đường dẫn để xử lý.' }); return; }
    try {
      const cached = await api.prediction(videoId(video), mode, signal); check(signal);
      if (isCompleted(cached)) emit(videoId(video), cached);
    } catch { check(signal); }
  });
  check(signal);
  const uncached = videos.filter(video => video.videoUrl && !isCompleted(latest.get(videoId(video))));
  if (!uncached.length) return;
  for (const video of uncached) emit(videoId(video), { status: 'pending', stage: 'ingestion', message: 'Đang xếp hàng xử lý.' });
  const pending = new Set<string>();
  try {
    const batch = await api.batch(uncached, mode, signal); check(signal);
    for (const result of batch.existing_predictions || []) {
      const id = aliases.get(result.video_id || '');
      if (id && isCompleted(result)) emit(id, result);
    }
    for (const result of batch.failed_videos || []) {
      const id = aliases.get(result.video_id || '');
      if (id && !isCompleted(latest.get(id))) emit(id, { ...result, status: 'error' });
    }
    for (const queued of batch.queued_videos || []) {
      const id = aliases.get(queued);
      if (id && !isCompleted(latest.get(id)) && latest.get(id)?.status !== 'error') pending.add(id);
    }
    for (const video of uncached) {
      const id = videoId(video);
      if (!pending.has(id) && !isCompleted(latest.get(id)) && latest.get(id)?.status !== 'error') emit(id, { status: 'error', message: 'Máy chủ chưa xếp video này vào hàng xử lý. Chạm Thử lại.' });
    }
  } catch (error) {
    check(signal);
    const message = messageOf(error); events.error(message);
    for (const video of uncached) if (!isCompleted(latest.get(videoId(video)))) emit(videoId(video), { status: 'error', message });
    return;
  }
  // Each video owns its loop; a slow/failed sibling cannot block its result.
  await Promise.all([...pending].map(async id => {
    let failures = 0;
    let polls = 0;
    while (polls < (session.maxPredictionPolls ?? 225)) {
      await wait(4000, signal); check(signal);
      if (session.isActive && !session.isActive()) continue;
      polls++;
      try {
        const result = await api.prediction(id, mode, signal); check(signal);
        if (result.status === 'completed' && !isCompleted(result)) throw new Error('Máy chủ trả kết quả phân loại không hợp lệ.');
        failures = 0; emit(id, result);
        if (isCompleted(result) || result.status === 'error') return;
      } catch (error) {
        check(signal);
        if (++failures >= 3) { emit(id, { status: 'error', message: messageOf(error) }); return; }
      }
    }
    emit(id, { status: 'error', message: 'Xử lý lâu hơn dự kiến. Chạm Thử lại để kiểm tra kết quả.' });
  }));
}

export async function searchVideos(keyword: string, type: VideoType, session: Session) {
  const { api, signal, events } = session;
  const wait = session.wait || delay;
  events.phase('searching');
  try {
    const request = await api.search(keyword.trim(), type === 'all' ? 'regular' : type, signal); check(signal);
    if (!request.dag_run_id || request.status === 'error') throw new Error(request.message || 'Không thể bắt đầu tìm kiếm.');
    let videos: Video[] | undefined;
    let failures = 0;
    for (let poll = 0; poll < (session.maxSearchPolls ?? 90); poll++) {
      await wait(2000, signal); check(signal);
      try {
        const result = await api.searchResult(request.dag_run_id, signal); check(signal);
        if (result.status === 'error') throw new Error(result.error || 'Tìm kiếm thất bại.');
        failures = 0;
        if (result.status === 'completed') { videos = normalizeSearchVideos(result.videos || []); break; }
      } catch (error) { check(signal); if (++failures >= 3) throw error; }
    }
    if (!videos) throw new Error('Tìm kiếm quá thời gian. Kiểm tra trạng thái máy chủ rồi thử lại.');
    // Commit the list before lookup, enqueue and prediction polling.
    events.videos(videos);
    if (videos.length) { events.phase('classifying'); await classifyVideos(videos, session); }
  } catch (error) { if (!signal.aborted) events.error(messageOf(error)); }
  finally { if (!signal.aborted) events.phase('idle'); }
}
