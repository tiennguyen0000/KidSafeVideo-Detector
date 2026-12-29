import type { Category, Mode, Video, VideoType } from './types';

export const modeName = (mode: Mode) => mode === 'balanced' ? 'Balanced' : 'Ultra-Light';
export const modelNames: Record<string, string> = {
  fusion_gated: 'Gated Fusion',
  baseline_image_only: 'Image Only', baseline_text_only: 'Text Only',
};
export const categories: Category[] = ['Safe', 'Aggressive', 'Sexual', 'Superstition'];
export const categoryNames: Record<Category, string> = {
  Safe: 'An toàn', Aggressive: 'Bạo lực', Sexual: 'Tình dục', Superstition: 'Mê tín',
};
export const videoId = (video: Video) => video.id || video.videoId || video.video_id || video.videoUrl || video.url || '';
export const isShort = (video: Video) => video.platform === 'tiktok' || video.platform === 'youtube-shorts'
  || video.type === 'short' || /shorts\/|tiktok.com/.test(video.videoUrl || video.url || '')
  || (typeof video.duration === 'number' && video.duration > 0 && video.duration <= 60);
export function percent(value?: number) {
  return typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—';
}
export function selectVideoType(videos: Video[], type: VideoType) {
  const matching = type === 'all' ? videos : videos.filter(video => type === 'short' ? isShort(video) : !isShort(video));
  // A mixed search response must not silently become an empty screen.
  return { videos: matching.length ? matching : videos, usedFallback: videos.length > 0 && matching.length === 0 };
}
export function normalizeSearchVideos(videos: Video[]): Video[] {
  const seen = new Set<string>();
  return videos.flatMap(video => {
    const source = video.videoUrl || video.url || playableUrl(video) || '';
    const id = videoId(video) || source;
    if (!id || seen.has(source || id)) return [];
    seen.add(source || id);
    return [{ ...video, id, videoUrl: source, title: video.title || 'Video chưa có tiêu đề' }];
  });
}
export function normalizeBaseUrl(value: string) {
  const url = new URL(value.trim());
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error('Nhập địa chỉ HTTP/HTTPS hợp lệ, ví dụ http://192.168.1.10:8001');
  }
  return url.toString().replace(/\/+$/, '');
}
export function playableUrl(video: Video) {
  const raw = video.videoUrl || video.url;
  if (raw) {
    try {
      const url = new URL(raw);
      const host = url.hostname.toLowerCase();
      if (url.protocol === 'https:' && ['youtube.com', 'www.youtube.com', 'm.youtube.com', 'youtu.be', 'tiktok.com', 'www.tiktok.com', 'vm.tiktok.com'].includes(host)) return url.toString();
    } catch { /* A malformed URL must never reach the player. */ }
    return null;
  }
  const id = (video.video_id || video.id || '').replace(/^yt_/, '');
  return /^[\w-]{11}$/.test(id) ? `https://www.youtube.com/watch?v=${id}` : null;
}
export function embedUrl(video: Video) {
  const raw = playableUrl(video);
  if (!raw) return null;
  const url = new URL(raw);
  if (url.hostname.includes('tiktok.com')) {
    const id = url.pathname.match(/\/video\/(\d+)/)?.[1];
    return id ? `https://www.tiktok.com/player/v1/${id}` : null;
  }
  const id = url.hostname === 'youtu.be' ? url.pathname.slice(1) : url.searchParams.get('v') || url.pathname.split('/').pop();
  return id && /^[\w-]{11}$/.test(id) ? `https://www.youtube.com/embed/${id}` : null;
}
