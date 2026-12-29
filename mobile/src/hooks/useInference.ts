import { useEffect, useRef, useState } from 'react';
import { AppState } from 'react-native';
import { videoId } from '../lib/domain';
import { classifyVideos, searchVideos, type Phase, type Session } from '../lib/inferenceSession';
import type { Prediction, Video, VideoType } from '../lib/types';
import { useApp } from '../state/AppContext';

export function useInference() {
  const { api, settings } = useApp();
  const [videos, setVideos] = useState<Video[]>([]);
  const [results, setResults] = useState<Record<string, Prediction>>({});
  const [phase, setPhase] = useState<Phase>('idle');
  const [error, setError] = useState<string | null>(null);
  const active = useRef<AbortController | null>(null);
  const retries = useRef(new Map<string, AbortController>());
  function cancel() {
    active.current?.abort();
    for (const controller of retries.current.values()) controller.abort();
    retries.current.clear();
  }
  useEffect(() => {
    const currentRetries = retries.current;
    return () => { active.current?.abort(); for (const controller of currentRetries.values()) controller.abort(); };
  }, []);
  function session(controller: AbortController, trackPhase = true): Session {
    const current = () => !controller.signal.aborted;
    return {
      api, mode: settings.mode, signal: controller.signal,
      isActive: () => !AppState.currentState || AppState.currentState === 'active',
      events: {
        videos: found => { if (current()) { setVideos(found); setResults({}); } },
        prediction: (id, result) => { if (current()) setResults(previous => ({ ...previous, [id]: result })); },
        phase: next => { if (current() && trackPhase) setPhase(next); },
        error: message => { if (current()) setError(message); },
      },
    };
  }
  async function search(keyword: string, type: VideoType) {
    if (!keyword.trim()) return;
    cancel(); const controller = new AbortController(); active.current = controller;
    setError(null); setVideos([]); setResults({});
    await searchVideos(keyword, type, session(controller));
  }
  async function retry(video: Video) {
    const id = videoId(video); retries.current.get(id)?.abort();
    const controller = new AbortController(); retries.current.set(id, controller); setError(null);
    try { await classifyVideos([video], session(controller, false)); }
    catch { /* The superseding search/retry owns cancellation. */ }
    finally { if (retries.current.get(id) === controller) retries.current.delete(id); }
  }
  function stop() {
    cancel(); setPhase('idle');
    setResults(previous => Object.fromEntries(Object.entries(previous).map(([id, result]) => [id, ['completed', 'error'].includes(result.status) ? result : { status: 'error', message: 'Đã dừng theo dõi. Chạm Thử lại để kiểm tra kết quả.' }])));
  }
  return { videos, results, phase, error, search, retry, stop };
}
