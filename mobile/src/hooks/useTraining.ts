import AsyncStorage from '@react-native-async-storage/async-storage';
import { useCallback, useEffect, useRef, useState } from 'react';
import { AppState } from 'react-native';
import { delay, messageOf } from '../lib/api';
import type { CsvFile, Fusion, Model, TrainingJob } from '../lib/types';
import { useApp } from '../state/AppContext';

export function useTraining() {
  const { api, settings } = useApp();
  const [models, setModels] = useState<Model[]>([]);
  const [files, setFiles] = useState<CsvFile[]>([]);
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [ready, setReady] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const fetchRef = useRef<AbortController | null>(null);
  const alive = useRef(true);
  const busyRef = useRef(false);
  const jobKey = `vguard.training.${settings.baseUrl}`;
  const refresh = useCallback(async () => {
    fetchRef.current?.abort(); const controller = new AbortController(); fetchRef.current = controller;
    const [registry, csv] = await Promise.allSettled([api.models(controller.signal), api.csvFiles(controller.signal)]);
    if (controller.signal.aborted) return;
    const failures: string[] = [];
    if (registry.status === 'fulfilled') {
      setModels(registry.value.models);
      if (registry.value.database_status === 'unavailable') failures.push('Chưa kết nối được cơ sở dữ liệu model.');
    } else failures.push(messageOf(registry.reason));
    if (csv.status === 'fulfilled') setFiles(csv.value.files); else failures.push(messageOf(csv.reason));
    setError(failures.length ? [...new Set(failures)].join('\n') : null);
    setLoading(false);
  }, [api]);
  const reload = useCallback(() => { setLoading(true); setError(null); return refresh(); }, [refresh]);
  useEffect(() => {
    alive.current = true;
    let active = true;
    AsyncStorage.getItem(jobKey).then(raw => {
      if (active && raw) { const stored = JSON.parse(raw); if (typeof stored.job_id === 'string') setJob(stored); }
    }).catch(() => { if (active) setError('Không khôi phục được job đã lưu trên thiết bị.'); }).finally(() => {
      if (active) { setReady(true); void refresh(); }
    });
    return () => { active = false; alive.current = false; fetchRef.current?.abort(); };
  }, [jobKey, refresh]);
  useEffect(() => {
    if (!ready || !job) return;
    AsyncStorage.setItem(jobKey, JSON.stringify(job)).catch(() => { if (alive.current) setError('Không lưu được trạng thái job trên thiết bị.'); });
  }, [job, jobKey, ready]);
  const running = job?.status === 'pending' || job?.status === 'processing';
  useEffect(() => {
    if (!ready || !running || !job?.job_id) return;
    const controller = new AbortController(); const { signal } = controller;
    const id = job.job_id;
    async function follow() {
      let failures = 0;
      while (!signal.aborted) {
        try {
          if (AppState.currentState && AppState.currentState !== 'active') { await delay(5000, signal); continue; }
          const latest = await api.trainingJob(id, signal);
          if (signal.aborted) return;
          setJob(latest); failures = 0;
          if (latest.status === 'completed') { setNotice('Huấn luyện hoàn tất. Model đã được cập nhật.'); void refresh(); return; }
          if (latest.status === 'error') { setError(latest.error || 'Job huấn luyện thất bại.'); return; }
          await delay(5000, signal);
        } catch (failure) {
          if (signal.aborted) return;
          if (++failures >= 3) { setError(`Tạm mất kết nối theo dõi job: ${messageOf(failure)} Job trên máy chủ vẫn tiếp tục.`); return; }
          try { await delay(5000, signal); } catch { return; }
        }
      }
    }
    void follow(); return () => controller.abort();
  }, [api, job?.job_id, ready, running, retry, refresh]);
  async function action(work: () => Promise<void>) {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true); setError(null); setNotice(null);
    try { await work(); } catch (failure) { if (alive.current) setError(messageOf(failure)); }
    finally { busyRef.current = false; if (alive.current) setBusy(false); }
  }
  const train = (epochs: number, fusion: Fusion, cached: boolean) => action(async () => {
    const response = await api.train(settings.mode, epochs, fusion, cached);
    if (alive.current) { setJob({ job_id: response.job_id, status: 'pending', mode: settings.mode }); setNotice('Đã gửi yêu cầu huấn luyện. Trạng thái được cập nhật tự động.'); }
  });
  const ingest = (path: string, auto: boolean) => action(async () => {
    const response = await api.ingest(path, auto, settings.mode);
    if (response.status !== 'triggered') throw new Error(response.message || 'Không thể bắt đầu nhập dữ liệu.');
    if (alive.current) setNotice('Đã gửi yêu cầu nhập dữ liệu. Pipeline sẽ tiếp tục tiền xử lý trên máy chủ.');
  });
  const preprocess = () => action(async () => {
    const response = await api.preprocess();
    if (response.status !== 'success') throw new Error(response.message || 'Không thể bắt đầu tiền xử lý.');
    if (alive.current) setNotice('Đã gửi yêu cầu tiền xử lý. Theo dõi tiến trình trong Airflow.');
  });
  return { models, files, job, running, ready, loading, busy, error, notice, refresh: reload, train, ingest, preprocess, reconnect: () => { setError(null); setRetry(value => value + 1); } };
}
