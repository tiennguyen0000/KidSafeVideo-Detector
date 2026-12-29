import type { CsvFile, ErrorAnalysis, Fusion, GateAnalysis, Health, InferenceBatch, Mode, Model, ModelMetrics, Prediction, Statistics, TrainingJob, Video } from './types';

export function createApi(baseUrl: string) {
  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const controller = new AbortController();
    const cancel = () => controller.abort();
    init.signal?.addEventListener('abort', cancel);
    if (init.signal?.aborted) controller.abort();
    const timeout = setTimeout(cancel, 25000);
    try {
      const response = await fetch(`${baseUrl}${path}`, {
        ...init, signal: controller.signal,
        headers: { ...(init.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }), ...init.headers },
      });
      let body;
      try { body = await response.json(); }
      catch (failure) {
        if (controller.signal.aborted) throw failure;
        if (response.ok) throw new Error('Máy chủ trả dữ liệu không hợp lệ.');
        body = {};
      }
      if (!response.ok) {
        const detail = body.detail || body.error || body.message;
        throw new Error(typeof detail === 'string' ? detail : `Yêu cầu thất bại (HTTP ${response.status}).`);
      }
      return body as T;
    } catch (error) {
      if (controller.signal.aborted && !init.signal?.aborted) throw new Error('Máy chủ phản hồi quá lâu. Kiểm tra kết nối rồi thử lại.');
      if (error instanceof TypeError) throw new Error('Không kết nối được máy chủ. Kiểm tra địa chỉ API và mạng Wi-Fi trong Cài đặt.');
      throw error;
    } finally {
      clearTimeout(timeout);
      init.signal?.removeEventListener('abort', cancel);
    }
  }
  const post = <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>(path, {
    method: 'POST', ...(body === undefined ? {} : { body: JSON.stringify(body) }), signal,
  });
  return {
    health: (signal?: AbortSignal) => request<Health>('/health', { signal }),
    statistics: (signal?: AbortSignal) => request<Statistics>('/api/statistics', { signal }),
    search: (keyword: string, video_type: string, signal?: AbortSignal) => post<{ status: string; dag_run_id?: string; message?: string }>('/api/search-videos', { keyword, video_type, max_results: 24 }, signal),
    searchResult: (id: string, signal?: AbortSignal) => request<{ status: string; videos?: Video[]; error?: string }>(`/api/search-results/${encodeURIComponent(id)}`, { signal }),
    batch: (videos: Video[], mode: Mode, signal?: AbortSignal) => post<InferenceBatch>('/api/inference/batch', { videos, mode }, signal),
    inference: (id: string, mode: Mode, signal?: AbortSignal) => post<Prediction>('/api/inference', { video_id: id, mode }, signal),
    prediction: (id: string, mode: Mode, signal?: AbortSignal) => request<Prediction>(`/api/inference/${encodeURIComponent(id)}?mode=${mode}`, { signal }),
    models: (signal?: AbortSignal) => request<{ models: Model[]; database_status?: string }>('/api/models', { signal }),
    metrics: (id: number, signal?: AbortSignal) => request<ModelMetrics>(`/api/models/${id}/metrics`, { signal }),
    errorAnalysis: (id: number, split: string, signal?: AbortSignal) => request<ErrorAnalysis>(`/api/models/${id}/error-analysis?split=${split}`, { signal }),
    gates: (id: number, split: string, signal?: AbortSignal) => request<GateAnalysis>(`/api/models/${id}/gate-weights?split=${split}`, { signal }),
    csvFiles: (signal?: AbortSignal) => request<{ files: CsvFile[] }>('/api/csv-files', { signal }),
    ingest: (path: string, auto: boolean, mode: Mode) => post<{ status: string; message?: string }>(`/api/ingest?${new URLSearchParams({ csv_path: path, auto_train: String(auto), mode })}`),
    preprocess: () => post<{ status: string; message?: string }>('/api/trigger-preprocessing'),
    train: (mode: Mode, epochs: number, fusion: Fusion, cached: boolean) => {
      const form = new FormData();
      form.append('mode', mode); form.append('epochs', String(epochs));
      form.append('fusion_type', fusion); form.append('skip_precompute_if_cached', String(cached));
      return request<{ job_id: string; status: string }>('/api/train', { method: 'POST', body: form });
    },
    trainingJob: (id: string, signal?: AbortSignal) => request<TrainingJob>(`/api/training-jobs/${encodeURIComponent(id)}`, { signal }),
  };
}
export type Api = ReturnType<typeof createApi>;
export const messageOf = (error: unknown) => error instanceof Error ? error.message : 'Có lỗi xảy ra. Vui lòng thử lại.';

export function delay(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const abort = () => { clearTimeout(timer); reject(new Error('Đã hủy')); };
    const timer = setTimeout(() => { signal.removeEventListener('abort', abort); resolve(); }, ms);
    if (signal.aborted) abort(); else signal.addEventListener('abort', abort, { once: true });
  });
}
