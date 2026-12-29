export type Mode = 'ultra_light' | 'balanced';
export type VideoType = 'all' | 'regular' | 'short';
export type Category = 'Safe' | 'Aggressive' | 'Sexual' | 'Superstition';
export type Fusion = 'gated' | 'image_only' | 'text_only';
export type Video = {
  id?: string; video_id?: string; videoId?: string; videoUrl?: string; url?: string;
  title: string; thumbnail?: string; channel_title?: string; channel?: string;
  platform?: string; source?: string; type?: string; duration?: number; views?: number;
};
export type Prediction = {
  video_id?: string; status: string; prediction?: Category; confidence?: number;
  source?: string; message?: string; error?: string; stage?: string;
};
export type InferenceBatch = {
  existing_predictions?: Prediction[]; queued_videos?: string[]; failed_videos?: Prediction[];
};
export type Metrics = {
  accuracy?: number; precision?: number; recall?: number; f1?: number; loss?: number;
  confusion_matrix?: number[][];
};
export type Model = {
  id: number; mode: Mode; model_type: string; version: string; is_active: boolean;
  metrics?: Metrics; created_at?: string; best_epoch?: number; total_epochs?: number;
};
export type TrainingJob = {
  job_id: string; status: string; error?: string; model_id?: number; mode?: Mode;
};
export type Health = { status: string; database?: string; mode?: Mode };
export type Statistics = {
  total_videos?: number; total_predictions?: number; inference_queue_length?: number;
  videos_by_label?: Record<string, number>; database_status?: string;
};
export type CsvFile = { name: string; path: string; size: number };
export type ModelMetrics = {
  model: Model;
  epochs: { epoch: number; train?: Metrics; val?: Metrics; test?: Metrics }[];
  summary: { best_accuracy?: number; best_f1?: number; best_epoch?: number; total_epochs?: number };
};
export type ErrorAnalysis = {
  data_quality?: { total_videos: number; empty_transcript_count: number; complete_data_count: number };
  misclassification_patterns?: { true_label: string; pred_label: string; count: number; avg_confidence: number }[];
  insights?: { type: string; message: string }[];
};
export type GateAnalysis = {
  error?: string; split?: string;
  per_class?: Record<string, { count: number; img_weight: number | null; txt_weight: number | null }>;
};
