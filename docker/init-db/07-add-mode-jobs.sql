-- Durable mode-aware job metadata. Kafka transports work; Citus stores state.

CREATE TABLE IF NOT EXISTS inference_jobs (
    video_id TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('ultra_light', 'balanced')),
    sample_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    requested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (video_id, mode)
);

CREATE INDEX IF NOT EXISTS idx_inference_jobs_mode_status
    ON inference_jobs(mode, status);

CREATE TABLE IF NOT EXISTS training_jobs (
    job_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('ultra_light', 'balanced')),
    fusion_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    error TEXT,
    model_id INTEGER,
    requested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_training_jobs_mode_status
    ON training_jobs(mode, status);

-- Safe for both fresh and existing Citus schemas.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM citus_tables
        WHERE table_name = 'public.inference_jobs'::regclass
    ) THEN
        PERFORM create_distributed_table('inference_jobs', 'video_id', colocate_with := 'videos_meta');
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM citus_tables
        WHERE table_name = 'public.training_jobs'::regclass
    ) THEN
        PERFORM create_reference_table('training_jobs');
    END IF;
END
$$;
