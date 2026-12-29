-- PostgreSQL application metadata schema.


CREATE TABLE IF NOT EXISTS videos_meta (
    video_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    label TEXT,
    status_preprocess TEXT DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_videos_meta_status ON videos_meta(status_preprocess);
CREATE INDEX idx_videos_meta_label ON videos_meta(label);
CREATE INDEX idx_videos_meta_created_at ON videos_meta(created_at);

CREATE TABLE IF NOT EXISTS videos_content (
    video_id TEXT PRIMARY KEY,
    title TEXT,
    transcript TEXT,
    storage_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_videos_content_storage ON videos_content(storage_path);


CREATE TABLE IF NOT EXISTS video_preprocess (
    id SERIAL,
    video_id TEXT NOT NULL,
    frames_extracted BOOLEAN DEFAULT FALSE,
    audio_extracted BOOLEAN DEFAULT FALSE,
    transcript_generated BOOLEAN DEFAULT FALSE,
    frames_sampled BOOLEAN DEFAULT FALSE,
    frame_indices JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(video_id)
);

CREATE INDEX idx_video_preprocess_video_id ON video_preprocess(video_id);

CREATE TABLE IF NOT EXISTS samples (
    sample_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    label TEXT,
    augment_idx INTEGER DEFAULT 0,
    selected_frames TEXT,
    selected_chunks TEXT,
    split TEXT DEFAULT 'train',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (sample_id, video_id)
);

CREATE INDEX idx_samples_video ON samples(video_id);
CREATE INDEX idx_samples_sample ON samples(sample_id);
CREATE INDEX idx_samples_label ON samples(label);
CREATE INDEX idx_samples_split ON samples(split);
CREATE INDEX idx_samples_sample_split ON samples(sample_id, split);


CREATE TABLE IF NOT EXISTS fusion_config (
    id SERIAL PRIMARY KEY,
    mode TEXT NOT NULL,
    class_name TEXT NOT NULL,
    w_text FLOAT NOT NULL,
    w_img FLOAT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE,
    UNIQUE(mode, class_name, is_active)
);

CREATE INDEX idx_fusion_config_mode ON fusion_config(mode);
CREATE INDEX idx_fusion_config_active ON fusion_config(is_active);

CREATE TABLE IF NOT EXISTS model_registry (
    id SERIAL PRIMARY KEY,
    mode TEXT NOT NULL,
    model_type TEXT NOT NULL,
    version TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT FALSE,
    metrics JSONB,
    training_config JSONB,
    best_epoch INTEGER,
    total_epochs INTEGER,
    training_time_seconds FLOAT
);

CREATE INDEX idx_model_registry_mode ON model_registry(mode);
CREATE INDEX idx_model_registry_type ON model_registry(model_type);
CREATE INDEX idx_model_registry_active ON model_registry(is_active);

CREATE TABLE IF NOT EXISTS search_results (
    dag_run_id TEXT PRIMARY KEY,
    videos JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP NOT NULL
);

CREATE INDEX idx_search_results_expires ON search_results(expires_at);


CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL,
    video_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    y_pred TEXT NOT NULL,
    p_text JSONB,
    p_img JSONB,
    p_final JSONB,
    confidence FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_predictions_video_id ON predictions(video_id);
CREATE INDEX idx_predictions_mode ON predictions(mode);
CREATE INDEX idx_predictions_created_at ON predictions(created_at);

CREATE TABLE IF NOT EXISTS training_metrics (
    id SERIAL,
    model_id INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    split TEXT NOT NULL,

    loss FLOAT NOT NULL,
    accuracy FLOAT NOT NULL,
    precision FLOAT NOT NULL,
    recall FLOAT NOT NULL,
    f1 FLOAT NOT NULL,

    per_class_metrics JSONB,

    confusion_matrix JSONB,

    learning_rate FLOAT,
    batch_size INTEGER,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    UNIQUE(model_id, epoch, split)
);

CREATE INDEX idx_training_metrics_model_id ON training_metrics(model_id);
CREATE INDEX idx_training_metrics_split ON training_metrics(split);
CREATE INDEX idx_training_metrics_epoch ON training_metrics(epoch);

CREATE TABLE IF NOT EXISTS sample_predictions (
    id SERIAL,
    model_id INTEGER NOT NULL,
    sample_id TEXT NOT NULL,
    true_label TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    confidence FLOAT,
    p_text JSONB,
    p_img JSONB,
    p_final JSONB,
    split TEXT DEFAULT 'val',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_id, sample_id)
);

CREATE INDEX idx_sample_predictions_model ON sample_predictions(model_id);
CREATE INDEX idx_sample_predictions_sample ON sample_predictions(sample_id);
CREATE INDEX idx_sample_predictions_labels ON sample_predictions(true_label, predicted_label);
CREATE INDEX idx_sample_predictions_split ON sample_predictions(split);

CREATE TABLE IF NOT EXISTS gate_weights (
    id SERIAL,
    model_id INTEGER NOT NULL,
    split TEXT DEFAULT 'val',
    gate_weights_data JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_id, split)
);

CREATE INDEX idx_gate_weights_model ON gate_weights(model_id);
CREATE INDEX idx_gate_weights_split ON gate_weights(split);


CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';


CREATE OR REPLACE FUNCTION cleanup_expired_search_results()
RETURNS TRIGGER AS $$
BEGIN
    DELETE FROM search_results WHERE expires_at < CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';



INSERT INTO fusion_config (mode, class_name, w_text, w_img, is_active)
VALUES
    ('ultra_light', 'Aggressive', 0.5, 0.5, TRUE),
    ('ultra_light', 'Superstition', 0.6, 0.4, TRUE),
    ('ultra_light', 'Safe', 0.5, 0.5, TRUE),
    ('ultra_light', 'Sexual', 0.2, 0.8, TRUE),
    ('balanced', 'Aggressive', 0.5, 0.5, TRUE),
    ('balanced', 'Superstition', 0.6, 0.4, TRUE),
    ('balanced', 'Safe', 0.5, 0.5, TRUE),
    ('balanced', 'Sexual', 0.2, 0.8, TRUE)
ON CONFLICT (mode, class_name, is_active) DO NOTHING;


CREATE TRIGGER update_videos_meta_timestamp BEFORE UPDATE ON videos_meta
FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_videos_content_timestamp BEFORE UPDATE ON videos_content
FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_video_preprocess_timestamp BEFORE UPDATE ON video_preprocess
FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_samples_timestamp BEFORE UPDATE ON samples
FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER cleanup_search_results_on_insert AFTER INSERT ON search_results
FOR EACH STATEMENT EXECUTE FUNCTION cleanup_expired_search_results();
