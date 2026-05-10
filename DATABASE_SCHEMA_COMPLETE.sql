-- ============================================================================
-- VIDEO CLASSIFIER DATABASE SCHEMA - COMPLETE
-- ============================================================================
-- This file consolidates all database creation SQL from:
--   01-init.sql
--   02-remove-mode-column.sql
--   03-add-training-metrics.sql
--   04-add-search-results.sql
--   05-add-sample-predictions.sql
--   06-add-gate-weights.sql
-- ============================================================================

-- ============================================================================
-- PHASE 1: CORE TABLES
-- ============================================================================

-- Create videos table
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    label TEXT,  -- NULL for inference-only videos (not used for training)
    title TEXT,  -- Video title
    transcript TEXT,
    storage_path TEXT,
    status_preprocess TEXT DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_videos_status ON videos(status_preprocess);
CREATE INDEX idx_videos_label ON videos(label);
CREATE INDEX idx_videos_created_at ON videos(created_at);

-- Create video_preprocess table for tracking preprocessing steps
CREATE TABLE IF NOT EXISTS video_preprocess (
    id SERIAL PRIMARY KEY,
    video_id TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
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

-- Create training_samples table
CREATE TABLE IF NOT EXISTS training_samples (
    id SERIAL PRIMARY KEY,
    video_id TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    frame_indices JSONB,
    transcript_available BOOLEAN DEFAULT FALSE,
    mode_ready TEXT,
    split TEXT DEFAULT 'train',  -- 'train', 'val', 'test'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_training_samples_video_id ON training_samples(video_id);
CREATE INDEX idx_training_samples_split ON training_samples(split);
CREATE INDEX idx_training_samples_label ON training_samples(label);

-- Create training_samples_v2 table (pre-generated with augmentation)
CREATE TABLE IF NOT EXISTS training_samples_v2 (
    sample_id TEXT PRIMARY KEY,
    video_id TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
    label TEXT,  -- NULL for inference samples
    augment_idx INTEGER DEFAULT 0,
    selected_frames TEXT,  -- JSON array of frame indices
    selected_chunks TEXT,  -- JSON array of chunk indices
    split TEXT DEFAULT 'train',  -- 'train', 'val', 'test', 'inference'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_training_samples_v2_video ON training_samples_v2(video_id);
CREATE INDEX idx_training_samples_v2_label ON training_samples_v2(label);
CREATE INDEX idx_training_samples_v2_split ON training_samples_v2(split);

-- ============================================================================
-- PHASE 2: CONFIGURATION & MODEL REGISTRY
-- ============================================================================

-- Create fusion_config table
CREATE TABLE IF NOT EXISTS fusion_config (
    id SERIAL PRIMARY KEY,
    mode TEXT NOT NULL,  -- 'balanced' or 'ultra_light'
    class_name TEXT NOT NULL,
    w_text FLOAT NOT NULL,
    w_img FLOAT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE,
    UNIQUE(mode, class_name, is_active)
);

CREATE INDEX idx_fusion_config_mode ON fusion_config(mode);
CREATE INDEX idx_fusion_config_active ON fusion_config(is_active);

-- Create model_registry table
CREATE TABLE IF NOT EXISTS model_registry (
    id SERIAL PRIMARY KEY,
    mode TEXT NOT NULL,  -- 'balanced' or 'ultra_light'
    model_type TEXT NOT NULL,  -- 'text', 'image', 'fusion', 'fusion_gated', etc.
    version TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT FALSE,
    metrics JSONB,
    training_config JSONB,  -- Added in migration 03
    best_epoch INTEGER,  -- Added in migration 03
    total_epochs INTEGER,  -- Added in migration 03
    training_time_seconds FLOAT  -- Added in migration 03
);

CREATE INDEX idx_model_registry_mode ON model_registry(mode);
CREATE INDEX idx_model_registry_type ON model_registry(model_type);
CREATE INDEX idx_model_registry_active ON model_registry(is_active);

-- ============================================================================
-- PHASE 3: PREDICTIONS & RESULTS
-- ============================================================================

-- Create predictions table
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    video_id TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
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

-- Create training_metrics table (from migration 03)
CREATE TABLE IF NOT EXISTS training_metrics (
    id SERIAL PRIMARY KEY,
    model_id INTEGER REFERENCES model_registry(id) ON DELETE CASCADE,
    epoch INTEGER NOT NULL,
    split TEXT NOT NULL,  -- 'train', 'val', 'test'
    
    -- Overall metrics
    loss FLOAT NOT NULL,
    accuracy FLOAT NOT NULL,
    precision FLOAT NOT NULL,
    recall FLOAT NOT NULL,
    f1 FLOAT NOT NULL,
    
    -- Per-class metrics (JSONB)
    per_class_metrics JSONB,  -- {class_name: {precision, recall, f1}}
    
    -- Confusion matrix
    confusion_matrix JSONB,  -- [[tp, fp], [fn, tn]] for each class
    
    -- Training info
    learning_rate FLOAT,
    batch_size INTEGER,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    UNIQUE(model_id, epoch, split)
);

CREATE INDEX idx_training_metrics_model_id ON training_metrics(model_id);
CREATE INDEX idx_training_metrics_split ON training_metrics(split);
CREATE INDEX idx_training_metrics_epoch ON training_metrics(epoch);

-- Create sample_predictions table (from migration 05)
-- Stores per-sample predictions from training for error analysis
CREATE TABLE IF NOT EXISTS sample_predictions (
    id SERIAL PRIMARY KEY,
    model_id INTEGER REFERENCES model_registry(id) ON DELETE CASCADE,
    sample_id TEXT NOT NULL,  -- References training_samples_v2.sample_id
    true_label TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    confidence FLOAT,
    p_text JSONB,      -- Text model probabilities
    p_img JSONB,       -- Image model probabilities  
    p_final JSONB,     -- Final fused probabilities
    split TEXT DEFAULT 'val',  -- 'train', 'val', 'test'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_id, sample_id)
);

CREATE INDEX idx_sample_predictions_model ON sample_predictions(model_id);
CREATE INDEX idx_sample_predictions_sample ON sample_predictions(sample_id);
CREATE INDEX idx_sample_predictions_labels ON sample_predictions(true_label, predicted_label);
CREATE INDEX idx_sample_predictions_split ON sample_predictions(split);

-- Create gate_weights table (from migration 06)
-- Stores gated fusion analysis data
CREATE TABLE IF NOT EXISTS gate_weights (
    id SERIAL PRIMARY KEY,
    model_id INTEGER REFERENCES model_registry(id) ON DELETE CASCADE,
    split TEXT DEFAULT 'val',  -- 'train', 'val'
    gate_weights_data JSONB NOT NULL,  -- Per-class gate weight statistics
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_id, split)
);

CREATE INDEX idx_gate_weights_model ON gate_weights(model_id);
CREATE INDEX idx_gate_weights_split ON gate_weights(split);

-- ============================================================================
-- PHASE 4: CACHING & SEARCH
-- ============================================================================

-- Create search_results table (from migration 04)
-- For caching video search results across containers
CREATE TABLE IF NOT EXISTS search_results (
    dag_run_id TEXT PRIMARY KEY,
    videos JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP NOT NULL
);

CREATE INDEX idx_search_results_expires ON search_results(expires_at);

-- ============================================================================
-- PHASE 5: FUNCTIONS & TRIGGERS
-- ============================================================================

-- Create function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create triggers for updated_at
CREATE TRIGGER update_videos_updated_at BEFORE UPDATE ON videos
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_video_preprocess_updated_at BEFORE UPDATE ON video_preprocess
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_training_samples_v2_updated_at BEFORE UPDATE ON training_samples_v2
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Create function to auto-cleanup expired search results
CREATE OR REPLACE FUNCTION cleanup_expired_search_results()
RETURNS TRIGGER AS $$
BEGIN
    DELETE FROM search_results WHERE expires_at < CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Trigger to cleanup on insert (lazy cleanup)
CREATE TRIGGER cleanup_search_results_on_insert
    AFTER INSERT ON search_results
    FOR EACH STATEMENT EXECUTE FUNCTION cleanup_expired_search_results();

-- ============================================================================
-- PHASE 6: DEFAULT DATA
-- ============================================================================

-- Insert default fusion weights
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

-- ============================================================================
-- ============================================================================
-- Schema complete. Total objects:
-- - 11 tables
-- - 23 indexes
-- - 2 functions
-- - 4 triggers
-- - 8 default fusion config rows
-- ============================================================================
