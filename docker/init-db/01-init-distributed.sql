-- ============================================================================
-- DISTRIBUTED SCHEMA - PHASE 1: CORE TABLES (Citus Distribution)
-- ============================================================================
-- Run on COORDINATOR node only. Citus automatically replicates schema to workers.
-- 
-- Distribution Strategy:
-- - videos, training_samples_v2, predictions: DISTRIBUTED (hash/list/range sharding)
-- - fusion_config, model_registry: REFERENCE (100% replicated on all workers)
-- - training_metrics, sample_predictions: DISTRIBUTED (with colocation)
--
-- This replaces 01-init.sql for Citus deployments
-- ============================================================================

-- ============================================================================
-- VERTICAL FRAGMENTATION: Split videos table
-- ============================================================================

-- Create lightweight videos_meta table (frequently accessed metadata)
CREATE TABLE IF NOT EXISTS videos_meta (
    video_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    label TEXT,  -- NULL for inference-only videos
    status_preprocess TEXT DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_videos_meta_status ON videos_meta(status_preprocess);
CREATE INDEX idx_videos_meta_label ON videos_meta(label);
CREATE INDEX idx_videos_meta_created_at ON videos_meta(created_at);

-- Create videos_content table (heavy content, lazy-loaded)
CREATE TABLE IF NOT EXISTS videos_content (
    video_id TEXT PRIMARY KEY,
    title TEXT,
    transcript TEXT,  -- Large text/JSONB, only load when needed
    storage_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_videos_content FOREIGN KEY (video_id) 
        REFERENCES videos_meta(video_id) ON DELETE CASCADE
);

CREATE INDEX idx_videos_content_storage ON videos_content(storage_path);

-- ============================================================================
-- PHASE 1: HORIZONTAL FRAGMENTATION - DISTRIBUTED TABLES
-- ============================================================================

-- Create video_preprocess table (distributed, co-located with videos_meta)
CREATE TABLE IF NOT EXISTS video_preprocess (
    id SERIAL,  -- Local serial, not globally unique (acceptable for Citus)
    video_id TEXT NOT NULL,
    frames_extracted BOOLEAN DEFAULT FALSE,
    audio_extracted BOOLEAN DEFAULT FALSE,
    transcript_generated BOOLEAN DEFAULT FALSE,
    frames_sampled BOOLEAN DEFAULT FALSE,
    frame_indices JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(video_id),
    CONSTRAINT fk_video_preprocess FOREIGN KEY (video_id) 
        REFERENCES videos_meta(video_id) ON DELETE CASCADE
);

CREATE INDEX idx_video_preprocess_video_id ON video_preprocess(video_id);

-- Create training_samples table (distributed)
CREATE TABLE IF NOT EXISTS training_samples (
    id SERIAL,
    video_id TEXT NOT NULL,
    label TEXT NOT NULL,
    frame_indices JSONB,
    transcript_available BOOLEAN DEFAULT FALSE,
    mode_ready TEXT,
    split TEXT DEFAULT 'train',  -- 'train', 'val', 'test'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_training_samples FOREIGN KEY (video_id) 
        REFERENCES videos_meta(video_id) ON DELETE CASCADE
);

CREATE INDEX idx_training_samples_video_id ON training_samples(video_id);
CREATE INDEX idx_training_samples_split ON training_samples(split);
CREATE INDEX idx_training_samples_label ON training_samples(label);

-- Create training_samples_v2 table (PRIMARY - distributed by video_id, co-located with videos)
CREATE TABLE IF NOT EXISTS training_samples_v2 (
    sample_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    label TEXT,  -- NULL for inference samples
    augment_idx INTEGER DEFAULT 0,
    selected_frames TEXT,  -- JSON array of frame indices
    selected_chunks TEXT,  -- JSON array of chunk indices
    split TEXT DEFAULT 'train',  -- 'train', 'val', 'test', 'inference'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (sample_id, video_id),  -- Composite key includes partition column
    CONSTRAINT fk_training_samples_v2 FOREIGN KEY (video_id) 
        REFERENCES videos_meta(video_id) ON DELETE CASCADE
);

CREATE INDEX idx_training_samples_v2_video ON training_samples_v2(video_id);
CREATE INDEX idx_training_samples_v2_label ON training_samples_v2(label);
CREATE INDEX idx_training_samples_v2_split ON training_samples_v2(split);
CREATE INDEX idx_training_samples_v2_sample_split ON training_samples_v2(sample_id, split);

-- ============================================================================
-- PHASE 2: REFERENCE TABLES (100% Replicated on All Workers)
-- ============================================================================

-- Create fusion_config table (reference - replicated on all workers)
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

-- Create model_registry table (reference - replicated on all workers)
CREATE TABLE IF NOT EXISTS model_registry (
    id SERIAL PRIMARY KEY,
    mode TEXT NOT NULL,  -- 'balanced' or 'ultra_light'
    model_type TEXT NOT NULL,  -- 'text', 'image', 'fusion', 'fusion_gated', etc.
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

-- Create search_results table (reference - optional, for cache locality)
CREATE TABLE IF NOT EXISTS search_results (
    dag_run_id TEXT PRIMARY KEY,
    videos JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP NOT NULL
);

CREATE INDEX idx_search_results_expires ON search_results(expires_at);

-- ============================================================================
-- PHASE 3: DISTRIBUTED RESULT TABLES (Co-located with training_samples_v2)
-- ============================================================================

-- Create predictions table (distributed by created_at for range partitioning)
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL,
    video_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    y_pred TEXT NOT NULL,
    p_text JSONB,
    p_img JSONB,
    p_final JSONB,
    confidence FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_predictions FOREIGN KEY (video_id) 
        REFERENCES videos_meta(video_id) ON DELETE CASCADE
);

CREATE INDEX idx_predictions_video_id ON predictions(video_id);
CREATE INDEX idx_predictions_mode ON predictions(mode);
CREATE INDEX idx_predictions_created_at ON predictions(created_at);

-- Create training_metrics table (distributed by model_id)
CREATE TABLE IF NOT EXISTS training_metrics (
    id SERIAL,
    model_id INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    split TEXT NOT NULL,  -- 'train', 'val', 'test'
    
    -- Overall metrics
    loss FLOAT NOT NULL,
    accuracy FLOAT NOT NULL,
    precision FLOAT NOT NULL,
    recall FLOAT NOT NULL,
    f1 FLOAT NOT NULL,
    
    -- Per-class metrics (JSONB)
    per_class_metrics JSONB,
    
    -- Confusion matrix
    confusion_matrix JSONB,
    
    -- Training info
    learning_rate FLOAT,
    batch_size INTEGER,
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    UNIQUE(model_id, epoch, split),
    CONSTRAINT fk_training_metrics FOREIGN KEY (model_id) 
        REFERENCES model_registry(id) ON DELETE CASCADE
);

CREATE INDEX idx_training_metrics_model_id ON training_metrics(model_id);
CREATE INDEX idx_training_metrics_split ON training_metrics(split);
CREATE INDEX idx_training_metrics_epoch ON training_metrics(epoch);

-- Create sample_predictions table (distributed by sample_id hash, or co-located with training_samples_v2)
CREATE TABLE IF NOT EXISTS sample_predictions (
    id SERIAL,
    model_id INTEGER NOT NULL,
    sample_id TEXT NOT NULL,  -- References training_samples_v2.sample_id
    true_label TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    confidence FLOAT,
    p_text JSONB,      -- Text model probabilities
    p_img JSONB,       -- Image model probabilities
    p_final JSONB,     -- Final fused probabilities
    split TEXT DEFAULT 'val',  -- 'train', 'val', 'test'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_id, sample_id),
    CONSTRAINT fk_sample_predictions FOREIGN KEY (model_id) 
        REFERENCES model_registry(id) ON DELETE CASCADE
);

CREATE INDEX idx_sample_predictions_model ON sample_predictions(model_id);
CREATE INDEX idx_sample_predictions_sample ON sample_predictions(sample_id);
CREATE INDEX idx_sample_predictions_labels ON sample_predictions(true_label, predicted_label);
CREATE INDEX idx_sample_predictions_split ON sample_predictions(split);

-- Create gate_weights table (distributed by model_id)
CREATE TABLE IF NOT EXISTS gate_weights (
    id SERIAL,
    model_id INTEGER NOT NULL,
    split TEXT DEFAULT 'val',  -- 'train', 'val'
    gate_weights_data JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_id, split),
    CONSTRAINT fk_gate_weights FOREIGN KEY (model_id) 
        REFERENCES model_registry(id) ON DELETE CASCADE
);

CREATE INDEX idx_gate_weights_model ON gate_weights(model_id);
CREATE INDEX idx_gate_weights_split ON gate_weights(split);

-- ============================================================================
-- PHASE 4: FUNCTIONS & TRIGGERS (replicated to workers automatically)
-- ============================================================================

-- Create function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- NOTE: Triggers on distributed tables will be created AFTER distribution
-- For now, skip triggers on tables that will be distributed (videos_meta, videos_content, etc.)
-- Citus requires triggers to be defined on distributed tables after distribution

-- Create function to auto-cleanup expired search results
-- (search_results will be a reference table, so trigger can be created now)
CREATE OR REPLACE FUNCTION cleanup_expired_search_results()
RETURNS TRIGGER AS $$
BEGIN
    DELETE FROM search_results WHERE expires_at < CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Trigger to cleanup on insert (lazy cleanup)
-- NOTE: Creating after search_results becomes a reference table

-- ============================================================================
-- PHASE 5: DEFAULT DATA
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
-- NEXT: Run 02-horizontal-fragmentation.sql to configure Citus distribution
-- ============================================================================
