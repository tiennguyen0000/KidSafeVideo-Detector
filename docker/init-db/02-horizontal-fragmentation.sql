-- ============================================================================
-- HORIZONTAL FRAGMENTATION - CITUS DISTRIBUTION CONFIGURATION
-- ============================================================================
-- Run on COORDINATOR node only.
-- Configures how tables are distributed across 4 worker nodes.
--
-- Distribution Methods:
-- - HASH: Distribute by hash of the partition key
-- - REFERENCE: Replicate small lookup tables to every worker
-- ============================================================================

-- ============================================================================
-- DROP TRIGGERS BEFORE DISTRIBUTION (Citus requirement)
-- ============================================================================
DROP TRIGGER IF EXISTS update_videos_meta_timestamp ON videos_meta;
DROP TRIGGER IF EXISTS update_videos_content_timestamp ON videos_content;
DROP TRIGGER IF EXISTS update_samples_timestamp ON samples;
DROP TRIGGER IF EXISTS update_search_results_timestamp ON search_results;

-- ============================================================================
-- SECTION 0: CREATE REFERENCE TABLES FIRST (before distributed tables that reference them)
-- ============================================================================

-- Replicate fusion_config on all workers
SELECT create_reference_table('fusion_config');

-- Replicate model_registry on all workers
SELECT create_reference_table('model_registry');

-- Replicate search_results on all workers (optional, for cache locality)
SELECT create_reference_table('search_results');

-- ============================================================================
-- SECTION 1: DISTRIBUTE PRIMARY TABLES (HASH by video_id)
-- ============================================================================
-- These tables are distributed by video_id hash to:
-- - Ensure colocation (same video_id stays on the same worker)
-- - Balance load evenly across 4 workers
-- - Enable local joins between video-centric tables

-- Distribute videos_meta table (hash by video_id, 4 shards)
SELECT create_distributed_table('videos_meta', 'video_id', colocate_with := 'none');

-- Distribute videos_content table (hash by video_id, co-located with videos_meta)
SELECT create_distributed_table('videos_content', 'video_id', colocate_with := 'videos_meta');

-- Distribute video_preprocess table (hash by video_id, co-located with videos_meta)
SELECT create_distributed_table('video_preprocess', 'video_id', colocate_with := 'videos_meta');

-- Distribute samples table (hash by video_id, co-located with videos_meta)
-- This is the primary sample-level table used by preprocessing, training, and inference.
SELECT create_distributed_table('samples', 'video_id', colocate_with := 'videos_meta');

-- ============================================================================
-- SECTION 2: DISTRIBUTE RESULT TABLES (CO-LOCATED WITH TRAINING DATA)
-- ============================================================================

-- Distribute predictions table (hash by video_id, co-located with videos_meta)
SELECT create_distributed_table('predictions', 'video_id', colocate_with := 'videos_meta');

-- Distribute training_metrics table (hash by model_id, NOT co-located with samples)
-- Reason: model_id queries group by epoch/split; doesn't join with sample data frequently
SELECT create_distributed_table('training_metrics', 'model_id');

-- Distribute sample_predictions table (hash by model_id, co-located with training_metrics)
-- This allows efficient error analysis queries: filter by model_id + split, then analyze predictions
SELECT create_distributed_table('sample_predictions', 'model_id', colocate_with := 'training_metrics');

-- Distribute gate_weights table (hash by model_id, co-located with training_metrics)
SELECT create_distributed_table('gate_weights', 'model_id', colocate_with := 'training_metrics');

-- ============================================================================
-- VERIFICATION: Check distribution status (SIMPLIFIED QUERIES)
-- ============================================================================

-- View all distributed tables
SELECT table_name, citus_table_type, distribution_column, shard_count 
FROM citus_tables 
ORDER BY table_name;

-- Count total shards
SELECT 
    'Total Shards' as metric,
    count(*) as count
FROM pg_dist_shard;

-- Count reference tables
SELECT 
    'Reference Tables' as metric,
    count(*) as count
FROM citus_tables
WHERE citus_table_type = 'reference';

-- View colocation groups
SELECT 
    colocation_id,
    table_name,
    citus_table_type
FROM citus_tables
WHERE colocation_id IS NOT NULL
ORDER BY colocation_id, table_name;
SET citus.enable_local_execution = on;

-- Enable repartition joins (needed if Spark queries data across shards)
SET citus.enable_repartition_joins = on;

-- Set task executor type to adaptive (good balance for mixed workloads)
SET citus.task_executor_type = 'adaptive';
