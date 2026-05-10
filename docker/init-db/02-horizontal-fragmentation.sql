-- ============================================================================
-- HORIZONTAL FRAGMENTATION - CITUS DISTRIBUTION CONFIGURATION
-- ============================================================================
-- Run on COORDINATOR node only.
-- Configures how tables are distributed across 4 worker nodes.
--
-- Distribution Methods:
-- - HASH: Distribute by hash of column value (videos by video_id)
-- - LIST: Distribute by exact list values (training_samples_v2 by split)
-- - RANGE: Distribute by range (predictions by created_at)
-- ============================================================================

-- ============================================================================
-- DROP TRIGGERS BEFORE DISTRIBUTION (Citus requirement)
-- ============================================================================
DROP TRIGGER IF EXISTS update_videos_meta_timestamp ON videos_meta;
DROP TRIGGER IF EXISTS update_videos_content_timestamp ON videos_content;
DROP TRIGGER IF EXISTS update_training_samples_v2_timestamp ON training_samples_v2;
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
-- - Ensure co-location (same video_id stays on same worker)
-- - Balance load evenly across 4 workers
-- - Enable local joins between videos and training_samples_v2

-- Distribute videos_meta table (hash by video_id, 4 shards)
SELECT create_distributed_table('videos_meta', 'video_id', colocate_with := 'none');

-- Distribute videos_content table (hash by video_id, co-located with videos_meta)
SELECT create_distributed_table('videos_content', 'video_id', colocate_with := 'videos_meta');

-- Distribute video_preprocess table (hash by video_id, co-located with videos_meta)
SELECT create_distributed_table('video_preprocess', 'video_id', colocate_with := 'videos_meta');

-- Distribute training_samples table (hash by video_id, co-located with videos_meta)
SELECT create_distributed_table('training_samples', 'video_id', colocate_with := 'videos_meta');

-- Distribute training_samples_v2 table (hash by video_id, co-located with videos_meta)
-- This is the PRIMARY training data table used by Ray workers
SELECT create_distributed_table('training_samples_v2', 'video_id', colocate_with := 'videos_meta');

-- ============================================================================
-- SECTION 2: DISTRIBUTE RESULT TABLES (CO-LOCATED WITH TRAINING DATA)
-- ============================================================================

-- Distribute predictions table (hash by video_id, co-located with videos_meta)
-- Alternative: Could use created_at for range partitioning, but hash by video_id simplifies joins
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

-- Enable repartition joins (needed if Ray queries data across shards)
SET citus.enable_repartition_joins = on;

-- Set task executor type to adaptive (good balance for mixed workloads)
SET citus.task_executor_type = 'adaptive';

-- ============================================================================
-- MIGRATION NOTES
-- ============================================================================
-- 
-- If migrating from single-node PostgreSQL:
-- 
-- 1. Backup single-node data:
--    pg_dump video_classifier > backup.sql
-- 
-- 2. On Citus coordinator, create empty schema (01-init-distributed.sql)
-- 
-- 3. Migrate data (after verifying schema):
--    SELECT master_copy_shard_placement(shardid, 'source_node', source_port, 
--                                       'dest_node', dest_port, TRUE)
--    OR use application-level ETL to insert data back
-- 
-- 4. Verify shards balanced:
--    SELECT shardid, sum(shardlength) FROM pg_dist_shard GROUP BY shardid;
--    (Should be roughly equal size)
-- 
-- 5. If imbalanced, rebalance:
--    SELECT rebalance_table_shards('videos_meta');
--    SELECT rebalance_table_shards('training_samples_v2');
--
-- ============================================================================
