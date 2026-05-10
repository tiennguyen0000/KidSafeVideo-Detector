-- ============================================================================
-- VERIFICATION & DIAGNOSTICS - After Citus Cluster Setup
-- ============================================================================
-- Run these queries on COORDINATOR to verify distribution, performance,
-- and identify potential bottlenecks.
-- ============================================================================

-- ============================================================================
-- SECTION 1: CLUSTER HEALTH CHECK
-- ============================================================================

-- Check if all worker nodes are active
SELECT 
    node_id,
    node_name,
    node_port,
    active,
    node_type,
    CASE WHEN active THEN 'HEALTHY' ELSE 'DOWN' END as status
FROM citus_get_active_worker_nodes()
ORDER BY node_name;

-- Count nodes
SELECT 'Total Active Workers' as metric, count(*) as count FROM citus_get_active_worker_nodes();

-- Get Citus version
SELECT citus_version() as "Citus Version";

-- ============================================================================
-- SECTION 2: DISTRIBUTED TABLE INVENTORY
-- ============================================================================

-- List all distributed and reference tables
SELECT 
    table_schema,
    table_name,
    citus_table_type,
    column_name as distribution_column,
    colocation_id,
    shard_count
FROM citus_tables
WHERE table_schema NOT IN ('pg_catalog', 'citus_metadata', 'information_schema')
ORDER BY table_schema, table_name;

-- Count shards per table
SELECT 
    t.table_name,
    citus_table_type,
    count(s.shardid) as shard_count,
    sum(s.shardlength) / 1024.0 / 1024.0 as size_mb
FROM citus_tables t
LEFT JOIN pg_dist_shard s ON t.table_name::regclass = s.logicalrelid
WHERE t.table_schema = 'public'
GROUP BY t.table_name, citus_table_type
ORDER BY size_mb DESC;

-- ============================================================================
-- SECTION 3: SHARD DISTRIBUTION & BALANCE
-- ============================================================================

-- Show shard distribution across workers (should be roughly equal)
SELECT 
    w.node_name,
    count(distinct p.shardid) as shard_count,
    sum(s.shardlength) / 1024.0 / 1024.0 as size_mb,
    ROUND(100.0 * sum(s.shardlength) / (SELECT sum(shardlength) FROM pg_dist_shard), 2) as percent_total
FROM pg_dist_placement p
JOIN pg_dist_shard s ON p.shardid = s.shardid
JOIN pg_dist_node w ON p.nodeid = w.nodeid
WHERE p.shardstate = 1  -- Only active placements
GROUP BY w.node_name
ORDER BY size_mb DESC;

-- Show tables on each worker
SELECT 
    t.table_name,
    w.node_name,
    count(distinct p.shardid) as shard_count_on_worker,
    sum(s.shardlength) / 1024.0 / 1024.0 as size_mb_on_worker
FROM pg_dist_shard s
JOIN pg_dist_placement p ON s.shardid = p.shardid
JOIN pg_dist_node w ON p.nodeid = w.nodeid
JOIN citus_tables t ON s.logicalrelid = t.table_name::regclass
WHERE t.table_schema = 'public' AND p.shardstate = 1
GROUP BY t.table_name, w.node_name
ORDER BY t.table_name, w.node_name;

-- ============================================================================
-- SECTION 4: CO-LOCATION VERIFICATION
-- ============================================================================

-- Show colocation groups (tables that should JOIN locally)
SELECT 
    colocation_id,
    table_name,
    citus_table_type,
    distribution_column
FROM citus_tables
WHERE colocation_id IS NOT NULL
ORDER BY colocation_id, table_name;

-- Verify videos_meta colocation group members
SELECT 
    t.table_name,
    t.distribution_column,
    count(s.shardid) as shard_count,
    sum(s.shardlength) / 1024.0 / 1024.0 as size_mb
FROM citus_tables t
LEFT JOIN pg_dist_shard s ON t.table_name::regclass = s.logicalrelid
WHERE t.colocation_id = (SELECT colocation_id FROM citus_tables WHERE table_name = 'videos_meta')
GROUP BY t.table_name, t.distribution_column
ORDER BY t.table_name;

-- ============================================================================
-- SECTION 5: REFERENCE TABLE REPLICATION STATUS
-- ============================================================================

-- Show reference tables (should exist on all workers)
SELECT 
    table_name,
    'reference' as table_type,
    count(distinct p.nodeid) as replicas_count
FROM citus_tables t
LEFT JOIN pg_dist_shard s ON t.table_name::regclass = s.logicalrelid
LEFT JOIN pg_dist_placement p ON s.shardid = p.shardid
WHERE t.citus_table_type = 'reference'
GROUP BY table_name
ORDER BY table_name;

-- Verify fusion_config replicated on all 4 workers
SELECT 
    w.node_name,
    count(*) as fusion_config_row_count
FROM pg_dist_shard s
JOIN pg_dist_placement p ON s.shardid = p.shardid
JOIN pg_dist_node w ON p.nodeid = w.nodeid
WHERE s.logicalrelid = 'fusion_config'::regclass
GROUP BY w.node_name
UNION ALL
SELECT 'Coordinator Local Copy' as node_name, count(*) FROM fusion_config
ORDER BY node_name;

-- ============================================================================
-- SECTION 6: QUERY PERFORMANCE & LOCALITY
-- ============================================================================

-- Example 1: Test LOCAL JOIN performance
-- Expected: Should execute entirely on worker shard, ~1-5ms
EXPLAIN (ANALYZE, COSTS, BUFFERS, VERBOSE)
SELECT 
    ts.sample_id,
    ts.label,
    vm.filename,
    vm.status_preprocess
FROM training_samples_v2 ts
JOIN videos_meta vm ON ts.video_id = vm.video_id
WHERE ts.split = 'train'
LIMIT 1000;

-- Example 2: Test REFERENCE TABLE LOCAL READ
-- Expected: Should read from coordinator replica, ~1ms
EXPLAIN (ANALYZE, COSTS)
SELECT * FROM fusion_config WHERE mode = 'balanced' AND is_active = TRUE;

-- Example 3: Test BATCH INSERT distribution
-- Expected: Should route to multiple workers (not coordinator bottleneck)
EXPLAIN (ANALYZE, COSTS)
INSERT INTO predictions (video_id, mode, y_pred, confidence)
VALUES 
    ('vid-001', 'balanced', 'safe', 0.95),
    ('vid-002', 'balanced', 'aggressive', 0.87),
    ('vid-003', 'balanced', 'sexual', 0.76);

-- ============================================================================
-- SECTION 7: INDEX HEALTH & BLOAT
-- ============================================================================

-- Check index sizes per table
SELECT 
    t.table_name,
    i.indexname,
    pg_size_pretty(pg_relation_size(i.indexrelid)) as index_size
FROM pg_indexes i
JOIN citus_tables t ON i.tablename = t.table_name
WHERE i.schemaname = 'public'
ORDER BY pg_relation_size(i.indexrelid) DESC;

-- ============================================================================
-- SECTION 8: WRITE PERFORMANCE DIAGNOSTICS
-- ============================================================================

-- Check for blocked writes or locks
SELECT 
    schemaname,
    tablename,
    idx,
    idx_scan,
    idx_tup_read,
    idx_tup_fetch
FROM pg_stat_user_indexes
WHERE schemaname = 'public'
ORDER BY idx_scan DESC;

-- Monitor table scan stats
SELECT 
    schemaname,
    relname,
    seq_scan,
    seq_tup_read,
    idx_scan,
    idx_tup_fetch,
    n_tup_ins,
    n_tup_upd,
    n_tup_del
FROM pg_stat_user_tables
WHERE schemaname = 'public'
ORDER BY relname;

-- ============================================================================
-- SECTION 9: RAY WORKER INTEGRATION CHECKS
-- ============================================================================

-- Test: Can coordinator reach all workers?
SELECT run_command_on_workers('SELECT now()') as worker_ping;

-- Test: Reference table accessible from worker
SELECT run_command_on_workers(
    'SELECT count(*) FROM fusion_config'
) as fusion_config_count_on_worker;

-- Test: Local join works on worker
SELECT run_command_on_workers($$
    SELECT count(*) FROM training_samples_v2 ts
    JOIN videos_meta vm ON ts.video_id = vm.video_id
    WHERE ts.split = 'train'
$$) as local_join_count;

-- ============================================================================
-- SECTION 10: RECOMMENDATIONS
-- ============================================================================

-- IF any shard size is >2x mean (imbalance detected):
-- SELECT rebalance_table_shards('videos_meta');
-- SELECT rebalance_table_shards('training_samples_v2');
-- SELECT rebalance_table_shards('predictions');

-- IF write throughput is low, check:
-- - max_connections on coordinator (default 100, might need increase)
-- - shared_buffers, work_mem, effective_cache_size
-- - Enable connection pooling (PgBouncer) between API and coordinator

-- IF reference table reads lag, consider:
-- - Reducing CACHE_TTL_SECONDS in Ray worker code
-- - Querying model_registry directly instead of caching
-- - Using logical replication slots for stronger consistency

-- ============================================================================
-- USAGE:
-- psql -h coordinator_host -U video_classifier -d video_classifier -f 03-verify-citus.sql
-- ============================================================================
