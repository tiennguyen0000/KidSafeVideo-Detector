-- ============================================================================
-- CITUS INITIALIZATION - FIXED VERSION for Citus 12.1
-- ============================================================================
-- This script:
-- 1. Installs Citus extension on coordinator
-- 2. Adds 4 worker nodes to cluster
-- 3. Enables distributed features
-- ============================================================================

-- Install Citus extension on coordinator
CREATE EXTENSION IF NOT EXISTS citus;

-- Create schema for distributed system metadata
CREATE SCHEMA IF NOT EXISTS citus_management;

-- ============================================================================
-- WORKER NODE REGISTRATION
-- ============================================================================

-- Add 4 worker nodes
SELECT * from citus_add_node('postgres_worker_1', 5432);
SELECT * from citus_add_node('postgres_worker_2', 5432);
SELECT * from citus_add_node('postgres_worker_3', 5432);
SELECT * from citus_add_node('postgres_worker_4', 5432);

-- Wait for nodes to be available
SELECT pg_sleep(2);

-- ============================================================================
-- VERIFY WORKER REGISTRATION
-- ============================================================================

-- Check registered nodes
SELECT nodeid, nodename, nodeport FROM pg_dist_node ORDER BY nodeid;

-- Get active worker nodes
SELECT * FROM citus_get_active_worker_nodes();

-- ============================================================================
-- CITUS CONFIGURATION (Coordinator)
-- ============================================================================

-- Set appropriate node count for query planning
SET citus.shard_count = 4;
SET citus.shard_replication_factor = 1;

-- Enable local execution for better performance
SET citus.enable_repartition_joins = on;
SET citus.enable_local_execution = on;

-- ============================================================================
-- CONFIGURE WORKERS
-- ============================================================================

-- Configure shard settings on all workers
SELECT run_command_on_workers('SET citus.shard_count = 4');
SELECT run_command_on_workers('SET citus.shard_replication_factor = 1');
SELECT run_command_on_workers('SET citus.enable_local_execution = on');

-- ============================================================================
-- VERIFY CITUS READINESS
-- ============================================================================

-- Check if all workers are registered
SELECT count(*) as total_workers FROM pg_dist_node;

-- Display Citus version
SELECT citus_version();

-- Display summary
SELECT 'Citus cluster initialized successfully!' as status;
