-- ============================================================================
-- CITUS INITIALIZATION - FIXED for Citus 12.1
-- ============================================================================
-- This script initializes the Citus distributed cluster

-- Install Citus extension on coordinator
CREATE EXTENSION IF NOT EXISTS citus;

-- Create schema for distributed system metadata
CREATE SCHEMA IF NOT EXISTS citus_management;

-- ============================================================================
-- WORKER NODE REGISTRATION
-- ============================================================================

DO $$
DECLARE
    worker_name TEXT;
    workers TEXT[] := ARRAY[
        'postgres_worker_1',
        'postgres_worker_2',
        'postgres_worker_3',
        'postgres_worker_4'
    ];
    attempt_count INTEGER;
BEGIN
    FOREACH worker_name IN ARRAY workers
    LOOP
        attempt_count := 0;

        LOOP
            BEGIN
                PERFORM citus_add_node(worker_name, 5432);
                EXIT;
            EXCEPTION
                WHEN OTHERS THEN
                    attempt_count := attempt_count + 1;
                    IF attempt_count >= 30 THEN
                        RAISE EXCEPTION 'Could not register worker % after % attempts: %',
                            worker_name, attempt_count, SQLERRM;
                    END IF;
                    PERFORM pg_sleep(2);
            END;
        END LOOP;
    END LOOP;
END;
$$;

-- ============================================================================
-- VERIFY WORKER REGISTRATION
-- ============================================================================

-- Check registered nodes
SELECT nodeid, nodename, nodeport FROM pg_dist_node ORDER BY nodeid;

-- Get active worker nodes (simplified query for Citus 12.1)
SELECT * FROM citus_get_active_worker_nodes();

-- ============================================================================
-- CITUS CONFIGURATION (Coordinator)
-- ============================================================================

-- Persist the effective sharding settings before distributed tables are created
-- in later init scripts. Session-level SETs in this file do not carry over to
-- the next init script connection, so we use ALTER SYSTEM + reload.
ALTER SYSTEM SET citus.shard_count = 32;
ALTER SYSTEM SET citus.shard_replication_factor = 2;
SELECT pg_reload_conf();

-- Apply the same settings to the current session so any checks in this script
-- observe the final values immediately.
SET citus.shard_count = 32;
SET citus.shard_replication_factor = 2;

-- Enable local execution for better performance
SET citus.enable_repartition_joins = on;
SET citus.enable_local_execution = on;

-- ============================================================================
-- CONFIGURE WORKERS
-- ============================================================================

-- Configure shard settings on all workers
SELECT run_command_on_workers('SET citus.shard_count = 32');
SELECT run_command_on_workers('SET citus.shard_replication_factor = 2');
SELECT run_command_on_workers('SET citus.enable_local_execution = on');

-- ============================================================================
-- VERIFY CITUS READINESS
-- ============================================================================

-- Check if all workers are registered
SELECT count(*) as total_workers FROM pg_dist_node;

-- Display Citus version
SELECT citus_version();
