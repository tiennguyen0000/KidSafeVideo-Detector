"""
Ray Worker Example: Using CitusDatabaseClient for Local Joins on Distributed Data

This example shows how a Ray worker:
1. Connects to Citus coordinator
2. Loads reference tables locally (fusion_config, model_registry)
3. Fetches training data for its assigned shards
4. Performs co-located joins (videos_meta ⋈ training_samples_v2)
5. Processes results locally without network overhead
"""

import ray
import logging
from typing import List, Dict, Any
from datetime import datetime
import sys
sys.path.insert(0, '/workspace/backend')

from common.io.citus_client import CitusDatabaseClient, RayWorkerDBContext

logger = logging.getLogger(__name__)

# ============================================================================
# EXAMPLE 1: Basic Ray Worker with Citus Connection
# ============================================================================

@ray.remote
def ray_worker_fetch_training_data(worker_id: int, video_ids: List[str]):
    """
    Ray worker that fetches training data for assigned video_ids.
    
    Data locality: Since training_samples_v2 is co-located with videos_meta
    by video_id, Citus will route queries to the worker holding that shard.
    """
    
    logger.info(f"Worker {worker_id}: Starting job for {len(video_ids)} videos")
    
    # Initialize Citus client with connection pooling
    db = CitusDatabaseClient(
        host='postgres_coordinator',
        port=5432,
        database='video_classifier',
        user='video_classifier',
        password='changeme123'
    )
    
    try:
        # Load reference tables into worker memory (one-time cost)
        fusion_config = db.load_fusion_config_cache()
        logger.info(f"Worker {worker_id}: Loaded {len(fusion_config)} fusion configs")
        
        # Fetch training data with co-located join
        # Query: Get all training samples for assigned videos + their video metadata
        # This join runs LOCAL on the worker shard (zero network cost!)
        query = """
        SELECT 
            v.video_id,
            v.filename,
            v.status,
            t.sample_id,
            t.label,
            t.split,
            t.selected_frames,
            t.selected_chunks
        FROM videos_meta v
        INNER JOIN training_samples_v2 t ON v.video_id = t.video_id
        WHERE v.video_id = ANY(%s)
        ORDER BY v.video_id, t.sample_id
        """
        
        results = db.execute_query(query, (video_ids,))
        logger.info(f"Worker {worker_id}: Fetched {len(results)} rows")
        
        # Process locally
        processed_data = {
            'worker_id': worker_id,
            'total_rows': len(results),
            'video_count': len(set(row[0] for row in results)),
            'sample_count': len(results),
            'fusion_configs': len(fusion_config),
            'timestamp': datetime.now().isoformat()
        }
        
        return processed_data
        
    finally:
        db.close()


# ============================================================================
# EXAMPLE 2: Ray Worker with Context Manager (Cleaner)
# ============================================================================

@ray.remote
def ray_worker_with_context(worker_id: int, video_ids: List[str]):
    """
    Using RayWorkerDBContext for cleaner resource management.
    """
    
    logger.info(f"Worker {worker_id}: Context-based job")
    
    with RayWorkerDBContext(
        host='postgres_coordinator',
        port=5432,
        database='video_classifier',
        user='video_classifier',
        password='changeme123'
    ) as db_context:
        
        # Reference tables are auto-loaded and cached
        fusion_config = db_context.fusion_config
        logger.info(f"Worker {worker_id}: Fusion configs cached: {len(fusion_config)}")
        
        # Perform local join
        query = """
        SELECT 
            t.video_id,
            COUNT(*) as sample_count,
            COUNT(DISTINCT t.split) as split_types,
            COUNT(DISTINCT t.label) as label_types
        FROM videos_meta v
        INNER JOIN training_samples_v2 t ON v.video_id = t.video_id
        WHERE v.video_id = ANY(%s)
        GROUP BY t.video_id
        ORDER BY t.video_id
        """
        
        results = db_context.db.execute_query(query, (video_ids,))
        
        return {
            'worker_id': worker_id,
            'stats_by_video': [
                {
                    'video_id': row[0],
                    'total_samples': row[1],
                    'split_types': row[2],
                    'label_types': row[3]
                }
                for row in results
            ]
        }


# ============================================================================
# EXAMPLE 3: Ray Worker Training with Batch Writes
# ============================================================================

@ray.remote
def ray_worker_train_and_write(worker_id: int, epoch: int, model_id: str):
    """
    Complete training loop: fetch → train → write results back to Citus.
    
    All writes are distributed to correct workers by model_id.
    """
    
    logger.info(f"Worker {worker_id}: Epoch {epoch} - Model {model_id}")
    
    db = CitusDatabaseClient(
        host='postgres_coordinator',
        port=5432,
        database='video_classifier',
        user='video_classifier',
        password='changeme123'
    )
    
    try:
        # Fetch training data with custom batching
        training_samples, count = db.get_training_samples_with_video_meta(
            split='train',
            limit=10000,
            offset=0
        )
        
        logger.info(f"Worker {worker_id}: Fetched {count} samples")
        
        # Simulate training (normally this would be actual ML code)
        predictions = []
        for video_id, sample_id, label, *rest in training_samples:
            predictions.append({
                'model_id': model_id,
                'sample_id': sample_id,
                'video_id': video_id,
                'true_label': label,
                'predicted_label': label,  # Placeholder
                'confidence': 0.95,
                'epoch': epoch
            })
        
        # Batch write predictions back (distributed by model_id automatically)
        if predictions:
            db.batch_insert_sample_predictions(predictions)
            logger.info(f"Worker {worker_id}: Wrote {len(predictions)} predictions")
        
        # Write epoch metrics
        metrics = {
            'model_id': model_id,
            'epoch': epoch,
            'split': 'train',
            'loss': 0.123,
            'accuracy': 0.876,
            'samples_processed': len(predictions),
            'worker_id': worker_id
        }
        
        db.batch_insert_training_metrics([metrics])
        logger.info(f"Worker {worker_id}: Epoch {epoch} metrics written")
        
        return {
            'worker_id': worker_id,
            'epoch': epoch,
            'samples_trained': len(predictions),
            'status': 'success'
        }
        
    finally:
        db.close()


# ============================================================================
# EXAMPLE 4: Main Ray Cluster Orchestration
# ============================================================================

def main():
    """
    Demonstrates how 4 Ray workers coordinate with Citus:
    - Each worker gets assigned different video_ids
    - They perform local joins on their assigned shards
    - Data never leaves the worker shard (network efficient)
    """
    
    # Initialize Ray
    ray.init(ignore_reinit_error=True)
    
    logger.info("=" * 80)
    logger.info("Ray Worker + Citus Local Join Example")
    logger.info("=" * 80)
    
    # Simulate 4 Ray workers, each with different video_ids
    # In reality, these would be assigned based on shard distribution
    worker_video_assignments = {
        1: ['video_001', 'video_002', 'video_003'],
        2: ['video_004', 'video_005', 'video_006'],
        3: ['video_007', 'video_008', 'video_009'],
        4: ['video_010', 'video_011', 'video_012'],
    }
    
    # Example 1: Fetch training data across workers
    logger.info("\n[EXAMPLE 1] Fetching training data from all workers...")
    fetch_jobs = [
        ray_worker_fetch_training_data.remote(worker_id, video_ids)
        for worker_id, video_ids in worker_video_assignments.items()
    ]
    
    results = ray.get(fetch_jobs)
    logger.info(f"Results from {len(results)} workers:")
    for result in results:
        logger.info(f"  Worker {result['worker_id']}: {result['total_rows']} rows, "
                   f"{result['video_count']} videos")
    
    # Example 2: Context-based approach
    logger.info("\n[EXAMPLE 2] Using context manager...")
    context_jobs = [
        ray_worker_with_context.remote(worker_id, video_ids)
        for worker_id, video_ids in worker_video_assignments.items()
    ]
    
    context_results = ray.get(context_jobs)
    logger.info(f"Context results from {len(context_results)} workers")
    
    # Example 3: Training with batch writes
    logger.info("\n[EXAMPLE 3] Simulating training epoch...")
    train_jobs = [
        ray_worker_train_and_write.remote(worker_id, epoch=1, model_id='model_v1')
        for worker_id in worker_video_assignments.keys()
    ]
    
    train_results = ray.get(train_jobs)
    for result in train_results:
        logger.info(f"  Worker {result['worker_id']}: Trained {result['samples_trained']} samples")
    
    logger.info("\n" + "=" * 80)
    logger.info("All workers completed successfully!")
    logger.info("=" * 80)
    
    ray.shutdown()


# ============================================================================
# PERFORMANCE METRICS (What to expect)
# ============================================================================

"""
Expected Performance with Local Joins:

1. **Local Join Latency** (same worker shard):
   - videos_meta ⋈ training_samples_v2: <5ms (no network)
   - vs Network join: 50-100ms (coordinator round-trip)
   
2. **Reference Table Read Latency**:
   - fusion_config from memory: <1ms
   - vs DB query: 10-20ms

3. **Batch Insert Throughput**:
   - 1000 rows/ms locally (network is not bottleneck)
   - Connection pooling: reuse 5 connections across 4 workers

4. **Shard Distribution**:
   - videos_meta: 32 shards → ~3K videos per shard
   - training_samples_v2: 32 shards (co-located with videos)
   - Each Ray worker processes ~8K samples locally per batch

5. **Network Overhead**:
   - Coordinator round-trips: 1 per batch (fetch data)
   - Data transfer: network efficient (shards pre-filtered)
   - No intermediate result materialization
"""

if __name__ == '__main__':
    main()
