"""
RAY WORKER DATABASE INTEGRATION - Citus Distributed Setup
============================================================================
Patterns for Ray workers to efficiently query and write to distributed Citus DB.

Key Principles:
1. Local joins: Read from co-located tables on same worker shard
2. Reference table caching: Cache fusion_config + model_registry locally
3. Batch writes: Collect predictions, then bulk insert to avoid round-trips
4. Connection pooling: Maintain persistent connection to coordinator
5. Isolation: REPEATABLE READ to ensure consistency during training epoch

This module should be integrated into:
- backend/common/io/database.py (extend DatabaseClient)
- backend/common/pipelines/train_with_advanced_fusion.py (Ray worker code)
============================================================================
"""

import os
import psycopg2
from psycopg2.extras import RealDictCursor, Json, execute_batch
from psycopg2.pool import SimpleConnectionPool
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class CitusDatabaseClient:
    """
    Database client optimized for Citus distributed PostgreSQL.
    Handles connection pooling, reference table caching, and batch operations.
    """
    
    def __init__(self, pool_size: int = 5):
        """
        Initialize Citus DB client with connection pool.
        
        Args:
            pool_size: Number of connections in pool (per Ray worker)
        """
        self.host = os.environ.get('POSTGRES_HOST', 'localhost')
        self.port = int(os.environ.get('POSTGRES_PORT', '5432'))
        self.user = os.environ.get('POSTGRES_USER', 'video_classifier')
        self.password = os.environ.get('POSTGRES_PASSWORD', 'changeme123')
        self.database = os.environ.get('POSTGRES_DB', 'video_classifier')
        
        # Connection pool for this Ray worker
        self._pool = SimpleConnectionPool(
            1, pool_size,
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database,
            # Use REPEATABLE READ isolation for training data consistency
            isolation_level=psycopg2.extensions.ISOLATION_LEVEL_REPEATABLE_READ
        )
        
        # Local cache for reference tables (updated periodically)
        self._fusion_config_cache: Dict[Tuple[str, str], Dict] = {}
        self._model_registry_cache: Dict[int, Dict] = {}
        self._cache_timestamp = 0
        self.CACHE_TTL_SECONDS = 300  # 5-minute cache
        
    def get_connection(self):
        """Get a connection from the pool."""
        return self._pool.getconn()
    
    def return_connection(self, conn):
        """Return a connection to the pool."""
        if conn:
            self._pool.putconn(conn)
    
    def close_all(self):
        """Close all connections in pool."""
        self._pool.closeall()
    
    # ========================================================================
    # REFERENCE TABLE CACHING (Local reads, no network cost)
    # ========================================================================
    
    def load_fusion_config_cache(self) -> Dict[Tuple[str, str], Dict]:
        """
        Load fusion_config reference table into local cache.
        Call once at Ray worker startup, or periodically for updates.
        
        Returns:
            Dict: {(mode, class_name): {w_text, w_img, is_active}}
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT mode, class_name, w_text, w_img, is_active
                    FROM fusion_config
                    WHERE is_active = TRUE
                    ORDER BY mode, class_name
                """)
                rows = cur.fetchall()
                
            # Build cache dict: (mode, class_name) -> weights
            cache = {}
            for row in rows:
                key = (row['mode'], row['class_name'])
                cache[key] = {
                    'w_text': row['w_text'],
                    'w_img': row['w_img']
                }
            
            self._fusion_config_cache = cache
            self._cache_timestamp = datetime.now().timestamp()
            logger.info(f"Loaded {len(cache)} fusion config entries into cache")
            return cache
            
        except Exception as e:
            logger.error(f"Error loading fusion_config cache: {e}")
            raise
        finally:
            self.return_connection(conn)
    
    def load_active_model_cache(self) -> Dict[int, Dict]:
        """
        Load active models from model_registry into local cache.
        
        Returns:
            Dict: {model_id: {mode, model_type, artifact_path, version, ...}}
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT id, mode, model_type, version, artifact_path, is_active, metrics
                    FROM model_registry
                    WHERE is_active = TRUE
                    ORDER BY mode, model_type, created_at DESC
                """)
                rows = cur.fetchall()
            
            cache = {}
            for row in rows:
                cache[row['id']] = dict(row)
            
            self._model_registry_cache = cache
            self._cache_timestamp = datetime.now().timestamp()
            logger.info(f"Loaded {len(cache)} active models into cache")
            return cache
            
        except Exception as e:
            logger.error(f"Error loading model_registry cache: {e}")
            raise
        finally:
            self.return_connection(conn)
    
    def get_fusion_weights(self, mode: str, class_name: str) -> Optional[Dict[str, float]]:
        """
        Get fusion weights for a (mode, class_name) from local cache.
        **ZERO network cost** — reads from Ray worker memory.
        
        Args:
            mode: 'balanced' or 'ultra_light'
            class_name: Class label (e.g., 'Aggressive', 'Sexual')
        
        Returns:
            {'w_text': float, 'w_img': float} or None if not found
        """
        if not self._fusion_config_cache:
            self.load_fusion_config_cache()
        
        return self._fusion_config_cache.get((mode, class_name))
    
    def get_active_model_by_id(self, model_id: int) -> Optional[Dict]:
        """Get model from local cache."""
        if not self._model_registry_cache:
            self.load_active_model_cache()
        
        return self._model_registry_cache.get(model_id)
    
    # ========================================================================
    # LOCAL JOINT QUERIES (CO-LOCATED DATA - Same Shard)
    # ========================================================================
    
    def get_training_samples_with_video_meta(
        self, 
        split: str, 
        limit: Optional[int] = None,
        video_ids: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        Get training samples co-located with video metadata.
        
        **Key**: Both tables distributed by video_id → **LOCAL JOIN on worker shard**
        Executed entirely on single worker, no cross-network traffic.
        
        Args:
            split: 'train', 'val', 'test', 'inference'
            limit: Max rows to return
            video_ids: Optional list to filter by specific videos
        
        Returns:
            List of dicts with: sample_id, video_id, label, selected_frames, video_filename, status_preprocess
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # LOCAL JOIN: Both tables on same shard
                query = """
                    SELECT 
                        ts.sample_id,
                        ts.video_id,
                        ts.label,
                        ts.augment_idx,
                        ts.selected_frames,
                        ts.selected_chunks,
                        ts.split,
                        vm.filename,
                        vm.status_preprocess,
                        vm.created_at as video_created_at
                    FROM training_samples_v2 ts
                    LEFT JOIN videos_meta vm ON ts.video_id = vm.video_id
                    WHERE ts.split = %s
                """
                params = [split]
                
                if video_ids:
                    # Filter by specific videos (still local join if on same shard)
                    placeholders = ','.join(['%s'] * len(video_ids))
                    query += f" AND ts.video_id IN ({placeholders})"
                    params.extend(video_ids)
                
                if limit:
                    query += " LIMIT %s"
                    params.append(limit)
                
                cur.execute(query, params)
                return cur.fetchall()
        
        except Exception as e:
            logger.error(f"Error fetching training samples: {e}")
            raise
        finally:
            self.return_connection(conn)
    
    def get_sample_with_content(self, sample_id: str) -> Optional[Dict]:
        """
        Get sample + video content (lazy load heavy transcript).
        Joins training_samples_v2 with videos_meta + videos_content.
        
        **Benefit**: Only loads transcript when explicitly requested (vertical fragmentation).
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT 
                        ts.sample_id,
                        ts.video_id,
                        ts.label,
                        ts.selected_frames,
                        ts.selected_chunks,
                        vm.filename,
                        vc.title,
                        vc.transcript,
                        vc.storage_path
                    FROM training_samples_v2 ts
                    LEFT JOIN videos_meta vm ON ts.video_id = vm.video_id
                    LEFT JOIN videos_content vc ON ts.video_id = vc.video_id
                    WHERE ts.sample_id = %s
                """, (sample_id,))
                return cur.fetchone()
        except Exception as e:
            logger.error(f"Error fetching sample with content: {e}")
            raise
        finally:
            self.return_connection(conn)
    
    # ========================================================================
    # BATCH WRITES (Distributed Inserts, No Bottleneck)
    # ========================================================================
    
    def batch_insert_sample_predictions(
        self,
        model_id: int,
        predictions: List[Dict[str, Any]]
    ) -> int:
        """
        Batch insert sample predictions (Ray worker results after training epoch).
        
        **Pattern**: Collect all predictions from epoch, single batch write.
        Coordinator routes to appropriate shards; shards accept writes in parallel.
        
        Args:
            model_id: ID of trained model
            predictions: List of dicts:
                {sample_id, true_label, predicted_label, confidence, p_text, p_img, p_final, split}
        
        Returns:
            Number of rows inserted/updated
        """
        if not predictions:
            return 0
        
        conn = self.get_connection()
        try:
            with conn.cursor() as cur:
                # Use UPSERT to handle re-runs gracefully
                query = """
                    INSERT INTO sample_predictions 
                    (model_id, sample_id, true_label, predicted_label, confidence, p_text, p_img, p_final, split)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (model_id, sample_id) DO UPDATE SET
                        true_label = EXCLUDED.true_label,
                        predicted_label = EXCLUDED.predicted_label,
                        confidence = EXCLUDED.confidence,
                        p_text = EXCLUDED.p_text,
                        p_img = EXCLUDED.p_img,
                        p_final = EXCLUDED.p_final,
                        split = EXCLUDED.split
                """
                
                # Prepare batch tuples
                batch_data = [
                    (
                        model_id,
                        pred['sample_id'],
                        pred['true_label'],
                        pred['predicted_label'],
                        pred.get('confidence'),
                        Json(pred.get('p_text')) if pred.get('p_text') else None,
                        Json(pred.get('p_img')) if pred.get('p_img') else None,
                        Json(pred.get('p_final')) if pred.get('p_final') else None,
                        pred.get('split', 'val')
                    )
                    for pred in predictions
                ]
                
                # execute_batch is faster than individual executes
                execute_batch(cur, query, batch_data, page_size=1000)
                conn.commit()
                
                logger.info(f"Batch inserted {len(predictions)} sample predictions for model {model_id}")
                return len(predictions)
        
        except Exception as e:
            conn.rollback()
            logger.error(f"Error batch inserting sample predictions: {e}")
            raise
        finally:
            self.return_connection(conn)
    
    def batch_insert_training_metrics(
        self,
        model_id: int,
        metrics_list: List[Dict[str, Any]]
    ) -> int:
        """
        Batch insert training metrics for all epochs.
        
        Args:
            model_id: ID of trained model
            metrics_list: List of dicts:
                {epoch, split, loss, accuracy, precision, recall, f1, 
                 per_class_metrics, confusion_matrix, learning_rate, batch_size}
        
        Returns:
            Number of rows inserted
        """
        if not metrics_list:
            return 0
        
        conn = self.get_connection()
        try:
            with conn.cursor() as cur:
                query = """
                    INSERT INTO training_metrics 
                    (model_id, epoch, split, loss, accuracy, precision, recall, f1, 
                     per_class_metrics, confusion_matrix, learning_rate, batch_size)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (model_id, epoch, split) DO UPDATE SET
                        loss = EXCLUDED.loss,
                        accuracy = EXCLUDED.accuracy,
                        precision = EXCLUDED.precision,
                        recall = EXCLUDED.recall,
                        f1 = EXCLUDED.f1,
                        per_class_metrics = EXCLUDED.per_class_metrics,
                        confusion_matrix = EXCLUDED.confusion_matrix
                """
                
                batch_data = [
                    (
                        model_id,
                        m['epoch'],
                        m['split'],
                        m['loss'],
                        m['accuracy'],
                        m['precision'],
                        m['recall'],
                        m['f1'],
                        Json(m.get('per_class_metrics')) if m.get('per_class_metrics') else None,
                        Json(m.get('confusion_matrix')) if m.get('confusion_matrix') else None,
                        m.get('learning_rate'),
                        m.get('batch_size')
                    )
                    for m in metrics_list
                ]
                
                execute_batch(cur, query, batch_data, page_size=500)
                conn.commit()
                
                logger.info(f"Batch inserted {len(metrics_list)} metric rows for model {model_id}")
                return len(metrics_list)
        
        except Exception as e:
            conn.rollback()
            logger.error(f"Error batch inserting training metrics: {e}")
            raise
        finally:
            self.return_connection(conn)
    
    def batch_insert_predictions_inference(
        self,
        predictions: List[Dict[str, Any]]
    ) -> int:
        """
        Batch insert inference predictions (video_id -> prediction results).
        
        Distributed by video_id → spreads writes across workers.
        """
        if not predictions:
            return 0
        
        conn = self.get_connection()
        try:
            with conn.cursor() as cur:
                query = """
                    INSERT INTO predictions 
                    (video_id, mode, y_pred, p_text, p_img, p_final, confidence)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """
                
                batch_data = [
                    (
                        pred['video_id'],
                        pred['mode'],
                        pred['y_pred'],
                        Json(pred.get('p_text')) if pred.get('p_text') else None,
                        Json(pred.get('p_img')) if pred.get('p_img') else None,
                        Json(pred.get('p_final')) if pred.get('p_final') else None,
                        pred.get('confidence')
                    )
                    for pred in predictions
                ]
                
                execute_batch(cur, query, batch_data, page_size=1000)
                conn.commit()
                
                logger.info(f"Batch inserted {len(predictions)} inference predictions")
                return len(predictions)
        
        except Exception as e:
            conn.rollback()
            logger.error(f"Error batch inserting inference predictions: {e}")
            raise
        finally:
            self.return_connection(conn)
    
    # ========================================================================
    # QUERY EXAMPLES & PERFORMANCE TIPS
    # ========================================================================
    
    def explain_query_plan(self, query: str, params: List = None) -> str:
        """
        Show EXPLAIN ANALYZE plan for a query (for debugging distributed execution).
        
        Look for:
        - "Local Node Filter" = executed on coordinator (should minimize)
        - "Remote Scan" + worker node = remote execution (expected for distributed tables)
        - No "Coordinator" label in LOCAL JOINs = good (stays on worker shard)
        """
        conn = self.get_connection()
        try:
            with conn.cursor() as cur:
                explain_query = f"EXPLAIN (ANALYZE, COSTS, FORMAT JSON) {query}"
                cur.execute(explain_query, params or ())
                result = cur.fetchall()
                return result[0][0] if result else ""
        finally:
            self.return_connection(conn)


# ============================================================================
# INTEGRATION PATTERNS FOR RAY WORKERS
# ============================================================================

class RayWorkerDBContext:
    """
    Context manager for Ray worker database operations.
    Handles setup, caching, and cleanup.
    """
    
    def __init__(self, pool_size: int = 5):
        self.db = CitusDatabaseClient(pool_size=pool_size)
    
    def __enter__(self):
        # Load reference tables into memory at worker startup
        self.db.load_fusion_config_cache()
        self.db.load_active_model_cache()
        logger.info("Ray worker DB context initialized with reference table caches")
        return self.db
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Cleanup connection pool on worker shutdown
        self.db.close_all()
        logger.info("Ray worker DB connections closed")


# ============================================================================
# USAGE EXAMPLE (in Ray training code)
# ============================================================================

"""
# In backend/common/pipelines/train_with_advanced_fusion.py, Ray worker function:

@ray.remote
def ray_train_worker(training_config, worker_id):
    '''Ray worker training function with Citus DB integration.'''
    
    # Initialize DB context (loads reference tables into memory)
    with RayWorkerDBContext(pool_size=5) as db:
        
        # 1. Read training samples (LOCAL JOIN on same shard)
        samples = db.get_training_samples_with_video_meta(
            split='train',
            limit=10000
        )
        logger.info(f"Worker {worker_id} loaded {len(samples)} training samples")
        
        # 2. During training, lookup fusion weights from LOCAL cache (0 network cost)
        fusion_weights = db.get_fusion_weights('balanced', 'Aggressive')
        
        # 3. Train model on samples...
        # ... training loop ...
        
        # 4. Collect predictions during epoch
        epoch_predictions = []
        for sample_id, true_label, pred_label, confidence in training_results:
            epoch_predictions.append({
                'sample_id': sample_id,
                'true_label': true_label,
                'predicted_label': pred_label,
                'confidence': confidence,
                'p_text': {...},
                'p_img': {...},
                'p_final': {...},
                'split': 'train'
            })
        
        # 5. Batch write predictions (one round-trip to coordinator)
        db.batch_insert_sample_predictions(model_id, epoch_predictions)
        
        # 6. Batch write metrics for epoch
        metrics = [{
            'epoch': epoch,
            'split': 'train',
            'loss': loss_val,
            'accuracy': acc_val,
            'precision': prec_val,
            'recall': rec_val,
            'f1': f1_val,
            'per_class_metrics': {...},
            'confusion_matrix': [...],
            'learning_rate': lr,
            'batch_size': bs
        }]
        db.batch_insert_training_metrics(model_id, metrics)
"""
