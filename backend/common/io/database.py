"""Database client for Postgres."""
import os
from contextlib import contextmanager
from datetime import datetime
from typing import List, Dict, Any, Optional

import psycopg2
from psycopg2.extras import RealDictCursor, Json

VIDEO_SELECT_FIELDS = """
    vm.video_id,
    vm.filename,
    vm.label,
    vc.title,
    vc.transcript,
    vc.storage_path,
    vm.status_preprocess,
    vm.created_at,
    GREATEST(vm.updated_at, COALESCE(vc.updated_at, vm.updated_at)) AS updated_at
"""

VIDEO_FROM_CLAUSE = """
    FROM videos_meta vm
    LEFT JOIN videos_content vc ON vm.video_id = vc.video_id
"""


class DatabaseClient:
    """Client for interacting with Postgres database."""
    
    def __init__(self):
        self.host = os.environ.get('POSTGRES_HOST', 'localhost')
        self.port = int(os.environ.get('POSTGRES_PORT', '5432'))
        self.user = os.environ.get('POSTGRES_USER', 'video_classifier')
        self.password = os.environ.get('POSTGRES_PASSWORD', 'changeme123')
        self.database = os.environ.get('POSTGRES_DB', 'video_classifier')
        
        self._connection = None
    
    def connect(self):
        """Establish database connection."""
        if self._connection is None or self._connection.closed:
            self._connection = psycopg2.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                database=self.database
            )
        return self._connection
    
    def close(self):
        """Close database connection."""
        if self._connection and not self._connection.closed:
            self._connection.close()
            self._connection = None
    
    @contextmanager
    def cursor(self, dict_cursor=True):
        """Context manager for database cursor."""
        conn = self.connect()
        cursor_factory = RealDictCursor if dict_cursor else None
        cur = conn.cursor(cursor_factory=cursor_factory)
        try:
            yield cur
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            cur.close()
    
    def execute(self, query: str, params: tuple = None, fetch: bool = False) -> Optional[List[Dict]]:
        """Execute a SQL query."""
        with self.cursor() as cur:
            cur.execute(query, params)
            if fetch:
                return cur.fetchall()
            return None
    
    def upsert_video(self, video_id: str, filename: str, label: str, 
                     transcript: Optional[str] = None, storage_path: Optional[str] = None,
                     title: Optional[str] = None) -> None:
        """Insert or update a training video in the Citus schema."""
        with self.cursor() as cur:
            cur.execute(
                """
                SELECT vm.status_preprocess, vc.storage_path
                FROM videos_meta vm
                LEFT JOIN videos_content vc ON vm.video_id = vc.video_id
                WHERE vm.video_id = %s
                """,
                (video_id,),
            )
            existing = cur.fetchone()
            current_status = existing['status_preprocess'] if existing else 'pending'
            current_storage_path = existing['storage_path'] if existing else None
            next_status = (
                'pending'
                if not existing or (storage_path is not None and not current_storage_path)
                else current_status
            )

            cur.execute(
                """
                INSERT INTO videos_meta (video_id, filename, label, status_preprocess)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (video_id) DO UPDATE
                SET filename = EXCLUDED.filename,
                    label = EXCLUDED.label,
                    status_preprocess = EXCLUDED.status_preprocess
                """,
                (video_id, filename, label, next_status),
            )
            cur.execute(
                """
                INSERT INTO videos_content (video_id, title, transcript, storage_path)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (video_id) DO UPDATE
                SET title = EXCLUDED.title,
                    transcript = EXCLUDED.transcript,
                    storage_path = COALESCE(EXCLUDED.storage_path, videos_content.storage_path)
                """,
                (video_id, title, transcript, storage_path),
            )
    
    def upsert_video_for_inference(self, video_id: str, filename: str, storage_path: str, title: str = None) -> None:
        """
        Insert video record for inference-only (no label).
        Used for videos from YouTube search that need classification.
        
        These videos will NOT be added to training samples.
        """
        with self.cursor() as cur:
            cur.execute(
                """
                SELECT status_preprocess, label
                FROM videos_meta
                WHERE video_id = %s
                """,
                (video_id,),
            )
            existing = cur.fetchone()
            current_status = existing['status_preprocess'] if existing else 'pending'
            existing_label = existing['label'] if existing else None
            next_status = 'pending' if not existing or existing_label is None else current_status

            cur.execute(
                """
                INSERT INTO videos_meta (video_id, filename, label, status_preprocess)
                VALUES (%s, %s, NULL, %s)
                ON CONFLICT (video_id) DO UPDATE
                SET filename = COALESCE(EXCLUDED.filename, videos_meta.filename),
                    status_preprocess = %s
                """,
                (video_id, filename, next_status, next_status),
            )
            cur.execute(
                """
                INSERT INTO videos_content (video_id, title, storage_path)
                VALUES (%s, %s, %s)
                ON CONFLICT (video_id) DO UPDATE
                SET title = COALESCE(EXCLUDED.title, videos_content.title),
                    storage_path = COALESCE(EXCLUDED.storage_path, videos_content.storage_path)
                """,
                (video_id, title, storage_path),
            )
    
    def get_video(self, video_id: str) -> Optional[Dict]:
        """Get video by ID."""
        query = f"""
            SELECT {VIDEO_SELECT_FIELDS}
            {VIDEO_FROM_CLAUSE}
            WHERE vm.video_id = %s
        """
        results = self.execute(query, (video_id,), fetch=True)
        return results[0] if results else None
    
    def get_videos_by_status(self, status: str, limit: Optional[int] = 100) -> List[Dict]:
        """Get videos by preprocessing status."""
        query = f"""
            SELECT {VIDEO_SELECT_FIELDS}
            {VIDEO_FROM_CLAUSE}
            WHERE vm.status_preprocess = %s
            ORDER BY vm.created_at ASC
        """
        params = [status]

        if limit is not None:
            query += "\n            LIMIT %s"
            params.append(limit)

        return self.execute(query, tuple(params), fetch=True) or []

    def get_recent_videos_by_status(self, status: str, hours: int = 2, limit: Optional[int] = 100) -> List[Dict]:
        """Get videos by status that were created or updated recently."""
        query = f"""
            SELECT {VIDEO_SELECT_FIELDS}
            {VIDEO_FROM_CLAUSE}
            WHERE vm.status_preprocess = %s
              AND (
                  vm.created_at >= NOW() - (%s * INTERVAL '1 hour')
                  OR vm.updated_at >= NOW() - (%s * INTERVAL '1 hour')
                  OR COALESCE(vc.updated_at, vm.updated_at) >= NOW() - (%s * INTERVAL '1 hour')
              )
            ORDER BY vm.created_at DESC
        """
        params = [status, hours, hours, hours]

        if limit is not None:
            query += "\n            LIMIT %s"
            params.append(limit)

        return self.execute(query, tuple(params), fetch=True) or []
    
    def update_video_status(self, video_id: str, status: str) -> None:
        """Update video preprocessing status."""
        query = """
            UPDATE videos_meta
            SET status_preprocess = %s, updated_at = CURRENT_TIMESTAMP
            WHERE video_id = %s
        """
        self.execute(query, (status, video_id))
    
    def get_videos_pending(self, limit: int = 100) -> List[Dict]:
        """
        Get videos pending inference with their sample_id.
        
        Returns videos that:
        - Have status_preprocess = 'pending_to_inference'
        - Have inference samples in samples (split='inference')

        Backward compatibility:
        - Older rows may still have status='pending' even though inference
          samples already exist in MinIO/DB. Those rows are treated as ready
          for inference to avoid re-running preprocessing unnecessarily.
        """
        query = """
            SELECT
                vm.video_id,
                vm.filename,
                vm.label,
                vc.title,
                vc.transcript,
                vc.storage_path,
                vm.status_preprocess,
                vm.created_at,
                GREATEST(vm.updated_at, COALESCE(vc.updated_at, vm.updated_at)) AS updated_at,
                s.sample_id
            FROM videos_meta vm
            LEFT JOIN videos_content vc ON vm.video_id = vc.video_id
            INNER JOIN samples s ON vm.video_id = s.video_id
            WHERE vm.status_preprocess IN ('pending_to_inference', 'pending')
              AND s.split = 'inference'
            ORDER BY vm.created_at ASC
            LIMIT %s
        """
        return self.execute(query, (limit,), fetch=True) or []
    
    def update_video_transcript(self, video_id: str, transcript: str) -> None:
        """Update video transcript."""
        query = """
            INSERT INTO videos_content (video_id, transcript)
            VALUES (%s, %s)
            ON CONFLICT (video_id) DO UPDATE
            SET transcript = EXCLUDED.transcript
        """
        self.execute(query, (video_id, transcript))
    
    def upsert_video_preprocess(self, video_id: str, **kwargs) -> None:
        """Insert or update video preprocessing record."""
        fields = list(kwargs.keys())
        values = list(kwargs.values())
        
        set_clause = ', '.join([f"{field} = EXCLUDED.{field}" for field in fields])
        
        query = f"""
            INSERT INTO video_preprocess (video_id, {', '.join(fields)})
            VALUES (%s, {', '.join(['%s'] * len(fields))})
            ON CONFLICT (video_id) DO UPDATE
            SET {set_clause}
        """
        self.execute(query, tuple([video_id] + values))
    
    def get_video_preprocess(self, video_id: str) -> Optional[Dict]:
        """Get video preprocessing record."""
        query = "SELECT * FROM video_preprocess WHERE video_id = %s"
        results = self.execute(query, (video_id,), fetch=True)
        return results[0] if results else None
    
    def get_fusion_config(self, mode: str) -> Dict[str, Dict[str, float]]:
        """Get fusion weights for a mode."""
        query = """
            SELECT class_name, w_text, w_img 
            FROM fusion_config 
            WHERE mode = %s AND is_active = TRUE
        """
        results = self.execute(query, (mode,), fetch=True)
        
        config = {}
        for row in results:
            config[row['class_name']] = {
                'w_text': row['w_text'],
                'w_img': row['w_img']
            }
        
        return config
    
    def upsert_fusion_config(self, mode: str, weights: Dict[str, Dict[str, float]]) -> None:
        """
        Insert or update fusion configuration for a mode.
        
        Args:
            mode: Model mode ('ultra_light' or 'balanced')
            weights: Dict mapping class_name to {'text': w_text, 'image': w_img}
                    or {'w_text': w_text, 'w_img': w_img}
        """
        # Deactivate old configs
        query = "UPDATE fusion_config SET is_active = FALSE WHERE mode = %s"
        self.execute(query, (mode,))
        
        # Insert new configs
        for class_name, weight_dict in weights.items():
            # Support both formats: {'text': x, 'image': y} or {'w_text': x, 'w_img': y}
            w_text = weight_dict.get('text', weight_dict.get('w_text', 0.5))
            w_img = weight_dict.get('image', weight_dict.get('w_img', 0.5))
            
            query = """
                INSERT INTO fusion_config (mode, class_name, w_text, w_img, is_active)
                VALUES (%s, %s, %s, %s, TRUE)
            """
            self.execute(query, (mode, class_name, w_text, w_img))
    
    def get_active_models(self, mode: str) -> Dict[str, Dict]:
        """Get active model artifacts for a mode."""
        query = """
            SELECT model_type, version, artifact_path, metrics, training_config
            FROM model_registry
            WHERE mode = %s AND is_active = TRUE
        """
        results = self.execute(query, (mode,), fetch=True)
        
        models = {}
        for row in results:
            models[row['model_type']] = {
                'version': row['version'],
                'artifact_path': row['artifact_path'],
                'metrics': row['metrics'],
                'training_config': row.get('training_config') or {},
            }
        
        return models
    
    def register_model(self, mode: str, model_type: str, version: str, 
                      artifact_path: str, metrics: Dict = None, set_active: bool = True,
                      training_config: Dict = None, best_epoch: int = None,
                      total_epochs: int = None, training_time: float = None) -> int:
        """Register a new model version.
        
        Returns:
            model_id: The ID of the registered model
        """
        if set_active:
            # Deactivate previous models
            query = "UPDATE model_registry SET is_active = FALSE WHERE mode = %s AND model_type = %s"
            self.execute(query, (mode, model_type))
        
        # Insert new model
        query = """
            INSERT INTO model_registry (mode, model_type, version, artifact_path, metrics, is_active,
                                      training_config, best_epoch, total_epochs, training_time_seconds)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        result = self.execute(query, (
            mode, model_type, version, artifact_path,
            Json(metrics) if metrics else None,
            set_active,
            Json(training_config) if training_config else None,
            best_epoch, total_epochs, training_time
        ), fetch=True)
        
        return result[0]['id'] if result else None
    
    def insert_prediction(self, video_id: str, mode: str, y_pred: str,
                         p_text: Dict, p_img: Dict, p_final: Dict, confidence: float, metadata: Dict = None) -> None:
        """Insert prediction record.
        
        For two-stage predictions:
        - p_text: binary text probs
        - p_img: binary image probs  
        - p_final: multiclass probs (or binary if Safe)
        - metadata: additional info (stage, binary_probs, multiclass_probs)
        """
        # If metadata provided, merge it into p_final for backward compatibility
        if metadata:
            p_final_extended = dict(p_final)
            p_final_extended['_metadata'] = metadata
            p_final = p_final_extended
        
        query = """
            INSERT INTO predictions (video_id, mode, y_pred, p_text, p_img, p_final, confidence)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        self.execute(query, (video_id, mode, y_pred, Json(p_text), Json(p_img), Json(p_final), confidence))
    
    
    def save_training_metrics(self, model_id: int, epoch: int, split: str,
                                loss: float, accuracy: float, precision: float,
                                recall: float, f1: float, per_class_metrics: Dict,
                                confusion_matrix: list, learning_rate: float = None,
                                batch_size: int = None) -> None:
        """Save training metrics for a specific epoch."""
        query = """
            INSERT INTO training_metrics (
                model_id, epoch, split, loss, accuracy, precision, recall, f1,
                per_class_metrics, confusion_matrix, learning_rate, batch_size
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (model_id, epoch, split) DO UPDATE SET
                loss = EXCLUDED.loss,
                accuracy = EXCLUDED.accuracy,
                precision = EXCLUDED.precision,
                recall = EXCLUDED.recall,
                f1 = EXCLUDED.f1,
                per_class_metrics = EXCLUDED.per_class_metrics,
                confusion_matrix = EXCLUDED.confusion_matrix,
                learning_rate = EXCLUDED.learning_rate,
                batch_size = EXCLUDED.batch_size
        """
        self.execute(query, (
            model_id, epoch, split, loss, accuracy, precision, recall, f1,
            Json(per_class_metrics), Json(confusion_matrix),
            learning_rate, batch_size
        ))
    
    def get_training_metrics(self, model_id: int) -> List[Dict]:
        """Get all training metrics for a model."""
        query = """
            SELECT * FROM training_metrics
            WHERE model_id = %s
            ORDER BY epoch ASC, split ASC
        """
        return self.execute(query, (model_id,), fetch=True) or []
    
    def get_latest_prediction(self, video_id: str, mode: str = None) -> Optional[Dict]:
        """Get latest prediction for a video."""
        if mode:
            query = """
                SELECT * FROM predictions 
                WHERE video_id = %s AND mode = %s 
                ORDER BY created_at DESC 
                LIMIT 1
            """
            params = (video_id, mode)
        else:
            query = """
                SELECT * FROM predictions 
                WHERE video_id = %s 
                ORDER BY created_at DESC 
                LIMIT 1
            """
            params = (video_id,)
        
        results = self.execute(query, params, fetch=True)
        return results[0] if results else None

    def upsert_inference_job(self, video_id: str, mode: str, sample_id: str = None,
                             status: str = 'pending', error: str = None) -> None:
        """Create or refresh durable mode-aware inference job metadata."""
        now = datetime.utcnow()
        started_at = now if status == 'processing' else None
        completed_at = now if status in ('completed', 'error') else None
        query = """
            INSERT INTO inference_jobs (
                video_id, mode, sample_id, status, error,
                requested_at, started_at, completed_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (video_id, mode) DO UPDATE SET
                sample_id = COALESCE(EXCLUDED.sample_id, inference_jobs.sample_id),
                status = EXCLUDED.status,
                error = EXCLUDED.error,
                requested_at = CASE
                    WHEN EXCLUDED.status = 'pending' THEN EXCLUDED.requested_at
                    ELSE inference_jobs.requested_at
                END,
                started_at = CASE
                    WHEN EXCLUDED.status = 'processing' THEN EXCLUDED.started_at
                    ELSE inference_jobs.started_at
                END,
                completed_at = CASE
                    WHEN EXCLUDED.status IN ('completed', 'error') THEN EXCLUDED.completed_at
                    ELSE NULL
                END,
                updated_at = EXCLUDED.updated_at
        """
        self.execute(query, (
            video_id, mode, sample_id, status, error,
            now, started_at, completed_at, now,
        ))

    def get_inference_job(self, video_id: str, mode: str) -> Optional[Dict]:
        rows = self.execute(
            "SELECT * FROM inference_jobs WHERE video_id = %s AND mode = %s",
            (video_id, mode),
            fetch=True,
        ) or []
        return rows[0] if rows else None

    def clear_download_failure(self, video_id: str, mode: str) -> None:
        """Forget a recorded download failure (error job without sample) before retrying ingestion."""
        self.execute(
            "DELETE FROM inference_jobs WHERE video_id = %s AND mode = %s "
            "AND status = 'error' AND sample_id IS NULL",
            (video_id, mode),
        )

    def get_recoverable_inference_jobs(self, mode: str, limit: int = 10) -> List[Dict]:
        """Return durable jobs that need processing after Kafka transport."""
        return self.execute(
            """
            SELECT * FROM inference_jobs
            WHERE mode = %s AND status IN ('pending', 'processing')
            ORDER BY requested_at ASC
            LIMIT %s
            """,
            (mode, limit),
            fetch=True,
        ) or []

    def create_training_job(self, job_id: str, mode: str, fusion_type: str, config: Dict) -> None:
        query = """
            INSERT INTO training_jobs (job_id, mode, fusion_type, status, config)
            VALUES (%s, %s, %s, 'pending', %s)
            ON CONFLICT (job_id) DO NOTHING
        """
        self.execute(query, (job_id, mode, fusion_type, Json(config)))

    def update_training_job(self, job_id: str, status: str, error: str = None,
                            model_id: int = None) -> None:
        now = datetime.utcnow()
        started_at = now if status == 'processing' else None
        completed_at = now if status in ('completed', 'error') else None
        query = """
            UPDATE training_jobs
            SET status = %s,
                error = %s,
                model_id = COALESCE(%s, model_id),
                started_at = COALESCE(%s, started_at),
                completed_at = COALESCE(%s, completed_at),
                updated_at = %s
            WHERE job_id = %s
        """
        self.execute(query, (
            status, error, model_id, started_at, completed_at, now, job_id,
        ))

    def get_training_job(self, job_id: str) -> Optional[Dict]:
        rows = self.execute(
            "SELECT * FROM training_jobs WHERE job_id = %s",
            (job_id,),
            fetch=True,
        ) or []
        return rows[0] if rows else None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get overall statistics."""
        stats = {}

        query = "SELECT COUNT(*) as count FROM videos_meta"
        video_count = self.execute(query, fetch=True)
        stats['total_videos'] = video_count[0]['count'] if video_count else 0
        
        # Count videos by status
        query = "SELECT status_preprocess, COUNT(*) as count FROM videos_meta GROUP BY status_preprocess"
        status_counts = self.execute(query, fetch=True)
        stats['videos_by_status'] = {row['status_preprocess']: row['count'] for row in status_counts}
        
        # Count videos by label
        query = "SELECT label, COUNT(*) as count FROM videos_meta GROUP BY label"
        label_counts = self.execute(query, fetch=True)
        stats['videos_by_label'] = {row['label']: row['count'] for row in label_counts}
        
        # Count predictions
        query = "SELECT COUNT(*) as count FROM predictions"
        pred_count = self.execute(query, fetch=True)
        stats['total_predictions'] = pred_count[0]['count']

        inference_jobs = self.execute(
            "SELECT mode, status, COUNT(*) AS count FROM inference_jobs GROUP BY mode, status",
            fetch=True,
        ) or []
        stats['inference_jobs'] = {
            f"{row['mode']}:{row['status']}": row['count'] for row in inference_jobs
        }

        training_jobs = self.execute(
            "SELECT mode, status, COUNT(*) AS count FROM training_jobs GROUP BY mode, status",
            fetch=True,
        ) or []
        stats['training_jobs'] = {
            f"{row['mode']}:{row['status']}": row['count'] for row in training_jobs
        }
        
        return stats

    def count_videos_by_status(self, status: str) -> int:
        """Count videos with a given preprocessing status."""
        result = self.execute(
            "SELECT COUNT(*) AS count FROM videos_meta WHERE status_preprocess = %s",
            (status,),
            fetch=True,
        ) or []
        return result[0]['count'] if result else 0

    # ========================================================================
    # VIDEO SAMPLES (Pre-generated multimodal samples)
    # ========================================================================
    def upsert_sample(self, sample_id: str, video_id: str, label: str,
                      augment_idx: int, selected_frames: str, selected_chunks: str) -> None:
        """Insert or update a sample record."""
        query = """
            INSERT INTO samples
            (sample_id, video_id, label, augment_idx, selected_frames, selected_chunks)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (sample_id, video_id) DO UPDATE
            SET label = EXCLUDED.label,
                augment_idx = EXCLUDED.augment_idx,
                selected_frames = EXCLUDED.selected_frames,
                selected_chunks = EXCLUDED.selected_chunks
        """
        self.execute(query, (sample_id, video_id, label, augment_idx, selected_frames, selected_chunks))
    
    
    def get_samples(self, split: str) -> List[Dict]:
        """Get samples by split."""
        query = """
            SELECT * FROM samples WHERE split = %s
        """
        return self.execute(query, (split,), fetch=True) or []
    
    def update_sample_split(self, sample_id: str, video_id: str, split: str) -> None:
        """Update split for a specific sample."""
        query = """
            UPDATE samples SET split = %s, updated_at = CURRENT_TIMESTAMP
            WHERE sample_id = %s AND video_id = %s
        """
        self.execute(query, (split, sample_id, video_id))

    # ========================================================================
    # SAMPLE PREDICTIONS (Per-sample predictions for error analysis)
    # ========================================================================
    def save_sample_predictions_batch(self, model_id: int, predictions: List[Dict]) -> None:
        """Save batch of sample predictions for error analysis.
        
        Args:
            model_id: ID of the trained model
            predictions: List of dicts with keys:
                - sample_id: Training sample ID
                - true_label: Ground truth label
                - predicted_label: Model's predicted label
                - confidence: Prediction confidence (optional)
                - p_text: Text model probabilities (optional)
                - p_img: Image model probabilities (optional)
                - p_final: Final fused probabilities (optional)
                - split: Data split ('train', 'val', 'test')
        """
        if not predictions:
            return
            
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
        
        # Batch insert
        conn = self.connect()
        with conn.cursor() as cursor:
            for pred in predictions:
                cursor.execute(query, (
                    model_id,
                    pred['sample_id'],
                    pred['true_label'],
                    pred['predicted_label'],
                    pred.get('confidence'),
                    Json(pred.get('p_text')) if pred.get('p_text') else None,
                    Json(pred.get('p_img')) if pred.get('p_img') else None,
                    Json(pred.get('p_final')) if pred.get('p_final') else None,
                    pred.get('split', 'val')
                ))
            conn.commit()

    def get_sample_predictions(self, model_id: int, true_label: str = None, 
                                predicted_label: str = None, split: str = None,
                                limit: int = 100) -> List[Dict]:
        """Get sample predictions for error analysis."""
        conditions = ["model_id = %s"]
        params = [model_id]
        
        if true_label:
            conditions.append("true_label = %s")
            params.append(true_label)
        if predicted_label:
            conditions.append("predicted_label = %s")
            params.append(predicted_label)
        if split:
            conditions.append("split = %s")
            params.append(split)
        
        params.append(limit)
        
        query = f"""
            SELECT * FROM sample_predictions
            WHERE {' AND '.join(conditions)}
            ORDER BY confidence ASC
            LIMIT %s
        """
        return self.execute(query, tuple(params), fetch=True) or []

    # ========================================================================
    # GATE WEIGHTS ANALYSIS
    # ========================================================================
    def save_gate_weights(self, model_id: int, gate_weights: Dict, split: str = 'val') -> None:
        """Save gate weights analysis for a model.
        
        Stores gate weights both in the dedicated `gate_weights` table and in
        the model's metrics JSON for lightweight API access.
        
        Args:
            model_id: ID of the model
            gate_weights: Dict with per_class and overall gate weights stats
            split: Data split used for analysis ('val', 'train', 'test')
        """
        # Get current metrics
        query = "SELECT metrics FROM model_registry WHERE id = %s"
        result = self.execute(query, (model_id,), fetch=True)
        
        if not result:
            return
        
        current_metrics = result[0].get('metrics') or {}
        
        analyzed_at = datetime.now()

        # Add gate weights to metrics
        existing_gate_weights = current_metrics.get('gate_weights') or {}
        if not isinstance(existing_gate_weights, dict):
            existing_gate_weights = {}
        existing_gate_weights[split] = gate_weights
        existing_gate_weights['analyzed_at'] = analyzed_at.isoformat()
        current_metrics['gate_weights'] = existing_gate_weights
        
        # Update metrics
        update_query = """
            UPDATE model_registry
            SET metrics = %s
            WHERE id = %s
        """
        self.execute(update_query, (Json(current_metrics), model_id))

        upsert_query = """
            INSERT INTO gate_weights (model_id, split, gate_weights_data, created_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (model_id, split) DO UPDATE
            SET gate_weights_data = EXCLUDED.gate_weights_data,
                created_at = EXCLUDED.created_at
        """
        self.execute(upsert_query, (model_id, split, Json(gate_weights), analyzed_at))
    
    def save_test_metrics(self, model_id: int, test_metrics: Dict) -> None:
        """Store held-out test-split metrics under model_registry.metrics['test'].

        The top-level metrics keys stay the best-epoch validation metrics (used for
        checkpoint selection); 'test' holds the final evaluation on the test split.
        """
        result = self.execute("SELECT metrics FROM model_registry WHERE id = %s", (model_id,), fetch=True)
        if not result:
            return
        current_metrics = result[0].get('metrics') or {}
        current_metrics['test'] = {**test_metrics, 'evaluated_at': datetime.now().isoformat()}
        self.execute("UPDATE model_registry SET metrics = %s WHERE id = %s", (Json(current_metrics), model_id))

    def get_gate_weights(self, model_id: int) -> Optional[Dict]:
        """Get gate weights analysis for a model.
        
        Returns:
            Dict with gate weights data or None if not available
        """
        query = """
            SELECT split, gate_weights_data, created_at
            FROM gate_weights
            WHERE model_id = %s
            ORDER BY created_at DESC
        """
        rows = self.execute(query, (model_id,), fetch=True) or []

        if rows:
            gate_weights: Dict[str, Any] = {}
            latest_created_at = rows[0].get('created_at')
            for row in rows:
                gate_weights[row['split']] = row['gate_weights_data']
            if latest_created_at:
                gate_weights['analyzed_at'] = latest_created_at.isoformat()
            return gate_weights

        query = "SELECT metrics FROM model_registry WHERE id = %s"
        result = self.execute(query, (model_id,), fetch=True)
        
        if not result:
            return None
        
        metrics = result[0].get('metrics') or {}
        return metrics.get('gate_weights')


# Global database client instance
db = DatabaseClient()
