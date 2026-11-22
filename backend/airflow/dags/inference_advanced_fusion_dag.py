"""
Advanced Fusion Inference Pipeline DAG.

Consumes mode-isolated Kafka jobs and runs predictions using the matching fusion model.
Replaces legacy 4-model inference for better speed and accuracy.

Workflow:
    1. Load fusion models (text encoder + image encoder + fusion model)
    2. Consume Kafka jobs from video-inference-{mode}
    3. Process batch of videos (lock, predict, save to DB, update status to 'classified')

Expected performance:
    - 2x faster than legacy (40-90ms vs 80-120ms per video)
    - +2-6% accuracy improvement
    - Single unified model (10-50MB vs 50-100MB)

Spark Integration:
    - Spark is required for parallel inference
    - Failures are persisted and surfaced; there is no sequential fallback

Distributed coordination:
    - Kafka transports mode-isolated work
    - Citus inference_jobs stores durable status and retry metadata
"""

import os
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import logging
from common.modes import normalize_mode

# Setup logger
logger = logging.getLogger(__name__)


def is_spark_enabled() -> bool:
    """Check if Spark is enabled via environment."""
    return os.environ.get('USE_SPARK', 'true').lower() == 'true'


# Import after airflow context is ready
def get_clients():
    """Lazy import to avoid circular dependencies."""
    from common.io import db, storage, queue, config
    from common.pipelines.inference_advanced_fusion import (
        load_advanced_fusion_models,
        predict_advanced_fusion,
        get_cached_models,
        clear_model_cache
    )
    return db, storage, queue, config, load_advanced_fusion_models, predict_advanced_fusion, get_cached_models, clear_model_cache


# ============================================================================
# TASK FUNCTIONS
# ============================================================================

# The DAG is triggered after preprocessing/API publishes mode-specific Kafka jobs.


def load_models(**context):
    """
    Load advanced fusion models and cache them.
    
    Stores models in XCom for reuse by downstream tasks.
    """
    db, _, _, config, load_advanced_fusion_models, _, get_cached_models, _ = get_clients()
    
    mode = normalize_mode(context['dag_run'].conf.get('mode'))
    logger.info(f"Loading advanced fusion models for mode={mode}")
    
    # Check cache first
    cached_models = get_cached_models(mode)
    if cached_models:
        logger.info("Using cached models")
        return {
            'status': 'loaded_from_cache',
            'mode': mode,
            'fusion_type': cached_models.get('fusion_type', 'gated')
        }
    
    # Load models from DB + MinIO
    try:
        models = load_advanced_fusion_models(mode)
        logger.info(f"✅ Loaded {models['fusion_type']} fusion model successfully")
        
        return {
            'status': 'loaded',
            'mode': mode,
            'fusion_type': models['fusion_type'],
            'd_img': models.get('text_encoder').embedding_dim if hasattr(models['text_encoder'], 'embedding_dim') else 'N/A',
            'd_txt': models.get('image_encoder').embedding_dim if hasattr(models['image_encoder'], 'embedding_dim') else 'N/A'
        }
    
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise


def process_inference_batch(**context):
    """
    Process a batch of inference tasks from a mode-specific Kafka topic.
    
    For each video:
        1. Consume Kafka jobs for the requested mode
        2. Lock durable inference_jobs rows
        3. Run prediction with fusion model
        4. Save prediction to database
        5. Update video status to 'classified'
    
    Batch size: 10 videos (configurable)
    
    Spark is required for parallel processing.
    """
    db, storage, queue, config, _, predict_advanced_fusion, get_cached_models, _ = get_clients()
    
    mode = normalize_mode(context['dag_run'].conf.get('mode'))
    batch_size = context['dag_run'].conf.get('batch_size', 10)
    
    logger.info(f"Processing inference batch (mode={mode}, batch_size={batch_size})")

    if not is_spark_enabled():
        raise RuntimeError("Spark is required for inference; set USE_SPARK=true")
    
    from common.io.kafka_client import get_kafka_consumer

    consumer = get_kafka_consumer(group_id=f"inference-dag-{mode}", auto_offset_reset='earliest')
    try:
        tasks = list(consumer.consume_inference_tasks(
            mode=mode,
            max_messages=int(batch_size),
            timeout_ms=10000,
        ))
    finally:
        consumer.close()

    if not tasks:
        jobs = db.get_recoverable_inference_jobs(mode, int(batch_size))
        tasks = [{
            'video_id': job['video_id'],
            'mode': job['mode'],
            'sample_id': job['sample_id'],
            'metadata': {'source': 'citus_recovery'},
        } for job in jobs]
        if tasks:
            logger.warning("Recovering %s durable inference jobs for mode=%s", len(tasks), mode)
        else:
            logger.info("No Kafka or durable inference tasks available for mode=%s", mode)
            return {'processed': 0, 'failed': 0, 'mode': mode}

    logger.info("Consumed %s Kafka inference tasks for mode=%s", len(tasks), mode)
    locked_tasks = []
    for task in tasks:
        video_id = task.get('video_id')
        sample_id = task.get('sample_id')
        task_mode = task.get('mode')
        
        if not video_id or not sample_id or task_mode != mode:
            raise ValueError(f"Invalid inference Kafka metadata: {task}")

        existing_job = db.get_inference_job(video_id, mode)
        if existing_job and existing_job.get('status') == 'completed':
            logger.info("Skipping completed duplicate Kafka task: %s (%s)", video_id, mode)
            continue
        
        try:
            db.upsert_inference_job(video_id, mode, sample_id, status='processing')
            locked_tasks.append(task)
            logger.info(f"  Locked video: {video_id[:50]}... (sample={sample_id})")
        except Exception as e:
            logger.error(f"Failed to lock video {video_id}: {e}")
    
    tasks = locked_tasks
    if not tasks:
        logger.warning("No valid tasks after locking videos")
        return {'processed': 0, 'failed': 0, 'mode': mode}
    
    # =========================================================================
    # Spark processing is mandatory; errors are persisted and re-raised.
    # =========================================================================
    if is_spark_enabled():
        try:
            logger.info("💡 Using Spark for parallel inference (similar to training)")
            from common.spark import SparkBatchProcessor
            
            sample_ids = [t.get('sample_id') for t in tasks if t.get('sample_id')]
            
            if not sample_ids:
                logger.warning("No sample_ids found, cannot use Spark")
            else:
                storage_config = {
                    'host': os.environ.get('MINIO_HOST', 'minio'),
                    'port': int(os.environ.get('MINIO_PORT', '9000')),
                    'access_key': os.environ.get('MINIO_ACCESS_KEY', 'minioadmin'),
                    'secret_key': os.environ.get('MINIO_SECRET_KEY', 'minioadmin'),
                    'bucket': os.environ.get('MINIO_BUCKET', 'video-classifier'),
                }
                
                # Get model path
                active_models = db.get_active_models(mode)
                fusion_model = active_models.get('fusion_gated')
                
                if fusion_model:
                    processor = SparkBatchProcessor()
                    processor.set_config(storage_config, mode)
                    
                    # Calculate optimal partitions (similar to training logic)
                    # Use more partitions for larger batches
                    num_partitions = min(8, max(1, len(sample_ids) // 8))
                    batch_size = 32 if len(sample_ids) >= 20 else 16
                    
                    logger.info(f"Spark config: {len(sample_ids)} samples, {num_partitions} partitions, batch_size={batch_size}")
                    
                    results = processor.batch_inference(
                        sample_ids=sample_ids,
                        model_path=fusion_model['artifact_path'],
                        batch_size=batch_size,
                        num_partitions=num_partitions,
                        # Needed by image+text+audio models to find the per-video audio embedding.
                        video_ids={t['sample_id']: t['video_id'] for t in tasks if t.get('sample_id')},
                    )
                    
                    # Save predictions
                    processed = 0
                    failed_count = 0
                    for pred in results:
                        try:
                            # Find video_id for this sample
                            task = next((t for t in tasks if t.get('sample_id') == pred.get('sample_id')), None)
                            
                            if not task:
                                logger.warning(f"Could not find task for sample_id: {pred.get('sample_id')}")
                                failed_count += 1
                                continue
                            
                            video_id = task.get('video_id')
                            
                            if pred.get('status') != 'success':
                                logger.warning(f"Prediction failed for {video_id}: {pred.get('error', 'unknown error')}")
                                db.upsert_inference_job(video_id, mode, task.get('sample_id'), status='error', error=pred.get('error', 'Spark inference failed'))
                                failed_count += 1
                                continue
                            
                            db.insert_prediction(
                                video_id=video_id,
                                mode=mode,
                                y_pred=pred['y_pred'],
                                p_text={},
                                p_img={},
                                p_final=pred.get('probabilities', {}),
                                confidence=pred.get('confidence', 0.0)
                            )
                            db.upsert_inference_job(video_id, mode, task.get('sample_id'), status='completed')
                            db.update_video_status(video_id, 'classified')
                            processed += 1
                            logger.debug(f"✅ Spark processed: {video_id[:50]}... → {pred['y_pred']}")
                        except Exception as e:
                            logger.error(f"Failed to save prediction: {e}", exc_info=True)
                            failed_count += 1
                    
                    logger.info(f"✅ Spark inference complete: {processed} succeeded, {failed_count} failed out of {len(tasks)} total")
                    return {'processed': processed, 'failed': failed_count, 'mode': mode}
                else:
                    raise ValueError(f"No active fusion_gated model found for mode={mode}")
        
        except Exception as e:
            for task in tasks:
                db.upsert_inference_job(task['video_id'], mode, task['sample_id'], status='error', error=str(e))
            raise
    
    raise RuntimeError("Spark inference exited without producing a result")


def cleanup_models(**context):
    """
    Optional cleanup: Clear model cache if needed.
    
    Usually not needed as models stay cached for performance.
    """
    _, _, _, _, _, _, _, clear_model_cache = get_clients()
    
    # Only clear cache if explicitly requested
    if context['dag_run'].conf.get('clear_cache', False):
        clear_model_cache()
        logger.info("Model cache cleared")
    else:
        logger.info("Model cache retained for next run")


# ============================================================================
# DAG DEFINITION
# ============================================================================

default_args = {
    'owner': 'ml_team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=2),
    'execution_timeout': timedelta(minutes=30),
}

with DAG(
    'inference_advanced_fusion',
    default_args=default_args,
    description='Advanced fusion inference pipeline - Single unified model',
    schedule_interval=None,  # Triggered manually or by preprocessing
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['inference', 'ml', 'advanced_fusion', 'production'],
) as dag:
    
    # Task 1: Load models
    task_load = PythonOperator(
        task_id='load_models',
        python_callable=load_models,
    )
    
    # Task 2: Process batch
    task_process = PythonOperator(
        task_id='process_inference_batch',
        python_callable=process_inference_batch,
    )
    
    # Task 3: Cleanup (optional)
    task_cleanup = PythonOperator(
        task_id='cleanup_models',
        python_callable=cleanup_models,
        trigger_rule='all_done',  # Run even if previous tasks failed
    )
    
    # Define dependencies
    task_load >> task_process >> task_cleanup
