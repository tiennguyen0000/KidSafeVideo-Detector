"""
Training DAG for the four report-aligned classifier heads.

This pipeline trains the multimodal gated model and three baselines:
image_only, text_only, and average fusion.
"""

import os
import sys
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

sys.path.insert(0, '/opt/airflow')

from common.io import config, db
from common.modes import normalize_mode
from common.models.advanced_fusion import LABELS
import logging

logger = logging.getLogger(__name__)

FUSION_TYPE_TO_TASK_ID = {
    'gated': 'train_gated_fusion',
    'image_only': 'train_image_only_baseline',
    'text_only': 'train_text_only_baseline',
    'average': 'train_average_baseline',
}

FUSION_TYPE_ALIASES = {
    'image': 'image_only',
    'img_only': 'image_only',
    'image-only': 'image_only',
    'text': 'text_only',
    'txt_only': 'text_only',
    'text-only': 'text_only',
    'avg': 'average',
    'mean': 'average',
}

FUSION_TYPE_TO_MODEL_TYPE = {
    'gated': 'fusion_gated',
    'image_only': 'baseline_image_only',
    'text_only': 'baseline_text_only',
    'average': 'baseline_average',
}


def normalize_fusion_type(fusion_type: str) -> str:
    normalized = FUSION_TYPE_ALIASES.get(
        (fusion_type or 'gated').strip().lower(),
        (fusion_type or 'gated').strip().lower(),
    )
    if normalized not in FUSION_TYPE_TO_TASK_ID:
        raise ValueError(
            f"Unsupported fusion_type={fusion_type!r}. "
            f"Expected one of: {sorted(FUSION_TYPE_TO_TASK_ID)}"
        )
    return normalized


def parse_bool(value, default: bool = False) -> bool:
    """Parse Airflow conf/env boolean-like values."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {'1', 'true', 'yes', 'on'}


def training_conf(context) -> dict:
    """Load the durable Kafka-backed request selected by load_training_request."""
    loaded = context['ti'].xcom_pull(task_ids='load_training_request', key='training_conf')
    if not loaded:
        raise ValueError("Training request metadata was not loaded from Kafka")
    return loaded


def load_training_request(**context):
    """Consume exactly one mode-specific Kafka training request."""
    from common.io.kafka_client import get_kafka_consumer

    trigger_conf = context.get('dag_run').conf or {}
    mode = normalize_mode(trigger_conf.get('mode'))
    expected_job_id = trigger_conf.get('job_id')

    consumer = get_kafka_consumer(group_id=f"training-dag-{mode}", auto_offset_reset='earliest')
    try:
        messages = list(consumer.consume_training_tasks(mode=mode, max_messages=1, timeout_ms=10000))
    finally:
        consumer.close()

    if messages:
        message = messages[0]
    elif expected_job_id:
        job = db.get_training_job(expected_job_id)
        if not job or job.get('mode') != mode or job.get('status') not in ('pending', 'processing'):
            raise ValueError(f"No recoverable training job {expected_job_id} for mode={mode}")
        logger.warning("Recovering durable training job %s for mode=%s", expected_job_id, mode)
        message = {'job_id': expected_job_id, 'config': job.get('config') or {}}
    else:
        raise ValueError(f"No Kafka training task available for mode={mode}")

    # The topic may still hold an older request for this mode. The job that triggered this
    # run (dag_run.conf job_id) wins: its config is read from the durable training_jobs table.
    if expected_job_id and message.get('job_id') != expected_job_id:
        job = db.get_training_job(expected_job_id)
        if not job or job.get('mode') != mode:
            raise ValueError(f"Triggered training job {expected_job_id} not found for mode={mode}")
        logger.warning("Kafka returned job %s but this run was triggered for %s; using the triggered job",
                       message.get('job_id'), expected_job_id)
        message = {'job_id': expected_job_id, 'config': job.get('config') or {}}

    job_id = message.get('job_id')
    if not job_id:
        raise ValueError("Kafka training task is missing job_id")

    conf = dict(message.get('config') or {})
    conf.update({'job_id': job_id, 'mode': mode})
    db.update_training_job(job_id, 'processing')
    context['ti'].xcom_push(key='training_conf', value=conf)
    return conf


def mark_training_failed(context):
    """Persist any DAG task failure on the durable training job."""
    trigger_conf = context.get('dag_run').conf or {}
    loaded_conf = context['ti'].xcom_pull(task_ids='load_training_request', key='training_conf') or {}
    job_id = loaded_conf.get('job_id') or trigger_conf.get('job_id')
    if job_id:
        error = str(context.get('exception') or 'Airflow training task failed')
        db.update_training_job(job_id, 'error', error=error)

# Default DAG arguments
default_args = {
    'owner': 'video_classifier',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'on_failure_callback': mark_training_failed,
}


def check_training_requirements(**context):
    """Check if we have enough samples to train."""
    from collections import Counter
    
    # Get config
    conf = training_conf(context)
    mode = normalize_mode(conf.get('mode'))
    train_samples = db.get_samples(split='train')
    val_samples = db.get_samples(split='val')
    
    train_count = len(train_samples)
    val_count = len(val_samples)
    
    # Check class distribution
    train_labels = Counter(s['label'] for s in train_samples)
    val_labels = Counter(s['label'] for s in val_samples)
    
    logger.info("=" * 60)
    logger.info("Training Data Statistics (source=samples)")
    logger.info("=" * 60)
    logger.info(f"Total train samples: {train_count}")
    logger.info(f"Total val samples:   {val_count}")
    logger.info("")
    logger.info("Train class distribution:")
    for label, count in train_labels.items():
        logger.info(f"  {label:15s}: {count:4d} samples")
    logger.info("")
    logger.info("Val class distribution:")
    for label, count in val_labels.items():
        logger.info(f"  {label:15s}: {count:4d} samples")
    logger.info("=" * 60)
    
    # Check minimum samples per class
    min_train_per_class = min(train_labels.values()) if train_labels else 0
    min_val_per_class = min(val_labels.values()) if val_labels else 0
    
    min_required = 5
    missing_train = set(LABELS) - set(train_labels)
    missing_val = set(LABELS) - set(val_labels)
    if missing_train or missing_val:
        raise ValueError(
            f"Missing classes: train={sorted(missing_train)}, val={sorted(missing_val)}"
        )
    if min_train_per_class < min_required:
        raise ValueError(
            f"Not enough train samples. Minority class has {min_train_per_class}, need {min_required}"
        )
    if min_val_per_class < 1:
        raise ValueError("Validation split must contain at least one sample per class")
    
    logger.info(f"✅ Requirements met:")
    logger.info(f"   Train: Min {min_train_per_class} samples/class")
    logger.info(f"   Val:   Min {min_val_per_class} samples/class")
    logger.info(f"   AFTER balancing: {min_train_per_class * len(train_labels)} train, {min_val_per_class * len(val_labels)} val")
    
    return {
        'train_count': train_count,
        'val_count': val_count,
        'balanced_train': min_train_per_class * len(train_labels),
        'balanced_val': min_val_per_class * len(val_labels)
    }


def decide_fusion_type(**context):
    """
    Decide which fusion type to use based on config or DAG params.
    
    Returns:
        Airflow task id for the selected fusion/baseline training task.
    """
    conf = training_conf(context)
    fusion_type = normalize_fusion_type(conf.get('fusion_type', os.environ.get('FUSION_TYPE', 'gated')))
    
    logger.info(f"Fusion type selected: {fusion_type}")
    return FUSION_TYPE_TO_TASK_ID[fusion_type]


def _train_with_head(**context):
    """Shared training entrypoint for advanced fusion heads and baselines."""
    import torch

    sys.path.insert(0, '/opt/airflow')
    from common.pipelines.train_with_advanced_fusion import train_with_advanced_fusion

    conf = training_conf(context)
    task_id = context['task'].task_id
    requested_fusion_type = conf.get('fusion_type')
    default_fusion_type = {
        'train_gated_fusion': 'gated',
        'train_image_only_baseline': 'image_only',
        'train_text_only_baseline': 'text_only',
        'train_average_baseline': 'average',
    }[task_id]
    fusion_type = normalize_fusion_type(requested_fusion_type or default_fusion_type)

    mode = normalize_mode(conf.get('mode'))
    epochs = int(conf.get('epochs', os.environ.get('TRAIN_EPOCHS', 30)))
    batch_size = int(conf.get('batch_size', 16))
    learning_rate = float(conf.get('learning_rate', 1e-4))
    early_stopping = int(conf.get('early_stopping', 7))
    dropout = float(conf.get('dropout', 0.3))
    d_fused = int(conf.get('d_fused', 256))
    num_heads = int(conf.get('num_heads', 4))
    num_layers = int(conf.get('num_layers', 1))
    skip_precompute_if_cached = parse_bool(conf.get('skip_precompute_if_cached'), default=False)
    use_audio = parse_bool(conf.get('use_audio'), default=False)
    if use_audio and fusion_type != 'gated':
        raise ValueError("use_audio is only supported for fusion_type='gated'")
    distributed_backend = conf.get('distributed_backend', 'spark')
    if distributed_backend != 'spark':
        raise ValueError("Spark is the only supported training backend")

    sample_count = len(db.get_samples(split='train'))
    logger.info("Using samples table for training (train split has %s samples)", sample_count)

    device = 'cpu'

    logger.info("=" * 80)
    logger.info("VIDEO CLASSIFIER TRAINING (%s)", fusion_type)
    logger.info("=" * 80)
    logger.info("Mode: %s", mode)
    logger.info("Fusion/head type: %s", fusion_type)
    logger.info("Epochs: %s", epochs)
    logger.info("Batch size: %s", batch_size)
    logger.info("Learning rate: %s", learning_rate)
    logger.info("Early stopping: %s", early_stopping)
    logger.info("Dropout: %s", dropout)
    logger.info("Fusion dim: %s", d_fused)
    logger.info("Attn heads: %s", num_heads)
    logger.info("Attn layers: %s", num_layers)
    logger.info("Device: %s", device)
    logger.info("Distributed backend: %s", distributed_backend)
    logger.info("Skip precompute if cached: %s", skip_precompute_if_cached)
    logger.info("Audio modality: %s", use_audio)
    logger.info("=" * 80)

    try:
        model_id = train_with_advanced_fusion(
            mode=mode,
            fusion_type=fusion_type,
            num_epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            early_stopping=early_stopping,
            dropout=dropout,
            d_fused=d_fused,
            num_heads=num_heads,
            num_layers=num_layers,
            distributed_backend=distributed_backend,
            skip_precompute_if_cached=skip_precompute_if_cached,
            use_audio=use_audio,
        )
        db.update_training_job(conf['job_id'], 'processing', model_id=model_id)
        logger.info("Training completed for fusion_type=%s", fusion_type)
        return model_id
    except Exception as e:
        db.update_training_job(conf['job_id'], 'error', error=str(e))
        logger.error("Training failed for fusion_type=%s: %s", fusion_type, e, exc_info=True)
        raise


def validate_trained_models(**context):
    """
    Validate that models were trained and registered correctly.
    """
    conf = training_conf(context)
    mode = normalize_mode(conf.get('mode'))
    
    logger.info("=" * 80)
    logger.info("VALIDATING TRAINED MODELS")
    logger.info("=" * 80)
    
    fusion_type = normalize_fusion_type(conf.get('fusion_type', os.environ.get('FUSION_TYPE', 'gated')))

    # Check if selected model is registered
    active_models = db.get_active_models(mode)
    
    model_type = FUSION_TYPE_TO_MODEL_TYPE[fusion_type]
    if model_type not in active_models:
        raise ValueError(f"No active {model_type} model was registered for mode={mode}")
    
    model_info = active_models[model_type]
    logger.info(f"✅ Found active model: {model_type}")
    logger.info(f"  Version: {model_info['version']}")
    logger.info(f"  Path: {model_info['artifact_path']}")
    logger.info(f"  Metrics: {model_info.get('metrics', {})}")
    
    # Check if model file exists in MinIO
    from common.io import storage
    
    if not storage.object_exists(model_info['artifact_path']):
        logger.error(f"❌ Model file not found in MinIO: {model_info['artifact_path']}")
        raise ValueError("Model file not found in storage")
    
    logger.info(f"✅ Model file exists in MinIO")
    
    logger.info("=" * 80)
    logger.info("VALIDATION COMPLETE")
    logger.info("=" * 80)


def create_default_fusion_config(**context):
    """
    Create default fusion config (not used with advanced fusion, but kept for compatibility).
    
    Note: With advanced fusion, weights are learned, not manually set.
    But we keep this for backward compatibility with inference code.
    """
    conf = training_conf(context)
    mode = normalize_mode(conf.get('mode'))
    
    # Check if config already exists
    existing_config = db.get_fusion_config(mode)
    
    if existing_config:
        logger.info(f"Fusion config already exists for mode: {mode}")
        return existing_config
    
    logger.info("Creating default fusion configuration...")
    
    # Default fusion weights (used as fallback, but fusion model learns better weights)
    default_weights = {
        'Superstition': {'text': 0.6, 'image': 0.4},  # Text-heavy
        'Aggressive': {'text': 0.5, 'image': 0.5},    # Image-heavy
        'Sexual': {'text': 0.2, 'image': 0.8},        # Image-heavy
        'Safe': {'text': 0.5, 'image': 0.5},          # Balanced
    }
    
    db.upsert_fusion_config(mode, default_weights)
    logger.info(f"✅ Created default fusion config for mode: {mode}")
    
    return default_weights


def log_training_summary(**context):
    """Log training summary and next steps."""
    conf = training_conf(context)
    mode = normalize_mode(conf.get('mode'))
    fusion_type = normalize_fusion_type(conf.get('fusion_type', os.environ.get('FUSION_TYPE', 'gated')))
    
    logger.info("=" * 80)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"Mode: {mode}")
    logger.info(f"Fusion type: {fusion_type}")
    logger.info("")
    logger.info("Next steps:")
    logger.info("1. Check model in database: GET /api/models")
    logger.info("2. Test inference: POST /api/upload")
    logger.info("3. Monitor predictions: GET /api/statistics")
    if fusion_type == 'gated':
        logger.info("4. Visualize fusion behavior:")
        logger.info("   python backend/common/visualize_fusion.py")
    else:
        logger.info("4. Compare this baseline against fusion_gated in model_registry/training_metrics")
    db.update_training_job(conf['job_id'], 'completed')
    logger.info("=" * 80)


# Define the DAG
with DAG(
    'training_advanced_fusion',
    default_args=default_args,
    description='Training pipeline for gated fusion and three lightweight baselines',
    schedule_interval=None,  # Manual trigger or triggered by preprocessing
    catchup=False,
    max_active_runs=1,
    tags=['training', 'ml', 'advanced_fusion'],
) as dag:
    
    task_load_request = PythonOperator(
        task_id='load_training_request',
        python_callable=load_training_request,
    )

    # Step 1: Check requirements
    task_check = PythonOperator(
        task_id='check_requirements',
        python_callable=check_training_requirements,
    )
    
    # Step 2: Decide fusion type (branch)
    task_decide = BranchPythonOperator(
        task_id='decide_fusion_type',
        python_callable=decide_fusion_type,
    )
    
    # Step 3a: Train Gated Fusion (lightweight)
    task_train_gated = PythonOperator(
        task_id='train_gated_fusion',
        python_callable=_train_with_head,
    )
    
    # Step 3b: Train image-only baseline
    task_train_image_only = PythonOperator(
        task_id='train_image_only_baseline',
        python_callable=_train_with_head,
    )

    # Step 3c: Train text-only baseline
    task_train_text_only = PythonOperator(
        task_id='train_text_only_baseline',
        python_callable=_train_with_head,
    )

    # Step 3d: Train fixed average-fusion baseline
    task_train_average = PythonOperator(
        task_id='train_average_baseline',
        python_callable=_train_with_head,
    )
    
    # Step 4: Join (empty operator)
    task_join = EmptyOperator(
        task_id='join_training',
        trigger_rule='none_failed_min_one_success',
    )
    
    # Step 5: Validate models
    task_validate = PythonOperator(
        task_id='validate_models',
        python_callable=validate_trained_models,
    )
    
    # Step 6: Create default fusion config (for compatibility)
    task_fusion_config = PythonOperator(
        task_id='create_fusion_config',
        python_callable=create_default_fusion_config,
    )
    
    # Step 7: Log summary
    task_summary = PythonOperator(
        task_id='log_summary',
        python_callable=log_training_summary,
    )
    
    # Define dependencies
    task_load_request >> task_check >> task_decide
    train_tasks = [
        task_train_gated,
        task_train_image_only,
        task_train_text_only,
        task_train_average,
    ]

    task_decide >> train_tasks
    train_tasks >> task_join
    task_join >> task_validate >> task_fusion_config >> task_summary
