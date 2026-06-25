"""Shared status constants for video preprocessing and inference."""

STATUS_PENDING = "pending"
STATUS_PROCESSING = "processing"
STATUS_PREPROCESSED = "preprocessed"
STATUS_PENDING_TO_INFERENCE = "pending_to_inference"
STATUS_PROCESSING_INFERENCE = "processing_inference"
STATUS_CLASSIFIED = "classified"
STATUS_ERROR = "error"

INFERENCE_READY_STATUSES = {
    STATUS_PREPROCESSED,
    STATUS_PENDING_TO_INFERENCE,
    STATUS_PROCESSING_INFERENCE,
    STATUS_CLASSIFIED,
}

INFERENCE_PENDING_STATUSES = {
    STATUS_PENDING_TO_INFERENCE,
    STATUS_CLASSIFIED,
}

INFERENCE_PROCESSING_STATUSES = {
    STATUS_PROCESSING_INFERENCE,
}

PREPROCESS_PENDING_STATUSES = {
    STATUS_PENDING,
}

PREPROCESS_PROCESSING_STATUSES = {
    STATUS_PROCESSING,
}


def is_inference_ready_status(status: str | None) -> bool:
    """Return True when a video already has preprocessing outputs for inference."""
    return status in INFERENCE_READY_STATUSES


def is_preprocess_pending_status(status: str | None) -> bool:
    """Return True when a video is waiting for preprocessing."""
    return status in PREPROCESS_PENDING_STATUSES


def is_preprocess_processing_status(status: str | None) -> bool:
    """Return True when a video is actively being preprocessed."""
    return status in PREPROCESS_PROCESSING_STATUSES


def api_inference_status(status: str | None) -> str:
    """Normalize internal DB statuses to the frontend polling contract."""
    if status in INFERENCE_PROCESSING_STATUSES or status in PREPROCESS_PROCESSING_STATUSES:
        return "processing"
    if status == STATUS_PREPROCESSED:
        return "processing"
    if status in INFERENCE_PENDING_STATUSES or status in PREPROCESS_PENDING_STATUSES:
        return "pending"
    if status == STATUS_ERROR:
        return "error"
    return status or "pending"
