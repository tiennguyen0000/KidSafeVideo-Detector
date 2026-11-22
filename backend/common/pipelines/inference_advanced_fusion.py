"""
Inference with Advanced Fusion models.

This module provides inference functions for models trained with
VideoClassifierWithAttnPool (AttentionPooling + GatedFusion).

Direct 4-class classification: Safe, Aggressive, Sexual, Superstition

IMPORTANT: Requires pre-processed samples from preprocessing_dag.
           No fallback - sample_id is REQUIRED.
"""

import os
import json
import torch
import torch.nn as nn
import logging
import tempfile
from typing import Dict, Optional, List
from PIL import Image
from io import BytesIO

from common.io import db, storage, config
from common.models.text_encoder import get_text_encoder
from common.models.image_encoder import get_image_encoder
from common.modes import get_mode_config, normalize_mode
from common.models.advanced_fusion import (
    GatedFusionClassifier,
    LABELS,
)

# Import pooling classes from training pipeline to avoid duplication
from common.pipelines.train_with_advanced_fusion import (
    AttentionPooling, MultiHeadAttentionPooling, model_modalities,
    VideoClassifierWithAttnPool as TrainingVideoClassifier,
)

logger = logging.getLogger(__name__)

# Constants matching preprocessing
NUM_FRAME_SEGMENTS = 16
NUM_TRANSCRIPT_CHUNKS = 5


class VideoClassifierWithAttnPool(nn.Module):
    """
    Video classifier with attention pooling and the supported report-aligned heads.
    
    Architecture:
        Image: [16, d_img] → AttnPool → [d_img]
        Text:  [5, d_txt]  → AttnPool → [d_txt]
        Fusion: GatedFusion or fixed baselines → logits
    
    Supports both simple AttentionPooling and MultiHeadAttentionPooling.
    """
    
    def __init__(self, d_img: int, d_txt: int, 
                 d_fused: int = 256, dropout: float = 0.0,
                 use_multihead_pool: bool = False, num_heads: int = 4,
                 num_layers: int = 1, fusion_type: str = 'gated'):
        super().__init__()
        
        self.d_img = d_img
        self.d_txt = d_txt
        self.use_multihead_pool = use_multihead_pool
        self.fusion_type = fusion_type
        
        # Attention pooling layers
        if use_multihead_pool:
            # Find valid head counts for each dimension
            img_heads = self._find_valid_heads(d_img, max_heads=num_heads)
            txt_heads = self._find_valid_heads(d_txt, max_heads=num_heads)
            self.img_attn_pool = MultiHeadAttentionPooling(d_img, num_heads=img_heads, dropout=dropout)
            self.txt_attn_pool = MultiHeadAttentionPooling(d_txt, num_heads=txt_heads, dropout=dropout)
        else:
            self.img_attn_pool = AttentionPooling(d_img)
            self.txt_attn_pool = AttentionPooling(d_txt)
        
        self.fusion = GatedFusionClassifier(
            d_img=d_img,
            d_txt=d_txt,
            d_fused=d_fused,
            num_classes=4,
            dropout=dropout,
            use_layernorm=True
        )
    
    def _find_valid_heads(self, dim: int, max_heads: int = 8) -> int:
        """Find largest valid num_heads that divides dim evenly."""
        for h in range(max_heads, 0, -1):
            if dim % h == 0:
                return h
        return 1
    
    def forward(self, img_embs: torch.Tensor, txt_embs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with embeddings.
        
        Args:
            img_embs: (batch, 16, d_img) - frame embeddings
            txt_embs: (batch, 5, d_txt)  - chunk embeddings
        
        Returns:
            logits: (batch, num_classes)
        """
        # Attention pool
        img_pooled = self.img_attn_pool(img_embs)  # (batch, d_img)
        txt_pooled = self.txt_attn_pool(txt_embs)  # (batch, d_txt)
        
        # Gated Fusion
        logits, _ = self.fusion(img_pooled, txt_pooled)
        return logits
    
    def predict_single(self, img_emb: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
        """
        Prediction with already-pooled embeddings (for legacy compatibility).
        
        Args:
            img_emb: (1, d_img) - pooled image embedding
            txt_emb: (1, d_txt) - pooled text embedding
        
        Returns:
            logits: (1, num_classes)
        """
        logits, _ = self.fusion(img_emb, txt_emb)
        return logits


def load_advanced_fusion_models(mode='ultra_light'):
    """
    Load text encoder, image encoder, and fusion model.
    
    Args:
        mode: Model mode ('ultra_light' or 'balanced')
    
    Returns:
        Dict with:
            - text_encoder: Text encoder model
            - image_encoder: Image encoder model
            - fusion_model: VideoClassifierWithAttnPool (AttnPool + GatedFusion)
            - fusion_type: 'gated'
            - mode: Mode used
    """
    mode = normalize_mode(mode)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Loading advanced fusion models for mode={mode}, device={device}")
    
    # Get active models from registry
    active_models = db.get_active_models(mode)
    
    # Find fusion model. Prefer gated for production inference; baselines are
    # registered under baseline_* and are intentionally not auto-loaded here.
    fusion_type = None
    fusion_artifact_path = None
    
    model_info = active_models.get('fusion_gated')
    if model_info:
        fusion_type = 'gated'
        fusion_artifact_path = model_info['artifact_path']
    
    if not fusion_type or not fusion_artifact_path:
        logger.error("No active fusion model found. Use legacy inference or train fusion model first.")
        raise ValueError(f"No active fusion model found for mode {mode}")
    
    logger.info(f"Found fusion model: {fusion_type}")
    
    # Get model config
    model_config = get_mode_config(config, mode)
    training_config = model_info.get('training_config') or {}
    d_img = model_config.get('image_embedding_dim', 1280)
    d_txt = model_config.get('text_embedding_dim', 384)
    d_fused = training_config.get('d_fused', model_config.get('hidden_dim', 256))
    
    # Initialize encoders (without classifier heads)
    logger.info("Loading text encoder...")
    text_encoder = get_text_encoder(mode, num_classes=None, config=model_config)
    text_encoder = text_encoder.to(device).eval()
    
    logger.info("Loading image encoder...")
    image_encoder = get_image_encoder(mode, num_classes=None, config=model_config)
    image_encoder = image_encoder.to(device).eval()
    
    # Load fusion model weights from MinIO first to detect architecture
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as tmp:
        if not storage.download_file(fusion_artifact_path, tmp.name):
            raise ValueError(f"Failed to download fusion model from {fusion_artifact_path}")
        
        state_dict = torch.load(tmp.name, map_location=device)
        os.unlink(tmp.name)
    
    # Detect if MultiHeadAttentionPooling was used (check for 'queries' in img_attn_pool)
    use_multihead_pool = training_config.get('use_multihead_pool')
    if use_multihead_pool is None:
        raise ValueError(f"Model metadata missing use_multihead_pool for {fusion_artifact_path}")

    fusion_type = state_dict.get('fusion_type', fusion_type)
    use_audio = 'aud' in model_modalities(training_config)
    
    # Initialize VideoClassifierWithAttnPool (matching training architecture)
    logger.info(f"Loading {fusion_type} fusion model (audio={use_audio})...")
    
    if use_audio:
        # Image + text + audio models are built with the training class, which owns
        # the 3-modality gated head and the audio attention pool.
        fusion_model = TrainingVideoClassifier(
            d_img=d_img,
            d_txt=d_txt,
            d_fused=d_fused,
            dropout=0.0,
            num_heads=training_config.get('num_heads', 4),
            num_layers=training_config.get('num_layers', 1),
            use_multihead_pool=use_multihead_pool,
            fusion_type=fusion_type,
            use_audio=True,
            d_aud=int(training_config.get('d_aud', 2048)),
        )
    else:
        fusion_model = VideoClassifierWithAttnPool(
            d_img=d_img,
            d_txt=d_txt,
            d_fused=d_fused,
            dropout=0.0,  # No dropout for inference
            use_multihead_pool=use_multihead_pool,
            num_heads=training_config.get('num_heads', 4),
            num_layers=training_config.get('num_layers', 1),
            fusion_type=fusion_type,
        )
    
    # Load weights
    # The saved state_dict has structure:
    # {'img_attn_pool': {...}, 'txt_attn_pool': {...}, ['aud_attn_pool': {...},] 'fusion': {...}}
    if 'img_attn_pool' in state_dict:
        fusion_model.img_attn_pool.load_state_dict(state_dict['img_attn_pool'])
        logger.info("  Loaded img_attn_pool")
    if 'txt_attn_pool' in state_dict:
        fusion_model.txt_attn_pool.load_state_dict(state_dict['txt_attn_pool'])
        logger.info("  Loaded txt_attn_pool")
    if use_audio:
        fusion_model.aud_attn_pool.load_state_dict(state_dict['aud_attn_pool'])
        logger.info("  Loaded aud_attn_pool")
    if 'fusion' in state_dict:
        fusion_model.fusion.load_state_dict(state_dict['fusion'])
        logger.info(f"  Loaded fusion ({fusion_type})")
    
    logger.info(f"✅ Loaded fusion model from {fusion_artifact_path}")
    
    fusion_model = fusion_model.to(device).eval()
    
    return {
        'text_encoder': text_encoder,
        'image_encoder': image_encoder,
        'fusion_model': fusion_model,
        'fusion_type': fusion_type,
        'mode': mode,
        'device': device,
        'd_img': d_img,
        'd_txt': d_txt,
        'use_audio': use_audio,
        'artifact_path': fusion_artifact_path,
    }


def predict_advanced_fusion(video_id: str, models: Dict, sample_id: str = None) -> Optional[Dict]:
    """
    Direct 4-class prediction with advanced fusion.
    
    REQUIRES sample_id to load pre-generated frames and chunks from MinIO.
    No fallback - if sample_id is missing or data not found, returns None.
    
    Args:
        video_id: Video ID
        models: Dict from load_advanced_fusion_models()
        sample_id: REQUIRED - sample_id for pre-generated samples
    
    Returns:
        Dict with prediction results or None if error
    """
    try:
        text_encoder = models['text_encoder']
        image_encoder = models['image_encoder']
        fusion_model = models['fusion_model']
        device = models['device']
        mode = models['mode']
        d_img = models.get('d_img', 1280)
        d_txt = models.get('d_txt', 384)
        
        # sample_id is REQUIRED
        if not sample_id:
            logger.error(f"sample_id is required for {video_id}")
            return None
        
        logger.info(f"Predicting: video={video_id}, sample={sample_id}")
        
        # Load from pre-generated sample
        frames, chunks = load_sample_from_minio(sample_id, mode)
        
        if not frames:
            logger.error(f"No frames found for sample={sample_id}")
            return None
        
        if not chunks:
            logger.error(f"No chunks found for sample={sample_id}")
            return None
        
        logger.info(f"Loaded: {len(frames)} frames, {len(chunks)} chunks")
        
        # Encode and predict
        with torch.no_grad():
            # Encode frames - keep as sequence for attention pooling
            if frames:
                frame_embs = image_encoder.get_embeddings(frames)  # (N, D_img)
                # Pad to NUM_FRAME_SEGMENTS if needed
                if frame_embs.size(0) < NUM_FRAME_SEGMENTS:
                    pad = torch.zeros(NUM_FRAME_SEGMENTS - frame_embs.size(0), d_img)
                    frame_embs = torch.cat([frame_embs, pad], dim=0)
                elif frame_embs.size(0) > NUM_FRAME_SEGMENTS:
                    frame_embs = frame_embs[:NUM_FRAME_SEGMENTS]
                # Add batch dimension: (1, 16, D_img)
                img_embs = frame_embs.unsqueeze(0).to(device)
            else:
                img_embs = torch.zeros(1, NUM_FRAME_SEGMENTS, d_img).to(device)
            
            # Encode text chunks - keep as sequence for attention pooling
            if chunks:
                chunk_embs = text_encoder.get_embeddings(chunks)  # (N, D_txt)
                # Pad to NUM_TRANSCRIPT_CHUNKS if needed
                if chunk_embs.size(0) < NUM_TRANSCRIPT_CHUNKS:
                    pad = torch.zeros(NUM_TRANSCRIPT_CHUNKS - chunk_embs.size(0), d_txt)
                    chunk_embs = torch.cat([chunk_embs, pad], dim=0)
                elif chunk_embs.size(0) > NUM_TRANSCRIPT_CHUNKS:
                    chunk_embs = chunk_embs[:NUM_TRANSCRIPT_CHUNKS]
                # Add batch dimension: (1, 5, D_txt)
                txt_embs = chunk_embs.unsqueeze(0).to(device)
            else:
                txt_embs = torch.zeros(1, NUM_TRANSCRIPT_CHUNKS, d_txt).to(device)
            
            # VideoClassifierWithAttnPool forward: (batch, seq, dim) -> logits
            if models.get('use_audio'):
                from common.data.audio_embedding import get_audio_tensor
                aud_embs = get_audio_tensor(video_id).unsqueeze(0).to(device)  # (1, 16, d_aud)
                logits = fusion_model(img_embs, txt_embs, aud_embs)
            else:
                logits = fusion_model(img_embs, txt_embs)  # (1, num_classes)
            
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = torch.argmax(probs).item()
            confidence = probs[pred_idx].item()
            
            class_probs = {label: probs[i].item() for i, label in enumerate(LABELS)}
            final_prediction = LABELS[pred_idx]
            
            logger.info(f"Prediction: {final_prediction} (conf: {confidence:.3f})")
            
            return {
                'prediction': final_prediction,
                'confidence': confidence,
                'is_harmful': final_prediction != 'Safe',
                'class_probs': class_probs,
                'fusion_type': models['fusion_type']
            }
    
    except Exception as e:
        logger.error(f"Error in prediction: {e}", exc_info=True)
        return None


def load_sample_from_minio(sample_id: str, mode: str) -> tuple:
    """
    Load pre-generated sample from MinIO.
    
    Returns:
        Tuple of (frames: List[PIL.Image], chunks: List[str])
    """
    frames = []
    chunks = []

    expected_frame_count = NUM_FRAME_SEGMENTS
    try:
        sample_rows = db.execute(
            "SELECT selected_frames FROM samples WHERE sample_id = %s LIMIT 1",
            (sample_id,),
            fetch=True,
        )
        if sample_rows:
            selected_frames = sample_rows[0].get('selected_frames')
            if selected_frames:
                frame_indices = (
                    json.loads(selected_frames)
                    if isinstance(selected_frames, str)
                    else selected_frames
                )
                if isinstance(frame_indices, list) and frame_indices:
                    expected_frame_count = min(NUM_FRAME_SEGMENTS, len(frame_indices))
    except Exception:
        logger.debug(f"Could not determine expected frame count for sample={sample_id}", exc_info=True)
    
    # Load frames
    for i in range(expected_frame_count):
        frame_path = f"samples/{sample_id}/frame_{i:02d}.jpg"
        try:
            data = storage.download_data(frame_path, silent=True)
            if data:
                img = Image.open(BytesIO(data)).convert('RGB')
                frames.append(img)
        except Exception:
            pass
    
    # Load transcript chunks
    transcript_path = f"samples/{sample_id}/transcript.json"
    try:
        data = storage.download_data(transcript_path)
        if data:
            chunk_data = json.loads(data.decode('utf-8'))
            chunks = chunk_data.get('chunks', [])
    except Exception:
        pass
    
    logger.info(f"Loaded sample {sample_id}: {len(frames)} frames, {len(chunks)} chunks")
    return frames if frames else None, chunks if chunks else None


# Model cache (for reuse across multiple predictions)
_MODEL_CACHE = {}


def get_cached_models(mode='ultra_light'):
    """
    Get cached models or load if not in cache.
    
    Args:
        mode: Model mode
    
    Returns:
        Models dict from load_advanced_fusion_models()
    """
    mode = normalize_mode(mode)
    active_model = db.get_active_models(mode).get('fusion_gated')
    if not active_model:
        raise ValueError(f"No active fusion_gated model found for mode {mode}")

    cached = _MODEL_CACHE.get(mode)
    if not cached or cached.get('artifact_path') != active_model['artifact_path']:
        logger.info(f"Loading models into cache for mode={mode}")
        _MODEL_CACHE[mode] = load_advanced_fusion_models(mode)
    else:
        logger.info(f"Using cached models for mode={mode}")
    
    return _MODEL_CACHE[mode]


def clear_model_cache():
    """Clear model cache (useful for testing or memory management)."""
    global _MODEL_CACHE
    _MODEL_CACHE = {}
    logger.info("Model cache cleared")
