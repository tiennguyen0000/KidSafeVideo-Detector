"""
Baseline fusion heads for multimodal video classification.

These modules intentionally share the same forward signature as the advanced
fusion heads: forward(img_emb, txt_emb) -> (logits, representation). That keeps
the training pipeline simple and lets baselines reuse the existing attention
pooling, metrics, model registry, and sample prediction code.
"""

from typing import Tuple

import torch
import torch.nn as nn

from common.models.advanced_fusion import NUM_CLASSES


class _ProjectionHead(nn.Module):
    """Small MLP head used by simple baseline classifiers."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim) if use_layernorm else nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, max(hidden_dim // 2, num_classes)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(hidden_dim // 2, num_classes), num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.projection(x)
        logits = self.classifier(hidden)
        return logits, hidden


class ImageOnlyClassifier(nn.Module):
    """Baseline that classifies videos using only pooled image embeddings."""

    def __init__(
        self,
        d_img: int,
        d_txt: int = None,
        d_fused: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.head = _ProjectionHead(d_img, d_fused, num_classes, dropout)

    def forward(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.head(img_emb)


class TextOnlyClassifier(nn.Module):
    """Baseline that classifies videos using only pooled text embeddings."""

    def __init__(
        self,
        d_img: int = None,
        d_txt: int = 384,
        d_fused: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.head = _ProjectionHead(d_txt, d_fused, num_classes, dropout)

    def forward(
        self,
        img_emb: torch.Tensor = None,
        txt_emb: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.head(txt_emb)


class AverageFusionClassifier(nn.Module):
    """
    Baseline that projects image/text embeddings to a common space and averages
    them with fixed 0.5/0.5 weights before classification.
    """

    def __init__(
        self,
        d_img: int,
        d_txt: int,
        d_fused: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_fused),
            nn.LayerNorm(d_fused) if use_layernorm else nn.BatchNorm1d(d_fused),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(d_txt, d_fused),
            nn.LayerNorm(d_fused) if use_layernorm else nn.BatchNorm1d(d_fused),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_fused, max(d_fused // 2, num_classes)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(d_fused // 2, num_classes), num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_img = self.img_proj(img_emb)
        h_txt = self.txt_proj(txt_emb)
        h_fused = 0.5 * (h_img + h_txt)
        logits = self.classifier(h_fused)
        return logits, h_fused
