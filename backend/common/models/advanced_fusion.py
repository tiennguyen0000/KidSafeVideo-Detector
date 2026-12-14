"""
Core fusion modules for multimodal video classification.

This module intentionally keeps only the report-aligned gated fusion head and
shared classification loss utilities used by the active backend pipelines.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

# Label definitions
LABELS = ['Safe', 'Aggressive', 'Sexual', 'Superstition']
NUM_CLASSES = 4


class GatedFusionClassifier(nn.Module):
    """
    Lightweight Gated Multimodal Unit (GMU) Fusion.
    
    This uses a gating mechanism to dynamically weight image vs text modalities
    based on the input. The gate learns when to trust image more vs text more.
    
    Architecture:
        1. Project img_emb and txt_emb to common dimension d_fused
        2. Apply tanh activation to get hidden representations
        3. Compute gate z from concatenated projections
        4. Fused = z * h_img + (1 - z) * h_txt
        5. Direct 4-class classification
    
    Memory efficient: ~10-20MB parameters for typical configs.
    """
    
    def __init__(
        self,
        d_img: int,
        d_txt: int,
        d_fused: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        use_layernorm: bool = True
    ):
        """
        Args:
            d_img: Dimension of image embeddings
            d_txt: Dimension of text embeddings
            d_fused: Dimension of fused representation (default: 256)
            num_classes: Number of output classes (default: 4)
            dropout: Dropout probability (default: 0.3)
            use_layernorm: Whether to use layer normalization (default: True)
                          LayerNorm is preferred over BatchNorm for small batch sizes
        """
        super().__init__()
        
        self.d_img = d_img
        self.d_txt = d_txt
        self.d_fused = d_fused
        self.num_classes = num_classes
        
        # === PROJECTION LAYERS ===
        # Project image embeddings to common dimension
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_fused),
            nn.LayerNorm(d_fused) if use_layernorm else nn.BatchNorm1d(d_fused),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Project text embeddings to common dimension
        self.txt_proj = nn.Sequential(
            nn.Linear(d_txt, d_fused),
            nn.LayerNorm(d_fused) if use_layernorm else nn.BatchNorm1d(d_fused),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # === GATING MECHANISM ===
        # Gate network: takes concatenated projections and outputs gate weight
        self.gate = nn.Sequential(
            nn.Linear(d_fused * 2, d_fused),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(d_fused, d_fused),
            nn.Sigmoid()  # Output in [0, 1]
        )
        
        # === CLASSIFIER HEAD ===
        # Direct 4-class classification: Safe, Aggressive, Sexual, Superstition
        self.classifier = nn.Sequential(
            nn.Linear(d_fused, d_fused // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fused // 2, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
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
        txt_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with gated fusion.
        
        Args:
            img_emb: Image embeddings (B, D_img)
            txt_emb: Text embeddings (B, D_txt)
        
        Returns:
            logits: Classification logits (B, num_classes)
            h_fused: Fused hidden representation (B, d_fused) for analysis
        """
        batch_size = img_emb.size(0)
        
        # Step 1: Project both modalities to common dimension with activation
        h_img = self.img_proj(img_emb)  # (B, d_fused)
        h_txt = self.txt_proj(txt_emb)  # (B, d_fused)
        
        # Step 2: Compute gate from concatenated projections
        # Gate decides how much to trust image vs text
        concat = torch.cat([h_img, h_txt], dim=1)  # (B, 2*d_fused)
        z = self.gate(concat)  # (B, d_fused), values in [0, 1]
        
        # Step 3: Gated fusion
        # z close to 1 = trust image more
        # z close to 0 = trust text more
        h_fused = z * h_img + (1 - z) * h_txt  # (B, d_fused)
        
        # Step 4: Classify
        logits = self.classifier(h_fused)  # (B, num_classes)
        
        return logits, h_fused
    
    def get_gate_weights(
        self, 
        img_emb: torch.Tensor, 
        txt_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Get gate weights for analysis (how much model trusts image vs text).
        
        Returns:
            gate_weights: (B, d_fused) gate values in [0, 1]
                         Average across d_fused to get scalar per sample
        """
        with torch.no_grad():
            # Project
            h_img = self.img_proj(img_emb)
            h_txt = self.txt_proj(txt_emb)
            # Compute gate
            concat = torch.cat([h_img, h_txt], dim=1)
            z = self.gate(concat)  # (B, d_fused)
            return z


# ============================================================================
# MULTI-MODAL GATED FUSION (image + text + audio)
# ============================================================================

class MultiModalGatedFusionClassifier(nn.Module):
    """
    Gated Multimodal Unit generalised to M modalities (used for image + text + audio).

    Architecture (identical to the head validated with 5-fold CV in
    scripts/experiment_fusion_variants.py, variant mm:img+txt+aud):
        1. h_m = Dropout(ReLU(LayerNorm(Linear(x_m))))       per modality, (B, d_fused)
        2. z   = softmax_m( MLP(concat(h_1..h_M)) )            (B, M, d_fused), sums to 1 over M
        3. h   = sum_m z_m * h_m
        4. classifier(h) -> logits

    With M=2 the softmax gate is equivalent to the sigmoid gate of GatedFusionClassifier.
    GatedFusionClassifier is kept unchanged so existing image+text checkpoints still load.
    """

    def __init__(
        self,
        dims: Dict[str, int],
        modalities: Tuple[str, ...] = ('img', 'txt', 'aud'),
        d_fused: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.modalities = tuple(modalities)
        self.d_fused = d_fused
        self.projs = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(dims[m], d_fused),
                nn.LayerNorm(d_fused),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for m in self.modalities
        })
        n = len(self.modalities)
        self.gate = nn.Sequential(
            nn.Linear(d_fused * n, d_fused),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(d_fused, d_fused * n),
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_fused, d_fused // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fused // 2, num_classes),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _project_and_gate(self, *pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(pooled) != len(self.modalities):
            raise ValueError(f"Expected {len(self.modalities)} inputs {self.modalities}, got {len(pooled)}")
        h = torch.stack([self.projs[m](x) for m, x in zip(self.modalities, pooled)], dim=1)  # (B, M, d)
        z = self.gate(h.flatten(1)).view(h.size(0), len(self.modalities), self.d_fused).softmax(dim=1)
        return h, z

    def forward(self, *pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            *pooled: pooled embeddings in the order of self.modalities, each (B, d_m)
        Returns:
            logits (B, num_classes), h_fused (B, d_fused)
        """
        h, z = self._project_and_gate(*pooled)
        h_fused = (z * h).sum(dim=1)
        return self.classifier(h_fused), h_fused

    def get_gate_weights(self, *pooled: torch.Tensor) -> torch.Tensor:
        """Gate values (B, M, d_fused); average over the last dim for one weight per modality."""
        with torch.no_grad():
            _, z = self._project_and_gate(*pooled)
        return z


# ============================================================================
# LOSS FUNCTION FOR 4-CLASS CLASSIFICATION
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    This loss focuses training on hard examples by down-weighting easy examples.
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Args:
            alpha: Weighting factor (default: 1.0)
            gamma: Focusing parameter (default: 2.0). Higher gamma = more focus on hard examples
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (B, C) - logits
            targets: (B,) - class labels
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)  # Probability of correct class
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def compute_classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.1,
    class_weights: torch.Tensor = None,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0
) -> Dict[str, torch.Tensor]:
    """
    Compute cross-entropy or focal loss for 4-class classification.
    
    Args:
        logits: (B, 4) - Classification logits
        labels: (B,) - Class labels (0-3)
        label_smoothing: Label smoothing factor (default: 0.1) - helps prevent overfitting
        class_weights: Optional class weights for imbalanced data
        use_focal_loss: Whether to use focal loss instead of CE
        focal_gamma: Gamma parameter for focal loss (default: 2.0)
    
    Returns:
        Dict containing:
            - loss: Total loss
            - accuracy: Batch accuracy
    """
    if use_focal_loss:
        # Focal loss with label smoothing
        # First apply label smoothing to cross entropy, then focal weighting
        num_classes = logits.size(-1)
        if label_smoothing > 0:
            # Smooth labels: (1 - smoothing) for correct class, smoothing/(num_classes-1) for others
            smooth_labels = torch.zeros_like(logits).scatter_(
                1, labels.unsqueeze(1), 1.0
            )
            smooth_labels = smooth_labels * (1 - label_smoothing) + label_smoothing / num_classes
            # Compute cross entropy with soft labels
            log_probs = F.log_softmax(logits, dim=-1)
            ce_loss = -(smooth_labels * log_probs).sum(dim=-1)  # (B,)
        else:
            ce_loss = F.cross_entropy(logits, labels, reduction='none')
        
        # Apply focal weighting
        probs = torch.softmax(logits, dim=-1)
        p_t = probs.gather(1, labels.unsqueeze(1)).squeeze(1)  # Probability of correct class
        focal_weight = (1 - p_t) ** focal_gamma
        loss = (focal_weight * ce_loss).mean()
    else:
        # Standard cross-entropy with optional class weights and label smoothing
        loss = F.cross_entropy(
            logits, 
            labels,
            weight=class_weights,
            label_smoothing=label_smoothing
        )
    
    # Compute accuracy
    preds = torch.argmax(logits, dim=1)
    accuracy = (preds == labels).float().mean()
    
    return {
        'loss': loss,
        'accuracy': accuracy.item()
    }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def example_usage():
    """Example of how to use the active gated fusion module."""
    
    print("=" * 80)
    print("EXAMPLE USAGE OF GATED FUSION")
    print("=" * 80)
    
    # Hyperparameters
    batch_size = 16
    d_img = 1280  # EfficientNet-B0 embedding dimension
    d_txt = 384   # SentenceTransformer embedding dimension
    
    # Create dummy data
    img_emb = torch.randn(batch_size, d_img)
    txt_emb = torch.randn(batch_size, d_txt)
    
    labels = torch.randint(0, NUM_CLASSES, (batch_size,))
    
    print(f"\nBatch size: {batch_size}")
    print(f"Image embedding dim: {d_img}")
    print(f"Text embedding dim: {d_txt}")
    
    print("\n" + "=" * 80)
    print("GATED FUSION CLASSIFIER")
    print("=" * 80)
    
    gated_model = GatedFusionClassifier(
        d_img=d_img,
        d_txt=d_txt,
        d_fused=256,
        dropout=0.3
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in gated_model.parameters())
    print(f"Number of parameters: {num_params:,} (~{num_params/1e6:.2f}M)")
    
    # Forward pass
    logits, h_fused = gated_model(img_emb, txt_emb)
    
    print(f"Output shapes:")
    print(f"  - logits: {logits.shape}  (4-way classification)")
    print(f"  - h_fused: {h_fused.shape}  (Fused representation)")
    
    # Compute loss
    loss_dict = compute_classification_loss(logits, labels)
    
    print(f"\nLoss: {loss_dict['loss']:.4f}")
    print(f"Accuracy: {loss_dict['accuracy']:.4f}")
    
    # Analyze gate weights
    gate_weights = gated_model.get_gate_weights(img_emb, txt_emb)
    avg_gate = gate_weights.mean(dim=1)  # Average across dimensions
    print(f"\nGate weights (avg): {avg_gate[:5].tolist()}")
    print(f"  → Values close to 1.0 = Trust image more")
    print(f"  → Values close to 0.0 = Trust text more")
    
    print("\nTraining tips:")
    print("  - Typical learning rate: 1e-4 to 5e-4")
    print("  - Typical batch size: 16-32")
    print("  - Use label smoothing on larger datasets to reduce overconfidence")


if __name__ == '__main__':
    example_usage()
