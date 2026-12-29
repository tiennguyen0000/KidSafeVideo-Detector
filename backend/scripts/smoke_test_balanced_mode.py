"""Service-free balanced-mode training and Kafka contract smoke test."""

import sys
import types
from pathlib import Path

import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from common.modes import mode_topic, normalize_mode  # noqa: E402

# The head smoke test is intentionally service-free; the training module only
# needs these objects when a real data pipeline is started.
io_stub = types.ModuleType("common.io")
io_stub.db = types.SimpleNamespace()
io_stub.storage = types.SimpleNamespace()
io_stub.config = types.SimpleNamespace(models={})
sys.modules["common.io"] = io_stub

from common.models.advanced_fusion import NUM_CLASSES  # noqa: E402
from common.pipelines.train_with_advanced_fusion import (  # noqa: E402
    VideoClassifierWithAttnPool,
    normalize_fusion_type,
)


def run_balanced_head_smoke(rows: int = 52) -> None:
    torch.manual_seed(42)
    model = VideoClassifierWithAttnPool(
        d_img=2048,
        d_txt=768,
        d_fused=512,
        dropout=0.4,
        num_heads=4,
        use_multihead_pool=True,
        fusion_type="gated",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    labels = torch.arange(rows) % NUM_CLASSES

    for start in range(0, rows, 8):
        end = min(start + 8, rows)
        image = torch.randn(end - start, 16, 2048)
        text = torch.randn(end - start, 5, 768)
        logits = model(image, text)
        assert logits.shape == (end - start, NUM_CLASSES)
        loss = torch.nn.functional.cross_entropy(logits, labels[start:end])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    state = model.state_dict()
    reloaded = VideoClassifierWithAttnPool(
        d_img=2048,
        d_txt=768,
        d_fused=512,
        dropout=0.4,
        num_heads=4,
        use_multihead_pool=True,
        fusion_type="gated",
    )
    reloaded.load_state_dict(state)


def run_contract_smoke() -> None:
    for removed_type in ('average', 'avg', 'mean', 'temporal_gated'):
        try:
            normalize_fusion_type(removed_type)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Removed head {removed_type} must be rejected')

    for fusion_type in ('gated', 'image_only', 'text_only'):
        assert normalize_fusion_type(fusion_type) == fusion_type
        model = VideoClassifierWithAttnPool(32, 16, d_fused=16, fusion_type=fusion_type)
        logits = model(torch.randn(2, 16, 32), torch.randn(2, 5, 16))
        assert logits.shape == (2, NUM_CLASSES)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
        loss.backward()
        assert any(parameter.grad is not None for parameter in model.fusion.parameters())

    assert normalize_mode("balanced") == "balanced"
    assert mode_topic("video-inference", "balanced") == "video-inference-balanced"
    assert mode_topic("video-inference", "ultra_light") == "video-inference-ultra-light"
    assert mode_topic("video-training", "balanced") == "video-training-balanced"
    assert mode_topic("video-training", "ultra_light") == "video-training-ultra-light"
    try:
        normalize_mode("unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown modes must fail explicitly")


if __name__ == "__main__":
    run_contract_smoke()
    run_balanced_head_smoke()
    print("Balanced mode smoke test passed with 52 synthetic training rows")
