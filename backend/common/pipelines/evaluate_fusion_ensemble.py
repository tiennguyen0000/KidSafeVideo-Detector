"""
Evaluate validation-tuned probability ensembles for trained fusion heads.

This script is intentionally evaluation-only. It loads already trained model
artifacts, aligns validation/test samples by sample_id, searches a small simplex
grid on validation macro-F1, and reports the fixed-weight result on test.

Example inside the Airflow container:
    python /opt/airflow/common/pipelines/evaluate_fusion_ensemble.py \
        --model gated=2 --model image_only=13 --model text_only=14
"""

import argparse
import json
import os
import sys
import tempfile
from itertools import combinations
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/app")
sys.path.insert(0, "/opt/airflow")

from common.io import db, storage  # noqa: E402
from common.pipelines.train_with_advanced_fusion import (  # noqa: E402
    PrecomputedDataset,
    VideoClassifierWithAttnPool,
    collate_fn,
    compute_metrics,
)


DEFAULT_D_IMG = 1280
DEFAULT_D_TXT = 384
DEFAULT_D_FUSED = 256
DEFAULT_BATCH_SIZE = 64


def parse_model_specs(specs: List[str]) -> Dict[str, int]:
    models: Dict[str, int] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --model {spec!r}; expected name=id")
        name, raw_id = spec.split("=", 1)
        models[name.strip()] = int(raw_id)
    return models


def load_model(model_id: int, fallback_fusion_type: str, device: torch.device) -> VideoClassifierWithAttnPool:
    row = db.execute(
        "select artifact_path, training_config from model_registry where id=%s",
        (model_id,),
        fetch=True,
    )[0]

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        storage.download_file(row["artifact_path"], tmp_path)
        state = torch.load(tmp_path, map_location=device)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    cfg = row.get("training_config") or {}
    fusion_type = state.get("fusion_type", fallback_fusion_type)
    model = VideoClassifierWithAttnPool(
        cfg.get("d_img", DEFAULT_D_IMG),
        cfg.get("d_txt", DEFAULT_D_TXT),
        cfg.get("d_fused", DEFAULT_D_FUSED),
        0.0,
        cfg.get("num_heads", 4),
        cfg.get("num_layers", 1),
        cfg.get("use_multihead_pool", False),
        fusion_type,
    ).to(device)
    model.img_attn_pool.load_state_dict(state["img_attn_pool"])
    model.txt_attn_pool.load_state_dict(state["txt_attn_pool"])
    model.fusion.load_state_dict(state["fusion"])
    model.eval()
    return model


def predict_probs(
    model: VideoClassifierWithAttnPool,
    samples: List[dict],
    cache_dir: str,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    dataset = PrecomputedDataset(cache_dir, samples, model.d_img, model.d_txt)
    loader = DataLoader(dataset, batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    probs: List[np.ndarray] = []
    labels: List[int] = []

    with torch.no_grad():
        for batch in loader:
            logits = model(batch["img_embs"].to(device), batch["txt_embs"].to(device))
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.extend(batch["y"].cpu().tolist())

    return np.vstack(probs), np.array(labels)


def metric_dict(labels: np.ndarray, preds: np.ndarray) -> dict:
    metrics = compute_metrics(labels.tolist(), preds.tolist(), 0.0)
    return {
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }


def simplex_weights(parts: int, steps: int) -> Iterable[Tuple[float, ...]]:
    if parts == 1:
        yield (1.0,)
        return

    def rec(remaining: int, count: int, prefix: List[int]):
        if count == 1:
            yield tuple((prefix + [remaining])[i] / steps for i in range(parts))
            return
        for value in range(remaining + 1):
            yield from rec(remaining - value, count - 1, prefix + [value])

    for weights in rec(steps, parts, []):
        if all(weight > 0 for weight in weights):
            yield weights


def search_ensemble(
    val_probs: Dict[str, np.ndarray],
    test_probs: Dict[str, np.ndarray],
    y_val: np.ndarray,
    y_test: np.ndarray,
    step: int,
) -> dict:
    names = list(val_probs)
    best = None

    for size in range(1, len(names) + 1):
        for subset in combinations(names, size):
            for weights in simplex_weights(size, step):
                val_mix = sum(weight * val_probs[name] for weight, name in zip(weights, subset))
                val_metrics = metric_dict(y_val, val_mix.argmax(axis=1))

                if best is None or (val_metrics["f1"], val_metrics["accuracy"]) > (
                    best["val"]["f1"],
                    best["val"]["accuracy"],
                ):
                    test_mix = sum(weight * test_probs[name] for weight, name in zip(weights, subset))
                    best = {
                        "models": subset,
                        "weights": weights,
                        "val": val_metrics,
                        "test": metric_dict(y_test, test_mix.argmax(axis=1)),
                    }

    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="ultra_light")
    parser.add_argument("--cache-dir", default="/tmp/embedding_cache/ultra_light")
    parser.add_argument("--grid-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec in name=id format, e.g. gated=2",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_specs = parse_model_specs(args.model)
    val_samples = sorted(db.get_samples(split="val"), key=lambda sample: sample["sample_id"])
    test_samples = sorted(db.get_samples(split="test"), key=lambda sample: sample["sample_id"])

    val_probs: Dict[str, np.ndarray] = {}
    test_probs: Dict[str, np.ndarray] = {}
    y_val = None
    y_test = None

    for name, model_id in model_specs.items():
        model = load_model(model_id, name, device)
        val_probs[name], y_val = predict_probs(model, val_samples, args.cache_dir, device, args.batch_size)
        test_probs[name], y_test = predict_probs(model, test_samples, args.cache_dir, device, args.batch_size)
        print(
            json.dumps(
                {
                    "model": name,
                    "model_id": model_id,
                    "val": metric_dict(y_val, val_probs[name].argmax(axis=1)),
                    "test": metric_dict(y_test, test_probs[name].argmax(axis=1)),
                },
                ensure_ascii=False,
            )
        )

    result = search_ensemble(val_probs, test_probs, y_val, y_test, args.grid_steps)
    print(json.dumps({"best_by_val_f1": result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
