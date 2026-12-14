"""
Evaluate an already-trained model on the test split without retraining.

Useful when a training run saved its model (model_registry) but crashed during
the final test evaluation. Missing test embeddings are computed with Spark
(same path as training) and the metrics are printed and saved to a JSON file.

Run inside the Airflow container:
    docker compose exec airflow python /opt/airflow/scripts/evaluate_model_test.py --model-id 2
"""

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, "/opt/airflow")
sys.path.insert(0, "/app")

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from common.io import config, db, storage  # noqa: E402
from common.pipelines.train_with_advanced_fusion import (  # noqa: E402
    CACHE_DIR,
    LABELS,
    PrecomputedDataset,
    VideoClassifierWithAttnPool,
    collate_fn,
    compute_metrics,
    model_modalities,
    precompute_embeddings,
    test_metrics_payload,
)

REPORT_DIR = "/opt/airflow/data/reports"


def load_model(model_id: int):
    rows = db.execute(
        "SELECT id, mode, model_type, version, artifact_path, training_config FROM model_registry WHERE id = %s",
        (model_id,),
        fetch=True,
    )
    if not rows:
        raise SystemExit(f"model_id={model_id} not found in model_registry")
    info = rows[0]
    tc = info["training_config"] or {}
    if isinstance(tc, str):
        tc = json.loads(tc)

    mode = info["mode"]
    cfg = config.models.get(mode, {})
    d_img = cfg.get("image_embedding_dim", 1280)
    d_txt = cfg.get("text_embedding_dim", 384)

    use_audio = "aud" in model_modalities(tc)
    model = VideoClassifierWithAttnPool(
        d_img=d_img,
        d_txt=d_txt,
        d_fused=tc["d_fused"],
        dropout=tc.get("dropout", 0.3),
        num_heads=tc.get("num_heads", 4),
        num_layers=tc.get("num_layers", 1),
        use_multihead_pool=tc["use_multihead_pool"],
        fusion_type=tc.get("fusion_type", "gated"),
        use_audio=use_audio,
        d_aud=int(tc.get("d_aud", 2048)),
    )
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp = f.name
    try:
        if not storage.download_file(info["artifact_path"], tmp):
            raise SystemExit(f"Could not download {info['artifact_path']}")
        state = torch.load(tmp, map_location="cpu")
    finally:
        os.unlink(tmp)
    model.img_attn_pool.load_state_dict(state["img_attn_pool"])
    model.txt_attn_pool.load_state_dict(state["txt_attn_pool"])
    if use_audio:
        model.aud_attn_pool.load_state_dict(state["aud_attn_pool"])
    model.fusion.load_state_dict(state["fusion"])
    model.eval()
    return info, mode, d_img, d_txt, model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=int, required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save", action="store_true",
                        help="Store the test metrics in model_registry.metrics['test'] (shown in View Metrics)")
    args = parser.parse_args()
    if args.save and args.split != "test":
        raise SystemExit("--save only applies to --split test")

    info, mode, d_img, d_txt, model = load_model(args.model_id)
    print(f"Model {info['id']}: {info['model_type']} {info['version']} (mode={mode})")

    samples = db.get_samples(split=args.split)
    if not samples:
        raise SystemExit(f"No samples for split={args.split}")
    cache_dir = f"{CACHE_DIR}/{mode}"
    precompute_embeddings(samples, mode, None, None, d_img, d_txt, cache_dir)

    missing = [s["sample_id"] for s in samples
               if not os.path.exists(os.path.join(cache_dir, f"{s['sample_id']}.pt"))]
    if missing:
        raise SystemExit(f"{len(missing)} embeddings still missing, aborting")
    if model.use_audio:
        from common.data.audio_embedding import sync_audio_embeddings
        print(f"Audio sync: {sync_audio_embeddings([s['video_id'] for s in samples])}")

    loader = DataLoader(PrecomputedDataset(cache_dir, samples, d_img, d_txt, use_audio=model.use_audio,
                                           d_aud=model.d_aud),
                        batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["img_embs"], batch["txt_embs"], batch.get("aud_embs"))
            y_pred.extend(logits.argmax(1).tolist())
            y_true.extend(batch["y"].tolist())
    m = compute_metrics(y_true, y_pred, 0.0)

    print(f"\n=== {args.split.upper()} RESULTS ({len(samples)} samples) ===")
    print(f"Accuracy : {m.accuracy:.4f}")
    print(f"Macro P  : {m.precision:.4f}")
    print(f"Macro R  : {m.recall:.4f}")
    print(f"Macro F1 : {m.f1:.4f}")
    print(f"\n{'Class':13s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s}")
    for label in LABELS:
        pc = m.per_class[label]
        print(f"{label:13s} {pc['precision']:7.3f} {pc['recall']:7.3f} {pc['f1']:7.3f}")
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(" " * 13 + "".join(f"{l[:6]:>8s}" for l in LABELS))
    for i, label in enumerate(LABELS):
        print(f"{label:13s}" + "".join(f"{int(v):8d}" for v in m.confusion_matrix[i]))

    os.makedirs(REPORT_DIR, exist_ok=True)
    out = os.path.join(REPORT_DIR, f"eval_model{info['id']}_{args.split}_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "model_id": info["id"], "model_type": info["model_type"], "version": info["version"],
            "mode": mode, "split": args.split, "n_samples": len(samples),
            "accuracy": float(m.accuracy), "macro_precision": float(m.precision),
            "macro_recall": float(m.recall), "macro_f1": float(m.f1),
            "per_class": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in m.per_class.items()},
            "confusion_matrix": m.confusion_matrix.tolist(),
        }, f, indent=2)
    print(f"\nSaved: {out}  (on host: data/reports/)")

    if args.save:
        db.save_test_metrics(info["id"], test_metrics_payload(m, len(samples)))
        print(f"Stored test metrics in model_registry for model_id={info['id']}")


if __name__ == "__main__":
    main()
