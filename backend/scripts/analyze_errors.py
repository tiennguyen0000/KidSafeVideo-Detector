"""
Error analysis for a trained Gated Fusion model, compared with the image-only
and text-only baselines on the same split.

For every sample it records the gated prediction and probability, the baseline
predictions, the mean gate value (1 = trust image, 0 = trust text) and the
transcript. Wrong samples are written to an HTML page with a 4x4 grid of the
16 frames so they can be reviewed by eye.

Run inside the Airflow container:
    docker compose exec airflow python /opt/airflow/scripts/analyze_errors.py \
        --gated 10 --image 11 --text 9 --split val

Output (host: data/reports/error_analysis_model<gated>_<split>_<stamp>/):
    samples.csv    one row per sample (correct and wrong)
    summary.json   counts per error category, confusion pairs, gate stats
    index.html     wrong samples with frame grids, transcript and predictions
    grids/*.jpg    frame grid per wrong sample
"""

import argparse
import csv
import html
import io
import json
import os
import sys
from collections import Counter
from datetime import datetime

sys.path.insert(0, "/opt/airflow")
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from common.io import db, storage  # noqa: E402
from common.pipelines.train_with_advanced_fusion import (  # noqa: E402
    CACHE_DIR,
    LABELS,
    PrecomputedDataset,
    collate_fn,
    precompute_embeddings,
)
from evaluate_model_test import load_model  # noqa: E402

REPORT_DIR = "/opt/airflow/data/reports"
THUMB = 112          # thumbnail size in the 4x4 grid
SHORT_TEXT = 20      # transcripts shorter than this (chars) count as "no text"
HIGH_CONF = 0.8      # wrong with p >= this -> candidate label problem


def predict(model, loader, with_gate=False):
    """Return dict sample_id -> (probs list, gate mean or None)."""
    out = {}
    with torch.no_grad():
        for batch in loader:
            img_emb, txt_emb, aud_emb = batch["img_embs"], batch["txt_embs"], batch.get("aud_embs")
            if not getattr(model, "use_audio", False):
                aud_emb = None
            logits = model(img_emb, txt_emb, aud_emb)
            probs = F.softmax(logits, dim=1)
            gates = None
            if with_gate:
                z = model.fusion.get_gate_weights(*model.pool(img_emb, txt_emb, aud_emb))
                # Image share: sigmoid gate (B, d) or softmax gate (B, M, d) -> index 0 = image
                gates = z.mean(dim=1) if z.dim() == 2 else z[:, 0].mean(dim=1)
            for i, sid in enumerate(batch["sample_id"]):
                out[sid] = (probs[i].tolist(), float(gates[i]) if gates is not None else None)
    return out


def fetch_transcripts(video_ids):
    rows = db.execute(
        "SELECT video_id, title, transcript FROM videos_content WHERE video_id = ANY(%s)",
        (list(video_ids),),
        fetch=True,
    ) or []
    return {r["video_id"]: r for r in rows}


def frame_grid(sample_id, frames):
    """Build a 4x4 grid from the sample's frames in MinIO. Returns JPEG bytes or None."""
    keys = []
    if isinstance(frames, str):
        try:
            frames = json.loads(frames)
        except ValueError:
            frames = []
    for f in frames or []:
        key = f if isinstance(f, str) else (f.get("path") or f.get("key") if isinstance(f, dict) else None)
        if key:
            keys.append(key)
    if not keys:
        keys = [f"samples/{sample_id}/frame_{i:02d}.jpg" for i in range(16)]
    grid = Image.new("RGB", (THUMB * 4, THUMB * 4), (40, 40, 40))
    found = 0
    for i, key in enumerate(keys[:16]):
        data = storage.download_data(key, silent=True)
        if not data:
            continue
        try:
            im = Image.open(io.BytesIO(data)).convert("RGB").resize((THUMB, THUMB))
        except Exception:
            continue
        grid.paste(im, ((i % 4) * THUMB, (i // 4) * THUMB))
        found += 1
    if not found:
        return None
    buf = io.BytesIO()
    grid.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gated", type=int, required=True, help="model_registry id of the gated model")
    parser.add_argument("--image", type=int, help="model id of the image-only baseline")
    parser.add_argument("--text", type=int, help="model id of the text-only baseline")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--no-grids", action="store_true", help="skip downloading frames")
    args = parser.parse_args()

    g_info, mode, d_img, d_txt, g_model = load_model(args.gated)
    print(f"Gated model {g_info['id']} ({g_info['model_type']}, mode={mode})")
    baselines = {}
    for name, mid in (("image", args.image), ("text", args.text)):
        if mid:
            info, b_mode, _, _, model = load_model(mid)
            if b_mode != mode:
                raise SystemExit(f"model {mid} is mode={b_mode}, expected {mode}")
            baselines[name] = model
            print(f"{name}-only model {info['id']} ({info['model_type']})")

    samples = db.get_samples(split=args.split)
    cache_dir = f"{CACHE_DIR}/{mode}"
    precompute_embeddings(samples, mode, None, None, d_img, d_txt, cache_dir)
    use_audio = getattr(g_model, "use_audio", False)
    if use_audio:
        from common.data.audio_embedding import sync_audio_embeddings
        print(f"Audio sync: {sync_audio_embeddings([s['video_id'] for s in samples])}")
    loader = DataLoader(PrecomputedDataset(cache_dir, samples, d_img, d_txt, use_audio=use_audio),
                        batch_size=64, shuffle=False, collate_fn=collate_fn)

    g_pred = predict(g_model, loader, with_gate=True)
    b_pred = {name: predict(m, loader) for name, m in baselines.items()}
    texts = fetch_transcripts({s["video_id"] for s in samples})

    # Leakage check: videos of this split that also appear in train.
    leak = 0
    if args.split != "train":
        train_vids = {s["video_id"] for s in db.get_samples(split="train")}
        leak = len({s["video_id"] for s in samples} & train_vids)

    rows = []
    for s in samples:
        sid = s["sample_id"]
        probs, gate = g_pred[sid]
        pred_idx = max(range(len(LABELS)), key=lambda i: probs[i])
        t = texts.get(s["video_id"], {})
        transcript = (t.get("transcript") or "").strip()
        row = {
            "sample_id": sid,
            "video_id": s["video_id"],
            "true": s["label"],
            "gated_pred": LABELS[pred_idx],
            "gated_conf": round(probs[pred_idx], 4),
            "p_true": round(probs[LABELS.index(s["label"])], 4),
            "gate_mean": round(gate, 4),
            "has_text": len(transcript) >= SHORT_TEXT,
            "transcript_len": len(transcript),
            "title": t.get("title") or "",
            "transcript": transcript,
            "frames": s.get("selected_frames"),
        }
        row["correct"] = row["gated_pred"] == row["true"]
        for name in baselines:
            bp = b_pred[name][sid][0]
            row[f"{name}_pred"] = LABELS[max(range(len(LABELS)), key=lambda i: bp[i])]
        if "image" in baselines and "text" in baselines:
            img_ok = row["image_pred"] == row["true"]
            txt_ok = row["text_pred"] == row["true"]
            if row["correct"]:
                row["category"] = "correct"
            elif not img_ok and not txt_ok:
                row["category"] = "all_wrong"          # no model gets it: hard or label issue
            elif img_ok and txt_ok:
                row["category"] = "fusion_broke_both"  # both baselines right, fusion wrong
            elif img_ok:
                row["category"] = "fusion_missed_image"
            else:
                row["category"] = "fusion_missed_text"
        else:
            row["category"] = "correct" if row["correct"] else "wrong"
        rows.append(row)

    wrong = [r for r in rows if not r["correct"]]
    correct = [r for r in rows if r["correct"]]

    def mean(vals):
        vals = list(vals)
        return round(sum(vals) / len(vals), 4) if vals else None

    def err_rate(group):
        return round(sum(not r["correct"] for r in group) / len(group), 4) if group else None

    with_text = [r for r in rows if r["has_text"]]
    no_text = [r for r in rows if not r["has_text"]]
    summary = {
        "gated_model": args.gated, "image_model": args.image, "text_model": args.text,
        "split": args.split, "n_samples": len(rows), "n_wrong": len(wrong),
        "accuracy": round(len(correct) / len(rows), 4),
        "videos_also_in_train": leak,
        "categories": dict(Counter(r["category"] for r in rows)),
        "confusion_pairs_true_to_pred": dict(Counter(f"{r['true']} -> {r['gated_pred']}" for r in wrong).most_common()),
        "wrong_per_true_class": dict(Counter(r["true"] for r in wrong)),
        "text_presence": {
            "with_text": {"n": len(with_text), "error_rate": err_rate(with_text)},
            "no_text": {"n": len(no_text), "error_rate": err_rate(no_text)},
        },
        "high_conf_wrong": sum(r["gated_conf"] >= HIGH_CONF for r in wrong),
        "gate_mean": {"correct": mean(r["gate_mean"] for r in correct),
                      "wrong": mean(r["gate_mean"] for r in wrong)},
        "gated_conf_mean": {"correct": mean(r["gated_conf"] for r in correct),
                            "wrong": mean(r["gated_conf"] for r in wrong)},
    }

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    out_dir = os.path.join(REPORT_DIR, f"error_analysis_model{args.gated}_{args.split}_{stamp}")
    os.makedirs(os.path.join(out_dir, "grids"), exist_ok=True)

    fields = ["sample_id", "video_id", "true", "gated_pred", "gated_conf", "p_true", "gate_mean",
              "image_pred", "text_pred", "category", "correct", "has_text", "transcript_len",
              "title", "transcript"]
    with open(os.path.join(out_dir, "samples.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # HTML review page: wrong samples, grouped by confusion pair, most confident first.
    wrong.sort(key=lambda r: (r["true"], r["gated_pred"], -r["gated_conf"]))
    parts = [
        "<html><head><meta charset='utf-8'><title>Error analysis</title><style>",
        "body{font-family:sans-serif;margin:20px} .s{display:flex;gap:16px;border-bottom:1px solid #ccc;padding:12px 0}",
        ".t{max-width:700px;white-space:pre-wrap;font-size:13px} .h{font-weight:bold}",
        ".lbl{display:inline-block;padding:2px 6px;border-radius:4px;background:#eee;margin-right:4px}",
        "</style></head><body>",
        f"<h2>Model {args.gated} – {args.split} – {len(wrong)}/{len(rows)} wrong</h2>",
        "<p>Gate: 1 = trust image, 0 = trust text. Note column: fill in your verdict in samples.csv.</p>",
    ]
    current = None
    for i, r in enumerate(wrong, 1):
        pair = f"{r['true']} → {r['gated_pred']}"
        if pair != current:
            parts.append(f"<h3>True {html.escape(pair)}</h3>")
            current = pair
        img_tag = "<div style='width:448px'>(no frames)</div>"
        if not args.no_grids:
            data = frame_grid(r["sample_id"], r["frames"])
            if data:
                with open(os.path.join(out_dir, "grids", f"{r['sample_id']}.jpg"), "wb") as f:
                    f.write(data)
                img_tag = f"<img src='grids/{r['sample_id']}.jpg' width='448'>"
        preds = (f"<span class='lbl'>gated: {r['gated_pred']} ({r['gated_conf']:.2f})</span>"
                 f"<span class='lbl'>p(true)={r['p_true']:.2f}</span>"
                 f"<span class='lbl'>gate={r['gate_mean']:.2f}</span>")
        for name in ("image", "text"):
            if f"{name}_pred" in r:
                preds += f"<span class='lbl'>{name}: {r[f'{name}_pred']}</span>"
        parts.append(
            f"<div class='s'>{img_tag}<div><div class='h'>#{i} {r['sample_id']} "
            f"(video {html.escape(str(r['video_id']))}) – {r['category']}</div>"
            f"<div>{preds}</div><p><b>Title:</b> {html.escape(r['title'])}</p>"
            f"<div class='t'><b>Transcript ({r['transcript_len']} chars):</b> "
            f"{html.escape(r['transcript'][:1500]) or '<i>(empty)</i>'}</div></div></div>"
        )
        if i % 20 == 0:
            print(f"  grids: {i}/{len(wrong)}")
    parts.append("</body></html>")
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved to {out_dir} (host: data/reports/{os.path.basename(out_dir)}/)")


if __name__ == "__main__":
    main()
