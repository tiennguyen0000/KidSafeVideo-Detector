"""
Stratified, video-grouped k-fold cross-validation on train+val for comparing
fusion variants (default: image+text vs image+text+audio, same architecture).

- Pool = all train + val samples. Test is NOT used for any decision; it is only
  evaluated and reported for reference.
- Folds are built per VIDEO (all samples of a video stay in the same fold) and
  stratified by label, so augmented copies never leak between train and val.
- In each validation fold only the original sample of a video (augment_idx = 0)
  is evaluated, like the real val split. Training folds keep all samples.
- Every (variant, fold, seed) uses the same recipe as experiment_fusion_variants.py.
- Comparison is paired: same folds and seeds for every variant.

Run inside the Airflow container:
    docker compose exec -d airflow sh -c "python /opt/airflow/scripts/experiment_kfold.py \
        > /opt/airflow/data/reports/experiments/run_kfold.log 2>&1"
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, "/opt/airflow")
sys.path.insert(0, "/app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.io import config, db  # noqa: E402
from common.pipelines.train_with_advanced_fusion import CACHE_DIR, LABELS, precompute_embeddings  # noqa: E402
from experiment_fusion_variants import REPORT_DIR, load_audio, load_split, train_one  # noqa: E402


def make_folds(samples, k, seed):
    """Return fold index per sample: stratified by label, grouped by video."""
    video_label = {}
    for s in samples:
        video_label.setdefault(s["video_id"], s["label"])
    by_label = defaultdict(list)
    for vid, label in sorted(video_label.items()):
        by_label[label].append(vid)
    rng = random.Random(seed)
    video_fold = {}
    for label in sorted(by_label):
        vids = by_label[label]
        rng.shuffle(vids)
        for i, vid in enumerate(vids):
            video_fold[vid] = i % k
    return [video_fold[s["video_id"]] for s in samples]


def subset(data, idx):
    idx = torch.as_tensor(idx, dtype=torch.long)
    return {k: (v[idx] if v is not None else None) for k, v in data.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="mm:img+txt,mm:img+txt+aud")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--fold-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    variants = args.variants.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    need_audio = any(v.startswith("mm:") and "aud" in v[3:].split("+") for v in variants)

    mode = "ultra_light"
    cfg = config.models.get(mode, {})
    d_img = cfg.get("image_embedding_dim", 1280)
    d_txt = cfg.get("text_embedding_dim", 384)
    cache_dir = f"{CACHE_DIR}/{mode}"

    pool = db.get_samples(split="train") + db.get_samples(split="val")
    test = db.get_samples(split="test")
    pool.sort(key=lambda r: r["sample_id"])
    test.sort(key=lambda r: r["sample_id"])
    precompute_embeddings(pool + test, mode, None, None, d_img, d_txt, cache_dir)

    audio = load_audio({s["video_id"] for s in pool + test}) if need_audio else None
    print("Loading embeddings into memory...", flush=True)
    pool_data = load_split(pool, cache_dir, d_img, d_txt, audio)
    test_data = load_split(test, cache_dir, d_img, d_txt, audio)
    del audio

    folds = make_folds(pool, args.folds, args.fold_seed)
    aug = [int(s.get("augment_idx") or 0) for s in pool]
    fold_info = []
    for f in range(args.folds):
        tr = [i for i, fi in enumerate(folds) if fi != f]
        va = [i for i, fi in enumerate(folds) if fi == f and aug[i] == 0]
        fold_info.append((tr, va))
        counts = {l: sum(pool[i]["label"] == l for i in va) for l in LABELS}
        print(f"Fold {f}: train {len(tr)} samples | val {len(va)} samples {counts}", flush=True)

    os.makedirs(REPORT_DIR, exist_ok=True)
    out_path = os.path.join(REPORT_DIR, f"kfold_{datetime.now():%Y%m%d_%H%M%S}.json")
    results = {"args": vars(args), "runs": []}

    for f, (tr, va) in enumerate(fold_info):
        data = {"train": subset(pool_data, tr), "val": subset(pool_data, va), "test": test_data}
        for variant in variants:
            for seed in seeds:
                print(f"\n=== fold {f} | {variant} | seed {seed} ===", flush=True)
                r, _ = train_one(variant, seed, data, d_img, d_txt, args)
                r["fold"] = f
                print(f"  -> fold {f} {variant} seed {seed}: val acc {r['val']['accuracy']:.4f} "
                      f"f1 {r['val']['f1']:.4f} | test acc {r['test']['accuracy']:.4f}", flush=True)
                results["runs"].append(r)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=2)
        del data

    # Per-fold means (over seeds), then mean/std over folds, plus paired differences.
    def fold_mean(variant, f, split, metric):
        return float(np.mean([r[split][metric] for r in results["runs"]
                              if r["variant"] == variant and r["fold"] == f]))

    summary = {}
    for v in variants:
        row = {}
        for split in ("val", "test"):
            for metric in ("accuracy", "f1"):
                vals = [fold_mean(v, f, split, metric) for f in range(args.folds)]
                row[f"{split}_{metric}"] = [round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=1)), 4)]
                row[f"{split}_{metric}_per_fold"] = [round(x, 4) for x in vals]
        summary[v] = row
    paired = {}
    if len(variants) >= 2:
        a, b = variants[0], variants[-1]
        for split in ("val", "test"):
            for metric in ("accuracy", "f1"):
                diffs = [fold_mean(b, f, split, metric) - fold_mean(a, f, split, metric) for f in range(args.folds)]
                paired[f"{split}_{metric}"] = {
                    "mean_diff": round(float(np.mean(diffs)), 4),
                    "std_diff": round(float(np.std(diffs, ddof=1)), 4),
                    "folds_better": int(sum(d > 0 for d in diffs)),
                    "per_fold": [round(d, 4) for d in diffs],
                }
        paired["compare"] = f"{b} minus {a}"
    results["summary"] = summary
    results["paired"] = paired
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("\n" + "=" * 90)
    print(f"{args.folds}-fold CV on train+val (mean ± std over folds; each fold = mean of {len(seeds)} seeds)")
    print(f"{'variant':18s} {'cv val acc':>16s} {'cv val f1':>16s} {'test acc':>16s} {'test f1':>16s}")
    for v, s in summary.items():
        cells = [f"{s[k][0]*100:6.2f} ± {s[k][1]*100:4.2f}" for k in ("val_accuracy", "val_f1", "test_accuracy", "test_f1")]
        print(f"{v:18s} " + " ".join(f"{c:>16s}" for c in cells))
    if paired:
        print(f"\nPaired difference ({paired['compare']}):")
        for k in ("val_accuracy", "val_f1", "test_accuracy", "test_f1"):
            p = paired[k]
            print(f"  {k:14s} {p['mean_diff']*100:+.2f} ± {p['std_diff']*100:.2f}  "
                  f"better in {p['folds_better']}/{args.folds} folds  per fold: "
                  + ", ".join(f"{d*100:+.2f}" for d in p["per_fold"]))
    print(f"\nSaved: {out_path} (host: data/reports/experiments/)")


if __name__ == "__main__":
    main()
