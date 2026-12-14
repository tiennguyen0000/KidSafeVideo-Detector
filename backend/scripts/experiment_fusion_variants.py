"""
Multi-seed experiments for fusion-head variants on cached embeddings.

Trains directly from the embedding cache (no Airflow, no model_registry) with the
same recipe as the production ultra_light gated training:
    AdamW lr=1e-4 wd=0.01, CosineAnnealingWarmRestarts(T_0=5, T_mult=2),
    focal loss (gamma=2) + label smoothing 0.1, grad clip 1.0, batch 16,
    best epoch chosen by val accuracy, early stopping patience 7.

Selection must be done on VAL. TEST is reported only.

Variants (--variants, comma separated):
    baseline   current production model (AttnPool + GatedFusion, image + text)
    tanh       GatedFusion with tanh instead of ReLU in img_proj/txt_proj (original GMU)
    temporal   frames: Linear 1280->256 + positional emb + 1 Transformer layer, then AttnPool
    textquery  frames pooled with attention whose query comes from the pooled text
    head:<t>   production baseline head, t in image_only, text_only, average
    mm:<mods>  N-modality gated fusion over any subset of img, txt, aud joined by '+',
               e.g. mm:img+txt (sanity check vs baseline), mm:img+txt+aud, mm:img+aud,
               mm:txt+aud, mm:aud (audio only)
    mmavg:<mods> same as mm:<mods> but with fixed equal weights 1/M (average fusion, no gate)

Audio embeddings come from scripts/extract_audio_embeddings.py (PANNs CNN14,
[16, 2048] per video). They are loaded only when an mm:* variant uses 'aud'.

Run inside the Airflow container (long: use -d and follow the log):
    docker compose exec -d airflow sh -c "python /opt/airflow/scripts/experiment_fusion_variants.py \
        --variants baseline,mm:img+txt+aud --seeds 0,1,2,3,4 \
        > /opt/airflow/data/reports/experiments/run.log 2>&1"
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime

sys.path.insert(0, "/opt/airflow")
sys.path.insert(0, "/app")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402

from common.io import config, db, storage  # noqa: E402
from common.models.advanced_fusion import GatedFusionClassifier, compute_classification_loss  # noqa: E402
from common.pipelines.train_with_advanced_fusion import (  # noqa: E402
    CACHE_DIR,
    LABEL_TO_IDX,
    LABELS,
    NUM_CHUNKS,
    NUM_FRAMES,
    AttentionPooling,
    VideoClassifierWithAttnPool,
    compute_metrics,
    precompute_embeddings,
)

REPORT_DIR = "/opt/airflow/data/reports/experiments"
NUM_CLASSES = len(LABELS)
AUDIO_DIR = "/tmp/embedding_cache/audio_cnn14"
AUDIO_MINIO_PREFIX = "embeddings_audio/cnn14/"
NUM_AUDIO_SEGMENTS = 16
D_AUDIO = 2048


# ----------------------------------------------------------------------------
# Data: all embeddings in memory (float16 to keep RAM low)
# ----------------------------------------------------------------------------
def audio_key(video_id):
    """Must match scripts/extract_audio_embeddings.py."""
    return hashlib.sha1(str(video_id).encode("utf-8")).hexdigest()[:20]


def load_audio(video_ids):
    """Return {video_id: tensor [16, 2048] fp16}. Missing local files are fetched from MinIO."""
    os.makedirs(AUDIO_DIR, exist_ok=True)
    out, missing = {}, []
    for vid in video_ids:
        name = f"{audio_key(vid)}.pt"
        path = os.path.join(AUDIO_DIR, name)
        if not os.path.exists(path):
            data = storage.download_data(f"{AUDIO_MINIO_PREFIX}{name}", silent=True)
            if not data:
                missing.append(vid)
                continue
            with open(path, "wb") as f:
                f.write(data)
        d = torch.load(path, weights_only=False)
        out[vid] = d["audio_embs"].to(torch.float16)
    if missing:
        raise SystemExit(f"{len(missing)} audio embeddings missing (run extract_audio_embeddings.py first)")
    return out


def load_split(samples, cache_dir, d_img, d_txt, audio=None):
    n = len(samples)
    img = torch.zeros(n, NUM_FRAMES, d_img, dtype=torch.float16)
    txt = torch.zeros(n, NUM_CHUNKS, d_txt, dtype=torch.float16)
    aud = torch.zeros(n, NUM_AUDIO_SEGMENTS, D_AUDIO, dtype=torch.float16) if audio is not None else None
    y = torch.zeros(n, dtype=torch.long)
    missing = 0
    for i, s in enumerate(samples):
        path = os.path.join(cache_dir, f"{s['sample_id']}.pt")
        if os.path.exists(path):
            d = torch.load(path, weights_only=True)
            img[i] = d["img_embs"].to(torch.float16)
            txt[i] = d["txt_embs"].to(torch.float16)
        else:
            missing += 1
        if aud is not None:
            aud[i] = audio[s["video_id"]]
        y[i] = LABEL_TO_IDX[s["label"]]
    if missing:
        raise SystemExit(f"{missing} embeddings missing in {cache_dir}")
    return {"img": img, "txt": txt, "aud": aud, "y": y}


def batches(n, batch_size, shuffle, gen=None):
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def take(split, b):
    """Batch b of a split as float32 tensors."""
    aud = split["aud"][b].float() if split["aud"] is not None else None
    return split["img"][b].float(), split["txt"][b].float(), aud


# ----------------------------------------------------------------------------
# Variants
# ----------------------------------------------------------------------------
class ImageTextAdapter(nn.Module):
    """Wrap a 2-input (img, txt) model so it accepts the 3-input call."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, img, txt, aud=None):
        return self.model(img, txt)


class TemporalImagePool(nn.Module):
    """Linear 1280->d + positional embedding + 1 Transformer layer + attention pooling."""

    def __init__(self, d_in, d_model=256, n_frames=NUM_FRAMES, heads=4, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_model), nn.LayerNorm(d_model))
        self.pos = nn.Parameter(torch.zeros(1, n_frames, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=d_model * 2, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.pool = AttentionPooling(d_model)

    def forward(self, x):
        h = self.proj(x) + self.pos[:, : x.size(1)]
        return self.pool(self.encoder(h))


class TemporalModel(nn.Module):
    def __init__(self, d_img, d_txt, d_fused=256, dropout=0.3):
        super().__init__()
        self.img_pool = TemporalImagePool(d_img, d_fused, dropout=dropout)
        self.txt_pool = AttentionPooling(d_txt)
        self.fusion = GatedFusionClassifier(d_img=d_fused, d_txt=d_txt, d_fused=d_fused,
                                            num_classes=NUM_CLASSES, dropout=dropout)

    def forward(self, img, txt, aud=None):
        logits, _ = self.fusion(self.img_pool(img), self.txt_pool(txt))
        return logits


class TextQueryModel(nn.Module):
    """Image frames pooled with attention whose query is computed from the pooled text."""

    def __init__(self, d_img, d_txt, d_fused=256, d_attn=256, dropout=0.3):
        super().__init__()
        self.txt_pool = AttentionPooling(d_txt)
        self.q = nn.Linear(d_txt, d_attn)
        self.k = nn.Linear(d_img, d_attn)
        self.static = AttentionPooling(d_img)  # fallback / residual pooling
        self.scale = 1.0 / math.sqrt(d_attn)
        self.fusion = GatedFusionClassifier(d_img=d_img, d_txt=d_txt, d_fused=d_fused,
                                            num_classes=NUM_CLASSES, dropout=dropout)

    def forward(self, img, txt, aud=None):
        t = self.txt_pool(txt)                                   # (B, d_txt)
        scores = torch.einsum("bd,bfd->bf", self.q(t), self.k(img)) * self.scale
        w = torch.softmax(scores, dim=-1)
        img_text = (img * w.unsqueeze(-1)).sum(1)                # text-guided pooling
        img_pooled = 0.5 * (img_text + self.static(img))         # keep the static view as well
        logits, _ = self.fusion(img_pooled, t)
        return logits


class MultiGatedModel(nn.Module):
    """
    N-modality gated fusion (GMU generalised to M inputs).

    Each modality: AttnPool -> Linear(d_m, d) -> LayerNorm -> ReLU -> Dropout  => h_m
    Gate: MLP on concat(h_1..h_M) -> (B, M, d) -> softmax over M  => z_m
    Fused: sum_m z_m * h_m -> classifier (same head as GatedFusionClassifier).
    With M=2 the softmax gate is equivalent to the sigmoid gate of the production model;
    with M=1 it reduces to a single-modality baseline.
    """

    def __init__(self, mods, dims, d_fused=256, dropout=0.3, fixed_average=False):
        super().__init__()
        self.mods = mods
        self.fixed_average = fixed_average  # True: equal 1/M weights (average fusion), no learned gate
        self.pools = nn.ModuleDict({m: AttentionPooling(dims[m]) for m in mods})
        self.projs = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(dims[m], d_fused), nn.LayerNorm(d_fused), nn.ReLU(), nn.Dropout(dropout))
            for m in mods
        })
        M = len(mods)
        self.gate = nn.Sequential(
            nn.Linear(d_fused * M, d_fused), nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(d_fused, d_fused * M),
        ) if M > 1 and not fixed_average else None
        self.classifier = nn.Sequential(
            nn.Linear(d_fused, d_fused // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_fused // 2, NUM_CLASSES),
        )
        self.d_fused = d_fused
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def gate_weights(self, img, txt, aud=None):
        inputs = {"img": img, "txt": txt, "aud": aud}
        h = torch.stack([self.projs[m](self.pools[m](inputs[m])) for m in self.mods], dim=1)  # (B, M, d)
        if self.gate is None:
            M = len(self.mods)
            return h, torch.full((h.size(0), M, h.size(2)), 1.0 / M)
        z = self.gate(h.flatten(1)).view(h.size(0), len(self.mods), self.d_fused).softmax(dim=1)
        return h, z

    def forward(self, img, txt, aud=None):
        h, z = self.gate_weights(img, txt, aud)
        return self.classifier((z * h).sum(1))


def build_model(variant, d_img, d_txt, d_fused=256, dropout=0.3):
    if variant in ("baseline", "tanh"):
        model = VideoClassifierWithAttnPool(
            d_img=d_img, d_txt=d_txt, d_fused=d_fused, dropout=dropout, num_heads=4,
            num_layers=1, use_multihead_pool=False, fusion_type="gated",
        )
        if variant == "tanh":
            # img_proj / txt_proj = [Linear, LayerNorm, ReLU, Dropout]
            model.fusion.img_proj[2] = nn.Tanh()
            model.fusion.txt_proj[2] = nn.Tanh()
        return ImageTextAdapter(model)
    if variant.startswith("head:"):
        # Production heads other than gated: head:image_only, head:text_only, head:average
        model = VideoClassifierWithAttnPool(
            d_img=d_img, d_txt=d_txt, d_fused=d_fused, dropout=dropout, num_heads=4,
            num_layers=1, use_multihead_pool=False, fusion_type=variant[5:],
        )
        return ImageTextAdapter(model)
    if variant == "temporal":
        return TemporalModel(d_img, d_txt, d_fused, dropout)
    if variant == "textquery":
        return TextQueryModel(d_img, d_txt, d_fused, dropout=dropout)
    if variant.startswith("mm:") or variant.startswith("mmavg:"):
        fixed = variant.startswith("mmavg:")
        mods = variant.split(":", 1)[1].split("+")
        if not mods or any(m not in ("img", "txt", "aud") for m in mods):
            raise SystemExit(f"bad modality list in {variant}")
        dims = {"img": d_img, "txt": d_txt, "aud": D_AUDIO}
        return MultiGatedModel(mods, dims, d_fused, dropout, fixed_average=fixed)
    raise SystemExit(f"unknown variant {variant}")


# ----------------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------------
def loss_fn(logits, y):
    return compute_classification_loss(logits, y, use_focal_loss=True, focal_gamma=2.0,
                                       label_smoothing=0.1)["loss"]


def evaluate(model, split, batch_size=256):
    model.eval()
    probs, total = [], 0.0
    y = split["y"]
    with torch.no_grad():
        for b in batches(len(y), batch_size, shuffle=False):
            logits = model(*take(split, b))
            total += loss_fn(logits, y[b]).item() * len(b)
            probs.append(torch.softmax(logits, 1))
    probs = torch.cat(probs)
    m = compute_metrics(y.tolist(), probs.argmax(1).tolist(), total / len(y))
    return m, probs


def gate_summary(model, split):
    """Mean softmax gate per modality on a split (only for MultiGatedModel with M>1)."""
    if not isinstance(model, MultiGatedModel) or model.gate is None:
        return None
    model.eval()
    zs = []
    with torch.no_grad():
        for b in batches(len(split["y"]), 256, shuffle=False):
            _, z = model.gate_weights(*take(split, b))
            zs.append(z.mean(2))  # (B, M)
    z = torch.cat(zs)
    return {m: round(float(z[:, i].mean()), 4) for i, m in enumerate(model.mods)}


def train_one(variant, seed, data, d_img, d_txt, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    model = build_model(variant, d_img, d_txt)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5, T_mult=2)
    train, val = data["train"], data["val"]

    best_acc, best_state, best_epoch, patience = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for b in batches(len(train["y"]), args.batch_size, shuffle=True, gen=gen):
            loss = loss_fn(model(*take(train, b)), train["y"][b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        vm, _ = evaluate(model, val)
        if vm.accuracy > best_acc:
            best_acc, best_state, best_epoch, patience = vm.accuracy, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            patience += 1
        print(f"    [{variant} seed={seed}] epoch {epoch:2d} val_acc={vm.accuracy:.4f} "
              f"val_f1={vm.f1:.4f} best={best_acc:.4f}@{best_epoch}", flush=True)
        if patience >= args.patience:
            break

    model.load_state_dict(best_state)
    out = {"variant": variant, "seed": seed, "params": n_params, "best_epoch": best_epoch,
           "epochs_run": epoch, "seconds": round(time.time() - t0, 1)}
    probs = {}
    for split in ("val", "test"):
        m, p = evaluate(model, data[split])
        out[split] = {"accuracy": round(float(m.accuracy), 4), "f1": round(float(m.f1), 4),
                      "per_class_f1": {k: round(float(v["f1"]), 4) for k, v in m.per_class.items()}}
        probs[split] = p
    gates = gate_summary(model, data["val"])
    if gates:
        out["val_gate_mean"] = gates
    return out, probs


def summarize(runs, key_split, metric):
    vals = [r[key_split][metric] for r in runs]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="baseline,tanh")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    variants = args.variants.split(",")
    need_audio = any(":" in v and v.split(":", 1)[0] in ("mm", "mmavg") and "aud" in v.split(":", 1)[1].split("+")
                     for v in variants)

    mode = "ultra_light"
    cfg = config.models.get(mode, {})
    d_img = cfg.get("image_embedding_dim", 1280)
    d_txt = cfg.get("text_embedding_dim", 384)
    cache_dir = f"{CACHE_DIR}/{mode}"

    splits = {s: db.get_samples(split=s) for s in ("train", "val", "test")}
    # Fixed order so ensembles line up across seeds.
    for s in splits:
        splits[s].sort(key=lambda r: r["sample_id"])
    precompute_embeddings(splits["train"] + splits["val"] + splits["test"], mode, None, None,
                          d_img, d_txt, cache_dir)
    audio = None
    if need_audio:
        print("Loading audio embeddings...", flush=True)
        audio = load_audio({s["video_id"] for v in splits.values() for s in v})
    print("Loading embeddings into memory...", flush=True)
    data = {s: load_split(v, cache_dir, d_img, d_txt, audio) for s, v in splits.items()}
    del audio
    print({s: len(v) for s, v in splits.items()}, flush=True)

    os.makedirs(REPORT_DIR, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    out_path = os.path.join(REPORT_DIR, f"fusion_variants_{stamp}.json")
    seeds = [int(s) for s in args.seeds.split(",")]
    results = {"args": vars(args), "runs": [], "summary": {}}

    for variant in variants:
        runs, seed_probs = [], []
        for seed in seeds:
            print(f"\n=== {variant} seed={seed} ===", flush=True)
            r, p = train_one(variant, seed, data, d_img, d_txt, args)
            gate_txt = f" gates={r['val_gate_mean']}" if "val_gate_mean" in r else ""
            print(f"  -> val acc {r['val']['accuracy']:.4f} f1 {r['val']['f1']:.4f} | "
                  f"test acc {r['test']['accuracy']:.4f} f1 {r['test']['f1']:.4f} "
                  f"({r['seconds']}s, best epoch {r['best_epoch']}){gate_txt}", flush=True)
            runs.append(r)
            seed_probs.append(p)
            results["runs"].append(r)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

        summ = {}
        for split in ("val", "test"):
            for metric in ("accuracy", "f1"):
                mean, std = summarize(runs, split, metric)
                summ[f"{split}_{metric}"] = [round(mean, 4), round(std, 4)]
        per_class = {}
        for label in LABELS:
            vals = [r["val"]["per_class_f1"][label] for r in runs]
            per_class[label] = round(float(np.mean(vals)), 4)
        summ["val_per_class_f1_mean"] = per_class
        if len(seed_probs) > 1:
            ens = {}
            for split in ("val", "test"):
                p = torch.stack([sp[split] for sp in seed_probs]).mean(0)
                y = data[split]["y"]
                m = compute_metrics(y.tolist(), p.argmax(1).tolist(), 0.0)
                ens[split] = {"accuracy": round(float(m.accuracy), 4), "f1": round(float(m.f1), 4)}
            summ["seed_ensemble"] = ens
        results["summary"][variant] = summ
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print("\n" + "=" * 100)
    print(f"{'variant':16s} {'val acc':>16s} {'val f1':>16s} {'test acc':>16s} {'test f1':>16s}   ens val/test acc")
    for variant, s in results["summary"].items():
        cells = [f"{s[k][0]*100:6.2f} ± {s[k][1]*100:4.2f}" for k in ("val_accuracy", "val_f1", "test_accuracy", "test_f1")]
        ens = s.get("seed_ensemble")
        ens_txt = f"{ens['val']['accuracy']*100:.2f} / {ens['test']['accuracy']*100:.2f}" if ens else "-"
        print(f"{variant:16s} " + " ".join(f"{c:>16s}" for c in cells) + f"   {ens_txt}")
    print("\nVal per-class F1 (mean over seeds):")
    print(f"{'variant':16s} " + " ".join(f"{l[:12]:>12s}" for l in LABELS))
    for variant, s in results["summary"].items():
        print(f"{variant:16s} " + " ".join(f"{s['val_per_class_f1_mean'][l]*100:12.2f}" for l in LABELS))
    print(f"\nSaved: {out_path} (host: data/reports/experiments/)")


if __name__ == "__main__":
    main()
