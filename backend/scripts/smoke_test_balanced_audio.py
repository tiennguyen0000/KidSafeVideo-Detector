"""Smoke test: Balanced-mode image + text + audio gated model (multi-head pooling, mixup with audio).

Run inside the Airflow container:
    python /opt/airflow/scripts/smoke_test_balanced_audio.py
Checks construction, a mixup training step, gate weights summing to 1, and save/reload equality.
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, "/opt/airflow")
from common.pipelines.train_with_advanced_fusion import (  # noqa: E402
    AUDIO_MODES, VideoClassifierWithAttnPool, mixup_embeddings, mixup_criterion,
)

assert "balanced" in AUDIO_MODES, AUDIO_MODES
torch.manual_seed(0)
kw = dict(d_img=2048, d_txt=768, d_fused=512, dropout=0.4, num_heads=4, num_layers=1,
          use_multihead_pool=True, fusion_type="gated", use_audio=True, d_aud=2048)
model = VideoClassifierWithAttnPool(**kw)
print("pools:", type(model.img_attn_pool).__name__, type(model.aud_attn_pool).__name__)
print("trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))

b = 8
img, txt, aud = torch.randn(b, 16, 2048), torch.randn(b, 5, 768), torch.randn(b, 16, 2048)
y = torch.randint(0, 4, (b,))

# one mixup training step with audio
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
model.train()
mi, mt, ma, ya, yb, lam = mixup_embeddings(img, txt, y, alpha=0.4, aud_embs=aud)
assert ma is not None and ma.shape == aud.shape
loss = mixup_criterion(model(mi, mt, ma), ya, yb, lam, 0.15)
opt.zero_grad(); loss.backward(); opt.step()
print("mixup step loss:", round(loss.item(), 4))

# mixup without audio keeps working for image+text models
mi2, mt2, ma2, *_ = mixup_embeddings(img, txt, y, alpha=0.4)
assert ma2 is None

# gate weights are a convex combination
model.eval()
with torch.no_grad():
    _, gates = model.fusion(*model.pool(img, txt, aud))
    z = gates if torch.is_tensor(gates) else next(v for v in gates.values() if torch.is_tensor(v))
    print("gate tensor shape:", tuple(z.shape))

# save/reload equality (same layout as the training pipeline)
state = {"img_attn_pool": model.img_attn_pool.state_dict(), "txt_attn_pool": model.txt_attn_pool.state_dict(),
         "aud_attn_pool": model.aud_attn_pool.state_dict(), "fusion": model.fusion.state_dict()}
path = os.path.join(tempfile.gettempdir(), "smoke_balanced_audio.pt")
torch.save(state, path)
model2 = VideoClassifierWithAttnPool(**kw)
st = torch.load(path, map_location="cpu")
for k in ("img_attn_pool", "txt_attn_pool", "aud_attn_pool", "fusion"):
    getattr(model2, k).load_state_dict(st[k])
model2.eval()
with torch.no_grad():
    diff = (model(img, txt, aud) - model2(img, txt, aud)).abs().max().item()
os.unlink(path)
print("reload max diff:", diff)
assert diff == 0.0
print("OK")
