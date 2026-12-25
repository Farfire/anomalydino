"""One DINOv2 embedding per MVTec AD test photo, pooled on its most anomalous 1% patches (no masks used).

Same recipe as the clustering experiment, with the saved 1-reference anomaly maps. Writes poster/embeddings.npz (git-ignored).
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(os.environ["ANOMALYDINO_ROOT"])
MAPS = ROOT / "results/mvtec-1shot-12971/results_MVTec/dinov2_vits14_672/1-shot_preprocess=agnostic_res672_full/anomaly_maps/seed=0"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True, verbose=False).eval().to(dev).half()


def load(f):
    d = np.load(MAPS / f.parts[-4] / "test" / f.parts[-2] / f"{f.stem}.npy")
    h, w = d.shape
    x = cv2.resize(cv2.imread(str(f))[..., ::-1], (w * 14, h * 14), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return f, d, ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1).astype(np.float16)


def batches(size=8):
    with ThreadPoolExecutor(6) as pool:
        for cat in sorted(p for p in (ROOT / "data/mvtec_ad").iterdir() if p.is_dir()):
            files = sorted(cat.glob("test/*/*.png"))
            for i in range(0, len(files), size):
                yield list(pool.map(load, files[i:i + size]))


feats, meta = [], []
for batch in batches():
    x = torch.from_numpy(np.stack([b[2] for b in batch])).to(dev)
    with torch.no_grad():
        P = model.forward_features(x)["x_norm_patchtokens"].float().cpu().numpy()
    for (f, d, _), p in zip(batch, P):
        p = p / np.linalg.norm(p, axis=1, keepdims=True)
        v = d.ravel()
        top = np.argsort(v)[-max(1, int(0.01 * v.size)):]
        e = (p[top] * v[top, None]).sum(0)
        feats.append(e / np.linalg.norm(e))
        py, px = divmod(int(np.argmax(cv2.GaussianBlur(d, (0, 0), 1).ravel())), d.shape[1])
        meta.append((f.parts[-4], f.parts[-2], f.stem, (px + .5) / d.shape[1], (py + .5) / d.shape[0], float(v[top].mean())))
    if len(meta) % 200 < 8:
        print(len(meta), flush=True)
np.savez(Path(__file__).with_name("embeddings.npz"), X=np.array(feats, np.float32), meta=np.array(meta))
