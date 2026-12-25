"""Anomaly maps of one MVTec AD 2 scene under four lights, from one good photo in regular light.

    ANOMALYDINO_ROOT=<checkout with results/> python poster/lighting.py [product]
All four maps share one colour scale. Illustration on saved 700 px copies, not a benchmark.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps

SRC = Path(os.environ["ANOMALYDINO_ROOT"]) / "results/ad2-lighting-samples"
OUT = Path(__file__).with_name("gallery")
LIGHTS = ["regular", "overexposed", "underexposed", "shift_1"]
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True, verbose=False).eval()


def patches(path):
    im = cv2.imread(str(path))[..., ::-1]
    k = 672 / max(im.shape[:2])
    h, w = (int(s * k) // 14 for s in im.shape[:2])
    x = cv2.resize(im, (w * 14, h * 14), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = torch.tensor((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).permute(2, 0, 1)[None].float()
    with torch.no_grad():
        return F.normalize(model.forward_features(x)["x_norm_patchtokens"][0], dim=1), (h, w), im


for name in sys.argv[1:] or ["walnuts"]:
    ref = patches(SRC / f"{name}_good_000_regular.jpg")[0]
    maps = {}
    for light in LIGHTS:
        p, grid, im = patches(SRC / f"{name}_bad_000_{light}.jpg")
        maps[light] = (1 - (p @ ref.T).max(1).values).reshape(grid).numpy(), im
    lo, hi = np.percentile(np.stack([m for m, _ in maps.values()]), [2, 99.8])
    for light, (m, im) in maps.items():
        h, w = im.shape[:2]
        big = cv2.GaussianBlur(cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), w / 170)
        cv2.imwrite(str(OUT / f"light_{name}_{light}_photo.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
        cv2.imwrite(str(OUT / f"light_{name}_{light}_map.jpg"), (colormaps["inferno"](np.clip((big - lo) / (hi - lo), 0, 1))[..., 2::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(name, light, "score", round(float(np.sort(m.ravel())[-max(1, m.size // 100):].mean()), 3))
