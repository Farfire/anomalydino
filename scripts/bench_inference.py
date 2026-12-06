"""Time AnomalyDINO's core inference (DINOv2 ViT-S/14 patch embeddings + nearest-neighbor scoring) on one device.

Usage: python scripts/bench_inference.py <mvtec_root> <device: cpu|mps|cuda> [resolution=448] [n_test=40]
Uses screw: 1 normal reference image, then n_test test images. Prints the median time per test image.
"""
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

root, device = Path(sys.argv[1]), sys.argv[2]
res = int(sys.argv[3]) if len(sys.argv) > 3 else 448
n_test = int(sys.argv[4]) if len(sys.argv) > 4 else 40

model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
prep = transforms.Compose([transforms.Resize(res, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                           transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def sync():
    if device == "cuda": torch.cuda.synchronize()
    elif device == "mps": torch.mps.synchronize()


@torch.no_grad()
def embed(path):
    x = prep(Image.open(path).convert("RGB"))
    x = x[:, : x.shape[1] // 14 * 14, : x.shape[2] // 14 * 14].unsqueeze(0).to(device)  # crop to patch grid, as the official code
    f = model.forward_features(x)["x_norm_patchtokens"][0]
    return torch.nn.functional.normalize(f, dim=-1)


bank = embed(sorted((root / "screw/train/good").glob("*.png"))[0])
tests = sorted((root / "screw/test").glob("*/*.png"))[:: max(1, 160 // n_test)][:n_test]
for p in tests[:5]:  # warm-up
    embed(p)
times = []
for p in tests:
    sync(); t0 = time.perf_counter()
    d = 1 - (embed(p) @ bank.T).max(dim=1).values           # cosine distance to nearest normal patch
    score = d.topk(max(1, len(d) // 100)).values.mean().item()  # mean of top 1% patches
    sync(); times.append(time.perf_counter() - t0)
times.sort()
med = times[len(times) // 2]
print(f"device={device} res={res} images={len(times)} median={med*1000:.1f} ms/image  total={sum(times):.1f} s  "
      f"-> full MVTec AD test set (1725 images): {med*1725/60:.1f} min")
