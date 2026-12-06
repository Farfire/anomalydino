"""Pure model throughput: DINOv2 ViT-S/14 forward passes on random 448x448 batches (no disk, no preprocessing).
Usage: python scripts/bench_gpu_throughput.py <cpu|mps|cuda> [batch=32]"""
import sys, time, torch
dev = sys.argv[1]; bs = int(sys.argv[2]) if len(sys.argv) > 2 else 32
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
x = torch.randn(bs, 3, 448, 448, device=dev)
sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(dev, lambda: None)
with torch.no_grad():
    for b in (1, bs):
        xb = x[:b]
        for _ in range(3): m.forward_features(xb)
        sync(); t = time.perf_counter(); n = 10
        for _ in range(n): m.forward_features(xb)
        sync(); dt = (time.perf_counter() - t) / n
        print(f"device={dev} batch={b}: {dt/b*1000:.1f} ms/image, {b/dt:.0f} images/s")
