"""Turn AnomalyDINO patch-distance maps (.npy, seed 0) of the private MVTec AD 2 objects into the server's upload layout:
<out>/anomaly_images/<cat>/<split>/<name>.tiff, float16, full image size (bilinear upsampling + Gaussian sigma 4,
as the official runner does). Usage: python ad2_export_submission.py <run_dir> <ad2_root> <out>"""
import sys
from pathlib import Path
import cv2, numpy as np, tifffile
from PIL import Image

run, ad2, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n = 0
for f in sorted(run.glob("results_MVTecAD2/*/*/anomaly_maps/seed=0/*__test_private*/test/good/*.npy")):
    obj = f.parts[-4]
    cat, split = obj.split("__")
    w, h = Image.open(ad2 / cat / split / (f.stem + ".png")).size
    m = cv2.resize(np.load(f).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), 4)
    d = out / "anomaly_images" / cat / split
    d.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(d / (f.stem + ".tiff"), m.astype(np.float16))
    n += 1
print("exported", n, "anomaly maps to", out)
