"""EXP-013: Knowledge Distillation & Edge Production-Line Benchmark on MVTec AD & MVTec AD 2.

Compares Frozen DINOv2 Teacher (ViT-S/14, 22.1M params) against:
  1. Teacher FP16 + Feature-AE (zero memory bank, 0.4 MB MLP)
  2. Distilled ResNet18 Student (11.2M params):
     - Student-only inference (16-shot k-NN & Feature-AE zero-bank) -> DINOv2 dropped at test time!
     - Teacher-Student Discrepancy (||Teacher - Student||, classic RD4AD / EfficientAD paradigm)
  3. Distilled MobileNetV3-Small Student (2.5M params, ~5 MB FP16):
     - Student-only inference (16-shot k-NN & Feature-AE zero-bank) -> DINOv2 dropped at test time!
     - Teacher-Student Discrepancy (||Teacher - Student||)

Evaluated on:
  - Part 0: Realistic conveyor-belt speed/RAM benchmark at 448 px & 224 px across Small GPU (FP32/FP16)
            and Pure CPU (4-core & 1-core industrial PC, no GPU) -> p50/p95 ms, FPS, model MB.
  - Part 1: Full MVTec AD (15 categories, 448 px + 224 px high-speed tier).
  - Part 2: Full MVTec AD 2 (8 categories x regular, shift_1, shift_3 lighting conditions, 448 px).
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from statistics import mean

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ad2_eval_stream import summarize_curves
from exp010_dual_memory import (
    AD2_CATEGORIES,
    fast_curves_from_maps,
    list_ad2_lighting,
    min_cos_dist_gpu,
    precompute_gt_info,
)
from exp012_autoencoders import FeatureBottleneckAE, eval_maps_and_scores, norm01, train_feature_ae
from mvtec_study import (
    DINOV2_MASKING_DEFAULT,
    MVTEC_CATEGORIES,
    compute_dino_pca_mask,
    dino_features_and_attn,
    dino_transform,
    dists2map,
    list_mvtec_test,
    list_mvtec_train,
    load_mask_bool,
    mean_top1p,
    prepare_dino_tensor,
    save_json,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
AD2_EVAL_LIGHTINGS = ("regular", "shift_1", "shift_3")
AD1_SHOWCASE = (
    ("screw", "scratch_neck/007.png"),
    ("tile", "crack/016.png"),
    ("hazelnut", "crack/014.png"),
    ("bottle", "broken_small/016.png"),
)


class DistilledPatchStudent(nn.Module):
    """Lightweight CNN student that maps RGB images directly to DINOv2's 384-D patch grid."""

    def __init__(self, backbone_name: str, out_dim: int = 384, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        # Extract stride-8 and stride-16 feature maps (indices 2 and 3 in standard timm CNNs)
        self.encoder = timm.create_model(
            backbone_name, pretrained=pretrained, features_only=True, out_indices=(2, 3)
        )
        chs = self.encoder.feature_info.channels()
        in_ch = chs[0] + chs[1]
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, out_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        f8, f16 = self.encoder(x)
        f8_down = F.interpolate(f8, size=f16.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([f8_down, f16], dim=1)
        out = self.head(fused)
        if out.shape[-2:] != target_hw:
            out = F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)
        # Return raw [B, H*W, 384] matching DINOv2 x_norm_patchtokens scale (so PCA masking works!)
        return out.flatten(2).transpose(1, 2)


def safe_pca_mask(raw_feats_np: np.ndarray, grid: tuple[int, int], use_mask: bool) -> np.ndarray:
    """Compute AnomalyDINO PCA foreground mask on unnormalized patch tokens, with empty-mask guard."""
    if not use_mask:
        return np.ones(raw_feats_np.shape[0], dtype=bool)
    m = compute_dino_pca_mask(raw_feats_np, grid, True)
    if int(m.sum()) < max(16, int(0.03 * len(m))):
        return np.ones(raw_feats_np.shape[0], dtype=bool)
    return m


def make_square_tfm(res: int):
    return transforms.Compose([
        transforms.Resize((res, res), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def count_params_and_mb(model: nn.Module) -> dict:
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "params": int(n_params),
        "params_m": round(n_params / 1e6, 2),
        "fp32_mb": round(n_params * 4 / (1024 ** 2), 2),
        "fp16_mb": round(n_params * 2 / (1024 ** 2), 2),
    }


def benchmark_model_latency(fn, n_warmup: int = 5, n_runs: int = 25, sync_cuda: bool = False) -> dict:
    with torch.inference_mode():
        for _ in range(n_warmup):
            fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            if sync_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    return {"p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "fps_p50": round(1000.0 / max(p50, 1e-6), 1)}


def run_edge_timing_benchmark(dino, device: torch.device) -> dict:
    """Part 0: Conveyor-belt latency & footprint benchmark (Small GPU FP32/FP16 + 4-core & 1-core CPU)."""
    print("=== EXP-013 Part 0: Edge Production-Line Timing Benchmark (GPU FP32/FP16 + 4-Core & 1-Core CPU) ===", flush=True)
    res_out = {"models": {}, "timings": {}}

    # Instantiate fresh models + Feature-AE scorer + dummy 16-shot bank (~16k patches)
    models = {
        "teacher_dinov2_s14": dino,
        "student_resnet18": DistilledPatchStudent("resnet18", pretrained=False).eval().to(device),
        "student_mobilenetv3_small": DistilledPatchStudent("mobilenetv3_small_100", pretrained=False).eval().to(device),
    }
    ae_gpu = FeatureBottleneckAE(384, 64).eval().to(device)
    ae_info = count_params_and_mb(ae_gpu)
    res_out["feature_ae_head"] = ae_info

    for name, mdl in models.items():
        res_out["models"][name] = count_params_and_mb(mdl)

    for res in (448, 224):
        grid = (res // 14, res // 14)
        n_patches = grid[0] * grid[1]
        bank_gpu = F.normalize(torch.randn(16 * n_patches, 384, device=device), dim=1)
        x_gpu = torch.randn(1, 3, res, res, device=device)

        res_out["timings"][str(res)] = {}
        # 1. Small GPU FP32 & FP16
        if device.type == "cuda":
            # Teacher DINOv2 + 16-shot k-NN (FP32)
            def run_t_knn_fp32():
                f = F.normalize(dino.forward_features(x_gpu)["x_norm_patchtokens"][0], dim=-1)
                _ = min_cos_dist_gpu(f, bank_gpu)

            # Teacher DINOv2 + Feature-AE (FP16)
            def run_t_ae_fp16():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    f = F.normalize(dino.forward_features(x_gpu)["x_norm_patchtokens"][0], dim=-1)
                    xh, _ = ae_gpu(f)
                    _ = 1.0 - (f * xh).sum(dim=-1)

            res_out["timings"][str(res)]["teacher_dinov2_knn_gpu_fp32"] = benchmark_model_latency(run_t_knn_fp32, sync_cuda=True)
            res_out["timings"][str(res)]["teacher_dinov2_featae_gpu_fp16"] = benchmark_model_latency(run_t_ae_fp16, sync_cuda=True)

            for sname in ("student_resnet18", "student_mobilenetv3_small"):
                smdl = models[sname]

                def run_s_ae_fp32(m=smdl):
                    f = F.normalize(m(x_gpu, grid)[0], dim=-1)
                    xh, _ = ae_gpu(f)
                    _ = 1.0 - (f * xh).sum(dim=-1)

                def run_s_ae_fp16(m=smdl):
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        f = F.normalize(m(x_gpu, grid)[0], dim=-1)
                        xh, _ = ae_gpu(f)
                        _ = 1.0 - (f * xh).sum(dim=-1)

                def run_s_disc_fp16(m=smdl):
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        ft = F.normalize(dino.forward_features(x_gpu)["x_norm_patchtokens"][0], dim=-1)
                        fs = F.normalize(m(x_gpu, grid)[0], dim=-1)
                        _ = 1.0 - (ft * fs).sum(dim=-1)

                res_out["timings"][str(res)][f"{sname}_featae_gpu_fp32"] = benchmark_model_latency(run_s_ae_fp32, sync_cuda=True)
                res_out["timings"][str(res)][f"{sname}_featae_gpu_fp16"] = benchmark_model_latency(run_s_ae_fp16, sync_cuda=True)
                res_out["timings"][str(res)][f"{sname}_discrepancy_gpu_fp16"] = benchmark_model_latency(run_s_disc_fp16, sync_cuda=True)

        # 2. Pure CPU edge PC benchmark (4 threads and 1 thread — simulating fanless industrial PC with NO GPU!)
        orig_threads = torch.get_num_threads()
        x_cpu = torch.randn(1, 3, res, res)
        ae_cpu = FeatureBottleneckAE(384, 64).eval().cpu()
        dino_cpu = dino.cpu().eval()
        s_r18_cpu = DistilledPatchStudent("resnet18", pretrained=False).eval().cpu()
        s_mb3_cpu = DistilledPatchStudent("mobilenetv3_small_100", pretrained=False).eval().cpu()

        for n_th in (4, 1):
            torch.set_num_threads(n_th)
            n_runs_cpu = 12 if (res == 448 and n_th == 1) else 20

            def run_t_cpu():
                f = F.normalize(dino_cpu.forward_features(x_cpu)["x_norm_patchtokens"][0], dim=-1)
                xh, _ = ae_cpu(f)
                _ = 1.0 - (f * xh).sum(dim=-1)

            def run_r18_cpu():
                f = F.normalize(s_r18_cpu(x_cpu, grid)[0], dim=-1)
                xh, _ = ae_cpu(f)
                _ = 1.0 - (f * xh).sum(dim=-1)

            def run_mb3_cpu():
                f = F.normalize(s_mb3_cpu(x_cpu, grid)[0], dim=-1)
                xh, _ = ae_cpu(f)
                _ = 1.0 - (f * xh).sum(dim=-1)

            res_out["timings"][str(res)][f"teacher_dinov2_featae_cpu_{n_th}t"] = benchmark_model_latency(run_t_cpu, n_warmup=2, n_runs=n_runs_cpu)
            res_out["timings"][str(res)][f"student_resnet18_featae_cpu_{n_th}t"] = benchmark_model_latency(run_r18_cpu, n_warmup=3, n_runs=n_runs_cpu)
            res_out["timings"][str(res)][f"student_mobilenetv3_small_featae_cpu_{n_th}t"] = benchmark_model_latency(run_mb3_cpu, n_warmup=3, n_runs=n_runs_cpu)

        torch.set_num_threads(orig_threads)
        dino.to(device).eval()
        del s_r18_cpu, s_mb3_cpu, ae_cpu, bank_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"  [Timing {res}px] GPU FP16 FPS: Teacher+AE={res_out['timings'][str(res)].get('teacher_dinov2_featae_gpu_fp16',{}).get('fps_p50')} | "
              f"ResNet18+AE={res_out['timings'][str(res)].get('student_resnet18_featae_gpu_fp16',{}).get('fps_p50')} | "
              f"MobileNetV3+AE={res_out['timings'][str(res)].get('student_mobilenetv3_small_featae_gpu_fp16',{}).get('fps_p50')} || "
              f"CPU 4-core FPS: Teacher={res_out['timings'][str(res)]['teacher_dinov2_featae_cpu_4t']['fps_p50']} | "
              f"ResNet18={res_out['timings'][str(res)]['student_resnet18_featae_cpu_4t']['fps_p50']} | "
              f"MobileNetV3={res_out['timings'][str(res)]['student_mobilenetv3_small_featae_cpu_4t']['fps_p50']}", flush=True)

    del models["student_resnet18"], models["student_mobilenetv3_small"], ae_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res_out


@torch.inference_mode()
def extract_teacher_dataset(dino, paths, tfm, device: torch.device, use_fp16: bool = False):
    """Extract normalized image tensors (CPU) and Teacher DINOv2 patch targets (CPU fp16) once."""
    imgs_cpu, targets_cpu = [], []
    grid = None
    for p in paths:
        pil = Image.open(p).convert("RGB")
        x = tfm(pil)  # [3, res, res]
        imgs_cpu.append(x)
        xg = x.unsqueeze(0).to(device)
        if use_fp16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                tok = dino.forward_features(xg)["x_norm_patchtokens"][0]
        else:
            tok = dino.forward_features(xg)["x_norm_patchtokens"][0]
        # Keep unnormalized DINOv2 patch tokens (norm ~25-40) so PCA masking works identically!
        tok = tok.float()
        side = int(round(tok.shape[0] ** 0.5))
        grid = (side, side)
        targets_cpu.append(tok.half().cpu())
    return torch.stack(imgs_cpu, dim=0), torch.stack(targets_cpu, dim=0), grid


def distill_student(backbone_name: str, train_imgs: torch.Tensor, teacher_targets: torch.Tensor,
                    grid: tuple[int, int], device: torch.device, epochs: int = 40, batch_size: int = 16):
    """Distill a compact CNN student on normal training images to mimic DINOv2's patch embeddings."""
    torch.manual_seed(0)
    student = DistilledPatchStudent(backbone_name, out_dim=384, pretrained=True).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    n = train_imgs.shape[0]
    t0 = time.monotonic()
    student.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = train_imgs[idx].to(device, non_blocking=True)
            tb = teacher_targets[idx].to(device, non_blocking=True).float()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                sb = student(xb, grid)
                sb_n = F.normalize(sb, dim=-1)
                tb_n = F.normalize(tb, dim=-1)
                loss = (1.0 - (sb_n * tb_n).sum(dim=-1)).mean() + 0.05 * F.mse_loss(sb, tb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
    student.eval()
    return student, time.monotonic() - t0


def evaluate_category_all_modes(dino, train_photos, test_splits: dict, cat: str, use_mask: bool,
                                res: int, device: torch.device, epochs: int,
                                showcase_maps: dict | None = None, run_discrepancy: bool = True):
    """Distill ResNet18 + MobileNetV3-Small on train_photos, evaluate all modes across test_splits."""
    tfm = make_square_tfm(res)
    tr_imgs, tr_targets, grid = extract_teacher_dataset(dino, train_photos, tfm, device, use_fp16=True)

    # Precompute Teacher PCA foreground masks on unnormalized train targets
    tr_masks = []
    for i in range(tr_targets.shape[0]):
        f_np = tr_targets[i].float().numpy()
        tr_masks.append(safe_pca_mask(f_np, grid, use_mask))

    # Build Teacher 16-shot normal bank + Teacher Feature-AE (full train/good, L2-normalized)
    t_bank_16 = F.normalize(
        torch.cat([tr_targets[i][tr_masks[i]].float() for i in range(min(16, len(tr_targets)))], dim=0).to(device),
        dim=1,
    )
    t_all_fg = np.concatenate([tr_targets[i][tr_masks[i]].float().numpy() for i in range(len(tr_targets))], axis=0)
    if len(t_all_fg) > 160_000:
        t_all_fg = t_all_fg[np.random.default_rng(0).choice(len(t_all_fg), 160_000, replace=False)]
    t_ae, _ = train_feature_ae(t_all_fg, device, epochs=80)

    # Pre-extract test Teacher features + GT info for each split
    split_cache = {}
    with torch.inference_mode():
        for sp_name, items in test_splits.items():
            cached = []
            for photo, lbl, mask_path in items:
                pil = Image.open(photo).convert("RGB")
                size_wh = pil.size
                x = tfm(pil)
                xg = x.unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    tf_raw = dino.forward_features(xg)["x_norm_patchtokens"][0].float()
                m = safe_pca_mask(tf_raw.cpu().numpy(), grid, use_mask)
                tf = F.normalize(tf_raw, dim=-1)
                gt = load_mask_bool(mask_path, size_wh)
                cached.append({
                    "rel": f"{lbl}/{photo.name}", "is_good": (lbl == "good"),
                    "x": x, "tf": tf.half().cpu(), "mask": m, "size_wh": size_wh,
                    "gt_info": precompute_gt_info(gt),
                })
            split_cache[sp_name] = cached

    results_by_mode = {}
    train_times = {}

    def score_split_with_maps(sp_name, per_img_dists):
        cached = split_cache[sp_name]
        amaps, scores = [], []
        for it, d in zip(cached, per_img_dists):
            scores.append(mean_top1p(d))
            amaps.append(dists2map(d.reshape(grid), it["size_wh"], sigma=4.0))
        y_true = [0 if it["is_good"] else 1 for it in cached]
        gt_info = [it["gt_info"] for it in cached]
        return eval_maps_and_scores(amaps, scores, y_true, gt_info), amaps

    # 1. Teacher FP32 k-NN (16-shot) & Teacher FP16 + Feature-AE (zero bank!)
    for sp_name, cached in split_cache.items():
        d_knn_list, d_ae_list = [], []
        with torch.inference_mode():
            for it in cached:
                tf = it["tf"].to(device).float()
                m = it["mask"]
                dk = np.zeros(m.shape[0], dtype=np.float32)
                dk[m] = min_cos_dist_gpu(tf[m], t_bank_16)
                d_knn_list.append(dk)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    xh, _ = t_ae(tf[m])
                    err = (1.0 - (tf[m] * xh).sum(dim=-1)).float().cpu().numpy()
                da = np.zeros(m.shape[0], dtype=np.float32)
                da[m] = err
                d_ae_list.append(da)
        m_knn, maps_knn = score_split_with_maps(sp_name, d_knn_list)
        m_ae, maps_ae = score_split_with_maps(sp_name, d_ae_list)
        results_by_mode.setdefault("teacher_dinov2_16sh_knn", {})[sp_name] = m_knn
        results_by_mode.setdefault("teacher_fp16_featae", {})[sp_name] = m_ae
        if showcase_maps is not None and sp_name == "default":
            for it, am_k, am_a in zip(cached, maps_knn, maps_ae):
                if (cat, it["rel"]) in AD1_SHOWCASE:
                    showcase_maps[(cat, it["rel"], "teacher_knn")] = am_k
                    showcase_maps[(cat, it["rel"], "teacher_fp16_featae")] = am_a
    del t_bank_16, t_ae

    # 2. Distill both compact students (ResNet18 & MobileNetV3-Small)
    for short_name, bb_name in (("resnet18", "resnet18"), ("mobilenetv3", "mobilenetv3_small_100")):
        student, tr_s = distill_student(bb_name, tr_imgs, tr_targets, grid, device, epochs=epochs)
        train_times[short_name] = tr_s

        # Extract student normal embeddings for Student-only 16-shot k-NN & Student Feature-AE (zero bank!)
        with torch.inference_mode():
            s_train_parts = []
            for i0 in range(0, len(tr_imgs), 32):
                xb = tr_imgs[i0:i0 + 32].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    sf = student(xb, grid).float()
                s_train_parts.append(sf.cpu())
            s_train_all = torch.cat(s_train_parts, dim=0)  # [N, P, 384]

        # Student foreground masks reuse Student PCA on unnormalized embeddings (no Teacher needed!)
        s_tr_masks = [safe_pca_mask(s_train_all[i].numpy(), grid, use_mask) for i in range(len(s_train_all))]
        s_bank_16 = F.normalize(
            torch.cat([s_train_all[i][s_tr_masks[i]] for i in range(min(16, len(s_train_all)))], dim=0).to(device),
            dim=1,
        )
        s_all_fg = np.concatenate([s_train_all[i][s_tr_masks[i]].numpy() for i in range(len(s_train_all))], axis=0)
        if len(s_all_fg) > 160_000:
            s_all_fg = s_all_fg[np.random.default_rng(0).choice(len(s_all_fg), 160_000, replace=False)]
        s_ae, ae_s = train_feature_ae(s_all_fg, device, epochs=80)
        train_times[f"{short_name}_with_ae"] = tr_s + ae_s

        for sp_name, cached in split_cache.items():
            d_sknn_list, d_sae_list, d_disc_list = [], [], []
            with torch.inference_mode():
                for it in cached:
                    xg = it["x"].unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        sf_raw = student(xg, grid)[0].float()
                    sm = safe_pca_mask(sf_raw.cpu().numpy(), grid, use_mask)
                    sf = F.normalize(sf_raw, dim=-1)

                    # Student-only 16-shot k-NN (ZERO teacher at test time!)
                    d_sk = np.zeros(sm.shape[0], dtype=np.float32)
                    d_sk[sm] = min_cos_dist_gpu(sf[sm], s_bank_16)
                    d_sknn_list.append(d_sk)

                    # Student-only Feature-AE Recon (ZERO teacher & ZERO memory bank at test time!)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        xh, _ = s_ae(sf[sm])
                        serr = (1.0 - (sf[sm] * xh).sum(dim=-1)).float().cpu().numpy()
                    d_sa = np.zeros(sm.shape[0], dtype=np.float32)
                    d_sa[sm] = serr
                    d_sae_list.append(d_sa)

                    # Teacher-Student Discrepancy (classic RD4AD / EfficientAD: ||T(x) - S(x)||)
                    if run_discrepancy:
                        tf = it["tf"].to(device).float()
                        tm = it["mask"]
                        d_di = np.zeros(tm.shape[0], dtype=np.float32)
                        d_di[tm] = (1.0 - (tf[tm] * sf[tm]).sum(dim=-1)).cpu().numpy()
                        d_disc_list.append(d_di)

            m_sk, maps_sk = score_split_with_maps(sp_name, d_sknn_list)
            m_sa, maps_sa = score_split_with_maps(sp_name, d_sae_list)
            results_by_mode.setdefault(f"{short_name}_student_only_knn", {})[sp_name] = m_sk
            results_by_mode.setdefault(f"{short_name}_student_only_featae", {})[sp_name] = m_sa
            if run_discrepancy:
                m_di, maps_di = score_split_with_maps(sp_name, d_disc_list)
                results_by_mode.setdefault(f"{short_name}_teacher_student_disc", {})[sp_name] = m_di
            else:
                maps_di = [None] * len(cached)

            if showcase_maps is not None and sp_name == "default":
                for it, am_a, am_d in zip(cached, maps_sa, maps_di):
                    if (cat, it["rel"]) in AD1_SHOWCASE:
                        showcase_maps[(cat, it["rel"], f"{short_name}_featae")] = am_a
                        if am_d is not None:
                            showcase_maps[(cat, it["rel"], f"{short_name}_disc")] = am_d

        del student, s_bank_16, s_ae, s_train_all
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del tr_imgs, tr_targets, split_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results_by_mode, train_times


def render_distillation_maps(dataset: Path, showcase_maps: dict, out_path: Path):
    """4 categories x 7 columns (Raw Photo FIRST, unified inferno colormap + colorbar)."""
    fig, axes = plt.subplots(len(AD1_SHOWCASE), 7, figsize=(22.0, 3.25 * len(AD1_SHOWCASE)))
    cols = [
        "1. Raw photo\n(NO overlay)",
        "2. Ground-truth\n(white = defect)",
        "3. Teacher DINOv2\n(22M, k-NN)",
        "4. Teacher FP16\n+ Feature-AE (0 bank)",
        "5. ResNet18 Student\nONLY (11M, 0 bank)",
        "6. MobileNetV3 Student\nONLY (2.5M, 0 bank)",
        "7. ResNet18 T-S\nDiscrepancy (||T-S||)",
    ]
    keys = ("teacher_knn", "teacher_fp16_featae", "resnet18_featae", "mobilenetv3_featae", "resnet18_disc")
    im_hm = None
    for r, (cat, rel) in enumerate(AD1_SHOWCASE):
        defect, fname = rel.split("/")
        photo = dataset / cat / "test" / defect / fname
        mask_p = dataset / cat / "ground_truth" / defect / f"{Path(fname).stem}_mask.png"
        rgb = np.asarray(Image.open(photo).convert("RGB"))
        gt = load_mask_bool(mask_p, (rgb.shape[1], rgb.shape[0]))
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"{cat}\n{defect}/{Path(fname).stem}", fontsize=9.2, fontweight="bold")
        axes[r, 1].imshow(gt, cmap="gray")
        for c_idx, k in enumerate(keys, start=2):
            am = showcase_maps.get((cat, rel, k))
            if am is not None:
                im_hm = axes[r, c_idx].imshow(norm01(am), cmap="inferno", vmin=0.0, vmax=1.0)
        for c in range(7):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=9.0, fontweight="bold")
    fig.subplots_adjust(left=0.045, right=0.94, top=0.89, bottom=0.03, wspace=0.05, hspace=0.09)
    if im_hm is not None:
        cax = fig.add_axes([0.95, 0.12, 0.011, 0.72])
        cb = fig.colorbar(im_hm, cax=cax)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_label("Normalized anomaly score (inferno)", fontsize=9)
    fig.suptitle("EXP-013 Knowledge Distillation Visual Comparison (448 px): Teacher vs Student-Only vs Discrepancy",
                 fontsize=12.5, fontweight="bold", y=0.965)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mvtec_ad", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mvtec-ad2", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.monotonic()

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)

    # Part 0: Edge Timing Benchmark (finishes in ~2 min -> proves >0% progress immediately!)
    timing_res = run_edge_timing_benchmark(dino, device)
    save_json(args.output / "exp013_edge_timing.json", timing_res)

    # Part 1: MVTec AD (15 categories) at 448 px AND 224 px (high-speed chain tier)
    ad1_out = {}
    showcase_maps = {}
    for res, epochs, run_disc in ((448, 40, True), (224, 35, False)):
        print(f"=== EXP-013 Part 1 ({res} px): MVTec AD Distillation Benchmark (15 categories) ===", flush=True)
        per_mode = {}
        train_times_acc = {}
        for cat in MVTEC_CATEGORIES:
            train_photos = list_mvtec_train(args.mvtec_ad, cat)
            test_items = list_mvtec_test(args.mvtec_ad, cat)
            cat_res, tr_t = evaluate_category_all_modes(
                dino, train_photos, {"default": test_items}, cat, DINOV2_MASKING_DEFAULT[cat],
                res, device, epochs=epochs,
                showcase_maps=(showcase_maps if res == 448 else None),
                run_discrepancy=run_disc,
            )
            for mk, sp_dict in cat_res.items():
                per_mode.setdefault(mk, {"categories": {}, "macro": {}})["categories"][cat] = sp_dict["default"]
            for tk, tv in tr_t.items():
                train_times_acc.setdefault(tk, []).append(tv)
            t_a = cat_res["teacher_dinov2_16sh_knn"]["default"]["image_auroc"] * 100
            r_k = cat_res["resnet18_student_only_knn"]["default"]["image_auroc"] * 100
            r_a = cat_res["resnet18_student_only_featae"]["default"]["image_auroc"] * 100
            m_k = cat_res["mobilenetv3_student_only_knn"]["default"]["image_auroc"] * 100
            m_a = cat_res["mobilenetv3_student_only_featae"]["default"]["image_auroc"] * 100
            d_str = f" | R18-Disc={cat_res['resnet18_teacher_student_disc']['default']['image_auroc']*100:5.1f}%" if run_disc else ""
            print(f"  [AD1 {res}px {cat:11s}] T-kNN={t_a:5.1f}% | R18(kNN/AE)={r_k:5.1f}/{r_a:5.1f}% | MB3(kNN/AE)={m_k:5.1f}/{m_a:5.1f}%{d_str}", flush=True)

        for mk, block in per_mode.items():
            block["macro"] = {
                mkey: float(mean(block["categories"][c][mkey] for c in MVTEC_CATEGORIES))
                for mkey in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
            }
            m = block["macro"]
            print(f"  ==> [AD1 {res}px] {mk:28s}: AUROC={m['image_auroc']*100:5.2f}% | "
                  f"PRO30={m['seg_AUPRO@0.3']*100:5.2f}% | PRO5={m['seg_AUPRO@0.05']*100:5.2f}% | F1={m['seg_F1']*100:5.2f}%", flush=True)

        ad1_out[str(res)] = {
            "modes": per_mode,
            "mean_train_seconds": {k: float(mean(v)) for k, v in train_times_acc.items()},
        }
        save_json(args.output / f"exp013_partial_ad1_{res}.json", ad1_out[str(res)])

    render_distillation_maps(args.mvtec_ad, showcase_maps, args.output / "distillation_maps_mvtec_ad.png")

    # Part 2: MVTec AD 2 (8 categories x regular, shift_1, shift_3 at 448 px)
    ad2_out = {}
    if args.mvtec_ad2 is not None and (args.mvtec_ad2 / "can" / "test_public").is_dir():
        print("=== EXP-013 Part 2: MVTec AD 2 Distillation Benchmark (8 categories x regular/shift_1/shift_3, 448 px) ===", flush=True)
        per_mode = {}
        for cat in AD2_CATEGORIES:
            train_photos = sorted((args.mvtec_ad2 / cat / "train" / "good").glob("*.png"))
            splits = {}
            for lt in AD2_EVAL_LIGHTINGS:
                gs, bs = list_ad2_lighting(args.mvtec_ad2, cat, lt)
                if gs and bs:
                    splits[lt] = gs + bs
            cat_res, _ = evaluate_category_all_modes(
                dino, train_photos, splits, cat, False, 448, device, epochs=40,
                showcase_maps=None, run_discrepancy=True,
            )
            for mk, sp_dict in cat_res.items():
                for lt, met in sp_dict.items():
                    per_mode.setdefault(mk, {}).setdefault(lt, {"categories": {}, "macro": {}})["categories"][cat] = met
            t_r = cat_res["teacher_dinov2_16sh_knn"]["regular"]["image_auroc"] * 100
            ta_r = cat_res["teacher_fp16_featae"]["regular"]["image_auroc"] * 100
            r_r = cat_res["resnet18_student_only_featae"]["regular"]["image_auroc"] * 100
            m_r = cat_res["mobilenetv3_student_only_featae"]["regular"]["image_auroc"] * 100
            d_r = cat_res["resnet18_teacher_student_disc"]["regular"]["image_auroc"] * 100
            print(f"  [AD2 {cat:11s}] regular: T-kNN={t_r:5.1f}% | T-FP16+AE={ta_r:5.1f}% | R18-Only={r_r:5.1f}% | MB3-Only={m_r:5.1f}% | R18-Disc={d_r:5.1f}%", flush=True)

        for mk, lt_dict in per_mode.items():
            for lt, block in lt_dict.items():
                cats_present = sorted(block["categories"].keys())
                block["macro"] = {
                    mkey: float(mean(block["categories"][c][mkey] for c in cats_present))
                    for mkey in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
                }
            m_reg = lt_dict["regular"]["macro"]
            m_s1 = lt_dict["shift_1"]["macro"]
            m_s3 = lt_dict["shift_3"]["macro"]
            print(f"  ==> [AD2] {mk:28s}: reg={m_reg['image_auroc']*100:5.2f}/{m_reg['seg_AUPRO@0.05']*100:5.2f} | "
                  f"s1={m_s1['image_auroc']*100:5.2f}/{m_s1['seg_AUPRO@0.05']*100:5.2f} | "
                  f"s3={m_s3['image_auroc']*100:5.2f}/{m_s3['seg_AUPRO@0.05']*100:5.2f}", flush=True)
        ad2_out = {"resolution": 448, "lightings": list(AD2_EVAL_LIGHTINGS), "modes": per_mode}

    final = {
        "timing": timing_res,
        "mvtec_ad": ad1_out,
        "mvtec_ad2": ad2_out,
        "total_seconds": time.monotonic() - t0,
    }
    save_json(args.output / "exp013_distillation_edge.json", final)
    print(f"EXP-013 FINISHED in {final['total_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
