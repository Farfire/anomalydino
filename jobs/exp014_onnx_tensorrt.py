"""EXP-014: Production Inference Runtime Benchmark — PyTorch vs ONNX Runtime vs TensorRT.

Exports our 3 flagship AnomalyDINO deployment pipelines to standard ONNX format:
  1. Frozen DINOv2 ViT-S/14 + Feature-AE (22.2M params, zero memory bank)
  2. Distilled ResNet18 Student + Feature-AE (11.4M params, student-only, zero memory bank)
  3. Distilled MobileNetV3-Small Student + Feature-AE (2.6M params, student-only, zero memory bank)

Verifies numerical parity (max absolute error & cosine similarity vs PyTorch) and benchmarks
batch=1 conveyor-belt latency (p50/p95 ms, FPS) and file size (MB) at 448 px and 224 px across:
  - PyTorch GPU (FP32, FP16) and PyTorch CPU (4-core, 1-core)
  - ONNX Runtime CPU (4-core, 1-core) — lightweight, zero PyTorch dependency on edge PCs!
  - ONNX Runtime GPU (CUDAExecutionProvider FP32 & FP16)
  - TensorRT FP16 (via TensorrtExecutionProvider or native tensorrt Python engine, if available)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp012_autoencoders import FeatureBottleneckAE
from exp013_distillation_edge import DistilledPatchStudent
from mvtec_study import save_json


class TeacherFeatureAEPipeline(nn.Module):
    """Single fused module: RGB [1, 3, H, W] -> patch anomaly map [1, gh, gw] (zero memory bank)."""

    def __init__(self, dino: nn.Module, ae: FeatureBottleneckAE, grid_hw: tuple[int, int]):
        super().__init__()
        self.dino = dino
        self.ae = ae
        self.gh, self.gw = grid_hw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.dino.forward_features(x)["x_norm_patchtokens"]  # [1, N, 384]
        f = F.normalize(tok, dim=-1)
        xh, _ = self.ae(f)
        err = 1.0 - (f * xh).sum(dim=-1)
        return err.reshape(x.shape[0], self.gh, self.gw)


class StudentFeatureAEPipeline(nn.Module):
    """Single fused edge module: RGB [1, 3, H, W] -> patch anomaly map [1, gh, gw] (NO teacher, NO bank!)."""

    def __init__(self, student: DistilledPatchStudent, ae: FeatureBottleneckAE, grid_hw: tuple[int, int]):
        super().__init__()
        self.student = student
        self.ae = ae
        self.gh, self.gw = grid_hw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.student(x, (self.gh, self.gw))  # [1, N, 384]
        f = F.normalize(tok, dim=-1)
        xh, _ = self.ae(f)
        err = 1.0 - (f * xh).sum(dim=-1)
        return err.reshape(x.shape[0], self.gh, self.gw)


def time_fn(fn, n_warmup: int = 8, n_runs: int = 35, sync_cuda: bool = False) -> dict:
    for _ in range(n_warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(ts, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    return {"p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "fps_p50": round(1000.0 / max(p50, 1e-6), 1)}


def export_onnx_model(module: nn.Module, x_dummy: torch.Tensor, onnx_path: Path):
    module.eval()
    # Export with opset 17 (broadly supported by ONNX Runtime & TensorRT; dynamo=False for clean static graph)
    export_kwargs = dict(
        input_names=["image"],
        output_names=["anomaly_map"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(module, x_dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(module, x_dummy, str(onnx_path), **export_kwargs)


def export_onnx_fp16_native(module: nn.Module, x_gpu_fp32: torch.Tensor, onnx_fp16: Path) -> bool:
    """Export clean FP16 ONNX directly from PyTorch half() on GPU (avoids onnxconverter Cast bugs)."""
    try:
        import copy
        m16 = copy.deepcopy(module).cuda().half().eval()
        x16 = x_gpu_fp32.cuda().half()
        export_onnx_model(m16, x16, onnx_fp16)
        del m16
        torch.cuda.empty_cache()
        return True
    except Exception as exc:
        print(f"  [warn] Native FP16 ONNX export skipped ({exc})", flush=True)
        return False


def benchmark_ort(onnx_path: Path, x_np: np.ndarray, ref_out: np.ndarray, provider: str,
                  num_threads: int = 4, trt_fp16: bool = False, cache_dir: Path | None = None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1

    if provider == "TensorrtExecutionProvider":
        prov_list = [
            ("TensorrtExecutionProvider", {
                "trt_fp16_enable": trt_fp16,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache_dir),
            }),
            "CUDAExecutionProvider",
        ]
    elif provider == "CUDAExecutionProvider":
        prov_list = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        prov_list = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=prov_list)
    active_providers = sess.get_providers()
    # Warmup & numerical parity check
    out = sess.run(None, {"image": x_np})[0].astype(np.float32)
    max_diff = float(np.max(np.abs(out - ref_out)))
    mean_diff = float(np.mean(np.abs(out - ref_out)))

    n_runs = 15 if (provider == "CPUExecutionProvider" and x_np.shape[-1] == 448 and num_threads == 1) else 35
    stats = time_fn(lambda: sess.run(None, {"image": x_np}), n_warmup=6, n_runs=n_runs, sync_cuda=False)
    stats["max_abs_diff"] = round(max_diff, 6)
    stats["mean_abs_diff"] = round(mean_diff, 6)
    stats["active_providers"] = active_providers
    del sess
    return stats


def benchmark_native_tensorrt(onnx_path: Path, x_np: np.ndarray, ref_out: np.ndarray, fp16: bool = True):
    """Build and time a native NVIDIA TensorRT engine directly if `tensorrt` Python API is installed."""
    try:
        import tensorrt as trt
    except ImportError:
        return None

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH") else 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            return {"error": "; ".join(errs)}

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB
    if fp16 and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)

    t_build0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        return {"error": "TensorRT engine build returned None"}
    build_s = time.perf_counter() - t_build0

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()

    inp_t = torch.from_numpy(x_np).cuda().contiguous()
    out_shape = tuple(engine.get_tensor_shape("anomaly_map"))
    out_t = torch.empty(out_shape, dtype=torch.float32, device="cuda")
    context.set_tensor_address("image", int(inp_t.data_ptr()))
    context.set_tensor_address("anomaly_map", int(out_t.data_ptr()))
    stream = torch.cuda.current_stream().cuda_stream

    def run_once():
        context.execute_async_v3(stream_handle=stream)

    run_once()
    torch.cuda.synchronize()
    out_np = out_t.cpu().numpy()
    stats = time_fn(run_once, n_warmup=10, n_runs=50, sync_cuda=True)
    stats["build_seconds"] = round(build_s, 2)
    stats["engine_mb"] = round(len(bytes(serialized)) / (1024 ** 2), 2)
    stats["max_abs_diff"] = round(float(np.max(np.abs(out_np - ref_out))), 6)
    stats["mean_abs_diff"] = round(float(np.mean(np.abs(out_np - ref_out))), 6)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trt_cache = args.output / "trt_cache"
    trt_cache.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    t0 = time.monotonic()

    import onnxruntime as ort
    avail_providers = ort.get_available_providers()
    try:
        import tensorrt as trt
        trt_version = trt.__version__
    except ImportError:
        trt_version = None
    print(f"=== EXP-014 Runtime Benchmark | ORT={ort.__version__} providers={avail_providers} | TensorRT={trt_version} ===", flush=True)

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    ae_t = FeatureBottleneckAE(384, 64).eval()
    s_r18 = DistilledPatchStudent("resnet18", pretrained=False).eval()
    ae_r18 = FeatureBottleneckAE(384, 64).eval()
    s_mb3 = DistilledPatchStudent("mobilenetv3_small_100", pretrained=False).eval()
    ae_mb3 = FeatureBottleneckAE(384, 64).eval()

    results = {
        "ort_version": ort.__version__,
        "ort_providers": avail_providers,
        "tensorrt_version": trt_version,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "benchmarks": {},
    }

    for res in (448, 224):
        grid = (res // 14, res // 14)
        x_cpu = torch.randn(1, 3, res, res)
        x_np = x_cpu.numpy()
        x_gpu = x_cpu.to(device)
        results["benchmarks"][str(res)] = {}

        pipelines = [
            ("teacher_dinov2_featae", TeacherFeatureAEPipeline(dino, ae_t, grid)),
            ("student_resnet18_featae", StudentFeatureAEPipeline(s_r18, ae_r18, grid)),
            ("student_mobilenetv3_featae", StudentFeatureAEPipeline(s_mb3, ae_mb3, grid)),
        ]

        for name, pipe in pipelines:
            print(f"\n--- [{res}px] {name} ---", flush=True)
            entry = {}
            pipe_cpu = pipe.cpu().eval()
            with torch.inference_mode():
                ref_out = pipe_cpu(x_cpu).numpy()

            # 1. PyTorch CPU (4 threads & 1 thread)
            orig_th = torch.get_num_threads()
            for nth in (4, 1):
                torch.set_num_threads(nth)
                n_r = 12 if (res == 448 and nth == 1) else 25
                with torch.inference_mode():
                    entry[f"pytorch_cpu_{nth}t"] = time_fn(lambda: pipe_cpu(x_cpu), n_warmup=3, n_runs=n_r)
            torch.set_num_threads(orig_th)

            # 2. Export ONNX (FP32 + native FP16 on GPU)
            onnx_fp32 = args.output / f"{name}_{res}.onnx"
            onnx_fp16 = args.output / f"{name}_{res}_fp16.onnx"
            export_onnx_model(pipe_cpu, x_cpu, onnx_fp32)
            entry["onnx_fp32_mb"] = round(onnx_fp32.stat().st_size / (1024 ** 2), 2)
            has_onnx_fp16 = export_onnx_fp16_native(pipe_cpu, x_gpu, onnx_fp16) if device.type == "cuda" else False
            if has_onnx_fp16:
                entry["onnx_fp16_mb"] = round(onnx_fp16.stat().st_size / (1024 ** 2), 2)

            # 3. PyTorch GPU (FP32 & FP16)
            if device.type == "cuda":
                pipe_gpu = pipe.to(device).eval()
                with torch.inference_mode():
                    entry["pytorch_gpu_fp32"] = time_fn(lambda: pipe_gpu(x_gpu), n_warmup=8, n_runs=40, sync_cuda=True)

                    def run_pt_fp16():
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            return pipe_gpu(x_gpu)

                    entry["pytorch_gpu_fp16"] = time_fn(run_pt_fp16, n_warmup=8, n_runs=40, sync_cuda=True)
                pipe.cpu()
                torch.cuda.empty_cache()

            # 4. ONNX Runtime CPU (4 threads & 1 thread)
            for nth in (4, 1):
                entry[f"ort_cpu_{nth}t"] = benchmark_ort(onnx_fp32, x_np, ref_out, "CPUExecutionProvider", num_threads=nth)

            # 5. ONNX Runtime GPU (CUDA EP: FP32 & FP16)
            if "CUDAExecutionProvider" in avail_providers:
                entry["ort_gpu_fp32"] = benchmark_ort(onnx_fp32, x_np, ref_out, "CUDAExecutionProvider")
                if has_onnx_fp16:
                    try:
                        entry["ort_gpu_fp16"] = benchmark_ort(onnx_fp16, x_np.astype(np.float16), ref_out, "CUDAExecutionProvider")
                    except Exception as exc:
                        entry["ort_gpu_fp16"] = {"error": str(exc)[:200]}

            # 6. TensorRT (native Python TensorRT FP16 engine, or ORT TensorRT EP fallback)
            if device.type == "cuda":
                try:
                    trt_native = benchmark_native_tensorrt(onnx_fp32, x_np, ref_out, fp16=True)
                    if trt_native is not None:
                        entry["tensorrt_gpu_fp16"] = trt_native
                    elif "TensorrtExecutionProvider" in avail_providers:
                        entry["tensorrt_gpu_fp16"] = benchmark_ort(
                            onnx_fp32, x_np, ref_out, "TensorrtExecutionProvider", trt_fp16=True, cache_dir=trt_cache
                        )
                except Exception as exc:
                    entry["tensorrt_gpu_fp16"] = {"error": str(exc)[:200]}

            # Remove bulky .onnx files after timing so results folder stays compact
            onnx_fp32.unlink(missing_ok=True)
            onnx_fp16.unlink(missing_ok=True)

            results["benchmarks"][str(res)][name] = entry
            print(
                f"  CPU 4t: PyTorch={entry['pytorch_cpu_4t']['fps_p50']:5.1f} FPS -> ORT={entry['ort_cpu_4t']['fps_p50']:5.1f} FPS "
                f"({entry['ort_cpu_4t']['fps_p50']/max(entry['pytorch_cpu_4t']['fps_p50'],1e-6):.2f}x) | "
                f"GPU FP16: PyTorch={entry.get('pytorch_gpu_fp16',{}).get('fps_p50')} FPS | "
                f"ORT={entry.get('ort_gpu_fp16', entry.get('ort_gpu_fp32',{})).get('fps_p50')} FPS | "
                f"TRT={entry.get('tensorrt_gpu_fp16',{}).get('fps_p50')} FPS",
                flush=True,
            )

    results["total_seconds"] = round(time.monotonic() - t0, 1)
    save_json(args.output / "exp014_onnx_tensorrt.json", results)
    print(f"\nEXP-014 FINISHED in {results['total_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
