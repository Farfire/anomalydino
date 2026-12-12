"""Zero-shot WinCLIP pilot with matched generic and defect-specific prompts.

Uses OpenCLIP's ViT-B/16+ at 240 px, 2x2 and 3x3 masked patch windows,
and WinCLIP's harmonic aggregation. The prompt sets are specific to this
pilot. No annotated masks are used to select windows or score images.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torchvision.transforms.functional import InterpolationMode, resize

from ad2_eval_stream import curves_from_maps, summarize_curves

BACKBONE = "ViT-B-16-plus-240"
WEIGHTS = "laion400m_e31"
TEMPERATURE = 0.07
TEMPLATES = ("a photo of {}", "a close-up of {}", "an inspection image of {}")
PROMPTS = {
    "can": {
        "normal": ("a soda can with an intact label", "a soda can with clean print", "an undamaged soda can"),
        "generic": ("a defective soda can", "a damaged soda can", "an anomalous soda can"),
        "ink": ("a soda can label with an ink smear or missing print",),
        "scratch": ("a soda can label with a thin surface scratch",),
        "color": ("a soda can label with a local printing color error",),
    },
    "walnuts": {
        "normal": ("intact walnuts with natural shell grooves", "whole walnuts with undamaged shells", "a pile of intact walnuts"),
        "generic": ("defective walnuts", "damaged walnuts", "anomalous walnuts"),
        "crack": ("a walnut shell with a crack or hole",),
        "exposed_kernel": ("a broken walnut shell with a piece of kernel sticking out",),
        "foreign_object": ("a hazelnut mixed into a pile of walnuts",),
    },
}
MVTEC_AD_DESCRIPTIONS = {
    "bottle": ("a glass bottle", "a chipped glass rim", "a broken section of the bottle", "contamination inside the bottle"),
    "cable": ("an electrical cable", "a bent or missing wire", "cut or punctured cable insulation", "swapped wires in a cable"),
    "capsule": ("a pharmaceutical capsule", "a cracked or punctured capsule shell", "a scratched or squeezed capsule", "faulty printing on a capsule"),
    "carpet": ("a carpet surface", "a cut or hole in a carpet", "a discolored patch in a carpet", "a stray thread or metal fragment on a carpet"),
    "grid": ("a metal mesh grid", "a bent or broken grid wire", "a glue spot on a grid", "a foreign thread or metal fragment on a grid"),
    "hazelnut": ("a hazelnut shell", "a crack in a hazelnut shell", "a cut or hole in a hazelnut shell", "an unusual printed mark on a hazelnut"),
    "leather": ("a leather surface", "a cut or puncture in leather", "a stained or glued spot on leather", "an abnormal fold in leather"),
    "metal_nut": ("a metal hex nut", "a bent or scratched metal nut", "a discolored metal nut", "an upside-down metal nut"),
    "pill": ("a tablet pill", "a cracked or scratched pill", "a stained or discolored pill", "a pill with incorrect printing or shape"),
    "screw": ("a metal screw", "a scratch on a screw head or neck", "damaged screw threads", "a damaged screw tip"),
    "tile": ("a ceramic tile", "a crack or rough patch on a tile", "a glue strip or oil stain on a tile", "a gray streak on a tile"),
    "toothbrush": ("a toothbrush head", "a toothbrush head with missing bristles", "uneven or damaged toothbrush bristles", "a gap in a toothbrush bristle tuft"),
    "transistor": ("an electronic transistor", "a bent or cut transistor lead", "a damaged transistor case", "a misplaced transistor"),
    "wood": ("a wood surface", "a hole or scratch in wood", "a discolored patch on wood", "a liquid stain on wood"),
    "zipper": ("a zipper", "broken or split zipper teeth", "squeezed or rough zipper teeth", "defective zipper fabric"),
}


def mvtec_ad_prompts():
    return {
        category: {
            "normal": tuple(f"{obj} {state}" for state in ("without damage", "in normal condition", "without defects")),
            "generic": tuple(f"{obj} {state}" for state in ("with a defect", "with damage", "with an anomaly")),
            **{f"defect_{i}": (description,) for i, description in enumerate(descriptions, start=1)},
        }
        for category, (obj, *descriptions) in MVTEC_AD_DESCRIPTIONS.items()
    }


def test_images(dataset, category, original):
    root = dataset / ("test" if original else "test_public")
    if original:
        photos = sorted(root.glob("*/*.png"))
    else:
        photos = sorted(root.glob("good/*_regular.png")) + sorted(root.glob("bad/*_regular.png"))
        assert len(photos) == 15 + {"can": 12, "walnuts": 10}[category]
    assert photos and any(photo.parent.name == "good" for photo in photos)
    for photo in photos:
        label = photo.parent.name
        mask = None
        if label != "good":
            gt = (dataset if original else root) / "ground_truth" / label
            mask = gt / f"{photo.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(mask)
        yield photo, mask


def text_embeddings(model, tokenizer, prompts):
    groups = {
        group: model.encode_text(tokenizer([template.format(p) for p in descriptions for template in TEMPLATES])
                                 .to("cuda")).mean(0)
        for group, descriptions in prompts.items()
    }
    groups["specific"] = torch.stack([value for key, value in groups.items() if key not in ("normal", "generic")]).mean(0)
    normal = F.normalize(groups.pop("normal"), dim=0)
    return list(groups), F.normalize(torch.stack(list(groups.values())), dim=1) - normal


def window_geometry(shape):
    grid = torch.arange(shape[0] * shape[1], device="cuda").reshape(shape)
    for size in (2, 3):
        indices = grid.unfold(0, size, 1).unfold(1, size, 1).reshape(-1, size * size)
        coverage = F.one_hot(indices, num_classes=grid.numel()).sum(dim=1).float()
        class_index = torch.zeros_like(indices[:, :1])
        yield torch.cat((class_index, indices + 1), dim=1), coverage


def scores(features, margin_embeddings):
    return ((F.normalize(features, dim=-1) @ margin_embeddings.T) / TEMPERATURE).sigmoid()


def infer(model, photo, margin_embeddings, geometry):
    visual = model.visual
    tokens = visual._embeds(photo)
    pooled, _ = visual._pool(visual.transformer(tokens))
    full_scores = scores(pooled @ visual.proj, margin_embeddings)[0]
    inverse_scales = [full_scores.reciprocal()]
    for indices, coverage in geometry:
        encoded = visual.transformer(tokens[0, indices])
        pooled, _ = visual._pool(encoded)
        window_scores = scores(pooled @ visual.proj, margin_embeddings)
        inverse_scales.append((coverage.T @ window_scores.reciprocal()) / coverage.sum(0)[:, None])
    maps = 3 / sum(inverse_scales)
    return full_scores.cpu().numpy(), maps.T.reshape(-1, *visual.grid_size).cpu().numpy()


def evaluate(records, map_index):
    def read_maps():
        for record in records:
            with np.load(record["map"]) as data:
                heatmap = data["scores"][map_index]
            width, height = record["size"]
            heatmap = np.asarray(Image.fromarray(heatmap).resize((width, height), Image.Resampling.BILINEAR))
            if record["mask"] is None:
                mask = np.zeros((height, width), dtype=bool)
            else:
                with Image.open(record["mask"]) as source:
                    mask = np.asarray(source.convert("L")) > 0
            yield heatmap, mask

    metrics = summarize_curves(curves_from_maps(read_maps), len(records))
    target = [record["mask"] is not None for record in records]
    metrics["image_auroc_global"] = roc_auc_score(target, [record["global"][map_index] for record in records])
    metrics["image_auroc_peak"] = roc_auc_score(target, [record["peak"][map_index] for record in records])
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--benchmark", choices=("mvtec-ad-2", "mvtec-ad"), default="mvtec-ad-2")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original = args.benchmark == "mvtec-ad"
    prompt_sets = mvtec_ad_prompts() if original else PROMPTS
    inputs = {category: list(test_images(args.dataset / category, category, original)) for category in prompt_sets}
    if original:
        counts = [mask is None for samples in inputs.values() for _, mask in samples]
        assert len(counts) == 1725 and sum(counts) == 467, "unexpected MVTec AD test split"
    started = time.monotonic()
    torch.cuda.get_device_properties(0)
    model, _, transform = open_clip.create_model_and_transforms(BACKBONE, pretrained=WEIGHTS, device="cuda")
    model.eval()
    tokenizer = open_clip.get_tokenizer(BACKBONE)
    geometry = list(window_geometry(model.visual.grid_size))
    height, width = model.visual.image_size
    results = {"model": BACKBONE, "weights": WEIGHTS, "commit": args.commit, "torch": torch.__version__,
               "open_clip": open_clip.__version__, "gpu": torch.cuda.get_device_name(0),
               "model_setup_seconds": time.monotonic() - started, "split": "test" if original else "test_public/regular",
               "benchmark": args.benchmark, "image_size": [width, height], "templates": TEMPLATES,
               "prompts": prompt_sets, "categories": {}}
    for category, prompts in prompt_sets.items():
        names, embeddings = text_embeddings(model, tokenizer, prompts)
        records = []
        output = args.output / category
        output.mkdir(exist_ok=True)
        for photo, mask in inputs[category]:
            with Image.open(photo) as source:
                size = source.size
                # Keep the entire field of view, including border defects.
                batch = transform(resize(source.convert("RGB"), [height, width],
                                         InterpolationMode.BICUBIC)).unsqueeze(0).to("cuda")
            start_image = time.monotonic()
            global_score, maps = infer(model, batch, embeddings, geometry)
            assert np.isfinite(maps).all() and maps.shape == (len(names), 15, 15)
            elapsed = time.monotonic() - start_image
            path = output / f"{photo.parent.name}_{photo.stem}.npz"
            np.savez_compressed(path, scores=maps)
            records.append({"file": str(photo.relative_to(args.dataset)), "size": size,
                            "mask": str(mask) if mask else None, "map": str(path),
                            "global": global_score.tolist(), "peak": maps.max(axis=(1, 2)).tolist(),
                            "inference_seconds": elapsed})
        print(f"{category}: encoded {len(records)} images", flush=True)
        results["categories"][category] = {
            "map_order": names,
            "metrics": {name: evaluate(records, names.index(name)) for name in ("generic", "specific")},
            "median_inference_seconds": float(np.median([item["inference_seconds"] for item in records])),
            "images": [{k: v for k, v in record.items() if k not in ("mask", "map")} |
                       {"map": str(Path(record["map"]).relative_to(args.output))} for record in records],
        }
        partial = args.output / "summary.partial.json"
        temporary = partial.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        temporary.replace(partial)
    results["total_seconds"] = time.monotonic() - started
    (args.output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("WinCLIP pilot finished", flush=True)


if __name__ == "__main__":
    main()
