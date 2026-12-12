#!/bin/bash
set -euo pipefail

REPO_DIR="${1:-/content/anomalydino_repo}"
OUT_DIR="${2:-/content/mvtec_study_output}"
ZIP_PATH="${3:-/content/mvtec-study-results.zip}"
MVTEC_SHA256="cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"
MVTEC_URL="https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz"

echo "[1/4] Installing Python packages (open-clip-torch, segment-anything)..."
pip install -q --no-deps open-clip-torch==2.32.0 2>/dev/null || pip install -q open-clip-torch
pip install -q ftfy regex timm git+https://github.com/facebookresearch/segment-anything.git

echo "[2/4] Locating or downloading official MVTec AD..."
DATA_DIR=""
for cand in /content/mvtec_ad /content/mvtec_anomaly_detection /content/data/mvtec_ad /content/data/mvtec_anomaly_detection; do
    if [[ -d "$cand/bottle/test/good" && -d "$cand/zipper/ground_truth" ]]; then
        DATA_DIR="$cand"
        break
    fi
done
if [[ -z "$DATA_DIR" ]]; then
    FOUND=$(find /content -maxdepth 4 -type d -name "zipper" 2>/dev/null | while read -r d; do
        parent=$(dirname "$d")
        if [[ -d "$parent/bottle/test/good" && -d "$parent/zipper/ground_truth" ]]; then
            echo "$parent"
            break
        fi
    done || true)
    DATA_DIR="$FOUND"
fi
if [[ -z "$DATA_DIR" ]]; then
    DATA_DIR="/content/mvtec_ad"
    ARCHIVE="/content/mvtec_anomaly_detection.tar.xz"
    mkdir -p "$DATA_DIR"
    if [[ ! -f "$ARCHIVE" ]]; then
        wget -c -q --show-progress -O "$ARCHIVE" "$MVTEC_URL"
    fi
    echo "$MVTEC_SHA256  $ARCHIVE" | sha256sum -c -
    tar -xJf "$ARCHIVE" -C "$DATA_DIR"
fi
echo "Using MVTec AD at: $DATA_DIR"

echo "[3/4] Running unified MVTec AD study (Parts 1, 2, 3, 4)..."
export OMP_NUM_THREADS=4
python3 -u "$REPO_DIR/jobs/mvtec_study.py" \
    "$DATA_DIR" \
    "$OUT_DIR" \
    --parts 1 2 3 4 \
    --sam-checkpoint /content/sam_vit_b_01ec64.pth

echo "[4/4] Packaging results zip (excluding bulky raw float16 caches)..."
rm -f "$ZIP_PATH"
(cd "$OUT_DIR" && zip -qr "$ZIP_PATH" part1_dinov2_0shot.json part2_winclip_shots.json part3_attention.json part4_sam.json panels_attention panels_sam)
ls -lh "$ZIP_PATH"
echo "READY: $ZIP_PATH"
