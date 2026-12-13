#!/bin/bash
set -euo pipefail
REPO_DIR="${1:-/content/anomalydino_repo}"
OUT_DIR="${2:-/content/mvtec_vis_sam_out}"
ZIP_PATH="${3:-/content/mvtec-vis-sam-results.zip}"
MVTEC_SHA256="cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"
MVTEC_URL="https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz"

pip install -q --no-deps open-clip-torch==2.32.0 2>/dev/null || pip install -q open-clip-torch
pip install -q ftfy regex timm git+https://github.com/facebookresearch/segment-anything.git

DATA_DIR=""
for cand in /content/mvtec_ad /content/mvtec_anomaly_detection /content/data/mvtec_ad /content/data/mvtec_anomaly_detection; do
    if [[ -d "$cand/bottle/test/good" && -d "$cand/zipper/ground_truth" ]]; then
        DATA_DIR="$cand"; break
    fi
done
if [[ -z "$DATA_DIR" ]]; then
    DATA_DIR="/content/mvtec_ad"; ARCHIVE="/content/mvtec_anomaly_detection.tar.xz"
    mkdir -p "$DATA_DIR"
    [[ -f "$ARCHIVE" ]] || wget -c -q --show-progress -O "$ARCHIVE" "$MVTEC_URL"
    echo "$MVTEC_SHA256  $ARCHIVE" | sha256sum -c -
    tar -xJf "$ARCHIVE" -C "$DATA_DIR"
fi

python3 -u "$REPO_DIR/jobs/mvtec_visuals_and_sam_tune.py" "$DATA_DIR" "$OUT_DIR" --sam-checkpoint /content/sam_vit_b_01ec64.pth
rm -f "$ZIP_PATH"
(cd "$OUT_DIR" && zip -qr "$ZIP_PATH" .)
ls -lh "$ZIP_PATH"
