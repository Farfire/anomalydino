#!/bin/bash
# Colab driver for EXP-015..019. Usage: bash jobs/colab_run.sh <exp015|exp016|exp017|exp018|exp019> <durable_out_dir>
# Each experiment writes only to its own <durable_out_dir> (Google Drive), with resumable JSON checkpoints.
set -euo pipefail
EXP=$1; OUT=$2; REPO=$(cd "$(dirname "$0")/.." && pwd); D=/content/data
mkdir -p "$OUT" "$D"; cd "$REPO/jobs"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "$EXP commit $(cat "$REPO/COMMIT" 2>/dev/null || git -C "$REPO" rev-parse --short HEAD) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) start $(date -u +%FT%TZ)" | tee -a "$OUT/run_info.txt"

get_mvtec() {
  [[ -d $D/mvtec_ad/zipper/ground_truth ]] && return
  # Official mydrive.ch link returns 404 since Dec 2026: use a public HF mirror, then verify every PNG
  # against the md5 manifest of Fabian's official local copy (6,612 PNGs, aggregate hash below).
  wget -c -q -O $D/mvtec.zip https://huggingface.co/datasets/hdtech/mvtech_anomaly_detection/resolve/main/mvtech_anomaly_detection.zip
  echo "87408b1aa72cc1c99d490315a7629fe9634ffca8524207f866bed07a7fa1d42f  $D/mvtec.zip" | sha256sum -c -
  mkdir -p $D/mvx && unzip -q $D/mvtec.zip -d $D/mvx && rm $D/mvtec.zip
  local GT; GT=$(find $D/mvx -type d -path "*/zipper/ground_truth" -not -path "*__MACOSX*" | head -1)
  mv "$(dirname "$(dirname "$GT")")" $D/mvtec_ad
  local H; H=$(cd $D/mvtec_ad && find . -name "*.png" | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do echo "$f $(md5sum "$f" | cut -d' ' -f1)"; done | sha256sum | cut -d' ' -f1)
  [[ $H == 315558702695164287f824ffa9d135dcadb1ca832a26a8bf4690eecbf098412f ]] || { echo "MVTec PNG manifest mismatch: $H"; exit 3; }
  echo "MVTec AD mirror verified (PNG manifest matches official copy)" | tee -a "$OUT/run_info.txt"
}
get_visa() {
  [[ -d $D/VisA_pytorch/1cls/pipe_fryum/ground_truth ]] && return
  wget -c -q -O $D/VisA.tar https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
  sha256sum $D/VisA.tar | tee -a "$OUT/run_info.txt"
  mkdir -p $D/VisA && tar -xf $D/VisA.tar -C $D/VisA && rm $D/VisA.tar
  [[ -d $D/spot-diff ]] || git clone -q https://github.com/amazon-science/spot-diff $D/spot-diff
  python $D/spot-diff/utils/prepare_data.py --split-type 1cls --data-folder $D/VisA --save-folder $D/VisA_pytorch \
    --split-file $D/spot-diff/split_csv/1cls.csv
}
get_ad2() {
  [[ -d $D/mvtec_ad_2/walnuts/test_private_mixed ]] && return
  wget -c -q -O $D/ad2.tar.gz https://mvtec-datasets.com/datasets/mvtec_ad2/mvtec_ad_2.tar.gz
  ls -l $D/ad2.tar.gz | tee -a "$OUT/run_info.txt"   # expected 32,739,596,982 bytes (EXP-002 DGX download)
  mkdir -p $D/ad2x && tar -xzf $D/ad2.tar.gz -C $D/ad2x && rm $D/ad2.tar.gz
  if [[ -d $D/ad2x/mvtec_ad_2 ]]; then mv $D/ad2x/mvtec_ad_2 $D/mvtec_ad_2; else mv $D/ad2x $D/mvtec_ad_2; fi
}

case $EXP in
  exp015)  # fusion on MVTec AD, then MVTec AD 2 regular light
    get_mvtec; python exp015_fusion.py $D/mvtec_ad "$OUT/mvtec" --kind mvtec
    get_ad2;   python exp015_fusion.py $D/mvtec_ad_2 "$OUT/ad2" --kind ad2 ;;
  exp016)  # VisA: official reproduction (detection, 448 px, 1-16 shots x 3 seeds), extensions, fusion
    get_visa
    [[ -d /content/AnomalyDINO ]] || git clone -q https://github.com/dammsi/AnomalyDINO /content/AnomalyDINO
    git -C /content/AnomalyDINO checkout -q dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0
    (cd /content/AnomalyDINO && python run_anomalydino.py --dataset VisA --data_root $D/VisA_pytorch/1cls/ \
       --shots 1 2 4 8 16 --num_seeds 3 --preprocess agnostic --resolution 448 --faiss_on_cpu --no-save_examples)
    mkdir -p "$OUT/official" && (cd /content/AnomalyDINO && find results_VisA -name "*.json" -o -name "*.csv" -o -name "*.yaml" \
       | tar -cf - -T - | tar -xf - -C "$OUT/official")
    python exp016_visa_extensions.py $D/VisA_pytorch/1cls "$OUT/extensions"
    python exp015_fusion.py $D/VisA_pytorch/1cls "$OUT/fusion" --kind visa ;;
  exp017)  # e-means vs k-means (clustering + bank compression)
    get_mvtec; python exp017_emeans.py $D/mvtec_ad "$OUT" ;;
  exp018)  # MVTec AD 2 lighting: fixed-threshold errors + references under the new lighting
    get_ad2; python exp018_ad2_lighting_refs.py $D/mvtec_ad_2 "$OUT" ;;
  exp019)  # MVTec AD 2 leaderboard: select config on test_public, export baseline + best for test_private(_mixed)
    get_ad2; python exp019_ad2_leaderboard.py select $D/mvtec_ad_2 "$OUT"
    BEST=$(cat "$OUT/DONE_select")
    [[ -n ${SELECT_ONLY:-} ]] && { echo "SELECT_ONLY set: skipping export (best=$BEST)"; touch "$OUT/ALL_DONE"; exit 0; }
    for CFG in baseline4_448 $BEST; do
      [[ -f "$OUT/DONE_export_$CFG" ]] && continue
      python exp019_ad2_leaderboard.py export $D/mvtec_ad_2 /content/sub --config $CFG
      (cd /content/sub && tar -cf "$OUT/submission_$CFG.tar" submission_$CFG) && touch "$OUT/DONE_export_$CFG"
    done
    [[ -d /content/ad2utils ]] || { mkdir -p /content/ad2utils && wget -q -O- \
      https://mvtec-datasets.com/datasets/mvtec_ad2/MVTecAD2_public_code_utils.tar.gz | tar -xz -C /content/ad2utils; }
    find /content/ad2utils -maxdepth 3 | tee "$OUT/ad2utils_files.txt" ;;
  *) echo "unknown $EXP"; exit 2 ;;
esac
echo "$EXP finished $(date -u +%FT%TZ)" | tee -a "$OUT/run_info.txt"; touch "$OUT/ALL_DONE"
