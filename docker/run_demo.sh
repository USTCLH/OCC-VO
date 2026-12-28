#!/usr/bin/env bash
# run_demo.sh [occupancy_dir gt_dir out_dir]: run OCC-VO on every scene, then evaluate.
set -euo pipefail
cd "$(dirname "$0")/.."
occ=${1:-sample/occupancy}
gt=${2:-sample/trajectory}
out=${3:-$(mktemp -d)}
python docker/run_scenes.py --occ "$occ" --gt "$gt" --out "$out" --variant "${VARIANT:-main}" \
  --jobs "${JOBS:-2}" --minutes "${MINUTES:-50}"
python docker/evaluate.py --occ "$occ" --gt "$gt" --traj "$out" --evo "${EVO_SCENES:-3}"
