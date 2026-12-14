#!/usr/bin/env bash
# Train the 20 candidate members behind mnist_ensemble.keras, then build the ensemble.
#   round 1: 5 seeds x {branch, vgg}, affine augmentation only
#   round 3: elastic distortion on half of each batch; 3 seeds x {branch, vgg}, 4 x resnet
# Measured epoch times on an RTX 5050 laptop GPU: vgg 9 s, resnet 14 s, branch 17 s,
# so about 4 hours for all 20 at 50 epochs. Re-running skips finished members.
set -euo pipefail
OUT=${OUT:-runs}
EPOCHS=${EPOCHS:-50}

train() {  # arch seed [extra args]
  local arch=$1 seed=$2; shift 2
  if [[ -f "$OUT/${arch}_s${seed}/val_probs.npy" ]]; then
    echo "skip ${arch}_s${seed}"; return
  fi
  python -m mnist_digit.train --arch "$arch" --seed "$seed" --epochs "$EPOCHS" --out "$OUT" "$@"
}

for seed in 1 2 3 4 5; do
  train branch "$seed"
  train vgg "$seed"
done
for seed in 11 12 13; do
  train branch "$seed" --elastic 0.5
  train vgg "$seed" --elastic 0.5
done
for seed in 11 12 13 14; do
  train resnet "$seed" --elastic 0.5
done

python -m mnist_digit.ensemble "$OUT" --rule "${RULE:-all}"
python -m mnist_digit.evaluate mnist_ensemble.keras --split val
