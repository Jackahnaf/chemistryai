#!/usr/bin/env bash
# Fetch the model weights that are not bundled inside their Python package.
# Everything else (CHGNet, SevenNet, MatterSim, ADMET-AI, RXNMapper) ships weights in the
# wheel; MACE and ANI-2x download their own checkpoints on first use.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://raw.githubusercontent.com/materialsvirtuallab/matgl/v2.1.0/pretrained_models
mkdir -p weights/matgl
for m in TensorNet-MatPES-PBE-v2025.1-PES M3GNet-MatPES-PBE-v2025.1-PES M3GNet-MP-2021.2.8-PES MEGNet-MP-2018.6.1-Eform; do
  mkdir -p "weights/matgl/$m"
  for f in model.json model.pt state.pt; do
    [ -s "weights/matgl/$m/$f" ] && continue
    echo "fetching $m/$f"
    curl -sfL -o "weights/matgl/$m/$f" "$BASE/$m/$f" || { [ "$f" = "state.pt" ] && rm -f "weights/matgl/$m/$f"; }
  done
done
echo "MatGL weights in weights/matgl/ ($(du -sh weights/matgl | cut -f1))"
