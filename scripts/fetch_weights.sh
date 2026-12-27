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

# CGCNN reference checkpoints (MIT, txie-93/cgcnn). Pinned by sha256 so a changed upstream file is refused.
CG=https://raw.githubusercontent.com/txie-93/cgcnn/master
mkdir -p weights/cgcnn
while read -r sum rel; do
  out="weights/cgcnn/$(basename "$rel")"
  [ -s "$out" ] || curl -sfL -o "$out" "$CG/$rel" || { echo "could not fetch $rel"; continue; }
  echo "$sum  $out" | sha256sum -c --quiet - || { echo "checksum mismatch for $out; removing"; rm -f "$out"; }
done <<'SUMS'
cb90bd2257dbf8cfc4e6b2b6d4348d4616e8e9680f1339b1461137032e0f1894 data/sample-regression/atom_init.json
e2f8bb910744f2c2f21d968285b6fd4316d795d0f3e7465ed0e3b4f3c92651a1 pre-trained/formation-energy-per-atom.pth.tar
1afe9260a0b7bd01d2a0a752fbac12be5badea6a56e57aeea5877ae8f9a32c57 pre-trained/final-energy-per-atom.pth.tar
d269775b9be0995c046abed3dd6556c281a3eff7b2e1d73cf81b99e2a1d4aa6c pre-trained/band-gap.pth.tar
5ed4ba15b5bd3e04ce6b0eca75f15bb6465557aada4097f11291ea1e7cd48afb pre-trained/efermi.pth.tar
0a3f66b9a0ee6acef11bb852717424a6c3560073239c17bdbea568cc43816dd3 pre-trained/bulk-moduli.pth.tar
34173bc59a0a8f9f74021155b304b74d9e709b1ff241d3f02e83031c9deb216c pre-trained/shear-moduli.pth.tar
8d152338550b49ff6c3790cccdb892ee8bafe513bc49ab21955cdf7807e89513 pre-trained/poisson-ratio.pth.tar
SUMS
echo "CGCNN weights in weights/cgcnn/ ($(ls weights/cgcnn | wc -l) files)"

# ProteinMPNN: the model code and the published checkpoints (MIT, dauparas/ProteinMPNN).
# Fetched rather than vendored so nothing from the upstream repository is redistributed here,
# and pinned by sha256 so a changed upstream file is refused rather than silently loaded.
PM=https://raw.githubusercontent.com/dauparas/ProteinMPNN/main
mkdir -p weights/proteinmpnn/vanilla weights/proteinmpnn/soluble
[ -s weights/proteinmpnn/LICENSE ] || curl -sfL -o weights/proteinmpnn/LICENSE "$PM/LICENSE" || echo "could not fetch the ProteinMPNN licence"
while read -r sum rel; do
  out="weights/proteinmpnn/${rel#*/}"
  case "$rel" in
    vanilla_model_weights/*) out="weights/proteinmpnn/vanilla/$(basename "$rel")" ;;
    soluble_model_weights/*) out="weights/proteinmpnn/soluble/$(basename "$rel")" ;;
    *) out="weights/proteinmpnn/$(basename "$rel")" ;;
  esac
  [ -s "$out" ] || curl -sfL -o "$out" "$PM/$rel" || { echo "could not fetch $rel"; continue; }
  echo "$sum  $out" | sha256sum -c --quiet - || { echo "checksum mismatch for $out; removing"; rm -f "$out"; }
done <<'SUMS'
74c8f9b7553422a7a0bbd705874844ee103c8926c2c96f154a87e0b824071e1b  protein_mpnn_utils.py
c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd  vanilla_model_weights/v_48_020.pt
7af52d090172c230c7f0e9d21e02203f6b3a38b16db58d3c7a3960e0a9a6e31a  soluble_model_weights/v_48_020.pt
SUMS
echo "ProteinMPNN code and weights in weights/proteinmpnn/ ($(find weights/proteinmpnn -name '*.pt' | wc -l) checkpoints)"
