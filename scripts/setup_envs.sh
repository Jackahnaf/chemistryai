#!/usr/bin/env bash
# Create the isolated model environments. Each model's dependency set lives in its own
# virtualenv under envs/, so conflicting requirements cannot break other integrations.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${CHEMISTRYAI_PYTHON:-3.11}
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/  (or adapt this script to python -m venv + pip)"; exit 1; }

# The envs/specs freezes were generated on Linux and contain CUDA wheels that do not exist
# on macOS, so pinned installs are on by default only on Linux. Override with CHEMISTRYAI_PINNED=0/1.
if [ "$(uname -s)" = "Darwin" ]; then PINNED_DEFAULT=0; else PINNED_DEFAULT=1; fi

mkenv () {                       # mkenv <name> <packages...>
  local name=$1; shift
  echo "=== envs/$name"
  uv venv "envs/$name" --python "$PY" -q
  if [ -f "envs/specs/$name.txt" ] && [ "${CHEMISTRYAI_PINNED:-$PINNED_DEFAULT}" = "1" ]; then
    uv pip install --python "envs/$name/bin/python" -r "envs/specs/$name.txt" -q
  else
    uv pip install --python "envs/$name/bin/python" "$@" -q
  fi
}

mkenv chem      rdkit numpy ase tblite
mkenv chgnet    chgnet rdkit
mkenv mace      mace-torch rdkit
mkenv sevenn    sevenn rdkit
mkenv mattersim mattersim rdkit
mkenv matgl     "matgl==2.2.1" rdkit
mkenv ani       torchani ase rdkit
# PySCF 2.10+ has no macOS arm64 wheel, so it would compile from source and fail there.
# 2.9.0 is the newest release with a macOS wheel.
if [ "$(uname -s)" = "Darwin" ]; then mkenv pyscf pyscf==2.9.0 ase rdkit numpy; else mkenv pyscf pyscf ase rdkit numpy; fi
mkenv admet     admet-ai
mkenv rxn       rxnmapper rdkit

# the web application itself
uv venv .venv --python "$PY" -q
uv pip install --python .venv/bin/python fastapi "uvicorn[standard]" pyyaml pydantic pytest httpx -q

bash scripts/fetch_weights.sh || echo "warning: weight download failed; MatGL models will report weights_missing"
echo
echo "Done. Start the server with: .venv/bin/uvicorn chemistryai.api:app --port 8000"
