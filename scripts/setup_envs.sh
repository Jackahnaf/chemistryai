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

build_env () {                   # build_env <name> <packages...>
  local name=$1; shift
  echo "=== envs/$name"
  uv venv "envs/$name" --python "${ENV_PY:-$PY}" -q
  if [ -f "envs/specs/$name.txt" ] && [ "${CHEMISTRYAI_PINNED:-$PINNED_DEFAULT}" = "1" ]; then
    uv pip install --python "envs/$name/bin/python" -r "envs/specs/$name.txt" -q
  else
    uv pip install --python "envs/$name/bin/python" "$@" -q
  fi
}
# A model environment that fails to build must not stop the rest of the setup: the
# models that need it report it as unavailable, and everything else still works.
FAILED_ENVS=""
mkenv () {                       # mkenv <name> <packages...>   (CHEMISTRYAI_ENV_PYTHON overrides the version)
  local name=$1
  if ! build_env "$@"; then
    FAILED_ENVS="$FAILED_ENVS $name"
    echo "warning: envs/$name did not build; its models will report the environment as unavailable"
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
# Phase 2 repairs
ENV_PY=3.12 mkenv orb orb-models ase rdkit          # orb-models needs Python >= 3.12
mkenv zeo       pyzeo ase rdkit numpy
mkenv raspa     RASPA2 ase numpy                    # compiles RASPA2's C code from the PyPI sdist (~2 min)
# M3GNet / MEGNet checkpoints are DGL-serialised: DGL 2.1.0 is the last release with Linux wheels on PyPI,
# and it needs torch 2.2.x (graphbolt ships per-torch libraries up to 2.2.1) and matgl 1.1.x.
mkenv matgldgl  "matgl==1.1.3" "dgl==2.1.0" "torch==2.2.1" "torchdata==0.7.1" "ase==3.23.0" "numpy<2" "pandas<2.3" "pymatgen<2025" pydantic rdkit

# Phase 3: physics and biology.
# Three environments, not one per model: the pure-Python scientific stacks share 'physics' and
# 'bio', and everything that needs PyTorch shares 'torchsci', so torch is installed once for the
# PINN, the neural operator and ProteinMPNN rather than three times.
mkenv physics   scikit-fem fipy qutip rebound astropy numpy scipy meshio
mkenv bio       biopython scikit-image libroadrunner scanpy igraph leidenalg imageio pooch numpy scipy
mkenv torchsci  deepxde torch numpy scipy

# the web application itself
uv venv .venv --python "$PY" -q
uv pip install --python .venv/bin/python fastapi "uvicorn[standard]" pyyaml pydantic pytest httpx python-multipart ase numpy anthropic -q   # ase/numpy only for scripts/audit_models.py

bash scripts/fetch_weights.sh || echo "warning: weight download failed; MatGL models will report weights_missing"
echo
if [ -n "$FAILED_ENVS" ]; then
  echo "Built with warnings. These model environments failed:$FAILED_ENVS"
  echo "Their models stay listed but will not run here until the environment builds (see the errors above)."
fi
echo "Done. Start the server with: .venv/bin/uvicorn chemistryai.api:app --port 8000"
