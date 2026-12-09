# ChemistryAI — Phase 1

A unified, queryable layer over existing computational chemistry and materials models.
Describe a scientific objective in plain language, find the models that can do it, run the
ones that are actually installed, and compare their outputs where that is scientifically valid.

This is a working prototype, not a mockup. On the machine it was built on, **20 of the 37
registered models execute real pretrained weights**, and `scripts/verify_integrations.py`
runs 43 integration checks against them.

```
Discover ──► Registry (37 models, YAML metadata) ──► Runner ──► isolated env per model
   │                   │                                              │
   │                   └── tasks.py: task contracts + comparable fields
   └── natural language or filters                                    └── adapters (shared interface)
```

## What is in it

| | |
|---|---|
| Models registered | **37** |
| Executing real weights here | **20** (`working`) |
| Partially integrated | **4** (`partial` — adapter exists, a dependency or weight download is blocked) |
| Catalog only | **13** (`catalog-only` — metadata plus a real execution pathway) |
| Scientific tasks | 23, in 5 categories |
| Tasks executable here | 14 |

### Models that run (verified in this environment)

**Universal interatomic potentials (crystals and molecules)** — CHGNet 0.3.0, MACE-MP-0
(medium), SevenNet-0, MatterSim v1 (1M), TensorNet (MatPES-PBE).
**Organic potentials** — MACE-OFF23 small and medium, ANI-2x.
**Quantum / semi-empirical reference** — PySCF (HF and DFT with analytic gradients), GFN2-xTB,
GFN1-xTB (via tblite).
**Molecular properties** — ADMET-AI (41 TDC endpoints), ESOL/Delaney solubility, RDKit
descriptor suite, QED, Morgan/ECFP fingerprints and Tanimoto similarity.
**Conformers** — MMFF94 and UFF via RDKit ETKDG.
**Reactions** — RXNMapper (atom mapping).

Each of those performs real work: CHGNet, MACE, SevenNet, MatterSim and TensorNet all return
energies, forces and stresses, do BFGS/FIRE relaxation (with cell relaxation through
`FrechetCellFilter`) and run short Langevin NVT MD; PySCF solves the actual SCF equations.

### Models that do not run here, and why

The blockers are environmental, stated per model in the registry and surfaced in the UI:

* **M3GNet (MP-2021), MEGNet (MP formation energy)** — checkpoints are serialised for the DGL
  backend; DGL publishes no Linux wheel on PyPI and its own wheel index is not reachable from
  this machine. Adapters are written; weights are downloaded.
* **MOFTransformer, AiZynthFinder, ALIGNN** — the packages install, but their weights live on
  figshare/Zenodo, which this machine's egress policy blocks.
* **Orb v3, UMA, EquiformerV2/OMat24, GemNet-OC (OC20), Uni-Mol** — weights are on Hugging Face
  or vendor S3 buckets (UMA is additionally gated), and all of them are unreachable here.
* **Molecular Transformer, Yield-BERT, ASKCOS, Zeo++, RASPA2, CGCNN, Chemprop** — legacy
  dependency stacks, multi-container services, compiled codes, or training frameworks with no
  general pretrained checkpoint.

Nothing in that list is faked. A `catalog-only` or `partial` model refuses to run and says why:

```json
{"ok": false, "error": {"kind": "not_executable",
 "message": "'Orb v3' is registered as catalog-only: ... the checkpoints are served from an
             Orbital Materials S3 bucket that this deployment's egress policy blocks ..."}}
```

## Scientific-credibility rules the code enforces

1. **No invented numbers.** The registry validator rejects any benchmark without a `source`
   URL and an `evidence` class: `paper-reported`, `leaderboard`, `chemistryai-verified`, or
   `unverified-claim`. Models with no verified number say so instead of carrying a plausible one.
2. **No invented outputs.** An adapter either produces the model's real output or raises; there
   is no fallback path that synthesises a result. `tests/test_execution.py` asserts that
   `partial` and `catalog-only` models refuse to run.
3. **Comparison requires compatible context.** Every task declares which output fields are
   comparable and what must match first (`requires_same`: geometry, DFT reference, gas,
   pressure, temperature, seed …). If two runs disagree on any of it, the field is reported as
   **not comparable**, with the reason. Absolute energies from different potentials are never
   compared; relaxed volumes and forces on the same geometry are.
4. **Agreement is not accuracy.** Every comparison carries that statement, plus a note when the
   models were trained against different levels of theory.
5. **Provenance on every run.** Each result records the model version, the installed package
   versions, timing, and the warnings the adapter attached (for example that the ESOL
   re-implementation substitutes RDKit's Crippen logP for the paper's Daylight clogP).

## Install and run

Requirements: Linux or macOS, Python 3.11, [uv](https://docs.astral.sh/uv/), ~8 GB of disk for
the model environments, no GPU needed.

```bash
git clone <this repo> && cd chemistryai
bash scripts/setup_envs.sh          # 10 isolated model envs + the app venv + weights (~10 min)
.venv/bin/uvicorn chemistryai.api:app --port 8000
# open http://localhost:8000
```

`scripts/setup_envs.sh` installs from the pinned freezes in `envs/specs/` by default; set
`CHEMISTRYAI_PINNED=0` to resolve fresh versions instead. Weights that are not bundled in a
wheel are fetched by `scripts/fetch_weights.sh` (MatGL) or downloaded by the library on first
use (MACE, ANI-2x).

Verify the installation:

```bash
.venv/bin/python scripts/verify_integrations.py   # runs every working integration, writes registry/verification/report.json
.venv/bin/python -m pytest tests/ -q              # registry integrity, execution, discovery, API
```

## Using it

### Natural language

```bash
curl -s localhost:8000/api/query -H 'content-type: application/json' \
  -d '{"query":"I have a SMILES string and want to predict molecular solubility."}' | jq
```

The query is parsed into a structured intent (task, chemical domain, input type) with the
evidence for each match, then scored against the registry. Every recommendation states why it
matched, what it needs as input, what it returns, its sourced benchmarks, its limitations, and
whether it is executable here. Try: *"predict the formation energy of a metal oxide"*,
*"adsorption properties of MOFs"*, *"calculate the energy and forces of a crystal structure"*,
*"atom-map this reaction"*.

### Filters

`GET /api/models?task=atomistic.relax&status=working&input_type=CIF&domain=batteries&license_type=MIT`
— filter by scientific task, category, integration status, input format, output type, chemical
domain, licence and free text. The same filters drive the Browse tab.

### Run a model

```bash
curl -s localhost:8000/api/run -H 'content-type: application/json' -d '{
  "model_id":"chgnet-0.3.0","task":"atomistic.relax",
  "inputs":{"structure":"<CIF text>","format":"cif"},
  "params":{"fmax":0.05,"relax_cell":true}}' | jq
```

Inputs accepted: SMILES, CIF, XYZ/extXYZ, POSCAR, PDB, reaction SMILES. SMILES given to an
atomistic model is embedded in 3D with RDKit ETKDG + MMFF, which the result discloses.

### Compare models

```bash
curl -s localhost:8000/api/compare -H 'content-type: application/json' -d '{
  "model_ids":["chgnet-0.3.0","mace-mp-0-medium","sevennet-0","mattersim-v1-1m"],
  "task":"atomistic.relax",
  "inputs":{"structure":"<CIF text>","format":"cif"},
  "params":{"fmax":0.05,"relax_cell":true}}' | jq '.fields'
```

Returns per-field values, the spread, and for each field whether the comparison is valid. A
realistic example: four MPtrj-trained potentials and one MatPES-trained potential relaxing the
same NaCl cell agree on volume to within rounding, except TensorNet-MatPES, which ends 42%
larger — the kind of disagreement the tool exists to surface, and which its notes correctly
attribute to a different training reference rather than to one model being "wrong".

## Architecture

```
chemistryai/
  tasks.py        task taxonomy: input schema, output meaning, comparable fields + requires_same
  registry.py     YAML loader + validator (refuses unsourced benchmarks, dishonest status)
  runner.py       persistent worker pool, one process per isolated environment, timeouts
  discovery.py    natural-language intent parsing and scored recommendation
  comparison.py   compatibility checking and spread statistics
  api.py          FastAPI endpoints + static UI
adapters/         model adapters; stdlib-only at import time, heavy imports lazy
  base.py         Adapter interface, version reporting, error kinds
  structures.py   input parsing/conversion/validation (CIF, XYZ, POSCAR, PDB, SMILES→3D)
  atomistic.py    one ASE-calculator adapter reused by 8 potentials + MatGL property models
  molecular.py    RDKit/ADMET adapters
  quantum.py      PySCF
  reactions.py    RXNMapper
  worker.py       JSON-line protocol, stdout protected from library chatter
registry/models/  37 YAML model records
registry/verification/report.json   integration checks measured on this machine
envs/specs/       pinned dependency freezes per environment
web/              single-page UI (no build step, no framework)
```

**Why a worker per environment.** CHGNet, MatterSim, matgl and ADMET-AI want mutually
incompatible pins. Each lives in its own virtualenv under `envs/`; the runner starts one
long-lived child process per environment, communicating over newline-delimited JSON, so model
weights load once and stay warm. A crash or timeout kills only that worker. Adding a model with
a hostile dependency set costs one more environment, not a dependency negotiation.

**Why task-specific adapters under a shared interface.** Forcing retrosynthesis and stress
tensors into one output schema would destroy the meaning of both. Instead a task defines the
contract and the comparable fields; an adapter implements `task_<id>` methods and returns
`{"value": …, "unit": …}` with definitions attached.

See `scripts/add_model.md` for adding a model or a task — the application does not change.

## Known gaps (Phase 2 candidates)

* No model executable here for formation energy, gas adsorption, retrosynthesis, forward
  prediction, yield or conditions — all blocked by weight hosting rather than by design. On a
  machine with Hugging Face and figshare access, ALIGNN, MOFTransformer, AiZynthFinder, Orb and
  UMA are each a short step from `working`.
* No GPU: large models and real MD timescales are out of reach, and MD here is capped per model.
* No persistent run store, job queue or authentication; runs are synchronous and in-memory.
* Natural-language parsing is a deterministic lexicon, not an LLM. It is auditable and offline,
  but it will miss unusual phrasings; the filters are the fallback.
* `chemistryai-verified` evidence currently covers integration and timing, not accuracy. Running
  a real accuracy benchmark (for example a Matbench Discovery subset) is the natural next step.
