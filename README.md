# ChemistryAI

**A verified computational chemistry workspace. Describe a calculation in plain language, and it runs the real model.**

ChemistryAI turns a research question into an executed calculation. You describe what you want, or attach a structure file. It finds the verified model for that task, asks for anything missing, runs the model in its own isolated environment, and reports the numbers with their units, the exact model version and the model's stated limitations.

It is built on a rule most AI demos skip: a result is only shown if a model actually produced it, and every model has to pass an independent audit before it is listed.

![A relaxation of silicon: labelled values, a rotatable 3D structure and the model's declared limitations](docs/screenshots/result.png)

## Why it's built this way

- **Every model is audited by execution, not by its documentation.** `scripts/audit_models.py` runs each model on real inputs and checks it for:
  - accepting each declared input format, with the same energy from CIF and POSCAR;
  - producing valid output of the right shape, with finite values and correct units;
  - responding to a different input with different numbers, and giving the same answer twice;
  - forces that match the finite-difference derivative of the energy, which shows a real network produced them;
  - physical sanity against cited references, such as silicon's lattice constant, water's O–H bond length, and MOF surface areas;
  - refusing bad input with a clear error rather than a crash or a made-up number.

  Current result: **27 registry entries, 214 checks, 214 passing.** The full output, with each check's observed value and its reference, is in `registry/verification/audit.json` and the Audit view.
- **Failures are failures.** A model that can't run is marked unavailable, not replaced silently. When a question has no verified model, the app says which part is missing and what the closest available calculation is.
- **The language model never picks a model from memory and never runs code.** If an API key is configured, Claude plans over the verified registry and writes prose about numbers the models produced. It can only cite values that a run returned. Without a key, the same workflow runs on a deterministic planner.
- **Scientific context is part of the result.** Each task declares what makes two results comparable, such as the geometry and the reference DFT settings. The comparison view refuses to compare values that were computed under different conditions.

## What it can do today

| Area | Verified capabilities |
| --- | --- |
| Crystals and materials | Formation energy (M3GNet, MEGNet, CGCNN), energies and forces (CHGNet, MACE-MP-0, SevenNet-0, MatterSim, TensorNet, Orb v3), relaxation with cell optimisation, property prediction (band gap, moduli and more with CGCNN), magnetic moments |
| Porous materials | Pore geometry and surface area (Zeo++), CO2 and other gas adsorption by grand-canonical Monte Carlo (RASPA2, TraPPE force field), defect generation by linker removal |
| Molecules | Energies and forces (ANI-2x, MACE-OFF23, GFN1/GFN2-xTB, PySCF DFT), molecular dynamics, conformers, MMFF94 and UFF optimisation |
| Molecular properties | Solubility (ESOL), drug-likeness (QED), ADMET and toxicity profiles (ADMET-AI), RDKit descriptors, Morgan fingerprints |
| Reactions | Atom mapping (RXNMapper) |

The conversational workspace also handles multi-step work. For example, it can remove a linker from a MOF and then compute the pore descriptors of the resulting structure. It reports each step, including the one that failed.

## Quick start

Requirements: macOS or Linux, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Jackahnaf/chemistryai.git
cd chemistryai
bash scripts/setup_envs.sh          # builds one isolated environment per model family (takes a while)
export ANTHROPIC_API_KEY=...        # optional; see Configuration
.venv/bin/uvicorn chemistryai.api:app --port 8000
```

Open http://localhost:8000. Try the examples in `examples/`:

- Upload `NaCl.cif` and ask for its formation energy.
- Upload `IRMOF-1.cif` and ask how much CO2 it adsorbs at 298 K and 1 bar.
- Upload `IRMOF-1.cif` and ask for its pore descriptors.

`setup_envs.sh` ends by listing any environment that failed to build. Those models stay listed as unavailable. On macOS, the RASPA2 environment does not build, because its C code assumes Linux. Adsorption is therefore Linux-only until that is fixed.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | unset | Turns on Claude-based planning and written interpretation. Create a key at console.anthropic.com. Without it, the deterministic planner runs. |
| `CHEMISTRYAI_LLM_MODEL` | `claude-opus-5-5` | Model for planning and interpretation. |
| `CHEMISTRYAI_LLM_EFFORT` | `medium` | Reasoning effort for those calls. |
| `CHEMISTRYAI_SESSIONS` | `var/sessions` | Where chat sessions and uploads are stored. |
| `CHEMISTRYAI_TIMEOUT` | `600` | Seconds before a model call is stopped and its worker restarted. |
| `CHEMISTRYAI_PINNED` | `1` on Linux, `0` on macOS | Install exact package versions from `envs/specs/`. |

## Architecture

```
request ──► intent (ontology + optional Claude)
        ──► retrieval (verified models for that task only)
        ──► planning, clarification, confirmation for expensive runs
        ──► execution (one isolated worker per model environment)
        ──► interpretation (units, warnings, limitations; prose only from recorded values)
```

- **Registry.** `registry/models/*.yaml` holds 27 entries. Each has sourced benchmarks, stated limitations, a licence with its source, an input scope and an audit verdict. The validator refuses a record that overclaims.
- **Ontology.** `registry/ontology.yaml` maps 39 scientific concepts onto tasks, with a role for each: direct, partial or supporting. It also records where no model exists, so discovery can say so.
- **Execution.** Each model family has its own virtual environment under `envs/`, and each runs as a persistent worker over a line-delimited JSON protocol. A crash or timeout kills only that worker.
- **Agent.** `chemistryai/agent.py` holds the session logic. Adding a model requires only a registry entry and an adapter. The agent never names a model.

More detail is in `docs/ARCHITECTURE.md`.

## Model status

- **Retained (19 models, 1 tool):** CHGNet, MACE-MP-0, MACE-OFF23 (small and medium), SevenNet-0, MatterSim, TensorNet-MatPES, ANI-2x, GFN1-xTB, GFN2-xTB, PySCF, ADMET-AI, ESOL, RDKit descriptors, RDKit QED, Morgan fingerprints, MMFF94, UFF, RXNMapper, and the RDKit depiction tool.
- **Repaired (6):** Orb v3, M3GNet, MEGNet, CGCNN, Zeo++ and RASPA2. Each was unavailable or partial in Phase 1 because of a dependency, weight-download or build problem, and each now runs with real pretrained weights. CGCNN uses the vendored MIT network with the published checkpoints.
- **Added (1 tool):** ChemistryAI structure tools for inspection, supercell generation and missing-linker defects. These are deterministic, with no pretrained weights, and they state their heuristics.
- **Removed (4):** molecular-transformer, rxn-yields-bert, askcos and chemprop. None produced reliable output in this deployment.
- **Parked (7):** published models that can't run in this sandbox, because their weights are hosted on services it can't reach. They are in `registry/pending/`, so discovery can say they exist without offering them for a calculation.

## Known limitations

- The app is for exploration and screening. Its outputs are model predictions, not measurements, and they carry the limits in each model's record.
- Nothing is reported as an uncertainty unless the model provides one.
- Some models have hard constraints. CHGNet and MatterSim need a periodic crystal, and each model refuses structures above its atom limit.
- **Not yet verified:** the Claude-based planning path has not been run with a live key. The workspace has been checked in a real browser, but the registry and audit views have only been checked through their API responses.
- On macOS, the RASPA2 adsorption model does not build.

## Development

```bash
.venv/bin/pytest tests                              # 146 tests
.venv/bin/python scripts/verify_integrations.py     # integration checks
.venv/bin/python scripts/audit_models.py            # full audit (several minutes)
```

To add a model, follow `scripts/add_model.md`. Every new model needs sourced benchmarks, stated limitations, a passing audit and an input scope.

## Licence and citations

The code in this repository is for research use. Each model keeps its own licence, recorded in its registry entry. The vendored CGCNN network is MIT-licensed (`adapters/vendor/cgcnn/LICENSE`). 3Dmol.js and uPlot are MIT-licensed and live in `web/vendor/`. If you publish results from a model, cite the papers listed in its record.
