# SciCore

**A verified computational science workspace. Describe a calculation in plain language, and it runs the real model — in chemistry, physics or biology.**

SciCore turns a research question into an executed calculation. You describe what you want, or attach a structure, a mesh, a sequence or a dataset. It finds the verified model for that task, asks for anything missing, runs the model in its own isolated environment, and reports the numbers with their units, the exact model version and the model's stated limitations.

It is built on a rule most AI demos skip: a result is only shown if a model actually produced it, and every model has to pass an independent audit before it is listed. Nobody using it installs a dependency, clones a repository, downloads weights, configures CUDA or writes an execution script.

![A relaxation of silicon: labelled values, a rotatable 3D structure and the model's declared limitations](docs/screenshots/result.png)

## Why it's built this way

- **Every model is audited by execution, not by its documentation.** `scripts/audit_models.py` runs each chemistry model on real inputs and checks it for:
  - accepting each declared input format, with the same energy from CIF and POSCAR;
  - producing valid output of the right shape, with finite values and correct units;
  - responding to a different input with different numbers, and giving the same answer twice;
  - forces that match the finite-difference derivative of the energy, which shows a real network produced them;
  - physical sanity against cited references, such as silicon's lattice constant, water's O–H bond length, and MOF surface areas;
  - refusing bad input with a clear error rather than a crash or a made-up number.

  Current result: **27 chemistry entries, 214 checks, 214 passing.** The full output, with each check's observed value and its reference, is in `registry/verification/audit.json` and the Audit view. The physics and biology models are checked the same way, against closed-form answers, in `tests/test_physics.py` and `tests/test_biology.py`: a waveguide cutoff against its analytic value, diffusion against the complementary error function, an N-body energy drift against the integrator's published behaviour, a helix's radius of gyration against the geometry it was generated with, an enzyme model against its analytic decay.
- **Failures are failures.** A model that can't run is marked unavailable, not replaced silently. When a question has no verified model, the app says which part is missing and what the closest available calculation is.
- **A catalogue entry is never dressed up as a working one.** Models that need hardware, restricted weights or hosts this deployment cannot reach live in `registry/pending/` and cannot be loaded by the runner at all. Discovery still names them, marked as published-but-unavailable, so the gap is visible.
- **The language model never picks a model from memory and never runs code.** If an API key is configured, Claude plans over the verified registry and writes prose about numbers the models produced. It can only cite values that a run returned. Without a key, the same workflow runs on a deterministic planner.
- **Scientific context is part of the result.** Each task declares what makes two results comparable, such as the geometry, the mesh, the reference DFT settings, or the sampling temperature. The comparison view refuses to compare values that were computed under different conditions.

## What it can do today

41 models and tools execute here, across 36 tasks. Disciplines are derived from the tasks a model serves, not declared by its record.

### Chemistry — 27 models, 26 tasks

| Area | Verified capabilities |
| --- | --- |
| Crystals and materials | Formation energy (M3GNet, MEGNet, CGCNN), energies and forces (CHGNet, MACE-MP-0, SevenNet-0, MatterSim, TensorNet, Orb v3), relaxation with cell optimisation, property prediction (band gap, moduli and more with CGCNN), magnetic moments |
| Porous materials | Pore geometry and surface area (Zeo++), CO2 and other gas adsorption by grand-canonical Monte Carlo (RASPA2, TraPPE force field), defect generation by linker removal |
| Molecules | Energies and forces (ANI-2x, MACE-OFF23, GFN1/GFN2-xTB, PySCF DFT), molecular dynamics, conformers, MMFF94 and UFF optimisation |
| Molecular properties | Solubility (ESOL), drug-likeness (QED), ADMET and toxicity profiles (ADMET-AI), RDKit descriptors, Morgan fingerprints |
| Reactions | Atom mapping (RXNMapper) |

### Physics — 7 models, 8 tasks

| Area | Verified capabilities |
| --- | --- |
| PDEs and finite elements | Poisson, Laplace, Helmholtz and steady heat on built-in or uploaded meshes, with the analytic solution reported alongside where one exists (scikit-fem); linear-elastic static stress and displacement |
| Electromagnetism | Waveguide cutoff frequencies and mode fields for rectangular and circular guides, against the analytic cutoffs (scikit-fem) |
| Transport and CFD | Finite-volume diffusion, convection-diffusion and Burgers' equation, with cell Péclet, Courant and Fourier numbers reported (FiPy) |
| Quantum dynamics | Driven and damped qubits, Jaynes-Cummings, transverse-field Ising ground states (QuTiP) |
| Astrophysics | N-body integration of built-in systems with the integrator's energy drift reported — IAS15 at 1e-16 against WHFast at 1e-6 is the comparison the registry exists to make (REBOUND); FLRW cosmological distances and ages (Astropy) |
| SciML | Physics-informed neural networks that train from scratch per run and report their own L2 error against the analytic solution, and a DeepONet operator-learning demonstration on locally generated data (DeepXDE on PyTorch) |

### Biology — 7 models, 11 tasks

| Area | Verified capabilities |
| --- | --- |
| Sequences | GC content, melting temperature, open reading frames, molecular weight, isoelectric point, GRAVY and instability index; pairwise alignment with a choice of substitution matrix (Biopython) |
| Structures | Radius of gyration, end-to-end distance, residue contacts, relative contact order, torsion-based secondary-structure fractions, B-factor statistics (Biopython) |
| Protein design | Fixed-backbone sequence design with the published ProteinMPNN checkpoints, vanilla and soluble, which are directly comparable on one backbone |
| Systems biology | Integration of uploaded SBML or built-in Michaelis-Menten, Lotka-Volterra and repressilator models, with the steady state where one exists (libRoadRunner) |
| Imaging | Nuclei and cell segmentation by Otsu thresholding with optional watershed splitting, with per-object morphometry and an overlay image (scikit-image) |
| Transcriptomics | A single-cell RNA-seq pipeline from a counts matrix — filtering, normalisation, HVG selection, PCA, neighbours, Leiden clustering and Wilcoxon marker genes (Scanpy) |

The conversational workspace also handles multi-step work. For example, it can remove a linker from a MOF and then compute the pore descriptors of the resulting structure. It reports each step, including the one that failed.

### Workflows: several models as one piece of work

The **Workflows** page connects models so that one step's output becomes the next step's input, with no file shuffling and no code. Steps that do not depend on each other run together; a step runs once everything it reads has succeeded.

A connection is only offered where it is scientifically defensible, and that is decided on the data, not on a file extension. A relaxed geometry may feed a supercell construction, and the unit cell is still checked when the value actually arrives. A conformer from a SMILES may not, because it is never periodic. Coordinates are never turned back into a SMILES, and a SMILES is never silently embedded into a structure: the page says why and points at the conformer-generation step that does that work properly, with a model, a version and a seed on record. Every value is validated before it is used, what was done to it is written next to the step that received it, and the run record (`workflow.json`) holds every model, version, package version, input and hand-over, so the whole thing can be submitted again and reproduced.

![A workflow running: each step with its model, the value it was handed and what was done to it, and its own results](docs/screenshots/workflow.png)

Three workflows ship with the deployment, one per discipline, and all three execute here:

| Workflow | What it does |
| --- | --- |
| **Molecule from SMILES to relaxed geometry** | MMFF94 conformer → GFN2-xTB single point *and* GFN2-xTB relaxation from that same conformer → structure inspection of the relaxed geometry. RDKit descriptors read the SMILES on their own branch. |
| **One mesh, heat and stress** | Steady heat conduction on an L-shaped domain, which publishes the mesh it solved on → plane-stress elasticity for steel *and* for aluminium on that very same mesh, so the two fields are comparable. |
| **Redesign a backbone and check the designs** | Backbone analysis *and* ProteinMPNN redesign of the same structure → sequence analysis of the best design, and an alignment of that design against the sequence it replaced. |

When a step fails, the steps below it are not run and say so rather than guessing. Running the workflow again keeps every step that already succeeded and is still configured the same way, so only the broken part is recomputed.

### Benchmarks: comparing models where the comparison means something

Two models can only be compared when they answer the same question. SciCore offers a comparison only between models that execute the *same task*, which is the same judgement the workflow builder uses, so a formation-energy model and a band-gap model are never ranked against each other because both happen to read a crystal.

A benchmark is a task, a set of cases, and a reference whose origin is stated on the page. Four kinds of reference exist and they are not treated alike:

| Reference | What it is | Example here |
| --- | --- | --- |
| `closed_form` | The exact solution of the equation, evaluated by the solvers themselves and only used when they agree on it | The Poisson and steady-heat problems |
| `measured` | A value measured in a laboratory and quoted from the literature with its citation | Diatomic bond lengths from Huber & Herzberg via NIST CCCBDB; the WR-90 waveguide cutoffs |
| `constructed` | A value built into the input on purpose, so the right answer is known by construction | An ideal helix generated at φ = −57°, ψ = −47°; a sequence with two planted reading frames |
| `none` | There is no ground truth, so no accuracy is reported and the benchmark must say why | Two ProteinMPNN checkpoints redesigning the same backbone |

Metrics come in three families that are never mixed: **accuracy** against a reference that comes from outside the comparison, **difference** between two models' predictions, and **runtime**. A difference is not evidence that either model is right, agreement is not accuracy, and there is no overall score and no ranking anywhere in the product. Errors are summarised per unit, never averaged across units, so ångström and degrees are never added together.

Six benchmarks ship, and every one of them executes here:

| Benchmark | Models compared | Reference |
| --- | --- | --- |
| **Elliptic PDE against the exact solution** | scikit-fem, DeepXDE PINN | closed form |
| **WR-90 waveguide cutoff frequencies** | scikit-fem | measured, Pozar ch. 3 |
| **Diatomic and water geometry** | 12 models that relax a structure | measured, NIST CCCBDB |
| **Backbone dihedrals of an ideal helix** | Biopython | constructed |
| **Open reading frames in a planted sequence** | Biopython | constructed |
| **Two ProteinMPNN checkpoints on one backbone** | ProteinMPNN vanilla, soluble | none, by design |

Before any number is shown the comparison checks that every model actually received the same input, by checksum, after the same normalisation. Where models expose different knobs — a network's training budget against a mesh's refinement — the settings each one used are recorded and the difference is shown as a note, because it is the same problem solved two ways.

When a comparison finishes, **Use one of these models in a workflow** opens the workflow builder with that model and its task already filled in, which is how the two features meet.

![The comparison page](docs/screenshots/benchmark.png)

### Provenance: every run writes down what it was

Nothing has to be switched on. When any execution finishes — one model, a comparison, or a workflow — two files appear beside its results: `provenance.json`, a versioned manifest, and `reproducibility.md`, the same record written for a person to read and keep beside a paper.

What is recorded is read from the run itself, never assumed: the model with its version, its adapter and that adapter's configuration, the checkpoint identified by a sha256 of the bytes on disk (and whether they match what the model record declares), a sha256 of every input, the parameters, what input preparation did, what each workflow hand-over did, the package versions the run reported, the machine, and the timestamps and status. Anything that cannot be read is recorded as unavailable with the reason — the accelerator field says this deployment is CPU-only rather than inventing a GPU. No credential, token or environment-variable value is ever written; settings are recorded by name.

### One click to run it again

Every finished execution has a **Reproduce this run** button. Before anything starts, the server checks what the record needs against what is here now and says which of three situations it is in:

- Everything matches, so it runs again as recorded.
- Something changed that does not change what runs — a package was updated, the hardware is different. The differences are listed, you confirm them, and they are recorded with the new run.
- The model is gone, its version changed, its adapter or configuration changed, or the checkpoint on disk is not the one that was used. The run is refused with the reason. **Nothing is ever substituted**: a different version is a different model.

The new run is linked to the one it reproduces, and when it finishes its outputs are compared with the original field by field. Only then does anything claim identity, and the claim is the result of that comparison. Where results differ, the difference is measured rather than merely announced — a last digit moving because threaded arithmetic reordered itself is reported as exactly that, and is still not called reproducible.

![Reproducing a run](docs/screenshots/reproduce.png)

## What a researcher does

Open the website, pick a discipline, and either describe the goal ("which residues contact each other in my protein?") or choose a task. The page lists the models that do it, says in plain language what each needs and what to keep in mind, and shows whether it is ready on this server. Paste or upload your file; the page tells you what it recognised ("PDB structure, 80 atoms, chain A") or what is wrong, before anything runs. Press **Run**. You see the job queued, then running, then finished, and you can download the results (`summary.txt`, CSV tables, the structure as CIF or PDB, images, FASTA) or come back to them for two weeks. Tick several models to run them side by side and compare. A model that cannot run on the server has no Run button; the page says why and which model can do the job instead.

Nothing is installed on the researcher's machine. The administrator prepares the server once with `scripts/provision.py`.

## Quick start

Requirements: macOS or Linux, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Jackahnaf/chemistryai.git
cd chemistryai
bash scripts/setup_envs.sh          # builds one isolated environment per model family (takes a while)
bash scripts/fetch_weights.sh       # fetches the checkpoints that are not bundled, each sha256-pinned
.venv/bin/python scripts/provision.py --warm   # report readiness; do first-use weight downloads now, not on a researcher's first run
export ANTHROPIC_API_KEY=...        # optional; see Configuration
.venv/bin/uvicorn chemistryai.api:app --port 8000
```

Open http://localhost:8000, pick a discipline, and try the examples in `examples/`:

- Upload `NaCl.cif` and ask for its formation energy.
- Upload `IRMOF-1.cif` and ask how much CO2 it adsorbs at 298 K and 1 bar.
- Solve the Poisson equation on the unit square with both the finite-element solver and the PINN, and compare their errors.
- Upload `example_orf.fasta` and ask for its open reading frames.
- Upload `ideal_helix_20.pdb` and design sequences for it with both ProteinMPNN checkpoints.
- Open **Workflows** and run any of the three shipped workflows, or build your own from the steps the page offers.

`setup_envs.sh` ends by listing any environment that failed to build. Those models stay listed as unavailable. On macOS, the RASPA2 environment does not build, because its C code assumes Linux. Adsorption is therefore Linux-only until that is fixed.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | unset | Turns on Claude-based planning and written interpretation. Create a key at console.anthropic.com. Without it, the deterministic planner runs. |
| `CHEMISTRYAI_LLM_MODEL` | `claude-opus-5-5` | Model for planning and interpretation. |
| `CHEMISTRYAI_LLM_EFFORT` | `medium` | Reasoning effort for those calls. |
| `CHEMISTRYAI_SESSIONS` | `var/sessions` | Where chat sessions and uploads are stored. |
| `CHEMISTRYAI_TIMEOUT` | `600` | Seconds before a model call is stopped and its worker restarted. |
| `CHEMISTRYAI_MAX_JOBS` / `CHEMISTRYAI_MAX_QUEUE` | `4` / `32` | Jobs that run at once, and jobs allowed to wait before the server answers "busy". |
| `CHEMISTRYAI_MAX_MEMORY_GB` | unset | Optional address-space ceiling per model worker, for servers shared between researchers. |
| `CHEMISTRYAI_CACHE` | `var/cache` | Where model libraries keep weights they download on first use. Mount it as a volume to survive redeploys. |
| `CHEMISTRYAI_JOBS` / `CHEMISTRYAI_JOB_TTL_DAYS` | `var/jobs` / `14` | Where job results and their files are kept, and for how long. |
| `CHEMISTRYAI_BACKEND` | `local` | Compute backend. Only `local` exists; see `docs/ARCHITECTURE.md` for the contract a cluster backend would meet. |
| `CHEMISTRYAI_PINNED` | `1` on Linux, `0` on macOS | Install exact package versions from `envs/specs/`. |

## Architecture

```
request ──► intent (ontology + optional Claude)
        ──► retrieval (verified models for that task only)
        ──► planning, clarification, confirmation for expensive runs
        ──► execution (one isolated worker per model environment)
        ──► interpretation (units, warnings, limitations; prose only from recorded values)
```

- **Registry.** `registry/models/*.yaml` holds 41 entries across the three disciplines. Each has sourced benchmarks, stated limitations, a licence with its source, an input scope and an integration status. The validator refuses a record that overclaims, including one that declares a discipline it does not serve.
- **Ontology.** `registry/ontology.yaml` maps 60 scientific concepts onto tasks, with a role for each: direct, partial or supporting. It also records where no model exists, so discovery can say so.
- **Execution.** Each model family has its own virtual environment under `envs/`, and each runs as a persistent worker over a line-delimited JSON protocol. A crash or timeout kills only that worker. PyTorch is installed once, in a shared `torchsci` environment, for the PINN, DeepONet and ProteinMPNN models.
- **Workflows.** `chemistryai/dataflow.py` holds the whole judgement about what one model may hand to another: the kinds of scientific data, which value each task publishes and where, what each input field demands of the data, the conversions that are allowed with the reason each is valid, and the ones that are refused with the reason and what to do instead. `chemistryai/workflows.py` holds the definition, its validation and the dependency order; execution reuses the existing job manager, so a workflow is queued, persisted, resumable and downloadable like any other run.
- **Benchmarks.** `chemistryai/metrics.py` holds the metrics with their families, units and the conditions under which each is meaningful; `chemistryai/benchmarks.py` holds the datasets, which models may be compared (the registry's own answer for that task), how a quantity is read out of a result and where each reference comes from. A comparison is turned into a workflow of independent steps and executed by the same job manager, so it inherits parallelism, persistence, per-step status, downloads and rerun.
- **Provenance.** `chemistryai/provenance.py` builds the manifest and the readable report from a finished job, works out what stands between a record and running it again, and compares two runs' outputs. The job manager writes both files for every execution; reproduction is an ordinary submission with a lineage block, so it inherits the queue, persistence and downloads.
- **Agent.** `chemistryai/agent.py` holds the session logic. Adding a model requires only a registry entry and an adapter. The agent never names a model.

More detail is in `docs/ARCHITECTURE.md`.

## Model status

- **Executing (39 models, 2 tools).** Chemistry: CHGNet, MACE-MP-0, MACE-OFF23 (small and medium), SevenNet-0, MatterSim, TensorNet-MatPES, ANI-2x, GFN1-xTB, GFN2-xTB, PySCF, ADMET-AI, ESOL, RDKit descriptors, RDKit QED, Morgan fingerprints, MMFF94, UFF, RXNMapper, Orb v3, M3GNet, MEGNet, CGCNN, Zeo++, RASPA2, and the RDKit depiction and structure tools. Physics: scikit-fem, FiPy, QuTiP, REBOUND, Astropy, DeepXDE PINN, DeepXDE DeepONet. Biology: Biopython sequences and structures, ProteinMPNN vanilla and soluble, libRoadRunner, scikit-image segmentation, Scanpy.
- **Parked (19).** Published models that can't run in this deployment, in `registry/pending/`, each with the specific reason: AlphaFold 2 and 3, ESMFold, ESM-2, Cellpose, scVI, AutoDock Vina and DeepPurpose in biology; OpenFOAM, FEniCSx, NVIDIA PhysicsNeMo and the Fourier neural operator in physics; and seven chemistry models whose weights are hosted on services this deployment cannot reach. Discovery names them so a researcher learns the model exists rather than that the task does not.
- **Tasks with no executable model (9 of 45).** In biology: protein structure prediction, protein embeddings, molecular docking and drug-target interaction. In chemistry: forward reaction prediction, retrosynthesis, yield prediction, condition prediction and catalysis. Every physics task has an executable model. Each uncovered task is still declared, most have parked models naming them, and the app says which part is missing instead of returning a guess.

## Known limitations

SciCore is built for exploration and screening, not for replacing measurement, so every output carries the limits in its model's record. Specifically:

- The PINN and DeepONet models train from scratch on each run. They are a demonstration of the method and its convergence, not pretrained operators.
- The protein design scores are the model's own likelihood, not a measured stability, and a designed sequence has not been shown to fold.
- Secondary structure is assigned from backbone torsions, not from hydrogen bonding as DSSP does.
- The Claude planning path has not yet been run with a live API key, and the RASPA2 adsorption model does not build on macOS.
- The benchmark reference values that come from the literature are quoted with their citation, not re-measured here. Where a reference is a closed form, it is the one the solvers evaluate themselves, and it is used only when every model in the comparison agrees on it.
- The benchmarks are deliberately small: a handful of cases per task, chosen because the reference is defensible. They establish that the metrics and the comparison are correct, not how a model ranks on a community leaderboard. For materials, [JARVIS-Leaderboard](https://pages.nist.gov/jarvis_leaderboard/) is the reference for how a full benchmark suite is organised.
- Nothing here is GPU-accelerated. Every model in the registry runs on CPU; the models that need a GPU are the parked ones.

## Development

```bash
.venv/bin/pytest tests                              # 319 tests
.venv/bin/python scripts/verify_integrations.py     # 60 integration checks
.venv/bin/python scripts/audit_models.py            # full chemistry audit (several minutes)
```

Every test and every integration check runs a real model: nothing in `tests/` is mocked, so a suite result of "passed" on a machine where an environment is missing is reported as `env_missing`, not as a pass.

To add a model, follow `scripts/add_model.md`. Every new model needs sourced benchmarks, stated limitations, a passing audit and an input scope.

## Licence and citations

The code in this repository is for research use. Each model keeps its own licence, recorded in its registry entry. The vendored CGCNN network is MIT-licensed (`adapters/vendor/cgcnn/LICENSE`); the ProteinMPNN code and checkpoints are MIT-licensed and fetched, not vendored (`weights/proteinmpnn/LICENSE`). 3Dmol.js and uPlot are MIT-licensed and live in `web/vendor/`. If you publish results from a model, cite the papers listed in its record.
