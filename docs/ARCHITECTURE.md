# Architecture notes

SciCore covers three disciplines — chemistry, physics and biology — on one registry, one
execution layer and one set of task contracts. A discipline is not a separate application and
not a separate code path: it is a property of a task.

## Disciplines

`chemistryai/tasks.py` declares `DISCIPLINES` and gives every `Task` a `discipline`. A model's
disciplines are **derived**, never declared: `Model.disciplines` is the set of disciplines of
the tasks its record serves, so a record cannot claim a discipline it does not execute, and the
27 chemistry records needed no edit when physics and biology were added. `Registry.for_discipline`
and the `discipline` query parameter on `/api/models` filter on that derived value, and
`/api/meta` reports per-discipline counts and categories for the UI's discipline bar.

The disciplines partition the active registry (every active model serves tasks in exactly one
discipline today), but nothing in the model enforces that: a record whose tasks span two
disciplines would simply appear under both, which is how future cross-disciplinary work will
arrive without a schema change.

## The three layers

1. **Metadata (declarative).** `registry/models/*.yaml`, validated by `chemistryai/registry.py`.
   A model record carries the sixteen metadata items Phase 1 asked for (name, application,
   paper, repository, year, authors/institutions, description, input format, output format,
   domain, benchmarks with evidence class, hardware, dependencies, licence with its source,
   weight availability, install/run instructions) plus limitations, metadata sources, an
   integration status with a human-readable reason, and a comparison group. Only records with
   `status: working` live in `registry/models/`; everything else lives in `registry/pending/`
   and is not loadable by the runner at all, so a catalogue entry cannot be executed by mistake.

2. **Execution (isolated).** `chemistryai/runner.py` owns one `Worker` per environment.
   `adapters/worker.py` runs inside the model's own virtualenv and speaks newline-delimited
   JSON over stdin/stdout. The protocol channel is duplicated away from fd 1 before any model
   library is imported, so progress bars and C-extension prints cannot corrupt it. Calls are
   serialised per worker with a lock and bounded by `CHEMISTRYAI_TIMEOUT` (default 600 s); a
   timeout kills the worker, which is restarted on the next call.

3. **Science (contracts).** `chemistryai/tasks.py` defines what a task means. The important
   construct is `ComparableField.requires_same`: the context that must be identical before two
   models' values for that field may be compared. `chemistryai/comparison.py` hashes the actual
   geometry used, reads the model's declared DFT reference, groups the runs by that context, and
   marks the field not comparable when more than one group exists. The context key covers the
   inputs of all three disciplines — a crystal or molecule, a sequence, a receptor, a PDE problem,
   an N-body system, an SBML model — and a comparison context may also be read from a run's
   *outputs*, which is how an adapter-reported mesh hash, material, image hash or dataset hash
   becomes part of comparability. This is what stops a Poisson solution on one mesh being compared
   with one on another, or two design scores sampled at different temperatures.

## From a researcher's click to a result

The website is the only interface a researcher uses; everything below it is the server's job.

1. **Discover and select.** `/api/query` reads a scientific objective and recommends models from the
   registry; `/api/tasks/{id}` returns the task's input contract, the models that execute it, each
   one's readiness (`chemistryai/provision.py`) and a reference runtime from the integration report.
2. **Configure.** The form is generated from the task's `input_schema`. `/api/preflight` runs the same
   checks as a submission (`chemistryai/inputs.py`): required fields, types, allowed values, size
   limits, and "this is a PDB file, not a SMILES string". It reports every wrong field at once and says
   what each pasted file was recognised as.
3. **Execute.** `POST /api/jobs` validates and normalises the inputs, then queues the run
   (`chemistryai/jobs.py`). A run is one model; several models make a comparison job. The queue is
   bounded (`CHEMISTRYAI_MAX_JOBS` running, `CHEMISTRYAI_MAX_QUEUE` waiting) and answers 429 when full.
   Status is `queued`, `running`, `succeeded` or `failed` with real timestamps; no percentage is shown
   because the models do not report one.
4. **Results.** The job record, the full run and its files are kept under `var/jobs/<id>/` for
   `CHEMISTRYAI_JOB_TTL_DAYS` (14) and survive a restart; a job a restart interrupted is reported as
   such. `chemistryai/outputs.py` writes only what the run produced: `result.json`, a plain-text
   `summary.txt`, a CSV for every table or series, the structure as CIF/XYZ/PDB, images as PNG/SVG,
   designed sequences as FASTA. Only files a job listed can be downloaded.
5. **Failures.** `chemistryai/guidance.py` rewrites runner errors for a researcher (their input, their
   settings, or the server) and names executable alternatives; the exact runner message stays under
   `error.technical`. Installation steps appear only as `for_administrator`.

## Environments, weights and the administrator

Each model family has an isolated virtualenv (`envs/`). Weights come from three places: inside the
model's package, a pinned file fetched once into `weights/` (declared as `weights.local_path` in the
record), or the model library's own first-use download, which is redirected into one server-controlled
cache (`CHEMISTRYAI_CACHE`, default `var/cache`) so it survives a redeploy and is never repeated.
Workers stay warm, so weights load once per server process. `scripts/provision.py` reports what is
ready and, with `--envs --weights --warm`, builds environments, fetches weights and performs the
first-use downloads ahead of the first researcher. The runner refuses early, with a reason, when a
declared weight file is missing.

## Compute backends

Everything above talks to `get_runner()`, which returns a `ComputeBackend` (`chemistryai/runner.py`):
`check`, `run`, `available_envs`, `shutdown`. `Runner`, the local one-worker-per-environment backend,
is the only implementation; `CHEMISTRYAI_BACKEND` selects among `BACKENDS`. A backend that submits to a
university cluster's scheduler would implement the same four methods and return the same `RunResult`;
no API, job, comparison or frontend code would change. It is not implemented, deliberately.

## Resource limits

A per-run timeout (`CHEMISTRYAI_TIMEOUT`, default 600 s) kills a runaway worker; an optional per-worker
memory ceiling (`CHEMISTRYAI_MAX_MEMORY_GB`, off by default because the right value depends on the
host); size limits per input field and per submission; a bounded queue; and server-chosen file names
for every download.

## Workflows and the hand-over between models

A workflow is a set of steps, each one an existing task on an existing model, configured as it
would be alone except that some input fields are filled from an earlier step's published output.
The dependency graph is read from those links alone; there is nothing else to declare.

The whole judgement about what may be handed to what lives in `chemistryai/dataflow.py`:

* **Kinds** (`KINDS`) are the kinds of scientific data that travel between steps, each with the
  representation and the units it travels in: an atomic structure travels as extended XYZ in
  angstrom with its lattice and periodic flags, a 2-D mesh as a Gmsh file in metres, a sequence as
  one-letter code.
* **Ports** (`PORTS`) say which value a finished task publishes and exactly where it is in the
  result. A port is a promise about a real output field, not a description of one.
* **Sinks** (`sinks()`) turn a task's input contract into a demand on the data: a `structure` field
  on `bio.protein_design` demands residues with a complete backbone; on `materials.adsorption` it
  demands a unit cell. Compatibility is decided against those demands and against what the value
  actually turns out to be (`facts()` parses it), never against a file extension.
* **Converters** (`CONVERTERS`) are the hand-overs that are allowed, each carrying the reason it is
  scientifically valid. Every one of them either passes the numbers across unchanged or reads a
  value that is already in the data (the one-letter sequence of a chain, a translated reading
  frame). None of them repairs, rescales or infers.
* **Refusals** (`REFUSALS`) are the hand-overs that look plausible and are not: coordinates to a
  SMILES (bond perception is a guess), a SMILES to coordinates (that is conformer generation, a
  calculation with a model and a seed, not a conversion), a nucleotide sequence to a protein one
  (that needs a reading frame and a genetic code). Each says why, and what to do instead.

Element coverage is enforced only where a model record states its coverage as element symbols.
Most records describe it in prose ("Z = 1-86"), which cannot be checked mechanically and is
therefore left to the model's own validation rather than guessed at.

`chemistryai/workflows.py` holds the definition, its validation — every problem at once, in words
a researcher can act on — and the dependency levels. Execution is in `JobManager`, so a workflow
is one job with the persistence, the queue, the two-week retention and the downloads that single
runs already have. Steps in one level run in a thread pool; a worker is per environment and
serialises its own calls, so two steps in different environments genuinely run at once. A failed
step's dependants are marked `skipped` with the reason, never run with substituted data. A rerun
keeps a step only when it succeeded, is configured exactly as before, and everything it reads was
kept too.

Each run writes `workflow.json`: the definition, the order, and per step the model, its version,
its environment, the installed package versions, the resolved inputs and parameters, and what each
hand-over did. That file is itself a runnable definition.

## Benchmarking and comparison

A comparison is only offered between models that execute the same task. That question is already
answered by the registry (`executable_for_task`), and the benchmark layer asks it rather than
inventing a second notion of comparability. Nothing in the product ranks two models that predict
different quantities.

`chemistryai/metrics.py` is the catalogue of measurements. Each metric carries its family, what it
measures, the condition under which it means anything, whether a smaller value is better and how
its unit relates to the quantity. The three families are kept apart everywhere, including in the
API and on the page:

* **accuracy** — distance from a reference that does not come from any model in the comparison.
* **difference** — distance between two models' predictions. This is never evidence about either
  one's accuracy, and agreement between models is never reported as confidence.
* **resource** — runtime and size. Reported, never scored.

There is no overall score and no ranking. Errors are aggregated per `(model, unit)` only, because
an ångström and a degree cannot be averaged. A metric that cannot be computed returns the reason
instead of a number; it is never silently dropped and never filled in.

`chemistryai/benchmarks.py` holds the datasets. A benchmark is a task, a description, a
`reference_kind`, a source with its citation and version, a licence, the metrics that apply, and
its cases. A case names the inputs, the parameters, how to read the predicted quantity out of a
result (`path`, `distance`, `angle`, `record_column`, `record_set`), the reference, the unit and
the limits worth knowing. Validation refuses a benchmark that declares a difference metric as
accuracy, or that has no ground truth without saying why it has none.

The four reference kinds are not interchangeable. `closed_form` is the exact solution of the
equation, which the adapters evaluate themselves; it is accepted only when every model in the
comparison produced the identical reference array, otherwise the case reports that there is no
shared ground truth. `measured` is quoted from the literature with its citation. `constructed`
means the answer is built into the input on purpose. `none` means no accuracy is reported at all.

Execution adds no engine. `build_workflow()` turns the selected models and cases into a workflow of
independent steps, one per (case, model), and submits it with the benchmark specification attached
to the job. Parallelism, per-step status, intermediate results, downloads, failure handling and
rerun therefore behave exactly as they do for a hand-built workflow, and `benchmark.json` sits
beside `workflow.json` in the same run directory. A rerun of a saved comparison keeps the runs it
can and recomputes the report from them.

Before any number is reported, the evaluation checksums what each run was actually given after
normalisation and states whether every model received the same scientific input. Solver settings
are checksummed separately: a network's training budget and a mesh's refinement are different
knobs on the same problem, so a difference there is recorded with the settings each model used and
shown as a note, not as a mismatched input.

## Provenance and reproduction

Every job the job manager finishes writes `provenance.json` and `reproducibility.md` into its own
directory, beside its results. `chemistryai/provenance.py` builds both from the job record, the
model record as the registry loaded it, and the filesystem. There is no separate tracking system,
no database and no new dependency: the job directory was already the unit of persistence, with its
own two-week retention and its own download endpoint, and this is two more files in it.

The manifest is versioned (`manifest_version`, currently 1.0) and holds, per execution:

* the model, its version, its adapter and that adapter's configuration;
* the checkpoint: its declared source, its path, and a sha256 over the bytes on disk, with
  `matches_record` saying whether those bytes are what the model record declares. A model with no
  learned parameters, or one whose library fetches its own cache, says which of those it is rather
  than leaving the field blank;
* a sha256 of every input and a combined checksum of the input set, plus the parameters and their
  checksum;
* what input preparation did, and for a workflow step what each hand-over did;
* the package versions the run itself reported, and the versions installed in that environment now,
  read from its `dist-info` directories without executing anything;
* the machine, the interpreter and the compute backend;
* the timestamps, the status, and a checksum over the outputs.

Two rules are enforced in the code rather than by convention. A value that cannot be read is
recorded as `{"value": null, "unavailable": "<why>"}`, so "we did not look" and "there is none" are
distinguishable. And no credential is captured: only this project's own settings are recorded, by
name, with the compute backend the single exception because its value names a class in
`chemistryai/runner.py`.

`differences()` compares a manifest with the server as it is now and sorts what it finds into
`blocking` and `changed`. Blocking means the thing that produced the result is not here: the model
is gone, its version changed, its adapter or configuration changed, the checkpoint on disk is
different, the checkpoint is missing, the environment is not installed. Those refuse the
reproduction rather than running something else, because substituting a model version silently is
the failure this whole feature exists to prevent. Changed means the run can proceed but not under
the recorded conditions — a package was updated, the hardware is different — and the caller must
acknowledge the list before the run starts; the list is then stored with the new job.

`reproduce()` is an ordinary submission. For a single run or a comparison it resubmits the recorded
task, models, inputs and parameters; for a workflow it reparses the stored definition and submits
it with no step reuse, because a reproduction that kept old results would not have reproduced
anything. The new job carries `reproduction = {"of": <id>, "differences": [...]}`, which is why a
reproduction inherits the queue, the persistence, the downloads and the provenance record itself.

When a reproduction finishes, `compare_outputs()` puts the two manifests' output checksums side by
side, and `how_far_apart()` measures every number in the results that differ. Identity is only ever
reported as the outcome of that comparison. Where the numbers differ, the size of the difference is
stated and interpreted: agreement to one part in 10^12 is named as floating-point arithmetic
reordering itself between runs, and is still not reported as reproducible.

## Error taxonomy

Adapters raise `InputError` (kind `invalid_input`) for anything the user can fix and
`AdapterError` for everything else. The runner adds `not_executable`, `unsupported_task`,
`env_missing`, `weights_missing`, `timeout`, `resource_limit`, `worker_crashed` and `internal_error`.
Workflows add `invalid_workflow` (the definition cannot run), `incompatible_data` (a value a step
produced is not what the next step needs, caught before that model is started) and
`dependency_failed` (a step was not run because something it reads did not produce a result).
Reproduction adds `cannot_reproduce` (what produced the recorded result is not here, and nothing
will be substituted for it) and `conditions_changed` (it can run, but something around it moved and
that has to be acknowledged first). The API returns HTTP 422 with the full record for a failed run
rather than a 500, so the UI can show the real reason.

## Adding scale

The registry is files; the executor is processes. To reach hundreds of models:

* model records stay one YAML document each (consider sharding `registry/models/` by category);
* environments become container images rather than virtualenvs, with the same JSON protocol —
  `Worker._start` is the only place that knows how a worker is launched;
* the synchronous `POST /api/run` becomes an enqueue + poll, with `RunResult` already shaped as
  a persistable record (it has a `run_id`, versions and timings);
* discovery's lexicon is data, and can be replaced by an embedding index over task and model
  descriptions without touching the scoring/explanation layer.

## What deliberately is not here

* No training, fine-tuning or model weights of our own: the point is aggregation.
* No unit auto-conversion between models. Units are declared and checked, not coerced;
  silently rescaling a quantity is how wrong comparisons get made.
* No placeholder execution. An adapter either runs the real library on the real input or the
  record is parked. Where a task has no executable model — protein structure prediction, docking,
  protein embeddings, drug-target interaction, and the chemistry gaps — discovery reports the gap
  and names the published models that would fill it, marked as unavailable here.
* No accuracy claims generated by this project. `registry/verification/report.json` records
  whether an integration runs and how long it takes on the host machine, and says so.
