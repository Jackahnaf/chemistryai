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

## Error taxonomy

Adapters raise `InputError` (kind `invalid_input`) for anything the user can fix and
`AdapterError` for everything else. The runner adds `not_executable`, `unsupported_task`,
`env_missing`, `timeout`, `worker_crashed` and `internal_error`. The API returns HTTP 422 with
the full record for a failed run rather than a 500, so the UI can show the real reason.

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
