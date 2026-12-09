# Adding a model

Adding an integration is two files, never a change to the application.

1. **Write the adapter** (or reuse one). Put it in `adapters/`.
   * If the model exposes an ASE calculator, subclass `ASECalculatorAdapter` in
     `adapters/atomistic.py` and implement `make_calculator()`. You get
     `atomistic.single_point`, `atomistic.relax` and `atomistic.md` for free.
   * Otherwise subclass `Adapter` and implement one method per task, named
     `task_<task id with dots replaced by underscores>`, returning
     `{"outputs": {...}, "warnings": [...]}`. Units belong in the output:
     `{"value": 1.23, "unit": "eV"}`.
   * Validate inputs and raise `InputError` for anything the model cannot handle.
     Never return a number the model did not produce.

2. **Register the metadata** as a new YAML document in `registry/models/`.
   Required fields are listed in `chemistryai/registry.py::REQUIRED`. The registry
   validator will refuse the entry if:
   * a benchmark has no `source` URL or an unknown `evidence` class;
   * `status: working` has no `execution.adapter`;
   * a task id is not in `chemistryai/tasks.py`.

3. **Create the environment** if the model needs its own dependency set:
   `uv venv envs/<name> --python 3.11 && uv pip install --python envs/<name>/bin/python <pkgs>`
   then point `execution.env` at it and add the pinned freeze to `envs/specs/<name>.txt`.

4. **Check it**: `.venv/bin/python scripts/verify_integrations.py` and
   `.venv/bin/python -m pytest tests/ -q`.

## Adding a task

Add a `Task` to `chemistryai/tasks.py` with its input schema, output description and
the list of `ComparableField`s. `requires_same` is the important part: it names the
context that must match before two models' numbers may be put side by side
(geometry, gas, pressure, DFT reference, ...). The comparison engine and the UI
pick both up automatically.
