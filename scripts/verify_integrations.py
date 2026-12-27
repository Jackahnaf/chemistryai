#!/usr/bin/env python
"""Run a smoke case against every 'working' integration and write a verification report.

This is the only place where ChemistryAI generates its own numbers, and they are
labelled 'chemistryai-verified' with the date, machine and package versions. It
verifies that an integration runs and what it costs here; it is NOT a scientific
accuracy benchmark.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import get_runner  # noqa: E402

CIF = open(os.path.join(ROOT, "examples", "Si_diamond.cif")).read()
XYZ = open(os.path.join(ROOT, "examples", "water_dimer.xyz")).read()
HELIX_PDB = open(os.path.join(ROOT, "examples", "ideal_helix_20.pdb")).read()
DNA = open(os.path.join(ROOT, "examples", "example_orf.fasta")).read()

CASES = {
    "atomistic.single_point": ({"structure": CIF, "format": "cif"}, {}),
    "atomistic.relax": ({"structure": CIF, "format": "cif"}, {"fmax": 0.1, "max_steps": 20}),
    "atomistic.md": ({"structure": CIF, "format": "cif"}, {"steps": 5, "temperature_K": 300}),
    "materials.magmom": ({"structure": CIF, "format": "cif"}, {}),
    "materials.formation_energy": ({"structure": CIF, "format": "cif"}, {}),
    "molecule.descriptors": ({"smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {}),
    "molecule.solubility": ({"smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {}),
    "molecule.druglikeness": ({"smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {}),
    "molecule.admet": ({"smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {}),
    "molecule.toxicity": ({"smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {}),
    "molecule.embedding": ({"smiles": "CCO"}, {}),
    "molecule.similarity": ({"smiles": "CCO", "smiles_b": "CCCO"}, {}),
    "molecule.conformer_optimization": ({"smiles": "CCCCO"}, {"n_conformers": 5}),
    "reaction.atom_mapping": ({"reaction_smiles": "CCO.CC(=O)O>>CCOC(C)=O"}, {}),
    "util.depict": ({"smiles": "CCO"}, {}),
    # physics: each case is the cheapest input that still exercises the integration end to end
    "physics.pde_solve": ({"problem": "poisson_1d"}, {"resolution": 21, "iterations": 400}),
    "physics.fem_static": ({"problem": "heat_conduction", "geometry": "unit_square"}, {"refine": 3}),
    "physics.em_modes": ({"cross_section": "rectangular", "polarization": "TE"}, {"n_modes": 2, "refine": 3}),
    "physics.transport": ({"problem": "diffusion"}, {"n_cells": 40, "n_steps": 20, "t_end": 0.005}),
    "physics.quantum_dynamics": ({"system": "driven_qubit"}, {"n_times": 21, "t_end": 5}),
    "physics.nbody": ({"system": "sun_earth"}, {"t_end_years": 5, "n_outputs": 5}),
    "physics.cosmology": ({"redshift": [0, 1], "cosmology": "Planck18"}, {}),
    "physics.operator_learning": ({"operator": "antiderivative"}, {"n_train": 20, "iterations": 300}),
    # biology
    "bio.sequence_analysis": ({"sequence": DNA}, {"min_orf_length": 5}),
    "bio.sequence_alignment": ({"sequence_a": "MKKEIIEELKKLAEEAK", "sequence_b": "MKREILEELKKLSEEAK"}, {}),
    "bio.structure_analysis": ({"structure": HELIX_PDB}, {}),
    "bio.protein_design": ({"structure": HELIX_PDB}, {"n_sequences": 2, "seed": 0}),
    "bio.systems_simulation": ({"model": "michaelis_menten"}, {"t_end": 10, "n_points": 20}),
    "bio.cell_segmentation": ({"example_image": "synthetic_nuclei"}, {"min_area_px": 30}),
    "bio.single_cell": ({"example_dataset": "blobs"}, {"n_pcs": 10, "n_neighbors": 10}),
}
# models that cannot take a periodic cell get a molecular case instead
MOLECULAR_ONLY = {"ani-2x", "gfn2-xtb", "gfn1-xtb", "pyscf-dft", "mace-off23-small", "mace-off23-medium"}
MOL_CASES = {
    "atomistic.single_point": ({"structure": XYZ, "format": "xyz"}, {}),
    "atomistic.relax": ({"structure": XYZ, "format": "xyz"}, {"fmax": 0.1, "max_steps": 20}),
    "atomistic.md": ({"structure": XYZ, "format": "xyz"}, {"steps": 5}),
}


def main():
    reg, runner = get_registry(), get_runner()
    report = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {"platform": platform.platform(), "python": platform.python_version(),
                    "cpu_count": os.cpu_count(), "gpu": "none"},
        "note": ("Each entry records whether the integration ran here and how long it took. "
                 "These are integration checks and timings, not accuracy benchmarks."),
        "results": [],
    }
    # Parked records are never loadable by the runner, so they are reported as what they are: a
    # catalogue entry with the reason it does not execute here.
    for p in reg.pending:
        report["results"].append({"model_id": p["id"], "status": p.get("status", "catalog-only"),
                                  "skipped": True,
                                  "reason": (p.get("status_detail") or "").strip().splitlines()[0]})
    for m in reg.all():
        if m.status != "working":
            report["results"].append({"model_id": m.id, "status": m.status, "skipped": True,
                                      "reason": m.status_detail.strip().splitlines()[0] if m.status_detail else ""})
            continue
        for task in m.execution.get("tasks", []):
            case = (MOL_CASES.get(task) if m.id in MOLECULAR_ONLY else None) or CASES.get(task)
            if not case:
                continue
            inputs, params = case
            t0 = time.time()
            r = runner.run(m.id, task, inputs, params)
            entry = {"model_id": m.id, "model_name": m.name, "task": task, "ok": r.ok,
                     "wall_s": round(time.time() - t0, 2), "timing": r.timing,
                     "versions": r.versions}
            if not r.ok:
                entry["error"] = r.error
            else:
                e = ((r.outputs or {}).get("energy") or (r.outputs or {}).get("log_solubility")
                     or (r.outputs or {}).get("l2_error") or (r.outputs or {}).get("peak_value")
                     or (r.outputs or {}).get("fundamental_cutoff_GHz") or (r.outputs or {}).get("mean_score")
                     or (r.outputs or {}).get("n_objects") or (r.outputs or {}).get("n_clusters")
                     or (r.outputs or {}).get("relative_energy_error"))
                if e:
                    entry["sample_output"] = {"value": e["value"], "unit": e["unit"]}
            report["results"].append(entry)
            print(f"{'OK ' if r.ok else 'FAIL'} {m.id:<24} {task:<34} {entry['wall_s']:>7.2f} s")
    out = os.path.join(ROOT, "registry", "verification", "report.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    ran = [r for r in report["results"] if not r.get("skipped")]
    print(f"\n{sum(1 for r in ran if r['ok'])}/{len(ran)} integration checks passed -> {out}")
    runner.shutdown()
    return 0 if all(r["ok"] for r in ran) else 1


if __name__ == "__main__":
    sys.exit(main())
