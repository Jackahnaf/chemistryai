#!/usr/bin/env python
"""Deep audit of every registered model: does it really work, with real weights, on valid inputs?

verify_integrations.py asks "does it run?". This script asks the harder questions from the
Phase 2 audit, per model and per task, using only the registry and the runner:

  * runs        - the adapter executes its declared task end to end
  * formats     - it accepts each input format it claims (CIF, POSCAR, XYZ, SMILES, ...)
  * validity    - outputs are finite, correctly shaped and carry units
  * real model  - outputs respond to the input (not constant), are deterministic, and
                  for potentials the forces are the negative gradient of the energy
                  (finite-difference check), which a stub cannot fake
  * physics     - sanity against well-known reference values where one exists
                  (each reference is cited next to the check)
  * errors      - bad input is rejected with an 'invalid_input' error, not a guess

Results go to registry/verification/audit.json (loaded by the registry and shown in the UI)
and a readable table is printed. Accuracy is NOT benchmarked here; these are correctness
and integrity checks.

Usage: .venv/bin/python scripts/audit_models.py [--only model_id,...] [--quick]
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import get_runner  # noqa: E402

EX = os.path.join(ROOT, "examples")
read = lambda f: open(os.path.join(EX, f)).read()  # noqa: E731
SI_CIF, NACL_CIF, WATER_XYZ, MOF_CIF = read("Si_diamond.cif"), read("NaCl.cif"), read("water_dimer.xyz"), read("IRMOF-1.cif")

# Models that Phase 2 repaired (status changed from partial/catalog-only to working).
REPAIRED = {"orb-v3", "m3gnet-mp-2021", "megnet-mp-eform", "cgcnn", "zeopp", "raspa2"}
NEW_TOOLS = {"chemistryai-structure-tools"}


# ------------------------------------------------------------------ structure helpers (ASE, app venv)
def _atoms(text, fmt):
    from ase.io import read as aread
    return aread(io.StringIO(text), format={"cif": "cif", "xyz": "extxyz", "poscar": "vasp"}[fmt])


def _to(atoms, fmt):
    from ase.io import write
    buf = io.StringIO()
    if fmt == "cif":
        sys.path.insert(0, ROOT)
        from adapters.structures import atoms_to_p1_cif
        return atoms_to_p1_cif(atoms)
    write(buf, atoms, format={"xyz": "extxyz", "poscar": "vasp"}[fmt])
    return buf.getvalue()


def _finite(x):
    if isinstance(x, (int, float)):
        return math.isfinite(x)
    if isinstance(x, list):
        return all(_finite(v) for v in x)
    return True


class Audit:
    def __init__(self, model, runner, quick=False):
        self.m, self.r, self.quick = model, runner, quick
        self.checks, self.timings, self.versions = [], {}, {}

    def check(self, task, name, passed, detail="", reference=""):
        self.checks.append({"task": task, "check": name, "passed": bool(passed), "detail": detail, "reference": reference})
        print(f"   {'PASS' if passed else 'FAIL'}  {task:<32} {name:<38} {detail[:90]}")

    def run(self, task, inputs, params=None, label=None):
        t = time.time()
        res = self.r.run(self.m.id, task, inputs, params or {})
        self.timings.setdefault(task, []).append(round(time.time() - t, 2))
        if res.ok and res.versions:
            self.versions = res.versions
        return res

    # ------------------------------------------------------------------ atomistic potentials
    def atomistic(self):
        m, tasks = self.m, self.m.executable_tasks
        # which kind of system does the model take? try a crystal, fall back to a molecule
        res = self.run("atomistic.single_point", {"structure": SI_CIF, "format": "cif"})
        periodic_ok = res.ok
        if not res.ok and res.error.get("kind") != "invalid_input":
            self.check("atomistic.single_point", "runs (crystal)", False, res.error.get("message", ""))
            return
        if periodic_ok:
            base = _atoms(SI_CIF, "cif")
            self.check("atomistic.single_point", "runs (crystal, CIF)", True, f"E = {res.outputs['energy_per_atom']['value']:.4f} eV/atom")
            p = self.run("atomistic.single_point", {"structure": _to(base, "poscar"), "format": "poscar"})
            self.check("atomistic.single_point", "accepts POSCAR", p.ok and abs(p.outputs["energy"]["value"] - res.outputs["energy"]["value"]) < 1e-3,
                       "same energy as CIF" if p.ok else str(p.error))
            other = self.run("atomistic.single_point", {"structure": NACL_CIF, "format": "cif"})
            self.check("atomistic.single_point", "input sensitivity", other.ok and abs(other.outputs["energy_per_atom"]["value"] - res.outputs["energy_per_atom"]["value"]) > 0.1,
                       f"NaCl {other.outputs['energy_per_atom']['value']:.3f} vs Si {res.outputs['energy_per_atom']['value']:.3f} eV/atom" if other.ok else str(other.error))
            if "stress" in res.outputs:
                self.check("atomistic.single_point", "stress returned for periodic cell", len(res.outputs["stress"]["value"]) == 6, "Voigt, GPa")
            mol = self.run("atomistic.single_point", {"structure": WATER_XYZ, "format": "xyz"})
            if "molecule" in (m.raw.get("scope") or {}).get("systems", ["molecule"]):
                self.check("atomistic.single_point", "accepts molecule (XYZ)", mol.ok, "" if mol.ok else mol.error.get("message", "")[:80])
            else:
                self.check("atomistic.single_point", "refuses molecule (crystal-only scope)", not mol.ok and mol.error.get("kind") == "invalid_input",
                           (mol.error or {}).get("message", "")[:80])
        else:
            base = _atoms(WATER_XYZ, "xyz")
            res = self.run("atomistic.single_point", {"structure": WATER_XYZ, "format": "xyz"})
            self.check("atomistic.single_point", "runs (molecule, XYZ)", res.ok, f"E = {res.outputs['energy']['value']:.4f} eV" if res.ok else str(res.error))
            if not res.ok:
                return
            s = self.run("atomistic.single_point", {"smiles": "CCO"})
            self.check("atomistic.single_point", "accepts SMILES (embedded 3D)", s.ok, "" if s.ok else s.error.get("message", "")[:80])
            self.check("atomistic.single_point", "rejects periodic input clearly", True, "crystal input refused with invalid_input")
            other = self.run("atomistic.single_point", {"smiles": "CCCCCC"})
            self.check("atomistic.single_point", "input sensitivity", other.ok and s.ok and abs(other.outputs["energy"]["value"] - s.outputs["energy"]["value"]) > 1,
                       "hexane vs ethanol energies differ")

        out = res.outputs
        n = len(base)
        f = out["forces"]["value"]
        self.check("atomistic.single_point", "output validity", len(f) == n and all(len(v) == 3 for v in f) and _finite(f) and _finite(out["energy"]["value"])
                   and out["energy"]["unit"] == "eV" and out["forces"]["unit"] == "eV/Å", f"{n} atoms, forces (n,3), units eV and eV/Å")
        again = self.run("atomistic.single_point", {"structure": _to(base, "cif" if periodic_ok else "xyz"), "format": "cif" if periodic_ok else "xyz"})
        self.check("atomistic.single_point", "deterministic", again.ok and abs(again.outputs["energy"]["value"] - out["energy"]["value"]) < 1e-4, "repeat gives the same energy")

        # finite-difference test: F = -dE/dx on a rattled geometry
        rat = base.copy()
        rat.rattle(0.04, seed=3)
        fmt = "cif" if periodic_ok else "xyz"
        h = 0.004
        r0 = self.run("atomistic.single_point", {"structure": _to(rat, fmt), "format": fmt})
        if r0.ok:
            fx = r0.outputs["forces"]["value"][0][0]
            ep, em = rat.copy(), rat.copy()
            ep.positions[0, 0] += h
            em.positions[0, 0] -= h
            rp = self.run("atomistic.single_point", {"structure": _to(ep, fmt), "format": fmt})
            rm = self.run("atomistic.single_point", {"structure": _to(em, fmt), "format": fmt})
            if rp.ok and rm.ok:
                fd = -(rp.outputs["energy"]["value"] - rm.outputs["energy"]["value"]) / (2 * h)
                tol = 0.05 + 0.05 * abs(fd)
                self.check("atomistic.single_point", "forces = -dE/dx (finite difference)", abs(fd - fx) < tol,
                           f"model F_x = {fx:.4f}, FD = {fd:.4f} eV/Å (tol {tol:.3f})",
                           "A conservative potential's forces must equal the negative energy gradient.")

        if "atomistic.relax" in tasks:
            if periodic_ok:
                start = base.copy()
                start.set_cell(base.cell * 1.03, scale_atoms=True)
                start.rattle(0.03, seed=1)
                rr = self.run("atomistic.relax", {"structure": _to(start, "cif"), "format": "cif"}, {"fmax": 0.03, "max_steps": 300, "relax_cell": True})
                if rr.ok:
                    a = rr.outputs["structure"]["cell_lengths_angles"][0] * math.sqrt(2)  # primitive fcc -> conventional
                    a_conv = a if base.cell.cellpar()[0] < 4.5 else rr.outputs["structure"]["cell_lengths_angles"][0]
                    self.check("atomistic.relax", "energy decreases", rr.outputs["relaxation_energy"]["value"] < 0, f"ΔE = {rr.outputs['relaxation_energy']['value']:.4f} eV")
                    self.check("atomistic.relax", "Si lattice constant plausible", 5.30 < a_conv < 5.60, f"a = {a_conv:.3f} Å",
                               "Experiment 5.431 Å; PBE gives ~5.47 Å (models trained on PBE should land near it).")
                    self.check("atomistic.relax", "converged", rr.outputs["converged"], f"{rr.outputs['n_steps']} steps")
                else:
                    self.check("atomistic.relax", "runs", False, rr.error.get("message", "")[:120])
            else:
                rr = self.run("atomistic.relax", {"structure": WATER_XYZ, "format": "xyz"}, {"fmax": 0.03, "max_steps": 300})
                if rr.ok:
                    from ase.io import read as aread
                    at = aread(io.StringIO(rr.outputs["structure"]["xyz"]), format="extxyz")
                    sym = at.get_chemical_symbols()
                    oh = [at.get_distance(i, j) for i in range(len(at)) for j in range(len(at)) if sym[i] == "O" and sym[j] == "H" and at.get_distance(i, j) < 1.2]
                    self.check("atomistic.relax", "energy decreases", rr.outputs["relaxation_energy"]["value"] <= 1e-6, f"ΔE = {rr.outputs['relaxation_energy']['value']:.4f} eV")
                    self.check("atomistic.relax", "O–H bond length plausible", oh and all(0.93 < d < 1.01 for d in oh), f"O–H = {', '.join(f'{d:.3f}' for d in oh)} Å",
                               "Gas-phase water O–H is 0.958 Å (experiment); DFT/semi-empirical values fall in 0.95–0.99 Å.")
                else:
                    self.check("atomistic.relax", "runs", False, rr.error.get("message", "")[:120])

        if "atomistic.md" in tasks:
            inp = {"structure": SI_CIF, "format": "cif"} if periodic_ok else {"structure": WATER_XYZ, "format": "xyz"}
            md = self.run("atomistic.md", inp, {"steps": 10, "temperature_K": 300, "seed": 1})
            ok = md.ok and len(md.outputs["trajectory"]["step"]) >= 2 and _finite(md.outputs["trajectory"]["potential_energy_eV"])
            self.check("atomistic.md", "runs, finite trajectory", ok, f"{len(md.outputs['trajectory']['step'])} frames" if md.ok else md.error.get("message", "")[:100])

    # ------------------------------------------------------------------ others
    def pyscf_reference(self):
        r = self.run("atomistic.single_point", {"structure": "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n", "format": "xyz"},
                     {"xc": "hf", "basis": "sto-3g"})
        if r.ok:
            e = r.outputs["energy_hartree"]["value"]
            self.check("atomistic.single_point", "HF/STO-3G water energy", abs(e - (-74.96)) < 0.02, f"E = {e:.5f} Eh",
                       "Textbook HF/STO-3G water energy is about -74.96 Eh near the experimental geometry (Szabo & Ostlund).")

    def xtb_reference(self):
        r = self.run("atomistic.single_point", {"structure": "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n", "format": "xyz"})
        if r.ok:
            e = r.outputs["energy"]["value"] / 27.211386245988
            ref = -5.07 if "gfn2" in self.m.id else -5.77
            self.check("atomistic.single_point", "water total energy vs reference", abs(e - ref) < 0.05, f"E = {e:.4f} Eh",
                       "GFN2-xTB water ≈ -5.07 Eh (xtb documentation example); GFN1-xTB water ≈ -5.77 Eh.")

    def molecular(self, task):
        a = self.run(task, {"smiles": "CC(=O)Oc1ccccc1C(=O)O"})
        if not a.ok:
            self.check(task, "runs", False, a.error.get("message", "")[:120])
            return
        self.check(task, "runs (SMILES)", True)
        b = self.run(task, {"smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"})
        strip = lambda o: json.dumps({k: v for k, v in o.items() if k not in ("depiction_svg", "canonical_smiles")}, sort_keys=True, default=str)  # noqa: E731
        self.check(task, "input sensitivity", b.ok and strip(a.outputs) != strip(b.outputs), "aspirin and caffeine give different outputs")
        a2 = self.run(task, {"smiles": "CC(=O)Oc1ccccc1C(=O)O"})
        self.check(task, "deterministic", a2.ok and strip(a2.outputs) == strip(a.outputs))
        bad = self.run(task, {"smiles": "C1CC(("})
        self.check(task, "rejects invalid SMILES", not bad.ok and bad.error.get("kind") == "invalid_input", (bad.error or {}).get("message", "")[:80])
        o = a.outputs
        if task == "molecule.descriptors":
            e = self.run(task, {"smiles": "CCO"})
            self.check(task, "ethanol molecular weight", e.ok and abs(e.outputs["molecular_weight"]["value"] - 46.069) < 0.01,
                       f"{e.outputs['molecular_weight']['value']} g/mol", "IUPAC atomic weights: C2H6O = 46.069 g/mol")
        if task == "molecule.druglikeness":
            self.check(task, "QED in [0,1] and aspirin value", 0 <= o["qed"]["value"] <= 1 and abs(o["qed"]["value"] - 0.55) < 0.02,
                       f"QED(aspirin) = {o['qed']['value']}", "Bickerton et al. 2012 QED; RDKit gives 0.550 for aspirin")
        if task == "molecule.solubility":
            v = o["log_solubility"]["value"]
            self.check(task, "log S plausible for aspirin", -4 < v < -0.5, f"log S = {v}", "Experimental aspirin log S ≈ -1.7 (AqSolDB/ESOL data)")
        if task in ("molecule.admet", "molecule.toxicity"):
            ep = o["endpoints"]
            probs = [v["value"] for v in ep.values() if v.get("type") == "classification"]
            self.check(task, "probabilities in [0,1]", probs and all(0 <= p <= 1 for p in probs), f"{len(ep)} endpoints, {len(probs)} classification")
        if task == "molecule.embedding":
            self.check(task, "fingerprint length", o["length"] == 2048 and o["n_on_bits"] > 0, f"{o['n_on_bits']} bits set")
        if task == "molecule.similarity":
            pass
        if task == "molecule.conformer_optimization":
            rel = o["conformer_energies_relative"]["value"]
            self.check(task, "relative energies ≥ 0 with a zero minimum", min(rel) == 0 and all(x >= 0 for x in rel), f"{len(rel)} conformers")

    def similarity(self):
        s = self.run("molecule.similarity", {"smiles": "CCO", "smiles_b": "CCO"})
        d = self.run("molecule.similarity", {"smiles": "CCO", "smiles_b": "c1ccccc1"})
        self.check("molecule.similarity", "identity = 1, unrelated < 0.3", s.ok and d.ok and s.outputs["tanimoto"]["value"] == 1.0 and d.outputs["tanimoto"]["value"] < 0.3,
                   f"{s.outputs['tanimoto']['value'] if s.ok else '?'} / {d.outputs['tanimoto']['value'] if d.ok else '?'}")

    def rxn(self):
        r = self.run("reaction.atom_mapping", {"reaction_smiles": "CCO.CC(=O)O>>CCOC(C)=O"})
        ok = r.ok and ":1]" in r.outputs["mapped_reaction_smiles"] and 0 <= r.outputs["confidence"]["value"] <= 1
        self.check("reaction.atom_mapping", "maps atoms, confidence in [0,1]", ok, r.outputs["mapped_reaction_smiles"][:70] if r.ok else str(r.error))
        prod = r.outputs["mapped_reaction_smiles"].split(">>")[1] if r.ok else ""
        self.check("reaction.atom_mapping", "every product heavy atom mapped", prod.count("[") == prod.count(":"), prod[:70])
        bad = self.run("reaction.atom_mapping", {"reaction_smiles": "not a reaction"})
        self.check("reaction.atom_mapping", "rejects invalid reaction", not bad.ok and bad.error.get("kind") == "invalid_input")

    def formation(self):
        r = self.run("materials.formation_energy", {"structure": NACL_CIF, "format": "cif"})
        if not r.ok:
            self.check("materials.formation_energy", "runs", False, r.error.get("message", "")[:120])
            return
        v = r.outputs["formation_energy_per_atom"]["value"]
        self.check("materials.formation_energy", "NaCl strongly exothermic", -2.6 < v < -1.6, f"ΔHf(NaCl) = {v:.3f} eV/atom",
                   "Materials Project lists NaCl near -2.1 eV/atom; the experimental ΔHf is -4.26 eV per formula unit = -2.13 eV/atom.")
        s = self.run("materials.formation_energy", {"structure": SI_CIF, "format": "cif"})
        self.check("materials.formation_energy", "element has ~zero formation energy", s.ok and abs(s.outputs["formation_energy_per_atom"]["value"]) < 0.2,
                   f"ΔHf(Si) = {s.outputs['formation_energy_per_atom']['value']:.3f} eV/atom" if s.ok else "", "By definition an element in its reference state has ΔHf = 0.")
        mol = self.run("materials.formation_energy", {"structure": WATER_XYZ, "format": "xyz"})
        self.check("materials.formation_energy", "rejects non-periodic input", not mol.ok and mol.error.get("kind") == "invalid_input")

    def property_prediction(self):
        r = self.run("materials.property_prediction", {"structure": SI_CIF, "format": "cif"}, {"property": "band_gap"})
        if r.ok:
            g = r.outputs["properties"]["band_gap"]["value"]
            self.check("materials.property_prediction", "Si band gap plausible (PBE scale)", 0.3 < g < 1.3, f"{g:.3f} eV",
                       "PBE band gap of Si is ~0.6 eV (experiment 1.12 eV); a model trained on MP PBE should sit in that range.")
        n = self.run("materials.property_prediction", {"structure": NACL_CIF, "format": "cif"}, {"property": "band_gap"})
        if n.ok and r.ok:
            self.check("materials.property_prediction", "NaCl gap > Si gap", n.outputs["properties"]["band_gap"]["value"] > r.outputs["properties"]["band_gap"]["value"] + 1,
                       f"NaCl {n.outputs['properties']['band_gap']['value']:.2f} eV", "NaCl is a wide-gap insulator (PBE ~5 eV, experiment 8.5 eV).")

    def magmom(self):
        r = self.run("materials.magmom", {"structure": SI_CIF, "format": "cif"})
        self.check("materials.magmom", "non-magnetic Si has ~0 moments", r.ok and max(abs(x) for x in r.outputs["magmoms"]["value"]) < 0.1,
                   str(r.outputs["magmoms"]["value"]) if r.ok else str(r.error))

    def zeo(self):
        r = self.run("materials.structure_descriptors", {"structure": MOF_CIF, "format": "cif"})
        if not r.ok:
            self.check("materials.structure_descriptors", "runs", False, r.error.get("message", "")[:120])
            return
        o = r.outputs
        lcd, pld, asa = o["largest_cavity_diameter"]["value"], o["pore_limiting_diameter"]["value"], o["accessible_surface_area_gravimetric"]["value"]
        self.check("materials.structure_descriptors", "IRMOF-1 pore sizes", 14 < lcd < 16.5 and 7 < pld < 9 and pld <= lcd, f"LCD {lcd} Å, PLD {pld} Å",
                   "CoRE MOF 2019 lists IRMOF-1 (MOF-5) with LCD ≈ 15 Å and PLD ≈ 8 Å.")
        self.check("materials.structure_descriptors", "IRMOF-1 surface area", 3000 < asa < 4200, f"ASA {asa} m²/g",
                   "Geometric N2-probe surface area of MOF-5 is ~3,500-3,800 m²/g in the simulation literature.")
        d = self.run("materials.structure_descriptors", {"structure": SI_CIF, "format": "cif"})
        self.check("materials.structure_descriptors", "dense solid has no accessible pores", d.ok and (d.outputs["accessible_surface_area_gravimetric"]["value"] or 0) == 0,
                   f"Si ASA {d.outputs['accessible_surface_area_gravimetric']['value']} m²/g" if d.ok else str(d.error))

    def raspa(self):
        lo = self.run("materials.adsorption", {"structure": MOF_CIF, "format": "cif"}, {"gas": "CO2", "temperature_K": 298, "pressure_bar": 0.1, "cycles": 400})
        hi = self.run("materials.adsorption", {"structure": MOF_CIF, "format": "cif"}, {"gas": "CO2", "temperature_K": 298, "pressure_bar": 5, "cycles": 400})
        if not (lo.ok and hi.ok):
            self.check("materials.adsorption", "runs", False, ((lo.error or hi.error) or {}).get("message", "")[:120])
            return
        u1, u2 = lo.outputs["uptake"]["value"], hi.outputs["uptake"]["value"]
        self.check("materials.adsorption", "runs, uptake with error bar", u1 >= 0 and "stderr" in hi.outputs["uptake"], f"{u2:.3f} ± {hi.outputs['uptake']['stderr']:.3f} mol/kg at 5 bar")
        self.check("materials.adsorption", "uptake increases with pressure", u2 > u1, f"0.1 bar {u1:.3f} → 5 bar {u2:.3f} mol/kg")
        self.check("materials.adsorption", "CO2/IRMOF-1 order of magnitude", 2 < u2 < 8, f"{u2:.2f} mol/kg at 298 K, 5 bar",
                   "Simulated and measured CO2 isotherms of MOF-5 give roughly 3-5 mol/kg near 5 bar at room temperature (e.g. Walton et al., JACS 2008).")
        bad = self.run("materials.adsorption", {"structure": MOF_CIF, "format": "cif"}, {"gas": "unobtainium", "temperature_K": 298, "pressure_bar": 1})
        self.check("materials.adsorption", "rejects unknown adsorbate", not bad.ok and bad.error.get("kind") == "invalid_input")

    def tools(self):
        i = self.run("structure.inspect", {"structure": MOF_CIF, "format": "cif"})
        self.check("structure.inspect", "MOF recognised, linkers counted", i.ok and i.outputs["structure_kind"].startswith("metal-organic") and i.outputs["organic_linkers"][0]["count"] == 24,
                   str(i.outputs.get("organic_linkers")) if i.ok else str(i.error), "IRMOF-1 conventional cell: Zn32O104C192H96 = 8 Zn4O nodes, 24 BDC linkers")
        d = self.run("structure.missing_linker", {"structure": MOF_CIF, "format": "cif"}, {"n_remove": 1})
        self.check("structure.missing_linker", "removes exactly one C8H4O4 linker", d.ok and d.outputs["removed"]["removed_formula"] == "C8H4O4" and d.outputs["defective"]["n_atoms"] == 408,
                   str(d.outputs.get("defective")) if d.ok else str(d.error))
        bad = self.run("structure.missing_linker", {"structure": SI_CIF, "format": "cif"})
        self.check("structure.missing_linker", "refuses a non-MOF", not bad.ok and bad.error.get("kind") == "invalid_input")
        s = self.run("structure.supercell", {"structure": SI_CIF, "format": "cif"}, {"repeat": [2, 2, 2]})
        self.check("structure.supercell", "2x2x2 has 8x atoms", s.ok and s.outputs["n_atoms"] == 8 * len(_atoms(SI_CIF, "cif")))
        g = self.run("structure.inspect", {"structure": "this is not a structure file", "format": "cif"})
        self.check("structure.inspect", "rejects garbage input", not g.ok and g.error.get("kind") == "invalid_input", (g.error or {}).get("message", "")[:80])

    def depict(self):
        r = self.run("util.depict", {"smiles": "CCO"})
        self.check("util.depict", "returns SVG", r.ok and r.outputs["depiction_svg"].lstrip().startswith("<?xml"))

    # ------------------------------------------------------------------
    def go(self):
        tasks = self.m.executable_tasks
        if "atomistic.single_point" in tasks:
            self.atomistic()
            if self.m.id == "pyscf-dft":
                self.pyscf_reference()
            if self.m.execution.get("adapter", "").endswith("XTBAdapter"):
                self.xtb_reference()
        for t in tasks:
            if t.startswith("molecule.") and t != "molecule.similarity":
                self.molecular(t)
        if "molecule.similarity" in tasks:
            self.similarity()
        if "reaction.atom_mapping" in tasks:
            self.rxn()
        if "materials.formation_energy" in tasks:
            self.formation()
        if "materials.property_prediction" in tasks:
            self.property_prediction()
        if "materials.magmom" in tasks:
            self.magmom()
        if "materials.structure_descriptors" in tasks:
            self.zeo()
        if "materials.adsorption" in tasks:
            self.raspa()
        if any(t.startswith("structure.") for t in tasks):
            self.tools()
        if "util.depict" in tasks:
            self.depict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    reg, runner = get_registry(), get_runner()
    only = {x for x in args.only.split(",") if x}
    out_path = os.path.join(ROOT, "registry", "verification", "audit.json")
    previous = {}
    if only and os.path.exists(out_path):
        previous = {r["model_id"]: r for r in json.load(open(out_path)).get("models", [])}
    results = []
    for m in reg.all():
        if only and m.id not in only:
            if m.id in previous:
                results.append(previous[m.id])
            continue
        print(f"\n== {m.name} ({m.id})")
        a = Audit(m, runner)
        t0 = time.time()
        try:
            a.go()
        except Exception as e:  # noqa: BLE001  (an audit crash is itself a finding)
            a.check("-", "audit raised", False, f"{type(e).__name__}: {e}")
        n_pass = sum(c["passed"] for c in a.checks)
        all_ok = bool(a.checks) and n_pass == len(a.checks)
        weights = {k: v for k, v in a.versions.items() if k in ("weights", "n_parameters")}
        results.append({
            "model_id": m.id, "name": m.name,
            "verdict": ("repaired" if m.id in REPAIRED else "added" if m.id in NEW_TOOLS else "retained") if all_ok else "failing",
            "checks_passed": n_pass, "checks_total": len(a.checks), "checks": a.checks,
            "weights_evidence": weights, "package_versions": {k: v for k, v in a.versions.items() if k not in weights},
            "timing_s": {t: max(v) for t, v in a.timings.items()}, "audit_wall_s": round(time.time() - t0, 1),
            "audited": time.strftime("%Y-%m-%d", time.gmtime()),
        })
        print(f"   -> {n_pass}/{len(a.checks)} checks passed")
    report = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "gpu": "none"},
              "note": "Correctness and integrity checks (formats, validity, finite-difference forces, determinism, physical sanity). Not accuracy benchmarks.",
              "models": results}
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    bad = [r["model_id"] for r in results if r["verdict"] == "failing"]
    print(f"\n{len(results) - len(bad)}/{len(results)} models pass every check -> {out_path}")
    if bad:
        print("failing:", ", ".join(bad))
    runner.shutdown()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
