"""Porous-material adapters: Zeo++ geometric descriptors and RASPA2 GCMC adsorption.

Both wrap compiled codes that call exit() or leak memory on some inputs, so each
calculation runs in a child process: a crash becomes a reported error instead of
taking the worker down.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile

from .base import Adapter, AdapterError, InputError
from .structures import atoms_to_dict, atoms_to_p1_cif, parse_structure

AVOGADRO = 6.02214076e23


def _perpendicular_widths(cell):
    import numpy as np
    a, b, c = np.asarray(cell)
    vol = abs(np.dot(a, np.cross(b, c)))
    return [vol / np.linalg.norm(np.cross(b, c)), vol / np.linalg.norm(np.cross(c, a)), vol / np.linalg.norm(np.cross(a, b))]


# ============================================================================ Zeo++
_ZEO_JOB = r"""
import json, os, sys
import numpy as np
from ase.io import read, write
from pyzeo.netstorage import AtomNetwork
from pyzeo.area_volume import surface_area, volume
args = json.loads(sys.argv[1])
atoms = read(args["path"])
if args["perturb"]:
    atoms.rattle(args["perturb"], seed=7)
p = os.path.join(args["dir"], "zeo.cif")
write(p, atoms, format="cif")
net = AtomNetwork.read_from_CIF(p, True)
res = os.path.join(args["dir"], "zeo.res")
net.calculate_free_sphere_parameters(res)
sa = surface_area(net, args["channel_radius"], args["probe_radius"], args["sa_samples"])
vo = volume(net, args["channel_radius"], args["probe_radius"], args["vol_samples"])
print("@@RESULT@@" + json.dumps({"res": open(res).read(),
                                  "sa": sa.decode() if isinstance(sa, bytes) else str(sa),
                                  "vol": vo.decode() if isinstance(vo, bytes) else str(vo)}))
"""


def _kv(text, key):
    m = re.search(re.escape(key) + r"\s+([-+0-9.eE]+)", text)
    return float(m.group(1)) if m else None


class ZeoppAdapter(Adapter):
    packages = ("pyzeo", "ase")

    def load(self):
        import pyzeo  # noqa: F401

    def task_materials_structure_descriptors(self, inputs, params):
        atoms = parse_structure(inputs, require_periodic=True, max_atoms=int(self.config.get("max_atoms", 5000)))
        probe = float(params.get("probe_radius", 1.86))
        chan = float(params.get("channel_radius", probe))
        if not 0 <= probe <= 3 or not 0 <= chan <= 3:
            raise InputError("probe_radius and channel_radius must be between 0 and 3 Å.")
        warnings = []
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "in.cif")
            with open(path, "w") as fh:
                fh.write(atoms_to_p1_cif(atoms))
            out, err = None, ""
            for perturb in (0.0, 0.001):
                job = {"path": path, "dir": d, "perturb": perturb, "probe_radius": probe, "channel_radius": chan,
                       "sa_samples": int(params.get("sa_samples", 2000)), "vol_samples": int(params.get("vol_samples", 5000))}
                p = subprocess.run([sys.executable, "-c", _ZEO_JOB, json.dumps(job)], capture_output=True, text=True,
                                   timeout=float(self.config.get("timeout_s", 600)))
                line = next((x for x in p.stdout.splitlines() if x.startswith("@@RESULT@@")), None)
                if line:
                    out = json.loads(line[len("@@RESULT@@"):])
                    if perturb:
                        warnings.append("Zeo++'s Voronoi decomposition failed on the exact geometry (a known numerical issue with "
                                        "high-symmetry cells), so atoms were displaced by at most ~0.001 Å to break the degeneracy. "
                                        "The effect on the descriptors is far below their reported precision.")
                    break
                err = (p.stdout + p.stderr)[-600:]
            if out is None:
                raise AdapterError(f"Zeo++ failed on this structure: {err.strip().splitlines()[-1] if err.strip() else 'no output'}")
        di, df, dif = [float(x) for x in out["res"].split()[1:4]]
        sa, vo = out["sa"], out["vol"]
        n_ch = _kv(sa, "Number_of_channels:")
        outputs = {
            "largest_cavity_diameter": {"value": round(di, 4), "unit": "Å", "definition": "Di: diameter of the largest included sphere"},
            "pore_limiting_diameter": {"value": round(df, 4), "unit": "Å", "definition": "Df: diameter of the largest free sphere that can diffuse through the structure"},
            "largest_included_sphere_along_path": {"value": round(dif, 4), "unit": "Å", "definition": "Dif"},
            "accessible_surface_area_gravimetric": {"value": _kv(sa, "ASA_m^2/g:"), "unit": "m²/g"},
            "accessible_surface_area_volumetric": {"value": _kv(sa, "ASA_m^2/cm^3:"), "unit": "m²/cm³"},
            "non_accessible_surface_area_gravimetric": {"value": _kv(sa, "NASA_m^2/g:"), "unit": "m²/g"},
            "accessible_volume_fraction": {"value": _kv(vo, "AV_Volume_fraction:"), "unit": "fraction",
                                           "definition": f"probe-accessible volume fraction for a {probe} Å probe"},
            "accessible_pore_volume": {"value": _kv(vo, "AV_cm^3/g:"), "unit": "cm³/g"},
            "density": {"value": _kv(sa, "Density:"), "unit": "g/cm³"},
            "unit_cell_volume": {"value": _kv(sa, "Unitcell_volume:"), "unit": "Å³"},
            "n_channels": int(n_ch) if n_ch is not None else None,
            "settings": {"probe_radius_A": probe, "channel_radius_A": chan, "radii": "Zeo++ default (CCDC) radii",
                         "sa_mc_samples_per_atom": int(params.get("sa_samples", 2000)), "vol_mc_samples": int(params.get("vol_samples", 5000))},
            "structure": atoms_to_dict(atoms),
            "raw": {"res": out["res"].strip(), "sa": sa.strip(), "vol": vo.strip()},
        }
        if n_ch == 0:
            warnings.append(f"No channel is accessible to a {chan} Å probe: the pores exist only as isolated pockets for this probe size.")
        return {"outputs": outputs, "warnings": warnings + [
            "Purely geometric analysis of a rigid framework; it says nothing about binding strength or flexibility."]}


# ============================================================================ RASPA2
GASES = {"co2": "CO2", "carbon dioxide": "CO2", "ch4": "methane", "methane": "methane", "n2": "N2", "nitrogen": "N2",
         "h2": "H2", "hydrogen": "H2", "o2": "O2", "oxygen": "O2", "co": "CO", "carbon monoxide": "CO",
         "h2s": "H2S", "ar": "argon", "argon": "argon", "kr": "krypton", "krypton": "krypton",
         "xe": "xenon", "xenon": "xenon", "ethane": "ethane", "c2h6": "ethane", "propane": "propane", "c3h8": "propane"}
_RASPA_JOB = r"""
import json, sys, RASPA2
args = json.loads(sys.argv[1])
script = RASPA2.create_script(args["molecule"], temperature=args["T"], pressure=args["P"], unit_cells=tuple(args["cells"]),
                              cycles=args["cycles"], init_cycles=args["init_cycles"], forcefield=args["forcefield"],
                              helium_void_fraction=args["hvf"])
raw = RASPA2.run_script(script, open(args["path"]).read())
res = RASPA2.parse(raw)
print("@@RESULT@@" + json.dumps({"parsed": res}, default=str))
"""


def _pm(v):
    """RASPA value list [x, '+/-', err, unit] -> (x, err)."""
    if isinstance(v, list) and len(v) >= 3 and v[1] == "+/-":
        return float(v[0]), float(v[2])
    return None, None


class RASPA2Adapter(Adapter):
    packages = ("RASPA2", "ase")

    def load(self):
        import RASPA2  # noqa: F401

    def task_materials_adsorption(self, inputs, params):
        gas_in = str(params.get("gas") or inputs.get("gas") or "").strip()
        if not gas_in:
            raise InputError("Which adsorbate? Give 'gas' (for example CO2, CH4, N2, H2, Ar, Kr, Xe).")
        molecule = GASES.get(gas_in.lower())
        if not molecule:
            raise InputError(f"Adsorbate '{gas_in}' has no TraPPE definition wired up here. Supported: {sorted(set(GASES.values()))}")
        T = float(params.get("temperature_K", 298.0))
        P_bar = float(params.get("pressure_bar", 1.0))
        if not 50 <= T <= 1000:
            raise InputError("temperature_K must be between 50 and 1000 K.")
        if not 1e-6 <= P_bar <= 500:
            raise InputError("pressure_bar must be between 1e-6 and 500 bar.")
        cycles = max(200, min(int(params.get("cycles", 1500)), 50000))
        init_cycles = max(100, min(int(params.get("init_cycles", cycles // 2)), 50000))
        ff = str(params.get("forcefield", "GenericMOFs"))
        if ff not in ("GenericMOFs", "GenericZeolites", "CrystalGenerator"):
            raise InputError("forcefield must be GenericMOFs, GenericZeolites or CrystalGenerator.")

        atoms = parse_structure(inputs, require_periodic=True, max_atoms=int(self.config.get("max_atoms", 5000)))
        raw_cif = inputs.get("structure") if (inputs.get("format") or "").lower() == "cif" or "_cell_length_a" in str(inputs.get("structure", "")) else None
        has_charges = bool(raw_cif and "_atom_site_charge" in raw_cif)
        cutoff = 12.8
        cells = [max(1, math.ceil(2 * cutoff / w)) for w in _perpendicular_widths(atoms.cell)]
        if cells[0] * cells[1] * cells[2] * len(atoms) > 20000:
            raise InputError(f"The simulation box would need {cells} unit cells ({cells[0]*cells[1]*cells[2]*len(atoms)} framework atoms); too large for this deployment.")
        hvf = params.get("helium_void_fraction")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "framework.cif")
            with open(path, "w") as fh:
                fh.write(raw_cif if has_charges else atoms_to_p1_cif(atoms))
            job = {"molecule": molecule, "T": T, "P": P_bar * 1e5, "cells": cells, "cycles": cycles, "init_cycles": init_cycles,
                   "forcefield": ff, "path": path, "charges": has_charges, "hvf": float(hvf) if hvf else 1.0}
            p = subprocess.run([sys.executable, "-c", _RASPA_JOB, json.dumps(job)], capture_output=True, text=True,
                               timeout=float(self.config.get("timeout_s", 3000)), cwd=d)
        line = next((x for x in p.stdout.splitlines() if x.startswith("@@RESULT@@")), None)
        if not line:
            tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
            raise AdapterError("RASPA2 did not produce a result: " + " | ".join(tail))
        res = json.loads(line[len("@@RESULT@@"):])["parsed"]
        try:
            nm = res["Number of molecules"][molecule]
        except KeyError as e:
            raise AdapterError(f"RASPA2 output did not contain loadings for {molecule}") from e

        def loading(kind, unit):
            v, e = _pm(nm.get(f"Average loading {kind} [{unit}]"))
            return v, e
        out = {}
        for key, unit, label in (("mol/kg framework", "mol/kg", "uptake"), ("milligram/gram framework", "mg/g", "uptake_mg_per_g"),
                                 ("cm^3 (STP)/gr framework", "cm³(STP)/g", "uptake_cm3stp_per_g"),
                                 ("cm^3 (STP)/cm^3 framework", "cm³(STP)/cm³", "uptake_cm3stp_per_cm3"),
                                 ("molecules/unit cell", "molecules/unit cell", "uptake_per_unit_cell")):
            v, e = loading("absolute", key)
            if v is not None:
                out[label] = {"value": round(v, 5), "unit": unit, "stderr": round(e, 5),
                              "definition": "absolute loading (GCMC ensemble average)",
                              "uncertainty_note": "block-average error reported by RASPA2 (statistical only)"}
        if hvf:
            v, e = loading("excess", "mol/kg framework")
            if v is not None:
                out["excess_uptake"] = {"value": round(v, 5), "unit": "mol/kg", "stderr": round(e, 5),
                                        "definition": f"excess loading using helium void fraction {hvf}"}
        enth = res.get("Enthalpy of adsorption", {})
        for k, v in enth.items():
            m = re.match(r"\s*([-+0-9.eE]+)\s*\+/-\s*([-+0-9.eE]+)", k)
            if m and v and "KJ/MOL" in str(v[0]).upper():
                out["enthalpy_of_adsorption"] = {"value": round(float(m.group(1)), 3), "unit": "kJ/mol", "stderr": round(float(m.group(2)), 3),
                                                 "definition": "ΔH_ads from energy/particle fluctuations; isosteric heat Qst = -ΔH"}
                break
        if "uptake" not in out:
            raise AdapterError("RASPA2 finished but no absolute loading could be parsed from its output.")
        out.update({
            "conditions": {"gas": molecule, "temperature_K": T, "pressure_bar": P_bar},
            "settings": {"method": "Grand-canonical Monte Carlo (RASPA2)", "forcefield": ff, "adsorbate_model": f"TraPPE {molecule}",
                         "cutoff_A": cutoff, "unit_cells": cells, "cycles": cycles, "initialization_cycles": init_cycles,
                         "framework_charges": "from the input CIF (_atom_site_charge)" if has_charges else "none",
                         "framework": "rigid"},
            "structure": atoms_to_dict(atoms),
        })
        warnings = ["Classical GCMC with a generic force field (UFF-type framework, TraPPE adsorbate) on a rigid framework: "
                    "a simulation estimate, not a measurement. Generic force fields are known to miss strong specific binding (e.g. open metal sites)."]
        if not has_charges and molecule in ("CO2", "N2", "CO", "H2S", "O2"):
            warnings.append(f"The framework has no partial charges, so framework–{molecule} electrostatics are omitted. "
                            "For quadrupolar gases such as CO2 this usually underestimates uptake; supply a CIF with _atom_site_charge (e.g. from EQeq or DDEC) to include them.")
        if cycles < 5000:
            warnings.append(f"Short run ({cycles} production cycles) for interactive use; the stderr shows the statistical uncertainty. Publication-quality numbers need longer runs.")
        return {"outputs": out, "warnings": warnings}
