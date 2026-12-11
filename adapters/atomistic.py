"""Generic adapter for any model that exposes an ASE Calculator.

One shared implementation of single-point, geometry optimisation and short MD;
each model subclass only says how to build its calculator. This is the pattern
that lets the registry grow to many interatomic potentials without new task code.
"""
from __future__ import annotations

import time

from .base import Adapter, AdapterError, InputError
from .structures import atoms_to_dict, check_elements, parse_structure

EV_A3_TO_GPA = 160.21766208


def count_parameters(obj, depth: int = 3) -> int:
    """Number of learned parameters in the torch modules reachable from a calculator.

    Reported with every result as evidence that a real network (not a stub) produced it.
    Returns 0 for non-torch calculators (xTB, force fields).
    """
    try:
        import torch
    except ImportError:
        return 0
    seen, total = set(), 0

    def walk(o, d):
        nonlocal total
        if o is None or id(o) in seen or d < 0:
            return
        seen.add(id(o))
        if isinstance(o, torch.nn.Module):
            total += sum(p.numel() for p in o.parameters())
            return
        if isinstance(o, (list, tuple)):
            for x in o:
                walk(x, d - 1)
            return
        for v in getattr(o, "__dict__", {}).values():
            if isinstance(v, (torch.nn.Module, list, tuple)) or hasattr(v, "__dict__"):
                walk(v, d - 1)

    walk(obj, depth)
    return total


class ASECalculatorAdapter(Adapter):
    periodic: bool | None = None          # True: crystals only, False: molecules only, None: both
    elements: list[str] | None = None     # restrict supported elements
    max_atoms = 1000
    packages = ("ase",)

    def make_calculator(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def load(self):
        self.calc = self.make_calculator()

    def weights_version(self):
        out = super().weights_version()
        n = count_parameters(getattr(self, "calc", None))
        if n:
            out["n_parameters"] = str(n)
        return out

    # ------------------------------------------------------------------ helpers
    def _atoms(self, inputs):
        atoms = parse_structure(inputs, require_periodic=self.periodic, max_atoms=int(self.config.get("max_atoms", self.max_atoms)))
        check_elements(atoms, self.elements)
        charge = int(inputs.get("charge", 0) or 0)
        if charge and not self.config.get("supports_charge"):
            raise InputError("This model does not support charged systems (charge must be 0).")
        atoms.calc = self.calc
        return atoms

    def _props(self, atoms) -> dict:
        import numpy as np

        e = float(atoms.get_potential_energy())
        f = np.asarray(atoms.get_forces())
        out = {
            "energy": {"value": e, "unit": "eV"},
            "energy_per_atom": {"value": e / len(atoms), "unit": "eV/atom"},
            "forces": {"value": f.round(6).tolist(), "unit": "eV/Å"},
            "max_force": {"value": float(np.linalg.norm(f, axis=1).max()), "unit": "eV/Å"},
        }
        if atoms.pbc.all():
            try:
                s = atoms.get_stress(voigt=True) * EV_A3_TO_GPA
                out["stress"] = {"value": [round(float(x), 6) for x in s], "unit": "GPa", "note": "Voigt order xx,yy,zz,yz,xz,xy; ASE sign convention"}
            except Exception:  # noqa: BLE001  (some calculators lack stress)
                pass
        return out

    # -------------------------------------------------------------------- tasks
    def task_atomistic_single_point(self, inputs, params):
        atoms = self._atoms(inputs)
        return {"outputs": {**self._props(atoms), "structure": atoms_to_dict(atoms)}}

    def task_atomistic_relax(self, inputs, params):
        from ase.optimize import BFGS, FIRE

        atoms = self._atoms(inputs)
        fmax = float(params.get("fmax", 0.05))
        steps = min(int(params.get("max_steps", 200)), 1000)
        relax_cell = bool(params.get("relax_cell", atoms.pbc.all())) and atoms.pbc.all()
        e0 = float(atoms.get_potential_energy())
        init = atoms_to_dict(atoms)
        target = atoms
        if relax_cell:
            from ase.filters import FrechetCellFilter
            target = FrechetCellFilter(atoms)
        opt_cls = FIRE if params.get("optimizer", "BFGS").upper() == "FIRE" else BFGS
        opt = opt_cls(target, logfile=None)
        traj = []
        opt.attach(lambda: traj.append(float(atoms.get_potential_energy())), interval=1)
        converged = bool(opt.run(fmax=fmax, steps=steps))
        props = self._props(atoms)
        out = {
            **props,
            "initial_energy": {"value": e0, "unit": "eV"},
            "relaxation_energy": {"value": props["energy"]["value"] - e0, "unit": "eV"},
            "converged": converged,
            "n_steps": opt.get_number_of_steps(),
            "settings": {"optimizer": opt_cls.__name__, "fmax_eV_per_A": fmax, "max_steps": steps, "relax_cell": relax_cell},
            "energy_trajectory": {"value": traj, "unit": "eV"},
            "initial_structure": init,
            "structure": atoms_to_dict(atoms),
        }
        warnings = [] if converged else [f"Optimisation did not converge to fmax={fmax} eV/Å within {steps} steps."]
        return {"outputs": out, "warnings": warnings}

    def task_atomistic_md(self, inputs, params):
        import numpy as np
        from ase import units
        from ase.md.langevin import Langevin
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

        atoms = self._atoms(inputs)
        T = float(params.get("temperature_K", 300))
        dt = float(params.get("timestep_fs", 1.0))
        steps = min(int(params.get("steps", 100)), int(self.config.get("max_md_steps", 500)))
        every = max(1, steps // 50)
        rng = np.random.default_rng(int(params.get("seed", 0)))
        MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
        dyn = Langevin(atoms, dt * units.fs, temperature_K=T, friction=float(params.get("friction_per_fs", 0.01)) / units.fs, rng=rng)
        rec = {"step": [], "time_fs": [], "potential_energy_eV": [], "kinetic_energy_eV": [], "temperature_K": []}

        def log():
            rec["step"].append(dyn.nsteps)
            rec["time_fs"].append(round(dyn.nsteps * dt, 3))
            rec["potential_energy_eV"].append(float(atoms.get_potential_energy()))
            rec["kinetic_energy_eV"].append(float(atoms.get_kinetic_energy()))
            rec["temperature_K"].append(float(atoms.get_temperature()))

        dyn.attach(log, interval=every)
        t = time.time()
        log()
        dyn.run(steps)
        return {
            "outputs": {
                "trajectory": rec,
                "settings": {"ensemble": "NVT (Langevin)", "temperature_K": T, "timestep_fs": dt, "steps": steps, "seed": int(params.get("seed", 0))},
                "wall_time_s": round(time.time() - t, 2),
                "structure": atoms_to_dict(atoms),
            },
            "warnings": ["Short demonstration MD on CPU; not equilibrated and not suitable for computing converged properties."],
        }


# ----------------------------------------------------------------------------- models
class CHGNetAdapter(ASECalculatorAdapter):
    # CHGNet's graph construction needs a periodic cell: an isolated molecule raises a
    # singular-matrix error (found by scripts/audit_models.py), so molecules are refused.
    periodic = True
    packages = ("chgnet", "torch", "ase", "pymatgen")

    def make_calculator(self):
        from chgnet.model import CHGNet, CHGNetCalculator
        model = CHGNet.load(model_name=self.config.get("version", "0.3.0"), verbose=False)
        return CHGNetCalculator(model=model, use_device="cpu")

    def task_materials_magmom(self, inputs, params):
        from chgnet.model import CHGNet  # noqa: F401
        from pymatgen.io.ase import AseAtomsAdaptor
        atoms = self._atoms(inputs)
        if not atoms.pbc.all():
            raise InputError("Magnetic moment prediction needs a periodic crystal.")
        struct = AseAtomsAdaptor.get_structure(atoms)
        pred = self.calc.model.predict_structure(struct)
        return {"outputs": {
            "magmoms": {"value": [round(float(x), 4) for x in pred["m"]], "unit": "μB", "per_site": atoms.get_chemical_symbols()},
            "energy_per_atom": {"value": float(pred["e"]), "unit": "eV/atom"},
        }}


class MACEMPAdapter(ASECalculatorAdapter):
    periodic = None
    packages = ("mace-torch", "torch", "e3nn", "ase")

    def make_calculator(self):
        from mace.calculators import mace_mp
        return mace_mp(model=self.config.get("variant", "medium"), default_dtype="float64", device="cpu")


class MACEOFFAdapter(ASECalculatorAdapter):
    periodic = False
    elements = ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
    packages = ("mace-torch", "torch", "e3nn", "ase", "rdkit")

    def make_calculator(self):
        from mace.calculators import mace_off
        return mace_off(model=self.config.get("variant", "small"), default_dtype="float64", device="cpu")


class SevenNetAdapter(ASECalculatorAdapter):
    periodic = None
    packages = ("sevenn", "torch", "e3nn", "ase")

    def make_calculator(self):
        from sevenn.calculator import SevenNetCalculator
        return SevenNetCalculator(self.config.get("variant", "7net-0"), device="cpu")


class MatterSimAdapter(ASECalculatorAdapter):
    periodic = None
    packages = ("mattersim", "torch", "ase")

    def make_calculator(self):
        from mattersim.forcefield import MatterSimCalculator
        return MatterSimCalculator(load_path=self.config.get("variant", "MatterSim-v1.0.0-1M.pth"), device="cpu")


class MatGLPESAdapter(ASECalculatorAdapter):
    periodic = None
    packages = ("matgl", "torch", "ase")

    def make_calculator(self):
        import os

        import matgl
        from matgl.ext.ase import PESCalculator
        path = os.path.join(os.environ["CHEMISTRYAI_ROOT"], "weights", "matgl", self.config["weights"])
        if not os.path.exists(os.path.join(path, "model.pt")):
            raise AdapterError(f"MatGL weights not found at {path}. Run scripts/fetch_weights.sh.", "weights_missing")
        return PESCalculator(matgl.load_model(path))


class OrbAdapter(ASECalculatorAdapter):
    periodic = None
    packages = ("orb-models", "torch", "ase")

    def make_calculator(self):
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator
        variant = self.config.get("variant", "orb_v3_conservative_inf_mpa")
        model, atoms_adapter = getattr(pretrained, variant)(device="cpu", precision="float32-high")
        return ORBCalculator(model, atoms_adapter, device="cpu")


class ANIAdapter(ASECalculatorAdapter):
    periodic = False
    elements = ["H", "C", "N", "O", "F", "S", "Cl"]
    packages = ("torchani", "torch", "ase")

    def make_calculator(self):
        import torchani
        return torchani.models.ANI2x().ase()


class XTBAdapter(ASECalculatorAdapter):
    periodic = False  # tblite supports PBC, but this integration is limited to molecules
    max_atoms = 200
    packages = ("tblite", "ase", "rdkit")

    def make_calculator(self):
        from tblite.ase import TBLite
        return TBLite(method=self.config.get("method", "GFN2-xTB"), verbosity=0)

    def _atoms(self, inputs):
        atoms = super()._atoms(inputs)
        charge = int(inputs.get("charge", 0) or 0)
        uhf = int(inputs.get("unpaired_electrons", 0) or 0)
        from tblite.ase import TBLite
        atoms.calc = TBLite(method=self.config.get("method", "GFN2-xTB"), charge=charge, multiplicity=uhf + 1, verbosity=0)
        return atoms


class MatGLPropertyAdapter(Adapter):
    """Structure -> scalar property models shipped with MatGL (e.g. MEGNet formation energy)."""

    packages = ("matgl", "torch", "pymatgen")

    def load(self):
        import os

        import matgl
        path = os.path.join(os.environ["CHEMISTRYAI_ROOT"], "weights", "matgl", self.config["weights"])
        if not os.path.exists(os.path.join(path, "model.pt")):
            raise AdapterError(f"MatGL weights not found at {path}. Run scripts/fetch_weights.sh.", "weights_missing")
        self.model = matgl.load_model(path)

    def _structure(self, inputs):
        from pymatgen.io.ase import AseAtomsAdaptor
        atoms = parse_structure(inputs, require_periodic=True, max_atoms=400)
        return AseAtomsAdaptor.get_structure(atoms), atoms

    def task_materials_formation_energy(self, inputs, params):
        struct, atoms = self._structure(inputs)
        val = float(self.model.predict_structure(struct))
        return {"outputs": {
            "formation_energy_per_atom": {"value": round(val, 5), "unit": "eV/atom",
                                          "definition": self.config.get("definition", "formation energy per atom vs elemental references")},
            "reference_dft": self.config.get("reference_dft", "unspecified"),
            "structure": atoms_to_dict(atoms),
        }, "warnings": ["Prediction is for the structure as given; the model was trained on DFT-relaxed structures, so relax first for best accuracy."]}
