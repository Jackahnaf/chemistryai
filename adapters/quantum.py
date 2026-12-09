"""Ab initio / DFT reference adapter (PySCF)."""
from __future__ import annotations

from .base import Adapter, AdapterError, InputError
from .structures import atoms_to_dict, parse_structure

HARTREE_EV = 27.211386245988
BOHR_A = 0.529177210903


class PySCFAdapter(Adapter):
    packages = ("pyscf", "ase", "rdkit")
    max_atoms = 25
    ALLOWED_BASIS = ("sto-3g", "6-31g", "6-31g*", "def2-svp", "def2-tzvp", "cc-pvdz")
    ALLOWED_XC = ("hf", "pbe", "pbe0", "b3lyp", "tpss", "wb97x-d3", "m06-2x")

    def load(self):
        import pyscf  # noqa: F401

    def _mol(self, inputs, params):
        from pyscf import gto

        atoms = parse_structure(inputs, require_periodic=False, max_atoms=self.max_atoms)
        basis = str(params.get("basis", self.config.get("basis", "def2-svp"))).lower()
        if basis not in self.ALLOWED_BASIS:
            raise InputError(f"basis must be one of {list(self.ALLOWED_BASIS)}")
        charge = int(inputs.get("charge", 0) or 0)
        spin = int(inputs.get("unpaired_electrons", 0) or 0)
        mol = gto.M(
            atom=[(s, tuple(p)) for s, p in zip(atoms.get_chemical_symbols(), atoms.get_positions())],
            basis=basis, charge=charge, spin=spin, verbose=0, unit="Angstrom",
        )
        return mol, atoms, basis

    def task_atomistic_single_point(self, inputs, params):
        from pyscf import dft, scf

        mol, atoms, basis = self._mol(inputs, params)
        xc = str(params.get("xc", self.config.get("xc", "pbe0"))).lower()
        if xc not in self.ALLOWED_XC:
            raise InputError(f"xc must be one of {list(self.ALLOWED_XC)}")
        if mol.nao > 260:
            raise InputError(f"This system needs {mol.nao} basis functions; this CPU deployment caps it at 260. Use a smaller molecule or basis.")
        restricted = mol.spin == 0
        if xc == "hf":
            mf = scf.RHF(mol) if restricted else scf.UHF(mol)
            method = "HF"
        else:
            mf = dft.RKS(mol) if restricted else dft.UKS(mol)
            mf.xc = xc
            method = f"DFT/{xc.upper()}"
        e = float(mf.kernel())
        if not mf.converged:
            raise AdapterError("SCF did not converge for this system; try a different basis, charge or spin.")
        grad = mf.nuc_grad_method().kernel()          # Hartree/Bohr
        forces = (-grad * HARTREE_EV / BOHR_A)
        import numpy as np
        f = np.asarray(forces)
        return {"outputs": {
            "energy": {"value": e * HARTREE_EV, "unit": "eV", "definition": f"total electronic energy, {method}/{basis}"},
            "energy_hartree": {"value": round(e, 8), "unit": "Hartree"},
            "energy_per_atom": {"value": e * HARTREE_EV / len(atoms), "unit": "eV/atom"},
            "forces": {"value": f.round(6).tolist(), "unit": "eV/Å"},
            "max_force": {"value": float(np.linalg.norm(f, axis=1).max()), "unit": "eV/Å"},
            "method": method, "basis": basis, "n_basis_functions": int(mol.nao),
            "homo_lumo_gap": {"value": self._gap(mf), "unit": "eV"},
            "structure": atoms_to_dict(atoms),
        }, "warnings": [
            "Absolute electronic energies are only comparable between calculations with the identical method, basis set and geometry; they are on a different scale from machine-learned potentials.",
            "No geometry optimisation, no dispersion correction unless the functional includes one, no solvent model.",
        ]}

    @staticmethod
    def _gap(mf):
        import numpy as np
        mo_e, occ = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
        if mo_e.ndim == 2:  # unrestricted
            mo_e, occ = mo_e.reshape(-1), occ.reshape(-1)
        homo = mo_e[occ > 0].max()
        lumo = mo_e[occ == 0].min()
        return round(float((lumo - homo) * HARTREE_EV), 4)
