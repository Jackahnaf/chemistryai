"""Deterministic structure tools (no learned parameters).

These are ChemistryAI's own utilities, used by the agent to understand uploaded
structures and to build inputs for multi-step workflows. They are registered as
tools, not models, and every output says exactly what was done.
"""
from __future__ import annotations

from collections import Counter

from .base import Adapter, InputError
from .structures import atoms_to_dict, parse_structure

METALS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce",
    "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Th", "U",
}
ORGANIC = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se"}


def _bond_graph(atoms, scale=1.15):
    from ase.neighborlist import natural_cutoffs, neighbor_list
    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=scale), self_interaction=False)
    adj = [set() for _ in range(len(atoms))]
    for a, b in zip(i, j):
        adj[a].add(int(b))
    return adj


def _components(adj, allowed):
    seen, comps = set(), []
    for s in allowed:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y in allowed and y not in seen:
                    seen.add(y)
                    stack.append(y)
        comps.append(sorted(comp))
    return comps


def _formula(symbols):
    c = Counter(symbols)
    order = (["C", "H"] if "C" in c else []) + sorted(k for k in c if k not in ("C", "H") or "C" not in c)
    return "".join(f"{k}{c[k] if c[k] > 1 else ''}" for k in order if k in c)


def _linkers(atoms):
    """Organic linkers of a framework: carbon-containing components once metal bonds are cut."""
    sym = atoms.get_chemical_symbols()
    adj = _bond_graph(atoms)
    nonmetal = {i for i, s in enumerate(sym) if s not in METALS}
    comps = _components(adj, nonmetal)
    linkers = [c for c in comps if any(sym[i] == "C" for i in c) and len(c) >= 4]
    metal_bonds = {}
    for k, c in enumerate(linkers):
        metal_bonds[k] = sorted({j for i in c for j in adj[i] if sym[j] in METALS})
    return linkers, comps, adj, metal_bonds


class StructureToolsAdapter(Adapter):
    packages = ("ase", "numpy")

    def task_structure_inspect(self, inputs, params):
        import numpy as np
        from ase.neighborlist import neighbor_list

        atoms = parse_structure(inputs, max_atoms=20000)
        sym = atoms.get_chemical_symbols()
        periodic = bool(atoms.pbc.all())
        elements = sorted(set(sym))
        out = {
            "formula": atoms.get_chemical_formula(mode="hill"),
            "n_atoms": len(atoms),
            "elements": elements,
            "composition": dict(Counter(sym)),
            "periodic": periodic,
            "has_metal": any(s in METALS for s in elements),
            "has_carbon": "C" in elements,
        }
        warnings = []
        if len(atoms) > 1:
            _, _, d = neighbor_list("ijd", atoms, 3.0)
            dmin = float(d.min()) if len(d) else None
            out["min_interatomic_distance"] = {"value": round(dmin, 4) if dmin else None, "unit": "Å"}
            if dmin is not None and dmin < 0.6:
                warnings.append(f"Two atoms are only {dmin:.2f} Å apart: the structure likely has overlapping or duplicated sites (partial occupancy or disorder in the CIF).")
        if periodic:
            vol = float(atoms.get_volume())
            mass = float(atoms.get_masses().sum())
            out["cell_lengths_angles"] = [round(float(x), 4) for x in atoms.cell.cellpar()]
            out["volume"] = {"value": round(vol, 3), "unit": "Å³"}
            out["density"] = {"value": round(mass / vol * 1.66053906660, 4), "unit": "g/cm³"}
        kind = "molecule"
        if periodic:
            kind = "inorganic crystal"
            if out["has_metal"] and "C" in elements and len(atoms) >= 40:
                linkers, _, _, _ = _linkers(atoms)
                if linkers:
                    kind = "metal-organic framework (heuristic)"
                    cnt = Counter(_formula([sym[i] for i in c]) for c in linkers)
                    out["organic_linkers"] = [{"formula": f, "count": n} for f, n in cnt.items()]
            elif not out["has_metal"] and set(elements) <= {"Si", "O", "Al", "P", "H"} and "O" in elements and len(atoms) > 30:
                kind = "zeolite-like framework (heuristic)"
            elif set(elements) <= ORGANIC and "C" in elements:
                kind = "molecular crystal / organic framework (heuristic)"
        out["structure_kind"] = kind
        out["structure"] = atoms_to_dict(atoms)
        return {"outputs": out, "warnings": warnings + (["The structure-kind label is a heuristic from composition and bonding, not a classification model."] if "heuristic" in kind else [])}

    def task_structure_missing_linker(self, inputs, params):
        import numpy as np

        atoms = parse_structure(inputs, require_periodic=True, max_atoms=20000)
        sym = atoms.get_chemical_symbols()
        if not any(s in METALS for s in sym):
            raise InputError("No metal atoms found: this does not look like a metal-organic framework, so there are no linkers to remove.")
        linkers, _, _, metal_bonds = _linkers(atoms)
        if not linkers:
            raise InputError("No organic linkers were identified (no carbon-containing component bonded between metal nodes).")
        n_remove = int(params.get("n_remove", 1))
        if not 1 <= n_remove < len(linkers):
            raise InputError(f"n_remove must be between 1 and {len(linkers) - 1} (this cell has {len(linkers)} linkers).")
        formulas = Counter(_formula([sym[i] for i in c]) for c in linkers)
        target = params.get("linker_formula") or formulas.most_common(1)[0][0]
        candidates = [k for k, c in enumerate(linkers) if _formula([sym[i] for i in c]) == target]
        if len(candidates) < n_remove:
            raise InputError(f"Only {len(candidates)} linker(s) with formula {target} found.")
        rng = np.random.default_rng(int(params.get("seed", 0)))
        chosen = sorted(int(x) for x in rng.choice(candidates, size=n_remove, replace=False))
        remove = sorted({i for k in chosen for i in linkers[k]})
        defect = atoms.copy()
        del defect[remove]
        removed_formula = _formula([sym[i] for i in remove])
        out = {
            "operation": "missing-linker defect: whole organic linker(s) deleted",
            "linkers_found": [{"formula": f, "count": n} for f, n in formulas.items()],
            "removed": {"n_linkers": n_remove, "linker_formula": target, "atoms_removed": len(remove),
                        "removed_formula": removed_formula, "linker_indices": chosen, "seed": int(params.get("seed", 0))},
            "undercoordinated_metal_sites": len({m for k in chosen for m in metal_bonds[k]}),
            "pristine": {"formula": atoms.get_chemical_formula(mode="hill"), "n_atoms": len(atoms)},
            "defective": {"formula": defect.get_chemical_formula(mode="hill"), "n_atoms": len(defect)},
            "defect_concentration": {"value": round(n_remove / len(linkers), 4), "unit": "fraction of linkers in the cell"},
            "structure": atoms_to_dict(defect),
        }
        return {"outputs": out, "warnings": [
            "The linker was deleted without capping groups, so the cell is no longer charge-balanced and the exposed metal sites are left bare. "
            "Real missing-linker defects are usually compensated (e.g. by OH⁻/H₂O or modulator such as formate); treat this as an idealised model.",
            "The defect cell has not been relaxed. Relax it with an interatomic potential before trusting energies.",
            "Linker identification is a bonding heuristic (covalent radii × 1.15 with metal bonds cut).",
        ]}

    def task_structure_supercell(self, inputs, params):
        atoms = parse_structure(inputs, require_periodic=True, max_atoms=20000)
        rep = params.get("repeat") or [2, 2, 2]
        if len(rep) != 3 or not all(1 <= int(x) <= 6 for x in rep):
            raise InputError("repeat must be three integers between 1 and 6.")
        sc = atoms.repeat([int(x) for x in rep])
        if len(sc) > 20000:
            raise InputError("Supercell would exceed 20,000 atoms.")
        return {"outputs": {"operation": f"supercell {rep}", "n_atoms": len(sc), "formula": sc.get_chemical_formula(mode="hill"),
                            "structure": atoms_to_dict(sc)}}
