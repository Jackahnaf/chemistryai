"""Input parsing / conversion helpers for atomistic structures (uses ASE lazily)."""
from __future__ import annotations

import io

from .base import InputError

MAX_ATOMS_DEFAULT = 300


def parse_structure(inputs: dict, *, require_periodic: bool | None = None, max_atoms: int = MAX_ATOMS_DEFAULT):
    """Return an ase.Atoms from inputs.

    Accepted keys: ``structure`` (text) + ``format`` ('cif' | 'xyz' | 'extxyz' | 'poscar' | 'pdb'),
    or ``smiles`` (molecule; 3D embedded with RDKit ETKDG + MMFF if RDKit is available).
    """
    from ase.io import read

    if inputs.get("smiles"):
        atoms = smiles_to_atoms(inputs["smiles"])
    else:
        text = inputs.get("structure")
        fmt = (inputs.get("format") or "").lower().strip()
        if not text or not text.strip():
            raise InputError("No structure provided. Supply 'structure' text (CIF/XYZ/POSCAR) or 'smiles'.")
        if not fmt:
            fmt = sniff_format(text)
        fmt_map = {"cif": "cif", "xyz": "extxyz", "extxyz": "extxyz", "poscar": "vasp", "vasp": "vasp", "pdb": "proteindatabank"}
        if fmt not in fmt_map:
            raise InputError(f"Unsupported structure format '{fmt}'. Use one of: cif, xyz, poscar, pdb.")
        try:
            atoms = read(io.StringIO(text), format=fmt_map[fmt], index=0)
        except Exception as e:  # noqa: BLE001
            # plain xyz fallback
            if fmt_map[fmt] == "extxyz":
                try:
                    atoms = read(io.StringIO(text), format="xyz", index=0)
                except Exception as e2:  # noqa: BLE001
                    raise InputError(f"Could not parse XYZ: {e2}") from e2
            else:
                raise InputError(f"Could not parse {fmt.upper()}: {e}") from e
    n = len(atoms)
    if n == 0:
        raise InputError("Structure contains no atoms.")
    if n > max_atoms:
        raise InputError(f"Structure has {n} atoms; this deployment limits CPU runs to {max_atoms} atoms.")
    periodic = bool(atoms.pbc.any())
    if require_periodic is True and not periodic:
        raise InputError("This model/task expects a periodic crystal (CIF/POSCAR with a unit cell).")
    if require_periodic is False and periodic:
        raise InputError("This model/task expects an isolated molecule (XYZ or SMILES), not a periodic cell.")
    return atoms


def sniff_format(text: str) -> str:
    t = text.lstrip()
    low = t.lower()
    if "_cell_length_a" in low or low.startswith("data_"):
        return "cif"
    first = t.splitlines()[0].strip()
    if first.isdigit():
        return "xyz"
    if low.startswith(("atom", "hetatm", "header", "crystal1", "remark")):
        return "pdb"
    return "poscar"


def smiles_to_atoms(smiles: str, seed: int = 42):
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as e:
        raise InputError("SMILES input needs RDKit, which is not installed in this model's environment; provide XYZ instead.") from e
    from ase import Atoms

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InputError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise InputError("RDKit could not embed a 3D conformer for this SMILES.")
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:  # noqa: BLE001
        pass
    conf = mol.GetConformer()
    return Atoms(symbols=[a.GetSymbol() for a in mol.GetAtoms()], positions=conf.GetPositions())


def atoms_to_dict(atoms) -> dict:
    """Serialise atoms for the UI (positions in Å)."""
    from ase.io import write

    buf = io.StringIO()
    write(buf, atoms, format="extxyz")
    d = {
        "symbols": atoms.get_chemical_symbols(),
        "formula": atoms.get_chemical_formula(),
        "n_atoms": len(atoms),
        "positions": atoms.get_positions().round(5).tolist(),
        "pbc": [bool(x) for x in atoms.pbc],
        "xyz": buf.getvalue(),
    }
    if atoms.pbc.any():
        d["cell"] = atoms.cell.array.round(5).tolist()
        d["cell_lengths_angles"] = [round(float(x), 4) for x in atoms.cell.cellpar()]
        d["volume_A3"] = round(float(atoms.get_volume()), 4)
        d["cif"] = atoms_to_p1_cif(atoms)
    return d


def atoms_to_p1_cif(atoms, title: str = "chemistryai") -> str:
    """Minimal, explicit P1 CIF writer (fractional coordinates, no symmetry).

    Written by hand because ASE's CIF writer changed its text/bytes behaviour across
    versions, and downstream codes (Zeo++, RASPA2) only need a plain P1 cell.
    """
    a, b, c, al, be, ga = atoms.cell.cellpar()
    lines = [f"data_{title}", "_symmetry_space_group_name_H-M    'P 1'", "_symmetry_Int_Tables_number      1",
             f"_cell_length_a    {a:.6f}", f"_cell_length_b    {b:.6f}", f"_cell_length_c    {c:.6f}",
             f"_cell_angle_alpha {al:.6f}", f"_cell_angle_beta  {be:.6f}", f"_cell_angle_gamma {ga:.6f}",
             "loop_", "_symmetry_equiv_pos_as_xyz", "  'x, y, z'",
             "loop_", "_atom_site_label", "_atom_site_type_symbol",
             "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"]
    for i, (s, f) in enumerate(zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions(wrap=True))):
        lines.append(f"{s}{i + 1} {s} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}")
    return "\n".join(lines) + "\n"


def check_elements(atoms, allowed: list[str] | None):
    if not allowed:
        return
    bad = sorted(set(atoms.get_chemical_symbols()) - set(allowed))
    if bad:
        raise InputError(f"Elements {bad} are outside this model's supported set {allowed}.")
