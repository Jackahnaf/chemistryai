"""Protein structure analysis from PDB coordinates (Biopython)."""
from __future__ import annotations

from .base import Adapter, InputError
from .bio_sequence import AA3to1


def parse_pdb(text, field="structure"):
    """Parse a PDB document into a Biopython structure, with user-fixable errors."""
    import io
    import warnings as _w

    from Bio.PDB import PDBParser
    from Bio.PDB.PDBExceptions import PDBConstructionWarning

    if not text or not str(text).strip():
        raise InputError(f"'{field}' is empty; upload a protein structure in PDB format")
    if "ATOM" not in text and "HETATM" not in text:
        raise InputError(f"'{field}' contains no ATOM or HETATM records, so it is not a PDB coordinate file")
    with _w.catch_warnings():
        _w.simplefilter("ignore", PDBConstructionWarning)
        try:
            structure = PDBParser(QUIET=True).get_structure("input", io.StringIO(text))
        except Exception as e:  # noqa: BLE001
            raise InputError(f"'{field}' could not be parsed as PDB: {e}") from None
    if not list(structure.get_atoms()):
        raise InputError(f"'{field}' parsed but holds no atoms")
    return structure


def pick_chain(structure, chain_id):
    model = next(structure.get_models())
    chains = {c.id: c for c in model}
    if chain_id:
        if chain_id not in chains:
            raise InputError(f"chain {chain_id!r} is not in this structure; it has chains {', '.join(sorted(chains) or ['(none)'])}")
        return chains[chain_id]
    return next(iter(chains.values()))


class BiopythonStructureAdapter(Adapter):
    packages = ("biopython", "numpy")

    def task_bio_structure_analysis(self, inputs, params):
        import numpy as np
        from Bio.PDB import PPBuilder
        from Bio.PDB.Polypeptide import is_aa

        structure = parse_pdb(inputs.get("structure"))
        model = next(structure.get_models())
        chain = pick_chain(structure, inputs.get("chain"))

        chain_rows = []
        for c in model:
            residues = [r for r in c if is_aa(r, standard=False)]
            seq = "".join(AA3to1.get(r.get_resname().strip().upper(), "X") for r in residues)
            chain_rows.append({"chain": c.id, "n_residues": len(residues),
                               "n_hetero": sum(1 for r in c if r.id[0] != " "),
                               "sequence": seq})

        residues = [r for r in chain if is_aa(r, standard=False)]
        if len(residues) < 3:
            raise InputError(f"chain {chain.id!r} has {len(residues)} amino-acid residues; at least 3 are needed")

        missing = [{"residue": f"{r.get_resname()}{r.id[1]}", "missing": [a for a in ("N", "CA", "C") if a not in r]}
                   for r in residues if not all(a in r for a in ("N", "CA", "C"))]
        coords = np.array([a.get_coord() for a in chain.get_atoms()], float)
        centre = coords.mean(axis=0)
        rg = float(np.sqrt(((coords - centre) ** 2).sum(axis=1).mean()))

        ca = np.array([r["CA"].get_coord() for r in residues if "CA" in r], float)
        rep = np.array([(r["CB"].get_coord() if "CB" in r else r["CA"].get_coord())
                        for r in residues if "CA" in r], float)
        d = np.linalg.norm(rep[:, None, :] - rep[None, :, :], axis=-1)
        sep = np.abs(np.arange(len(rep))[:, None] - np.arange(len(rep))[None, :])
        contact = (d < 8.0) & (sep >= 3)
        n_contacts = int(contact.sum() // 2)

        phi_psi, ss = [], []
        for poly in PPBuilder().build_peptides(chain):
            for r, (phi, psi) in zip(poly, poly.get_phi_psi_list()):
                p = None if phi is None else float(np.degrees(phi))
                s = None if psi is None else float(np.degrees(psi))
                phi_psi.append({"residue": f"{r.get_resname()}{r.id[1]}", "phi_deg": p, "psi_deg": s})
                ss.append(self._region(p, s))
        counted = [x for x in ss if x is not None]
        n = max(len(counted), 1)
        bfac = np.array([a.get_bfactor() for a in chain.get_atoms()], float)

        return {
            "outputs": {
                "method": "Coordinate analysis with Biopython; secondary structure from backbone dihedral angles",
                "n_models": len(list(structure.get_models())),
                "chains": chain_rows,
                "analysed_chain": chain.id,
                "n_residues": {"value": len(residues), "unit": "count"},
                "sequence": "".join(AA3to1.get(r.get_resname().strip().upper(), "X") for r in residues),
                "n_atoms": {"value": int(len(coords)), "unit": "count"},
                "radius_of_gyration_A": {"value": round(rg, 4), "unit": "A",
                                         "description": "All atoms of the analysed chain, unweighted by mass"},
                "end_to_end_distance_A": {"value": round(float(np.linalg.norm(ca[-1] - ca[0])), 4), "unit": "A",
                                          "description": "First to last CA"},
                "max_ca_ca_distance_A": {"value": round(float(np.max(np.linalg.norm(ca[:, None] - ca[None, :], axis=-1))), 4), "unit": "A"},
                "contacts": {"value": n_contacts, "unit": "count",
                             "description": "Residue pairs within 8 A (CB, or CA for glycine) separated by at least 3 in sequence"},
                "contact_order": {"value": round(float(np.sum(sep[np.triu(contact, 1)]) / max(n_contacts, 1) / len(rep)), 5),
                                  "unit": "fraction", "description": "Relative contact order (Plaxco 1998): mean sequence separation of contacts over chain length"},
                "helix_fraction": {"value": round(sum(1 for x in counted if x == "helix") / n, 4), "unit": "fraction"},
                "extended_fraction": {"value": round(sum(1 for x in counted if x == "extended") / n, 4), "unit": "fraction"},
                "other_fraction": {"value": round(sum(1 for x in counted if x == "other") / n, 4), "unit": "fraction"},
                "backbone_dihedrals": phi_psi[:500],
                "missing_backbone_atoms": missing[:50],
                "b_factor": {"mean": round(float(bfac.mean()), 3), "min": round(float(bfac.min()), 3),
                             "max": round(float(bfac.max()), 3),
                             "note": "In a predicted structure this column usually carries pLDDT, not a crystallographic B factor"},
                "deterministic": True,
            },
            "warnings": ["Secondary structure is assigned from (phi, psi) regions only, not from backbone hydrogen "
                         "bonds, so these fractions differ from DSSP and should not be reported as DSSP output.",
                         "Only one chain is analysed at a time; inter-chain contacts and symmetry mates are not considered."]
            + ([f"{len(missing)} residues are missing backbone atoms; dihedral-based measures skip them."] if missing else []),
        }

    @staticmethod
    def _region(phi, psi):
        if phi is None or psi is None:
            return None
        if -160 <= phi <= -20 and -120 <= psi <= 50:
            return "helix"
        if -180 <= phi <= -40 and (80 <= psi <= 180 or -180 <= psi <= -150):
            return "extended"
        return "other"
