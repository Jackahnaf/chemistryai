"""What one model's output has to be for another model to accept it.

A workflow is only worth having if the hand-over between two steps is scientifically defensible.
This module is the whole of that judgement, and nothing else in the package decides it:

  - KINDS          the kinds of scientific data that can travel between steps, each with the
                   representation it travels in and the units it travels in.
  - PORTS          which named values a finished task actually publishes, and where in the
                   result they are. A port is a promise about a real output field.
  - sinks()        what each task's input fields demand, read from the task contract and
                   sharpened where the field name alone does not say it (a 'structure' field on
                   a protein task demands a backbone; on a crystal task it demands a cell).
  - CONVERTERS     the hand-overs that are allowed, each with the reason it is scientifically
                   valid; and REFUSALS, the ones that look plausible and are not, each with the
                   reason it is refused and what to do instead.
  - facts()        what a value *actually* is, read from the value itself: periodic or not, how
                   many atoms, which elements, whether a protein backbone is present. Compatibility
                   is decided against these, not against a file extension.

Nothing here converts units silently and nothing here repairs data. A conversion either carries
the numbers across unchanged (a re-serialisation, a chain extracted from a PDB, a translated
reading frame) and says so in a note that is recorded with the run, or it is refused.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .tasks import TASKS

# --------------------------------------------------------------------------- kinds


@dataclass(frozen=True)
class Kind:
    id: str
    label: str
    carrier: str          # how the value travels: text | number | record
    units: str            # the units the value travels in, or "" where it has none
    description: str


KINDS: dict[str, Kind] = {k.id: k for k in [
    Kind("structure.atomic", "Atomic structure", "text", "Angstrom",
         "Atomic positions, and a unit cell when the structure is periodic. Travels as extended XYZ, "
         "which carries the Cartesian coordinates in Angstrom, the lattice vectors and the periodic "
         "boundary flags exactly as the producing model wrote them."),
    Kind("structure.protein", "Protein structure", "text", "Angstrom",
         "A biomolecular structure with chains and residues, travelling as PDB text."),
    Kind("sequence.protein", "Protein sequence", "text", "",
         "An amino-acid sequence in one-letter code."),
    Kind("sequence.nucleotide", "Nucleotide sequence", "text", "",
         "A DNA or RNA sequence in one-letter code."),
    Kind("smiles", "SMILES", "text", "",
         "A molecule as a SMILES string: connectivity and bond orders, no coordinates."),
    Kind("reaction_smiles", "Reaction SMILES", "text", "",
         "A reaction as reactant>agent>product SMILES."),
    Kind("mesh.tri2d", "2-D triangular mesh", "text", "metre",
         "A two-dimensional triangular finite-element mesh as a Gmsh ASCII file, vertices in metres."),
    Kind("number", "Number", "number", "declared per port",
         "A single number together with the unit the producing model reported."),
]}

# --------------------------------------------------------------------------- ports


@dataclass(frozen=True)
class Port:
    """A named value a finished task publishes, and where to find it in the result."""
    name: str
    kind: str
    path: str                      # dotted path into run["outputs"]; "[]" selects a list element
    label: str
    description: str
    unit: str = ""                 # for kind 'number': the unit the model reports it in
    #: what is statically known about the value, independent of the input (see facts())
    known: dict = field(default_factory=dict)
    #: when the value is one of a list, how a single element is chosen
    select: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "label": self.label, "unit": self.unit,
                "description": self.description, "known": self.known, "select": self.select,
                "kind_label": KINDS[self.kind].label, "kind_units": KINDS[self.kind].units}


_STRUCTURE_PORT = Port(
    "structure", "structure.atomic", "structure.xyz", "Structure",
    "The structure this run produced, as extended XYZ written by ASE: Cartesian coordinates in "
    "Angstrom plus the lattice and periodic flags when the structure is periodic.")

_MOLECULE_PORT = Port(
    "structure", "structure.atomic", "structure.xyz", "Lowest-energy conformer",
    "The lowest-energy conformer as XYZ, in Angstrom.", known={"periodic": False})

#: task id -> the values that task publishes for a later step.
PORTS: dict[str, tuple[Port, ...]] = {
    "atomistic.relax": (_STRUCTURE_PORT,),
    "atomistic.md": (Port("structure", "structure.atomic", "structure.xyz", "Final structure",
                          "The configuration at the last molecular-dynamics step, as extended XYZ."),),
    "atomistic.single_point": (Port("structure", "structure.atomic", "structure.xyz", "Structure as evaluated",
                                    "The geometry the energy was evaluated at, unchanged, as extended XYZ."),),
    "structure.supercell": (_STRUCTURE_PORT,),
    "structure.missing_linker": (Port("structure", "structure.atomic", "structure.xyz", "Defective structure",
                                      "The structure with the linker removed, as extended XYZ."),),
    "structure.inspect": (Port("structure", "structure.atomic", "structure.xyz", "Structure as read",
                               "The structure exactly as it was parsed, as extended XYZ."),),
    "molecule.conformer_optimization": (_MOLECULE_PORT,),
    "materials.formation_energy": (Port("structure", "structure.atomic", "structure.xyz", "Structure as evaluated",
                                        "The geometry the formation energy was evaluated at."),),
    "bio.protein_design": (
        Port("best_sequence", "sequence.protein", "best_sequence", "Best designed sequence",
             "The designed sequence the model scored best (lowest negative log-probability per residue).",
             select="lowest score"),
        Port("designed_sequences", "sequence.protein", "sequences[].sequence", "A designed sequence",
             "One of the designed sequences, chosen by its rank in the output.", select="by rank"),
        Port("native_sequence", "sequence.protein", "native_sequence", "Input chain's own sequence",
             "The sequence of the chain that was redesigned, read from the input structure. "
             "Published so a design can be aligned against what it replaced."),
        Port("best_score", "number", "best_score.value", "Best design score",
             "The best negative log-probability per designed residue.", unit="nats/residue"),
    ),
    "bio.sequence_analysis": (
        Port("longest_orf_peptide", "sequence.protein", "open_reading_frames[].peptide",
             "Longest open reading frame, translated",
             "The peptide of the longest open reading frame found in a nucleotide sequence, translated "
             "with the genetic code recorded in the run. Published only for DNA or RNA input.",
             select="longest open reading frame"),
    ),
    "bio.structure_prediction": (
        Port("structure", "structure.protein", "structure", "Predicted structure",
             "The predicted coordinates as PDB text."),
    ),
    "physics.fem_static": (
        Port("mesh", "mesh.tri2d", "mesh_gmsh", "Mesh actually solved on",
             "The triangular mesh this solve used, written back out as a Gmsh 2.2 ASCII file. A second "
             "solve that reads it works on exactly the same discretisation, which is what makes two "
             "fields on one geometry comparable."),
        Port("peak_value", "number", "peak_value.value", "Peak field value",
             "The largest temperature rise, or the largest displacement magnitude.", unit="per problem"),
    ),
    "physics.pde_solve": (
        Port("degrees_of_freedom", "number", "degrees_of_freedom.value", "Degrees of freedom",
             "The size of the discretisation used.", unit="count"),
    ),
}


def ports_for(task_id: str) -> tuple[Port, ...]:
    return PORTS.get(task_id, ())


def port(task_id: str, name: str) -> Port | None:
    return next((p for p in ports_for(task_id) if p.name == name), None)


# --------------------------------------------------------------------------- sinks (inputs)


@dataclass(frozen=True)
class Sink:
    """An input field of a task, expressed as a demand on the data rather than on a file name."""
    task: str
    field: str
    kind: str
    required: bool
    label: str
    description: str
    periodic: bool | None = None       # None: either is accepted
    needs_backbone: bool = False
    #: fields that are alternatives to each other (a structure or a SMILES, a model or an SBML file)
    alternatives: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"task": self.task, "field": self.field, "kind": self.kind, "required": self.required,
                "label": self.label, "description": self.description, "periodic": self.periodic,
                "needs_backbone": self.needs_backbone, "alternatives": list(self.alternatives),
                "kind_label": KINDS[self.kind].label}


#: Field types in the task contract that carry a kind of data on their own.
_TYPE_KIND = {"smiles": "smiles", "reaction_smiles": "reaction_smiles", "sequence": "sequence.protein"}

#: Where the field name and the task together say more than the declared type does.
_FIELD_KIND: dict[tuple[str, str], tuple[str, dict]] = {
    ("bio.structure_analysis", "structure"): ("structure.protein", {"needs_backbone": True}),
    ("bio.protein_design", "structure"): ("structure.protein", {"needs_backbone": True}),
    ("bio.docking", "receptor"): ("structure.protein", {"needs_backbone": True}),
    ("physics.fem_static", "mesh"): ("mesh.tri2d", {}),
    ("materials.adsorption", "structure"): ("structure.atomic", {"periodic": True}),
    ("materials.structure_descriptors", "structure"): ("structure.atomic", {"periodic": True}),
    ("structure.missing_linker", "structure"): ("structure.atomic", {"periodic": True}),
    ("structure.supercell", "structure"): ("structure.atomic", {"periodic": True}),
    ("materials.magmom", "structure"): ("structure.atomic", {"periodic": True}),
    # Formation energy per atom against elemental references, adsorption energies on a slab and the
    # property models in this registry are all defined for a periodic crystal, and every model that
    # executes these tasks here was trained on crystals.
    ("materials.formation_energy", "structure"): ("structure.atomic", {"periodic": True}),
    ("materials.property_prediction", "structure"): ("structure.atomic", {"periodic": True}),
    ("materials.catalysis", "structure"): ("structure.atomic", {"periodic": True}),
}

#: Sequence fields whose molecule type is not fixed by the task.
_EITHER_SEQUENCE = {"bio.sequence_analysis", "bio.sequence_alignment"}


def sinks(task_id: str) -> list[Sink]:
    """Every input field of a task that another step could fill, as a demand on the data."""
    t = TASKS[task_id]
    from .inputs import provide_one_of
    one_of = tuple(provide_one_of(task_id))
    out: list[Sink] = []
    for name, spec in t.input_schema.items():
        if spec.get("param") or name == "format":
            continue
        kind, extra = _FIELD_KIND.get((task_id, name), (None, {}))
        if kind is None:
            if spec.get("type") in _TYPE_KIND:
                kind = _TYPE_KIND[spec["type"]]
            elif name in ("structure", "receptor"):
                kind = "structure.atomic"
            else:
                continue                      # enums, images, tables: not fed from another step
        if kind == "sequence.protein" and task_id in _EITHER_SEQUENCE:
            # these tasks read DNA, RNA or protein and say which they found
            for k in ("sequence.protein", "sequence.nucleotide"):
                out.append(Sink(task_id, name, k, bool(spec.get("required")),
                                spec.get("description", ""), spec.get("description", ""),
                                alternatives=one_of))
            continue
        out.append(Sink(task_id, name, kind, bool(spec.get("required")), spec.get("description", ""),
                        spec.get("description", ""), periodic=extra.get("periodic"),
                        needs_backbone=bool(extra.get("needs_backbone")), alternatives=one_of))
    return out


def sink(task_id: str, field_name: str, kind: str | None = None) -> Sink | None:
    cands = [s for s in sinks(task_id) if s.field == field_name]
    if kind:
        cands = [s for s in cands if s.kind == kind] or cands
    return cands[0] if cands else None


# --------------------------------------------------------------------------- facts about a value


_AA3to1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}
_ELEMENTS = set(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf "
    "Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split())

_DNA, _RNA = set("ACGTN"), set("ACGUN")
_PROTEIN = set("ACDEFGHIKLMNPQRSTVWYXBZJUO*")
_ELEMENT = re.compile(r"^([A-Z][a-z]?)")


class DataProblem(Exception):
    """A value is not what the port promised, or not what the next step needs."""


def _xyz_facts(text: str) -> dict:
    lines = text.splitlines()
    if not lines or not lines[0].strip().isdigit():
        raise DataProblem("the value does not start with an atom count, so it is not an XYZ file")
    n = int(lines[0].strip())
    body = [ln for ln in lines[2:2 + n] if ln.strip()]
    if len(body) != n:
        raise DataProblem(f"the file declares {n} atoms but holds {len(body)} coordinate lines")
    symbols = []
    for ln in body:
        m = _ELEMENT.match(ln.strip())
        if not m:
            raise DataProblem(f"could not read an element symbol from the line {ln.strip()[:40]!r}")
        symbols.append(m.group(1))
    comment = (lines[1] if len(lines) > 1 else "").replace("'", '"')
    has_lattice = "Lattice=" in comment
    pbc = re.search(r'pbc="?\s*([TF])\s+([TF])\s+([TF])', comment)
    # ASE writes both Lattice and pbc for a periodic cell; a lattice with no pbc flags still means one
    periodic = has_lattice and (("T" in pbc.groups()) if pbc else True)
    return {"n_atoms": n, "elements": sorted(set(symbols)), "periodic": bool(periodic),
            "representation": "extxyz" if has_lattice else "xyz"}


def _cif_facts(text: str) -> dict:
    cell = re.findall(r"_cell_length_[abc]\s+([0-9.eE+-]+)", text)
    sites = len(re.findall(r"^\s*\w+\s+([A-Z][a-z]?)\s+[-0-9.]", text, re.M))
    if not cell:
        raise DataProblem("the value has no _cell_length_a, so it is not a CIF with a unit cell")
    return {"n_atoms": sites, "elements": sorted(set(re.findall(r"^\s*\w+\s+([A-Z][a-z]?)\s+[-0-9.]", text, re.M))),
            "periodic": True, "representation": "cif"}


def _pdb_facts(text: str) -> dict:
    atoms = [ln for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM"))]
    if not atoms:
        raise DataProblem("the value holds no ATOM or HETATM records, so it is not a PDB structure")
    chains: dict[str, dict] = {}
    for ln in atoms:
        ch = ln[21] if len(ln) > 21 and ln[21].strip() else "A"
        name = ln[12:16].strip()
        res = ln[17:20].strip()
        num = ln[22:27].strip()
        c = chains.setdefault(ch, {"residues": {}, "backbone": set()})
        c["residues"][num] = res
        if name in ("N", "CA", "C", "O"):
            c["backbone"].add((num, name))
    out_chains = {}
    for ch, c in chains.items():
        complete = sum(1 for num in c["residues"] if all((num, a) in c["backbone"] for a in ("N", "CA", "C", "O")))
        out_chains[ch] = {"n_residues": len(c["residues"]), "n_backbone_residues": complete,
                          "sequence": "".join(_AA3to1.get(c["residues"][k], "X") for k in c["residues"])}
    return {"n_atoms": len(atoms), "chains": out_chains,
            "has_backbone": any(c["n_backbone_residues"] >= 4 for c in out_chains.values()),
            "periodic": any(ln.startswith("CRYST1") for ln in text.splitlines()),
            "elements": sorted({(ln[76:78].strip() or ln[12:16].strip()[:1]).capitalize() for ln in atoms}),
            "representation": "pdb"}


def _mesh_facts(text: str) -> dict:
    if not text.lstrip().startswith("$MeshFormat"):
        raise DataProblem("the value does not begin with $MeshFormat, so it is not a Gmsh mesh file")
    m = re.search(r"\$Elements\s*\n\s*(\d+)", text)
    v = re.search(r"\$Nodes\s*\n\s*(\d+)", text)
    return {"n_elements": int(m.group(1)) if m else None, "n_vertices": int(v.group(1)) if v else None,
            "representation": "gmsh"}


def _sequence_facts(text: str, expect: str) -> dict:
    lines = [ln.strip() for ln in text.strip().splitlines()]
    header = lines[0][1:].strip() if lines and lines[0].startswith(">") else ""
    seq = "".join(ln for ln in lines if not ln.startswith(">")).replace(" ", "").replace("-", "").upper()
    if not seq:
        raise DataProblem("the value holds no sequence letters")
    letters = set(seq)
    bad = sorted(letters - (_DNA | _RNA | _PROTEIN))
    if bad:
        raise DataProblem(f"the value holds characters that are not sequence letters: {''.join(bad[:8])}")
    # What a sequence *is* cannot be settled by looking at its letters: a poly-alanine peptide is
    # spelled with the same A as DNA. The kind is therefore taken from the port that published the
    # value -- a protein design model publishes protein -- and the letters are only used to catch
    # the one unambiguous contradiction: a protein-only letter where a nucleotide is required.
    nucleotide_only = letters <= (_DNA | _RNA)
    if expect == "sequence.nucleotide" and not nucleotide_only:
        raise DataProblem(
            "the next step needs a nucleotide sequence, and this one holds "
            f"{''.join(sorted(letters - (_DNA | _RNA))[:8])}, which are amino-acid letters")
    molecule = ("protein" if expect == "sequence.protein" else
                "rna" if "U" in letters else "dna")
    return {"length": len(seq), "molecule": molecule, "header": header, "representation": "sequence",
            "letters_also_read_as_nucleotide": bool(nucleotide_only and expect == "sequence.protein")}


def facts(kind: str, value: Any) -> dict:
    """What this value actually is. Raises DataProblem when it is not the kind it claims to be."""
    if kind == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value != value:
            raise DataProblem("the value is not a finite number")
        return {"value": float(value)}
    if not isinstance(value, str) or not value.strip():
        raise DataProblem("the value is empty")
    if kind == "structure.atomic":
        t = value.lstrip()
        if "_cell_length_a" in t.lower() or t.lower().startswith("data_"):
            return _cif_facts(value)
        if t.startswith(("ATOM", "HETATM", "HEADER", "CRYST1", "REMARK")):
            return _pdb_facts(value)
        return _xyz_facts(value)
    if kind == "structure.protein":
        return _pdb_facts(value)
    if kind == "mesh.tri2d":
        return _mesh_facts(value)
    if kind in ("sequence.protein", "sequence.nucleotide"):
        return _sequence_facts(value, kind)
    if kind == "smiles":
        s = value.strip()
        if "\n" in s or " " in s:
            raise DataProblem("a SMILES string holds no spaces or line breaks")
        return {"length": len(s), "representation": "smiles"}
    if kind == "reaction_smiles":
        if ">" not in value:
            raise DataProblem("a reaction SMILES needs a '>' separating reactants from products")
        return {"representation": "reaction_smiles"}
    return {"representation": "text"}


# --------------------------------------------------------------------------- conversions


@dataclass(frozen=True)
class Conversion:
    """A value ready to be given to the next step, with the record of how it got there."""
    inputs: dict                 # the fields to set on the next step
    note: str                    # what was done, recorded with the run and shown to the researcher
    facts: dict = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Converter:
    from_kind: str
    to_kind: str
    name: str
    why_valid: str
    fn: Callable[[Any, dict, Sink, dict], Conversion]


def _structure_to_structure(value, fts, sink_: Sink, opts) -> Conversion:
    rep = fts.get("representation")
    fmt = {"extxyz": "xyz", "xyz": "xyz", "cif": "cif", "pdb": "pdb", "gmsh": None}.get(rep)
    if fmt is None:
        raise DataProblem(f"a structure in {rep!r} form cannot be handed to '{sink_.field}'")
    return Conversion(
        inputs={sink_.field: value, "format": fmt},
        note=f"The structure was passed on unchanged as {rep.upper()} and read back as {fmt.upper()}: "
             "the same Cartesian coordinates in Angstrom"
             + (", the same lattice vectors and the same periodic flags." if fts.get("periodic") else ", no unit cell."),
        facts=fts)


def _protein_to_structure(value, fts, sink_: Sink, opts) -> Conversion:
    return Conversion(inputs={sink_.field: value, "format": "pdb"},
                      note="The PDB structure was passed on unchanged; the next step reads the same atoms.",
                      facts=fts)


def _protein_to_sequence(value, fts, sink_: Sink, opts) -> Conversion:
    chains = fts.get("chains") or {}
    want = opts.get("chain")
    if want and want not in chains:
        raise DataProblem(f"chain {want!r} is not in this structure; it holds chains {', '.join(sorted(chains))}")
    ch = want or sorted(chains, key=lambda c: -chains[c]["n_residues"])[0]
    seq = chains[ch]["sequence"]
    if not seq or set(seq) == {"X"}:
        raise DataProblem(f"chain {ch!r} holds no standard amino-acid residues, so no sequence can be read from it")
    warnings = []
    if "X" in seq:
        warnings.append(f"{seq.count('X')} of the {len(seq)} residues in chain {ch} are not one of the standard "
                        "amino acids and were carried over as X.")
    return Conversion(
        inputs={sink_.field: f">chain_{ch}_from_structure\n{seq}\n"},
        note=f"The one-letter sequence of chain {ch} was read from the residue records of the structure "
             f"({len(seq)} residues, in the order they appear). No residue was added, removed or renamed; "
             "residues missing from the coordinates are missing from the sequence as well.",
        facts={"length": len(seq), "molecule": "protein", "chain": ch}, warnings=tuple(warnings))


def _sequence_to_sequence(value, fts, sink_: Sink, opts) -> Conversion:
    return Conversion(inputs={sink_.field: value},
                      note=f"The {fts.get('molecule', 'sequence')} sequence of {fts.get('length')} letters was "
                           "passed on letter for letter.",
                      facts=fts)


def _mesh_to_mesh(value, fts, sink_: Sink, opts) -> Conversion:
    return Conversion(inputs={sink_.field: value},
                      note=f"The mesh was passed on unchanged: {fts.get('n_elements')} elements and "
                           f"{fts.get('n_vertices')} vertices, vertex coordinates in metres, so the second solve "
                           "runs on exactly the same discretisation.",
                      facts=fts)


def _number_to_number(value, fts, sink_: Sink, opts) -> Conversion:
    return Conversion(inputs={sink_.field: float(value)},
                      note=f"The number was passed on unchanged in its own unit ({opts.get('unit') or 'unitless'}).",
                      facts=fts)


CONVERTERS: list[Converter] = [
    Converter("structure.atomic", "structure.atomic", "pass through",
              "Both sides speak the same thing: atomic positions in Angstrom, with the cell when there is one. "
              "The text is handed over as the producing model wrote it.", _structure_to_structure),
    Converter("structure.protein", "structure.atomic", "read PDB as atoms",
              "A protein structure is a set of atoms with coordinates in Angstrom; a task that asks for atoms can "
              "read it directly, and ASE parses PDB.", _protein_to_structure),
    Converter("structure.protein", "structure.protein", "pass through",
              "The same PDB text, unchanged.", _protein_to_structure),
    Converter("structure.protein", "sequence.protein", "read the chain's sequence",
              "The one-letter sequence of a chain is a direct reading of the residue names already in the "
              "structure. Nothing is predicted and no gap is filled.", _protein_to_sequence),
    Converter("sequence.protein", "sequence.protein", "pass through", "The same letters.", _sequence_to_sequence),
    Converter("sequence.nucleotide", "sequence.nucleotide", "pass through", "The same letters.", _sequence_to_sequence),
    Converter("mesh.tri2d", "mesh.tri2d", "pass through",
              "The same mesh file, so the second solve uses the same elements and the same vertices.", _mesh_to_mesh),
    Converter("number", "number", "pass through",
              "The same number in the same unit; a link between numbers of different units is refused.",
              _number_to_number),
]


@dataclass(frozen=True)
class Refusal:
    from_kind: str
    to_kind: str
    why: str
    instead: str


#: Hand-overs that look reasonable and are not. Each one is reported with its reason, so a
#: researcher is told why a connection cannot be made rather than being given a silent failure.
REFUSALS: tuple[Refusal, ...] = (
    Refusal("structure.atomic", "smiles",
            "Reading a SMILES string off a set of coordinates means guessing bonds, bond orders, "
            "protonation and charge. Those guesses are wrong often enough that the result would no longer "
            "be the molecule the first step computed.",
            "Give the SMILES to both steps from the workflow's own inputs, so each step starts from the same "
            "declared molecule."),
    Refusal("structure.protein", "smiles",
            "The same reason: bond perception from coordinates is a guess, and on a protein it is a very large one.",
            "Feed the structure to a task that takes a structure."),
    Refusal("smiles", "structure.atomic",
            "A SMILES string holds no coordinates. Turning one into a 3-D structure is a calculation in its own "
            "right (conformer generation and a force-field optimisation), not a format conversion, and its result "
            "depends on the method and the random seed.",
            "Add a conformer-optimisation step (molecule.conformer_optimization) and pass its structure on. The "
            "conformer then has a model, a version and a seed on record like any other step."),
    Refusal("structure.atomic", "sequence.protein",
            "A sequence can only be read from residue records. A plain atomic structure (XYZ, CIF, POSCAR) has "
            "element symbols and coordinates but no residues.",
            "Pass a PDB structure, whose residue records carry the sequence."),
    Refusal("sequence.protein", "structure.protein",
            "Going from sequence to structure is structure prediction, not a conversion.",
            "Add a structure-prediction step. No structure-prediction model executes in this deployment "
            "(see the unavailable models list), so this chain cannot be completed here."),
    Refusal("sequence.nucleotide", "sequence.protein",
            "A nucleotide sequence only becomes a peptide once a reading frame and a genetic code are chosen, "
            "which changes the data.",
            "Add a bio.sequence_analysis step: it finds the open reading frames and publishes the longest one's "
            "peptide, with the genetic code it used recorded in the run."),
    Refusal("structure.atomic", "structure.protein",
            "A task that asks for a protein structure needs residue and chain records with a complete "
            "N, CA, C, O backbone. A plain atomic structure carries element symbols and coordinates, and "
            "grouping those into residues would mean inventing the protein.",
            "Pass a PDB structure that keeps its residue records, or start the chain from a structure-prediction "
            "or structure-analysis step."),
    Refusal("mesh.tri2d", "structure.atomic",
            "A finite-element mesh is a discretisation of a continuum domain in metres. It has no atoms.", ""),
    Refusal("structure.atomic", "mesh.tri2d",
            "An atomic structure has no elements or connectivity a finite-element solver can use.", ""),
)


def declared_elements(text: str | None) -> set[str] | None:
    """The elements a model record names, when the record names them as symbols.

    Most records describe their coverage in words ("Z = 1-86", "common organic chemistry"). Those
    cannot be checked mechanically and are not treated as if they could be: only a plain list of
    element symbols is enforced, and anything else is left to the model's own validation, which
    knows its parameterisation.
    """
    if not text:
        return None
    tokens = [t for t in re.split(r"[,;/\s]+", text.strip()) if t]
    if not tokens or not all(t in _ELEMENTS for t in tokens):
        return None
    return set(tokens)


def converter_for(from_kind: str, to_kind: str) -> Converter | None:
    return next((c for c in CONVERTERS if c.from_kind == from_kind and c.to_kind == to_kind), None)


def refusal_for(from_kind: str, to_kind: str) -> Refusal | None:
    return next((r for r in REFUSALS if r.from_kind == from_kind and r.to_kind == to_kind), None)


# --------------------------------------------------------------------------- compatibility


@dataclass
class Compatibility:
    ok: bool
    reason: str = ""
    converter: str = ""
    why_valid: str = ""
    instead: str = ""
    checked_at_run_time: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reason": self.reason, "converter": self.converter,
                "why_valid": self.why_valid, "instead": self.instead,
                "checked_at_run_time": list(self.checked_at_run_time)}


def compatible(out: Port, dest: Sink, *, model_elements: str | None = None) -> Compatibility:
    """Can this port feed this field? Decided on the data the port carries, not on a file name."""
    conv = converter_for(out.kind, dest.kind)
    if conv is None:
        ref = refusal_for(out.kind, dest.kind)
        if ref:
            return Compatibility(False, ref.why, instead=ref.instead)
        return Compatibility(
            False,
            f"{KINDS[out.kind].label} is not the kind of data '{dest.field}' takes "
            f"({KINDS[dest.kind].label}), and no conversion between them is scientifically defined.")
    if out.kind == "number" and dest.kind == "number":
        return Compatibility(True, converter=conv.name, why_valid=conv.why_valid)

    later: list[str] = []
    known = out.known or {}
    if dest.periodic is True:
        if known.get("periodic") is False:
            return Compatibility(False, f"'{dest.field}' needs a periodic structure with a unit cell, and "
                                        f"{out.label.lower()} is always an isolated molecule.")
        later.append("that the structure really carries a unit cell")
    if dest.periodic is False:
        if known.get("periodic") is True:
            return Compatibility(False, f"'{dest.field}' needs an isolated molecule, and {out.label.lower()} "
                                        "is always periodic.")
        later.append("that the structure is not periodic")
    if dest.needs_backbone:
        if out.kind == "structure.atomic":
            return Compatibility(False, f"'{dest.field}' needs residues with a complete N, CA, C, O backbone. "
                                        f"{out.label} carries element symbols and coordinates only.",
                                 instead="Pass a PDB structure that keeps its residue records.")
        later.append("that a complete protein backbone is present")
    if declared_elements(model_elements):
        later.append(f"that every element is one the receiving model covers ({model_elements})")
    return Compatibility(True, converter=conv.name, why_valid=conv.why_valid, checked_at_run_time=tuple(later))


def _dig(outputs: dict, path: str, select: str, opts: dict):
    """Read a port's value out of a result. '[]' selects one element of a list."""
    node: Any = outputs
    parts = path.split(".")
    for i, part in enumerate(parts):
        if part.endswith("[]"):
            key = part[:-2]
            lst = (node or {}).get(key)
            if not isinstance(lst, list) or not lst:
                raise DataProblem(f"the step produced no '{key}', so there is nothing to pass on")
            rest = ".".join(parts[i + 1:])
            if select == "by rank":
                rank = int(opts.get("rank", 1))
                if not 1 <= rank <= len(lst):
                    raise DataProblem(f"rank {rank} was asked for but the step produced {len(lst)} of them")
                item = lst[rank - 1]
            elif select == "longest open reading frame":
                item = max(lst, key=lambda r: r.get("length_aa", 0))
            else:
                item = lst[0]
            return item.get(rest) if rest else item
        node = (node or {}).get(part) if isinstance(node, dict) else None
        if node is None:
            raise DataProblem(f"this step's result has no '{path}', so the value cannot be passed on")
    return node


def extract(out: Port, run_outputs: dict, opts: dict | None = None) -> tuple[Any, dict]:
    """Pull a port's value out of a finished run and check it is what the port promised."""
    value = _dig(run_outputs or {}, out.path, out.select, opts or {})
    if value is None:
        raise DataProblem(f"this step produced no value for '{out.name}'")
    return value, facts(out.kind, value)


def hand_over(out: Port, dest: Sink, value: Any, fts: dict, opts: dict | None = None,
              *, model_elements: str | None = None) -> Conversion:
    """Validate the value against what the next step needs, then convert it. Raises DataProblem."""
    opts = dict(opts or {})
    opts.setdefault("unit", out.unit)
    conv = converter_for(out.kind, dest.kind)
    if conv is None:
        ref = refusal_for(out.kind, dest.kind)
        raise DataProblem(ref.why if ref else
                          f"{KINDS[out.kind].label} cannot be handed to '{dest.field}', which takes "
                          f"{KINDS[dest.kind].label}")
    if dest.periodic is True and fts.get("periodic") is False:
        raise DataProblem(f"'{dest.field}' needs a periodic structure with a unit cell, and the structure this "
                          "step produced has none")
    if dest.periodic is False and fts.get("periodic") is True:
        raise DataProblem(f"'{dest.field}' needs an isolated molecule, and the structure this step produced is "
                          "periodic")
    if dest.needs_backbone and not fts.get("has_backbone"):
        raise DataProblem(f"'{dest.field}' needs residues with a complete N, CA, C and O backbone, and the "
                          "structure this step produced has none")
    allowed = declared_elements(model_elements)
    if allowed and fts.get("elements"):
        missing = [e for e in fts["elements"] if e not in allowed]
        if missing:
            raise DataProblem(
                f"the structure contains {', '.join(missing)}, which the receiving model does not cover "
                f"(it covers {model_elements})")
    return conv.fn(value, fts, dest, opts)


def next_steps(task_id: str, *, registry=None) -> list[dict]:
    """Which tasks a finished task can feed, and through which field. Used to build the UI."""
    from .registry import get_registry
    reg = registry or get_registry()
    out = []
    for p in ports_for(task_id):
        for other in TASKS:
            for s in sinks(other):
                c = compatible(p, s)
                if not c.ok:
                    continue
                models = [m.id for m in reg.executable_for_task(other)]
                out.append({"from_port": p.name, "from_port_label": p.label, "task": other,
                            "task_name": TASKS[other].name, "discipline": TASKS[other].discipline,
                            "field": s.field, "required": s.required, "executable_models": models,
                            **c.to_dict()})
    return out


def graph() -> dict:
    """The whole compatibility picture: every task's ports, sinks and the links they allow."""
    return {
        "kinds": {k: {"label": v.label, "units": v.units, "description": v.description, "carrier": v.carrier}
                  for k, v in KINDS.items()},
        "converters": [{"from": c.from_kind, "to": c.to_kind, "name": c.name, "why_valid": c.why_valid}
                       for c in CONVERTERS],
        "refusals": [{"from": r.from_kind, "to": r.to_kind, "why": r.why, "instead": r.instead} for r in REFUSALS],
        "tasks": {t: {"ports": [p.to_dict() for p in ports_for(t)], "sinks": [s.to_dict() for s in sinks(t)]}
                  for t in TASKS},
    }
