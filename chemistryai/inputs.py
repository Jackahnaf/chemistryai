"""Check and normalise a researcher's input before it reaches a model.

The browser sends whatever the form held: numbers as text, JSON as a string, a file pasted with
Windows line endings. This module turns that into the typed inputs the task contract declares, and
when it cannot, says which field is wrong and why in words a bench scientist can act on.

It deliberately does not duplicate the adapters' scientific validation (is this element covered,
is this a valid SMILES, is the step count in range): that stays with the model that knows. What
lives here is what any task needs and what can be decided without loading a model: required
fields, types, allowed values, size limits, and recognising that a file is not the kind of file
the field asks for.
"""
from __future__ import annotations

import json
import re

from .tasks import TASKS

MAX_FIELD_BYTES = 8 * 1024 * 1024          # one text field (a structure, a CSV, a mesh)
MAX_IMAGE_B64_BYTES = 32 * 1024 * 1024     # an encoded microscopy image
MAX_REQUEST_BYTES = 40 * 1024 * 1024       # everything in one submission

_FORMAT_NAMES = {
    "cif": "a CIF crystal structure", "xyz": "an XYZ molecule file", "poscar": "a POSCAR/VASP structure",
    "pdb": "a PDB protein structure", "smiles": "a SMILES string", "reaction_smiles": "a reaction SMILES",
}
_STRUCTURE_FORMATS = ("cif", "xyz", "poscar", "pdb")


class InputProblem(Exception):
    """One or more fields are unusable. `fields` maps field name -> what is wrong."""

    def __init__(self, fields: dict[str, str]):
        self.fields = fields
        super().__init__("; ".join(f"{k}: {v}" for k, v in fields.items()))


def _clean_text(text: str) -> str:
    """Undo what editors and operating systems do to a pasted file: BOM, CRLF, trailing blanks."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    out = "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
    return out + "\n" if "\n" in out else out.strip()


def detect(field: str, text: str) -> dict | None:
    """What kind of thing is this text? Cheap, pure-Python, no model environment needed."""
    from .agent import sniff_upload_format  # one definition of the formats, shared with the chat path
    t = text.strip()
    if not t:
        return None
    low = t.lower()
    if field in ("sequence", "sequence_a", "sequence_b"):
        recs = [ln for ln in t.splitlines() if ln.startswith(">")]
        body = "".join(ln.strip() for ln in t.splitlines() if not ln.startswith(">"))
        return {"format": "fasta" if recs else "sequence", "records": max(len(recs), 1), "length": len(body),
                "summary": f"{max(len(recs), 1)} sequence{'s' if len(recs) > 1 else ''}, {len(body)} letters"}
    if field == "counts_csv":
        rows = [r for r in t.splitlines() if r.strip()]
        return {"format": "csv", "summary": f"table with {len(rows)} rows, {len(rows[0].split(',')) if rows else 0} columns"}
    if field in ("sbml",):
        return {"format": "sbml", "summary": "SBML model" if "<sbml" in low else "not recognisable as SBML"}
    if field == "mesh":
        return {"format": "gmsh" if t.startswith("$MeshFormat") else "mesh",
                "summary": "Gmsh mesh" if t.startswith("$MeshFormat") else "mesh file"}
    if field in ("structure", "receptor", "smiles", "reaction_smiles", "smiles_b"):
        fmt = sniff_upload_format("", t)
        info = {"format": fmt, "summary": _FORMAT_NAMES.get(fmt, fmt)}
        if fmt == "pdb":
            atoms = [ln for ln in t.splitlines() if ln.startswith(("ATOM", "HETATM"))]
            chains = sorted({ln[21] for ln in atoms if len(ln) > 21 and ln[21].strip()})
            info["summary"] = f"PDB structure, {len(atoms)} atoms" + (f", chain{'s' if len(chains) > 1 else ''} {', '.join(chains)}" if chains else "")
        elif fmt == "xyz":
            first = t.splitlines()[0].strip()
            info["summary"] = f"XYZ molecule, {first} atoms" if first.isdigit() else "XYZ molecule"
        elif fmt == "cif":
            m = re.search(r"_chemical_formula_sum\s+['\"]?([^'\"\n]+)", t)
            info["summary"] = "CIF crystal structure" + (f", {m.group(1).strip()}" if m else "")
        return info
    return None


def _check_format(field: str, spec: dict, text: str) -> str | None:
    """Catch the common mix-ups: a protein file in a crystal slot, a file in the SMILES box."""
    kind = spec.get("type")
    info = detect(field, text)
    if not info:
        return None
    fmt = info.get("format")
    if kind == "smiles" or field in ("smiles", "smiles_b"):
        if fmt in _STRUCTURE_FORMATS and ("\n" in text.strip()):
            return (f"This looks like {_FORMAT_NAMES[fmt]}, not a SMILES string. "
                    "Paste a SMILES (for example CCO for ethanol), or choose a task that takes a structure file.")
        if " " in text.strip() and "\n" not in text.strip():
            return "A SMILES string has no spaces. Paste a single molecule such as CC(=O)Oc1ccccc1C(=O)O."
    if field in ("structure", "receptor") and fmt in ("smiles", "reaction_smiles") and "\n" not in text.strip():
        return ("This looks like a SMILES string, but this task needs a structure file "
                "(CIF, XYZ, POSCAR or PDB, depending on the task). Upload or paste the file contents.")
    if field in ("sequence", "sequence_a", "sequence_b") and re.search(r"^(ATOM|HETATM|data_|_cell_length)", text, re.M):
        return "This looks like a structure file, not a sequence. Paste the sequence as plain letters or FASTA."
    if field == "sbml" and "<sbml" not in text.lower():
        return "This does not look like an SBML document (it has no <sbml> element). Upload the .xml/.sbml file exported from your modelling tool."
    return None


def _coerce(field: str, spec: dict, value):
    t = spec.get("type")
    if t in ("number", "integer"):
        if isinstance(value, bool):
            raise ValueError("a number is expected")
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError:
                raise ValueError(f"'{value.strip()[:30]}' is not a number") from None
        if not isinstance(value, (int, float)) or value != value or value in (float("inf"), float("-inf")):
            raise ValueError("a finite number is expected")
        if t == "integer":
            if int(value) != value:
                raise ValueError("a whole number is expected")
            return int(value)
        return float(value) if not isinstance(value, int) else value
    if t == "boolean":
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("true", "yes", "1", "on"):
                return True
            if v in ("false", "no", "0", "off", ""):
                return False
            raise ValueError("yes or no is expected")
        return bool(value)
    if t in ("array", "object"):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                raise ValueError("could not be read; write it like [1, 2, 3]" if t == "array"
                                 else 'could not be read; write it like {"name": 1.0}') from None
        if t == "array" and not isinstance(value, list):
            raise ValueError("a list is expected, for example [1, 2, 3]")
        if t == "object" and not isinstance(value, dict):
            raise ValueError('a set of name: value pairs is expected, for example {"name": 1.0}')
        return value
    if t == "enum":
        allowed = spec.get("enum") or []
        if value in allowed:
            return value
        if isinstance(value, str):
            for a in allowed:
                if str(a).lower() == value.strip().lower():
                    return a
        raise ValueError(f"must be one of: {', '.join(map(str, allowed))}")
    if t == "image":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("choose an image file (PNG or TIFF)")
        if len(value) > MAX_IMAGE_B64_BYTES:
            raise ValueError(f"is larger than the {MAX_IMAGE_B64_BYTES * 3 // 4 // (1024 * 1024)} MB image limit")
        return value.strip()
    # text, string, smiles, sequence, reaction_smiles, ...
    if not isinstance(value, str):
        raise ValueError("text is expected")
    if len(value.encode("utf-8", "ignore")) > MAX_FIELD_BYTES:
        raise ValueError(f"is larger than the {MAX_FIELD_BYTES // (1024 * 1024)} MB limit for one input")
    if "\x00" in value:
        raise ValueError("is a binary file; this field takes plain text")
    return _clean_text(value)


_NICE = {"image_base64": "an image", "counts_csv": "a counts table", "sbml": "an SBML model",
         "example_image": "an example image", "example_dataset": "an example dataset", "model": "a built-in model"}


def provide_one_of(task_id: str) -> list[str]:
    """Tasks with no strictly required field take their subject from one of several alternatives
    (a structure or a SMILES, an SBML file or a built-in model). Name them so the form can say so."""
    schema = TASKS[task_id].input_schema
    if any(s.get("required") for s in schema.values()):
        return []
    alts = [k for k, s in schema.items() if not s.get("param") and k != "format"]
    # a built-in example or model chosen from a list always has a default, so nothing is demanded
    return [] if any(schema[k].get("type") == "enum" for k in alts) else alts


def prepare(task_id: str, inputs: dict | None, params: dict | None) -> tuple[dict, dict, list[str]]:
    """Validate against the task contract and return (inputs, params, notes).

    Raises InputProblem naming every wrong field at once, so a researcher fixes the form in one pass
    rather than one error per click.
    """
    task = TASKS[task_id]
    schema = task.input_schema
    given = {**(inputs or {}), **(params or {})}
    problems: dict[str, str] = {}
    out_inputs: dict = {}
    out_params: dict = {}
    notes: list[str] = []

    if sum(len(v) if isinstance(v, str) else 0 for v in given.values()) > MAX_REQUEST_BYTES:
        raise InputProblem({"_request": f"The submission is larger than {MAX_REQUEST_BYTES // (1024 * 1024)} MB in total."})

    unknown = [k for k in given if k not in schema]
    for k in unknown:
        problems[k] = f"is not an input of this task. It accepts: {', '.join(schema)}."

    for key, spec in schema.items():
        raw = given.get(key)
        blank = raw is None or (isinstance(raw, str) and raw.strip() == "")
        if blank:
            if spec.get("required"):
                problems[key] = f"is required. {spec.get('description', '')}".strip()
            continue
        try:
            val = _coerce(key, spec, raw)
        except ValueError as e:
            problems[key] = str(e)
            continue
        if isinstance(val, str) and spec.get("type") in ("text", "string", "smiles", "sequence", "reaction_smiles"):
            msg = _check_format(key, spec, val)
            if msg:
                problems[key] = msg
                continue
        (out_params if spec.get("param") else out_inputs)[key] = val

    one_of = provide_one_of(task_id)
    if one_of and not problems and not any(k in out_inputs for k in one_of):
        names = [_NICE.get(k, k) for k in one_of]
        problems["_request"] = (f"Provide {names[0]}." if len(names) == 1
                                else f"Provide at least one of: {', '.join(names)}.")
    if problems:
        raise InputProblem(problems)
    return out_inputs, out_params, notes
