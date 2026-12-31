"""Turn a finished run into files a researcher can download.

The model returns one JSON document. A lab does not work in JSON, so alongside the full record this
writes what the result actually contains in the formats other tools open: a plain-text summary for a
notebook, CSV for every table and series, the relaxed structure as CIF/XYZ/PDB, the overlay image as
a PNG, designed sequences as FASTA. Nothing here invents content: every file is a re-serialisation of
values the model returned, and a file is only written when the run produced that kind of output.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import os
import re

STRUCTURE_FORMATS = {"cif": "cif", "xyz": "xyz", "pdb": "pdb", "poscar": "vasp"}


def _is_scalar(x) -> bool:
    return isinstance(x, (int, float, str, bool)) or x is None


def _label(v: dict, key: str) -> str:
    unit = v.get("unit")
    return f"{key} ({unit})" if unit and unit not in ("dimensionless", "count") and not unit.startswith("same as") else key


def _numeric(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _columns(name: str, vals) -> list[tuple[str, list]]:
    """A list of numbers is one column; a list of short equal-length number lists is one column each."""
    if not isinstance(vals, list) or not vals:
        return []
    if all(_numeric(x) for x in vals):
        return [(name, vals)]
    if (all(isinstance(r, list) and r and all(_numeric(x) for x in r) for r in vals)
            and len({len(r) for r in vals}) == 1 and len(vals[0]) <= 4):
        if len(vals[0]) == 1:
            return [(name, [r[0] for r in vals])]
        return [(f"{name}_{i}", [r[i] for r in vals]) for i in range(len(vals[0]))]
    return []


def _series(outputs: dict) -> list[tuple[str, list]]:
    """Every numeric column in the outputs ({"value": [...], "unit": ...} or a bare list), flattened."""
    cols: list[tuple[str, list]] = []

    def walk(prefix: str, node):
        if isinstance(node, list):
            cols.extend(_columns(prefix, node))
            return
        if not isinstance(node, dict):
            return
        got = _columns(_label(node, prefix), node.get("value"))
        if got:
            cols.extend(got)
            return
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                walk(f"{prefix}.{k}" if prefix else k, v)

    for k, v in outputs.items():
        walk(k, v)
    return cols


def _csv_bytes(header: list[str], rows) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode()


def _tables(outputs: dict) -> dict[str, bytes]:
    files: dict[str, bytes] = {}

    cols = _series(outputs)
    by_len: dict[int, list] = {}
    for name, vals in cols:
        by_len.setdefault(len(vals), []).append((name, vals))
    for n, group in by_len.items():
        # one column on its own is a vector, not a table; keep it only when it is the whole result
        if len(group) < 2 and len(by_len) > 1:
            continue
        fname = "series.csv" if len(by_len) == 1 else f"series_{n}_points.csv"
        files[fname] = _csv_bytes([g[0] for g in group], zip(*[g[1] for g in group], strict=True))

    for key, v in outputs.items():
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", key)
        if isinstance(v, list) and v and all(isinstance(r, dict) for r in v):
            head = [k for k in v[0] if _is_scalar(v[0][k])]
            if head:
                files[f"{safe}.csv"] = _csv_bytes(head, ([r.get(h) for h in head] for r in v))
        elif isinstance(v, dict) and v and all(isinstance(g, list) and g and all(isinstance(r, dict) for r in g) for g in v.values()):
            head = [k for k in next(iter(v.values()))[0] if _is_scalar(next(iter(v.values()))[0][k])]
            rows = ([grp] + [r.get(h) for h in head] for grp, g in v.items() for r in g)
            files[f"{safe}.csv"] = _csv_bytes(["group"] + head, rows)
        elif isinstance(v, dict) and len(v) > 8 and all(_is_scalar(x) for x in v.values()):
            files[f"{safe}.csv"] = _csv_bytes(["name", "value"], v.items())
    return files


def _summary(run: dict) -> str:
    o = run.get("outputs") or {}
    lines = [f"{run.get('model_name', run.get('model_id'))} {run.get('model_version', '')}".strip(),
             f"Task: {run.get('task')}", f"Run: {run.get('run_id')}  Started: {run.get('started_at')}"]
    t = run.get("timing") or {}
    if t.get("total_s") is not None:
        lines.append(f"Computed in {t['total_s']:.2f} s on the server")
    lines += ["", "Results"]
    for k, v in o.items():
        if isinstance(v, dict) and "value" in v and _is_scalar(v["value"]):
            unit = f" {v['unit']}" if v.get("unit") and v["unit"] != "dimensionless" and not v["unit"].startswith("same as") else ""
            val = f"{v['value']:.6g}" if isinstance(v["value"], float) else v["value"]
            lines.append(f"  {k}: {val}{unit}")
        elif _is_scalar(o[k]) and not (isinstance(o[k], str) and len(o[k]) > 160):
            lines.append(f"  {k}: {o[k]}")
    if run.get("warnings"):
        lines += ["", "Warnings from the model"] + [f"  - {w}" for w in run["warnings"]]
    lines += ["", "These numbers come from the model named above. Agreement with another model is not evidence of accuracy;",
              "see the model's recorded limitations before using a result in a publication."]
    return "\n".join(lines) + "\n"


def build_files(run: dict) -> dict[str, tuple[bytes, str]]:
    """{filename: (bytes, description)} for a successful run. Empty for a failed one."""
    if not run.get("ok"):
        return {}
    o = run.get("outputs") or {}
    files: dict[str, tuple[bytes, str]] = {
        "result.json": (json.dumps(run, indent=1, default=str).encode(), "The complete record of this run: inputs, outputs, versions and timings."),
        "summary.txt": (_summary(run).encode(), "The headline values with their units, as plain text."),
    }
    for name, data in _tables(o).items():
        files[name] = (data, "Table of numbers from this run (opens in Excel, R, pandas, Origin).")

    struct = o.get("structure")
    if isinstance(struct, dict):
        for k, ext in STRUCTURE_FORMATS.items():
            if isinstance(struct.get(k), str) and struct[k].strip():
                files[f"structure.{ext}"] = (struct[k].encode(), f"The resulting structure in {k.upper()} format.")
    for k, v in o.items():
        if isinstance(v, str) and k.endswith("_png_base64"):
            try:
                files[f"{k[:-len('_png_base64')]}.png"] = (base64.b64decode(v), "Image produced by the run.")
            except ValueError:
                pass
        elif isinstance(v, str) and k.endswith("_gmsh") and v.strip():
            files[f"{k[:-len('_gmsh')]}.msh"] = (v.encode(), "The mesh this run solved on, as a Gmsh ASCII file.")
        elif isinstance(v, str) and k.endswith("_svg"):
            files[f"{k[:-4]}.svg"] = (v.encode(), "Drawing produced by the run.")
    seqs = o.get("sequences")
    if isinstance(seqs, list) and seqs and all(isinstance(s, dict) and "sequence" in s for s in seqs):
        fasta = "".join(f">design_{i + 1} score={s.get('score', '')}\n{s['sequence']}\n" for i, s in enumerate(seqs))
        files["designed_sequences.fasta"] = (fasta.encode(), "The designed sequences in FASTA format.")
    return files


def safe_name(name: str) -> bool:
    """Only names this module itself produces are ever served: no separators, no leading dot."""
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}", name)) and ".." not in name


def write_files(directory: str, run: dict, prefix: str = "") -> list[dict]:
    """Write the run's files, each named `prefix + name`, and return what was written."""
    os.makedirs(directory, exist_ok=True)
    listing = []
    for name, (data, desc) in build_files(run).items():
        if not safe_name(prefix + name):
            continue
        with open(os.path.join(directory, prefix + name), "wb") as fh:
            fh.write(data)
        listing.append({"name": prefix + name, "bytes": len(data), "description": desc})
    return listing
