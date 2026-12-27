"""Sequence and protein-structure analysis with Biopython.

Deterministic analysis, not prediction: every number here is computed from the sequence or the
coordinates you supply. Secondary structure is assigned from backbone dihedral angles, which is
an approximation of what DSSP does from hydrogen bonds, and the output says so.
"""
from __future__ import annotations

from collections import Counter

from .base import Adapter, InputError
from .physics_fem import _enum, _num

DNA = set("ACGTN")
RNA = set("ACGUN")
PROTEIN = set("ACDEFGHIKLMNPQRSTVWYXBZJUO*")
AA3to1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


def parse_sequence(text, molecule="auto", field="sequence"):
    """Accept raw sequence or FASTA; return (sequence, molecule, header)."""
    if not text or not str(text).strip():
        raise InputError(f"'{field}' is empty")
    lines = [ln.strip() for ln in str(text).strip().splitlines()]
    header = ""
    if lines and lines[0].startswith(">"):
        header = lines[0][1:].strip()
        if sum(1 for ln in lines if ln.startswith(">")) > 1:
            raise InputError(f"'{field}' holds more than one FASTA record; this task takes a single sequence")
        lines = [ln for ln in lines[1:] if not ln.startswith(">")]
    seq = "".join(lines).replace(" ", "").replace("\t", "").replace("-", "").upper()
    if not seq:
        raise InputError(f"'{field}' has a FASTA header but no sequence")
    bad = sorted(set(seq) - (DNA | RNA | PROTEIN))
    if bad:
        raise InputError(f"'{field}' contains characters that are not sequence letters: {''.join(bad[:8])}")
    if molecule in (None, "", "auto"):
        letters = set(seq)
        if letters <= DNA:
            molecule = "dna"
        elif letters <= RNA:
            molecule = "rna"
        elif letters <= PROTEIN:
            molecule = "protein"
        else:
            raise InputError(f"'{field}' mixes nucleotide and amino-acid letters; state 'molecule' explicitly")
    else:
        allowed = {"dna": DNA, "rna": RNA, "protein": PROTEIN}[molecule]
        bad = sorted(set(seq) - allowed)
        if bad:
            raise InputError(f"'{field}' was declared {molecule} but contains {''.join(bad[:8])}")
    return seq, molecule, header


class BiopythonSequenceAdapter(Adapter):
    packages = ("biopython", "numpy")

    def task_bio_sequence_analysis(self, inputs, params):
        from Bio.Seq import Seq
        from Bio.SeqUtils import gc_fraction, molecular_weight
        from Bio.SeqUtils.ProtParam import ProteinAnalysis

        seq, molecule, header = parse_sequence(inputs.get("sequence"), inputs.get("molecule", "auto"))
        if len(seq) > 200000:
            raise InputError("this deployment analyses sequences up to 200,000 letters")
        min_orf = _num(params, "min_orf_length", 30, 1, 100000, int)
        table = _num(params, "genetic_code", 1, 1, 33, int)
        comp = Counter(seq)
        out = {
            "molecule": molecule,
            "header": header,
            "length": {"value": len(seq), "unit": "letters"},
            "composition": {k: {"count": v, "fraction": round(v / len(seq), 6)} for k, v in sorted(comp.items())},
            "deterministic": True,
        }
        warnings = []
        if molecule in ("dna", "rna"):
            from Bio.SeqUtils import MeltingTemp as mt
            s = Seq(seq)
            out["gc_content"] = {"value": round(100.0 * gc_fraction(s), 4), "unit": "%"}
            out["molecular_weight"] = {
                "value": float(molecular_weight(s, seq_type="DNA" if molecule == "dna" else "RNA", double_stranded=False)),
                "unit": "Da", "description": "Single-stranded, linear, with 5'-phosphate"}
            if set(seq) <= DNA and len(seq) <= 10000:
                out["melting_temperature"] = {"value": float(mt.Tm_NN(s.replace("N", ""))), "unit": "degC",
                                              "description": "Nearest-neighbour Tm (SantaLucia 1998 defaults), 50 mM Na+, 25 nM strand"}
            orfs = self._orfs(seq if molecule == "dna" else seq.replace("U", "T"), min_orf, table)
            out["open_reading_frames"] = orfs[:50]
            out["n_open_reading_frames"] = {"value": len(orfs), "unit": "count"}
            out["longest_orf_aa"] = {"value": max((o["length_aa"] for o in orfs), default=0), "unit": "residues"}
            if len(orfs) > 50:
                warnings.append(f"{len(orfs)} ORFs were found; the 50 longest are listed.")
            warnings.append("ORFs are ATG-to-stop stretches in all six frames. They are candidate coding regions, "
                            "not gene predictions: no splicing, ribosome-binding site or codon-usage model is applied.")
        else:
            clean = "".join(c for c in seq if c in "ACDEFGHIKLMNPQRSTVWY")
            if len(clean) < len(seq):
                warnings.append(f"{len(seq) - len(clean)} non-standard or ambiguous residues were excluded from the "
                                "physicochemical properties, which are only defined for the 20 standard amino acids.")
            if not clean:
                raise InputError("no standard amino acids remain after removing ambiguous residues")
            pa = ProteinAnalysis(clean)
            out["molecular_weight"] = {"value": float(pa.molecular_weight()), "unit": "Da"}
            out["isoelectric_point"] = {"value": float(pa.isoelectric_point()), "unit": "pH"}
            out["aromaticity"] = {"value": float(pa.aromaticity()), "unit": "fraction",
                                  "description": "Phe + Trp + Tyr fraction (Lobry & Gautier 1994)"}
            out["gravy"] = {"value": float(pa.gravy()), "unit": "dimensionless",
                            "description": "Grand average of hydropathy (Kyte & Doolittle 1982); positive is hydrophobic"}
            out["instability_index"] = {"value": float(pa.instability_index()), "unit": "dimensionless",
                                        "description": "Guruprasad 1990; above 40 is predicted unstable in vitro"}
            out["extinction_coefficient_M_cm"] = {
                "value": [float(x) for x in pa.molar_extinction_coefficient()], "unit": "1/(M cm)",
                "description": "At 280 nm: [all cysteines reduced, all cystines oxidised]"}
            frac = pa.secondary_structure_fraction()
            out["secondary_structure_propensity"] = {
                "helix": round(float(frac[0]), 4), "turn": round(float(frac[1]), 4), "sheet": round(float(frac[2]), 4),
                "description": "Residue-propensity fractions, not a structural prediction"}
            warnings.append("Protein properties are sequence-derived estimates from published amino-acid scales; they "
                            "are not measurements and do not account for post-translational modification.")
        return {"outputs": out, "warnings": warnings}

    @staticmethod
    def _orfs(dna, min_aa, table):
        from Bio.Seq import Seq
        s = Seq(dna)
        found = []
        for strand, nuc in (("+", s), ("-", s.reverse_complement())):
            n = len(nuc)
            for frame in range(3):
                i = frame
                while i < n - 2:
                    if str(nuc[i:i + 3]).upper() == "ATG":
                        j = i
                        while j < n - 2:
                            codon = str(nuc[j:j + 3]).upper()
                            if codon in ("TAA", "TAG", "TGA"):
                                break
                            j += 3
                        length_aa = (j - i) // 3
                        if length_aa >= min_aa:
                            pep = str(Seq(str(nuc[i:j])).translate(table=table))
                            found.append({"strand": strand, "frame": frame + 1,
                                          "start": i + 1 if strand == "+" else n - j,
                                          "end": j if strand == "+" else n - i,
                                          "length_aa": length_aa, "stop_codon": codon if j < n - 2 else None,
                                          "peptide": pep[:500]})
                            i = j + 3
                            continue
                    i += 3
        return sorted(found, key=lambda o: -o["length_aa"])

    def task_bio_sequence_alignment(self, inputs, params):
        from Bio import Align
        from Bio.Align import substitution_matrices

        mode = _enum(inputs, "mode", ("global", "local"), "global")
        a, mol_a, head_a = parse_sequence(inputs.get("sequence_a"), inputs.get("molecule", "auto"), "sequence_a")
        b, mol_b, head_b = parse_sequence(inputs.get("sequence_b"), inputs.get("molecule", "auto"), "sequence_b")
        if mol_a != mol_b:
            raise InputError(f"the two sequences were read as different molecule types ({mol_a} and {mol_b}); "
                             "state 'molecule' explicitly")
        if max(len(a), len(b)) > 20000:
            raise InputError("this deployment aligns sequences up to 20,000 letters")

        aligner = Align.PairwiseAligner()
        aligner.mode = mode
        matrix_name = params.get("substitution_matrix")
        if mol_a == "protein":
            matrix_name = matrix_name or "BLOSUM62"
            try:
                aligner.substitution_matrix = substitution_matrices.load(matrix_name)
            except FileNotFoundError:
                raise InputError(f"unknown substitution matrix {matrix_name!r}; available: "
                                 f"{', '.join(substitution_matrices.load()[:12])}, ...") from None
            aligner.open_gap_score = _num(params, "open_gap_score", -11.0, -1000.0, 0.0)
            aligner.extend_gap_score = _num(params, "extend_gap_score", -1.0, -1000.0, 0.0)
        else:
            if matrix_name:
                try:
                    aligner.substitution_matrix = substitution_matrices.load(matrix_name)
                except FileNotFoundError:
                    raise InputError(f"unknown substitution matrix {matrix_name!r}") from None
            else:
                matrix_name = "match +2 / mismatch -1"
                aligner.match_score, aligner.mismatch_score = 2.0, -1.0
            aligner.open_gap_score = _num(params, "open_gap_score", -7.0, -1000.0, 0.0)
            aligner.extend_gap_score = _num(params, "extend_gap_score", -2.0, -1000.0, 0.0)

        alignments = aligner.align(a, b)
        best = alignments[0]
        aligned_a, aligned_b = best[0], best[1]
        matches = sum(1 for x, y in zip(aligned_a, aligned_b) if x == y and x != "-")
        mismatches = sum(1 for x, y in zip(aligned_a, aligned_b) if x != y and x != "-" and y != "-")
        gaps = sum(1 for x, y in zip(aligned_a, aligned_b) if x == "-" or y == "-")
        aligned_len = len(aligned_a)
        similar = matches
        if mol_a == "protein":
            m = aligner.substitution_matrix
            similar = sum(1 for x, y in zip(aligned_a, aligned_b)
                          if x != "-" and y != "-" and x in m.alphabet and y in m.alphabet and m[x, y] > 0)
        shortest = min(len(a), len(b))
        return {
            "outputs": {
                "method": f"{'Needleman-Wunsch (global)' if mode == 'global' else 'Smith-Waterman (local)'} "
                          f"alignment, Biopython PairwiseAligner",
                "mode": mode,
                "molecule": mol_a,
                "substitution_matrix": matrix_name,
                "gap_scores": {"open": float(aligner.open_gap_score), "extend": float(aligner.extend_gap_score)},
                "headers": {"sequence_a": head_a, "sequence_b": head_b},
                "lengths": {"sequence_a": len(a), "sequence_b": len(b)},
                "score": {"value": float(best.score), "unit": "matrix units"},
                "aligned_length": {"value": aligned_len, "unit": "columns"},
                "identities": {"value": matches, "unit": "count"},
                "mismatches": {"value": mismatches, "unit": "count"},
                "gap_columns": {"value": gaps, "unit": "count"},
                "percent_identity": {"value": round(100.0 * matches / aligned_len, 4) if aligned_len else 0.0, "unit": "%",
                                     "description": "Identities divided by aligned columns"},
                "percent_identity_over_shortest": {"value": round(100.0 * matches / shortest, 4) if shortest else 0.0, "unit": "%"},
                "percent_similarity": {"value": round(100.0 * similar / aligned_len, 4) if aligned_len else 0.0, "unit": "%",
                                       "description": "Positive-scoring columns (proteins); equals identity for nucleotides"},
                "n_optimal_alignments": {"value": int(min(len(alignments), 1000)), "unit": "count",
                                         "description": "Alignments achieving the optimal score (capped at 1000)"},
                "alignment": str(best)[:20000],
                "deterministic": True,
            },
            "warnings": ["Alignment scores depend entirely on the substitution matrix and gap penalties reported above; "
                         "scores computed with different settings are not comparable.",
                         "A high identity is evidence of similarity, not of homology or of shared function."],
        }
