"""Fixed-backbone protein sequence design with ProteinMPNN.

The model code (``protein_mpnn_utils.py``) and the published checkpoints are fetched by
``scripts/fetch_weights.sh`` into ``weights/proteinmpnn/`` rather than vendored, so nothing
from the upstream repository is redistributed here. Which checkpoint to load is a registry
field (``execution.config.weights``), so the two published weight sets are two registry
records sharing this adapter -- and therefore directly comparable on the same backbone.
"""
from __future__ import annotations

import os

from .base import Adapter, AdapterError, InputError
from .physics_fem import _num

ROOT = os.environ.get("CHEMISTRYAI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(ROOT, "weights", "proteinmpnn")
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


class ProteinMPNNAdapter(Adapter):
    packages = ("torch", "numpy")

    def weights_version(self):
        ck = self.config.get("weights", "v_48_020")
        return {"weights": f"{self.config.get('weight_set', 'vanilla')}/{ck}.pt"}

    def load(self):
        import sys

        import torch
        if WEIGHTS_DIR not in sys.path:
            sys.path.insert(0, WEIGHTS_DIR)
        util = os.path.join(WEIGHTS_DIR, "protein_mpnn_utils.py")
        if not os.path.exists(util):
            raise AdapterError(
                "ProteinMPNN's model code is not present. Run scripts/fetch_weights.sh to download "
                f"protein_mpnn_utils.py and the checkpoints into {WEIGHTS_DIR}.", "weights_missing")
        name = self.config.get("weights", "v_48_020")
        path = os.path.join(WEIGHTS_DIR, self.config.get("weight_set", "vanilla"), f"{name}.pt")
        if not os.path.exists(path):
            raise AdapterError(f"checkpoint {path} is missing; run scripts/fetch_weights.sh", "weights_missing")
        from protein_mpnn_utils import ProteinMPNN  # noqa: PLC0415  (only importable once the path is set)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self._noise = float(ck.get("noise_level", 0.0))
        self._k = int(ck.get("num_edges", 48))
        model = ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                            hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                            augment_eps=0.0, k_neighbors=self._k)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        self._model = model
        self._checkpoint = os.path.relpath(path, ROOT)

    def task_bio_protein_design(self, inputs, params):
        import numpy as np
        import torch
        from protein_mpnn_utils import StructureDatasetPDB, _S_to_seq, _scores, parse_PDB, tied_featurize

        text = inputs.get("structure")
        if not text or "ATOM" not in str(text):
            raise InputError("'structure' must be a protein backbone in PDB format (N, CA, C and O atoms)")
        n_seq = _num(params, "n_sequences", 4, 1, 32, int)
        temperature = _num(params, "temperature", 0.1, 1e-4, 1.0)
        seed = _num(params, "seed", 0, 0, 2 ** 31 - 1, int)
        omit = str(params.get("omit_amino_acids") or "").upper()
        bad = [c for c in omit if c not in ALPHABET[:20]]
        if bad:
            raise InputError(f"'omit_amino_acids' must be one-letter codes of the 20 standard amino acids; got {''.join(bad)}")

        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "input.pdb")
            with open(path, "w") as fh:
                fh.write(str(text))
            try:
                pdb_dicts = parse_PDB(path)
            except Exception as e:  # noqa: BLE001
                raise InputError(f"the structure could not be read as PDB: {e}") from None
        if not pdb_dicts:
            raise InputError("no chain with a complete backbone was found in 'structure'")
        entry = pdb_dicts[0]
        chains = sorted(k.split("_")[-1] for k in entry if k.startswith("seq_chain_"))
        requested = inputs.get("chain")
        if requested:
            if requested not in chains:
                raise InputError(f"chain {requested!r} is not in this structure; it has chains {', '.join(chains)}")
            design = [requested]
        else:
            design = [chains[0]]
        native = entry.get(f"seq_chain_{design[0]}", "")
        length = len(native)
        if length < 4:
            raise InputError(f"chain {design[0]!r} has {length} residues with a usable backbone; at least 4 are needed")
        if length > 1000:
            raise InputError("this deployment designs chains up to 1000 residues")

        fixed = params.get("fixed_positions")
        fixed_dict = None
        if fixed:
            if not isinstance(fixed, list) or not all(isinstance(i, int) for i in fixed):
                raise InputError("'fixed_positions' must be a list of 1-based integer residue positions")
            out_of_range = [i for i in fixed if i < 1 or i > length]
            if out_of_range:
                raise InputError(f"'fixed_positions' entries must be between 1 and {length}; got {out_of_range[:5]}")
            fixed_dict = {entry["name"]: {c: (fixed if c in design else []) for c in chains}}

        dataset = StructureDatasetPDB(pdb_dicts, truncate=None, max_length=20000)
        batch = [dataset[0]]
        device = torch.device("cpu")
        chain_dict = {entry["name"]: (design, [c for c in chains if c not in design])}
        omit_np = np.array([1.0 if a in omit else 0.0 for a in ALPHABET], dtype=np.float32)

        feat = tied_featurize(batch, device, chain_dict, fixed_dict, None, None, None, None, ca_only=False)
        (X, S, mask, _lengths, chain_M, chain_encoding_all, _cl, _vl, _ml, _mcl,
         chain_M_pos, omit_AA_mask, residue_idx, _dm, _tied, pssm_coef, pssm_bias,
         _plo, bias_by_res_all, _tb) = feat

        torch.manual_seed(seed)
        np.random.seed(seed)
        designable = chain_M * chain_M_pos
        sequences = []
        with torch.no_grad():
            for i in range(n_seq):
                randn = torch.randn(chain_M.shape, device=device)
                out = self._model.sample(
                    X, randn, S, chain_M, chain_encoding_all, residue_idx, mask=mask,
                    temperature=temperature, omit_AAs_np=omit_np,
                    bias_AAs_np=np.zeros(len(ALPHABET), dtype=np.float32),
                    chain_M_pos=chain_M_pos, omit_AA_mask=omit_AA_mask, pssm_coef=pssm_coef,
                    pssm_bias=pssm_bias, pssm_multi=0.0, pssm_log_odds_flag=False,
                    pssm_log_odds_mask=None, pssm_bias_flag=False, bias_by_res=bias_by_res_all)
                log_probs = self._model(X, out["S"], mask, designable, residue_idx, chain_encoding_all,
                                        randn, use_input_decoding_order=True,
                                        decoding_order=out["decoding_order"])
                score = float(_scores(out["S"], log_probs, mask * designable)[0])
                seq = _S_to_seq(out["S"][0], chain_M[0])
                recovery = (100.0 * sum(1 for a, b in zip(seq, native) if a == b) / max(len(native), 1)
                            if len(seq) == len(native) else None)
                sequences.append({"index": i + 1, "sequence": seq, "score": round(score, 4),
                                  "sequence_recovery_percent": None if recovery is None else round(recovery, 2)})

        scores = [s["score"] for s in sequences]
        recoveries = [s["sequence_recovery_percent"] for s in sequences if s["sequence_recovery_percent"] is not None]
        composition = {a: 0 for a in ALPHABET[:20]}
        for s in sequences:
            for ch in s["sequence"]:
                if ch in composition:
                    composition[ch] += 1
        total = max(sum(composition.values()), 1)

        return {
            "outputs": {
                "method": f"ProteinMPNN message-passing graph neural network, {self._k}-nearest-neighbour backbone graph, "
                          f"autoregressive sampling at temperature {temperature}",
                "checkpoint": self._checkpoint,
                "training_backbone_noise_A": self._noise,
                "designed_chain": design[0],
                "n_residues": length,
                "native_sequence": native,
                "sequences": sequences,
                "best_sequence": min(sequences, key=lambda s: s["score"])["sequence"],
                "mean_score": {"value": round(sum(scores) / len(scores), 4), "unit": "nats/residue",
                               "description": "Mean negative log-probability per designed residue; lower means the model finds the sequence more consistent with the backbone"},
                "best_score": {"value": round(min(scores), 4), "unit": "nats/residue"},
                "sequence_recovery": {"value": round(sum(recoveries) / len(recoveries), 2) if recoveries else None,
                                      "unit": "%", "description": "Mean identity to the input chain's own sequence"},
                "amino_acid_composition": {a: round(100.0 * c / total, 2) for a, c in composition.items() if c},
                "fixed_positions": fixed or [],
                "omitted_amino_acids": omit or None,
                "seed": seed,
                "deterministic": False,
            },
            "warnings": [
                "A design score is the model's own likelihood given the backbone. It is not a measured stability, "
                "solubility or expression level, and a well-scoring sequence has not been shown to fold.",
                "Sampling is stochastic: a different seed gives different sequences. Compare runs only at identical "
                "temperature, seed and sequence count.",
                f"This checkpoint was trained with {self._noise} A of Gaussian backbone noise; checkpoints trained "
                "with different noise behave differently on idealised versus experimental backbones.",
            ] + (["The input chain carries no side-chain-derived native sequence to recover, so sequence recovery is "
                  "not reported."] if not recoveries else []),
        }
