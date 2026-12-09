"""Reaction adapters."""
from __future__ import annotations

from .base import Adapter, AdapterError, InputError


class RXNMapperAdapter(Adapter):
    packages = ("rxnmapper", "transformers", "torch", "rdkit")

    def load(self):
        from rxnmapper import RXNMapper
        self.mapper = RXNMapper()

    def task_reaction_atom_mapping(self, inputs, params):
        from rdkit.Chem import rdChemReactions

        rxn = (inputs.get("reaction_smiles") or "").strip()
        if ">>" not in rxn and rxn.count(">") != 2:
            raise InputError("Provide a reaction SMILES of the form 'reactants>>products' (or reactants>agents>products).")
        try:
            rdChemReactions.ReactionFromSmarts(rxn, useSmiles=True)
        except Exception as e:  # noqa: BLE001
            raise InputError(f"RDKit could not parse the reaction SMILES: {e}") from e
        try:
            res = self.mapper.get_attention_guided_atom_maps([rxn])[0]
        except Exception as e:  # noqa: BLE001
            raise AdapterError(f"RXNMapper failed: {e}") from e
        svg = None
        try:
            from rdkit.Chem import Draw
            r = rdChemReactions.ReactionFromSmarts(res["mapped_rxn"], useSmiles=True)
            d = Draw.rdMolDraw2D.MolDraw2DSVG(700, 220)
            d.DrawReaction(r, highlightByReactant=True)
            d.FinishDrawing()
            svg = d.GetDrawingText()
        except Exception:  # noqa: BLE001
            pass
        return {"outputs": {
            "mapped_reaction_smiles": res["mapped_rxn"],
            "confidence": {"value": round(float(res["confidence"]), 4), "unit": "model confidence (0-1), not a calibrated probability"},
            "depiction_svg": svg,
        }}
