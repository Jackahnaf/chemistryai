"""CGCNN pretrained property models (Xie & Grossman, PRL 2018).

The network definition is vendored unchanged from the reference repository
(adapters/vendor/cgcnn/model.py, MIT licence). The featurisation reproduces the
reference ``CIFData`` defaults the published checkpoints were trained with:
neighbours within 8 Å, 12 nearest neighbours, Gaussian distance expansion
0-8 Å in 0.2 Å steps, and the reference ``atom_init.json`` element embedding.

Checkpoints are the ones published in the repository's ``pre-trained/`` folder
(fetched by scripts/fetch_weights.sh). They are loaded with
``torch.load(weights_only=True)``; argparse.Namespace is the only extra type
allowed, so a checkpoint cannot execute code on load.
"""
from __future__ import annotations

import json
import os

from .base import Adapter, AdapterError, InputError
from .structures import atoms_to_dict, parse_structure

#: checkpoint -> (output key, unit, definition). Units are those stated in the
#: reference repository's pre-trained/README.md.
PROPERTIES = {
    "formation-energy-per-atom": ("formation_energy_per_atom", "eV/atom", "DFT formation energy per atom vs elemental references (Materials Project, 2017 snapshot)"),
    "final-energy-per-atom": ("total_energy_per_atom", "eV/atom", "DFT total energy per atom (Materials Project, 2017 snapshot)"),
    "band-gap": ("band_gap", "eV", "DFT (PBE/PBE+U) band gap; PBE systematically underestimates experimental gaps"),
    "efermi": ("fermi_energy", "eV", "DFT Fermi energy"),
    "bulk-moduli": ("log_bulk_modulus", "log(GPa)", "log of the Voigt-Reuss-Hill bulk modulus, as published (log base not stated in the source)"),
    "shear-moduli": ("log_shear_modulus", "log(GPa)", "log of the Voigt-Reuss-Hill shear modulus, as published (log base not stated in the source)"),
    "poisson-ratio": ("poisson_ratio", "dimensionless", "Poisson ratio"),
}
PROPERTY_ALIASES = {
    "band_gap": "band-gap", "bandgap": "band-gap", "gap": "band-gap",
    "fermi": "efermi", "fermi_energy": "efermi",
    "bulk_modulus": "bulk-moduli", "bulk": "bulk-moduli",
    "shear_modulus": "shear-moduli", "shear": "shear-moduli",
    "poisson": "poisson-ratio", "poisson_ratio": "poisson-ratio",
    "formation_energy": "formation-energy-per-atom", "total_energy": "final-energy-per-atom",
}


class CGCNNAdapter(Adapter):
    packages = ("torch", "pymatgen")
    radius, max_nbr, dmin, step = 8.0, 12, 0.0, 0.2

    def load(self):
        import argparse

        import numpy as np
        import torch

        from .vendor.cgcnn.model import CrystalGraphConvNet

        torch.serialization.add_safe_globals([argparse.Namespace])
        root = os.path.join(os.environ["CHEMISTRYAI_ROOT"], "weights", "cgcnn")
        init = os.path.join(root, "atom_init.json")
        if not os.path.exists(init):
            raise AdapterError(f"CGCNN weights not found in {root}. Run scripts/fetch_weights.sh.", "weights_missing")
        with open(init) as fh:
            self.embedding = {int(k): np.array(v, dtype=float) for k, v in json.load(fh).items()}
        self.filter = np.arange(self.dmin, self.radius + self.step, self.step)
        self.models = {}
        for name in PROPERTIES:
            path = os.path.join(root, f"{name}.pth.tar")
            if not os.path.exists(path):
                continue
            ck = torch.load(path, map_location="cpu", weights_only=True)
            a = ck["args"] if isinstance(ck["args"], dict) else vars(ck["args"])
            net = CrystalGraphConvNet(len(next(iter(self.embedding.values()))), len(self.filter),
                                      atom_fea_len=a["atom_fea_len"], n_conv=a["n_conv"],
                                      h_fea_len=a["h_fea_len"], n_h=a["n_h"],
                                      classification=a["task"] == "classification")
            net.load_state_dict(ck["state_dict"])
            net.eval()
            self.models[name] = (net, ck["normalizer"], float(ck.get("best_mae_error", float("nan"))))
        if "formation-energy-per-atom" not in self.models:
            raise AdapterError("CGCNN formation-energy checkpoint missing. Run scripts/fetch_weights.sh.", "weights_missing")

    def weights_version(self):
        return {"weights": "txie-93/cgcnn pre-trained/ (" + ", ".join(sorted(self.models)) + ")"}

    # ------------------------------------------------------------------ graph
    def _graph(self, inputs):
        import numpy as np
        import torch
        from pymatgen.io.ase import AseAtomsAdaptor

        atoms = parse_structure(inputs, require_periodic=True, max_atoms=int(self.config.get("max_atoms", 500)))
        s = AseAtomsAdaptor.get_structure(atoms)
        missing = sorted({site.specie.symbol for site in s if site.specie.Z not in self.embedding})
        if missing:
            raise InputError(f"CGCNN has no element embedding for {missing}.")
        atom_fea = np.vstack([self.embedding[site.specie.Z] for site in s])
        nbrs = [sorted(n, key=lambda x: x[1]) for n in s.get_all_neighbors(self.radius, include_index=True)]
        sparse = 0
        idx, dist = [], []
        for n in nbrs:
            if len(n) < self.max_nbr:
                sparse += 1
                idx.append([x[2] for x in n] + [0] * (self.max_nbr - len(n)))
                dist.append([x[1] for x in n] + [self.radius + 1.0] * (self.max_nbr - len(n)))
            else:
                idx.append([x[2] for x in n[: self.max_nbr]])
                dist.append([x[1] for x in n[: self.max_nbr]])
        dist = np.array(dist)
        nbr_fea = np.exp(-((dist[..., None] - self.filter) ** 2) / self.step ** 2)
        g = (torch.Tensor(atom_fea), torch.Tensor(nbr_fea), torch.LongTensor(np.array(idx)),
             [torch.arange(len(s), dtype=torch.long)])
        warn = [f"{sparse} atom(s) have fewer than {self.max_nbr} neighbours within {self.radius} Å; the graph is padded as in the reference code."] if sparse else []
        return g, atoms, warn

    def _predict(self, name, g):
        import torch
        net, norm, _ = self.models[name]
        with torch.no_grad():
            out = net(*g)
        return float(out.view(-1)[0]) * float(norm["std"]) + float(norm["mean"])

    def _entry(self, name, value):
        key, unit, definition = PROPERTIES[name]
        return key, {"value": round(value, 5), "unit": unit, "definition": definition,
                     "reference_validation_mae": round(self.models[name][2], 4)}

    # ------------------------------------------------------------------ tasks
    def task_materials_formation_energy(self, inputs, params):
        g, atoms, warn = self._graph(inputs)
        key, entry = self._entry("formation-energy-per-atom", self._predict("formation-energy-per-atom", g))
        return {"outputs": {key: entry, "reference_dft": "Materials Project PBE/PBE+U (2017 snapshot)",
                            "structure": atoms_to_dict(atoms)},
                "warnings": warn + ["Predicted for the structure as given; the model was trained on DFT-relaxed structures, so relax first for best accuracy.",
                                    "reference_validation_mae is the checkpoint's own validation MAE recorded at training time, not an uncertainty for this prediction."]}

    def task_materials_property_prediction(self, inputs, params):
        g, atoms, warn = self._graph(inputs)
        want = str(params.get("property") or "all").lower().strip()
        if want in ("", "all"):
            names = [n for n in self.models if n != "formation-energy-per-atom"]
        else:
            name = PROPERTY_ALIASES.get(want, want)
            if name not in self.models:
                raise InputError(f"CGCNN has no checkpoint for property '{want}'. Available: {sorted(PROPERTY_ALIASES)}")
            names = [name]
        props = dict(self._entry(n, self._predict(n, g)) for n in names)
        return {"outputs": {"properties": props, "reference_dft": "Materials Project PBE/PBE+U (2017 snapshot)",
                            "structure": atoms_to_dict(atoms)},
                "warnings": warn + ["Each property comes from a separately trained CGCNN checkpoint; values are ML estimates of DFT quantities, not measurements.",
                                    "reference_validation_mae is the checkpoint's own validation MAE recorded at training time, not an uncertainty for this prediction."]}
