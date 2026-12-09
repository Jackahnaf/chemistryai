"""Molecular (SMILES-based) adapters: RDKit, ESOL, QED, fingerprints, RDKit force fields, ADMET-AI."""
from __future__ import annotations

from .base import Adapter, AdapterError, InputError


def _mol(inputs):
    from rdkit import Chem

    smi = (inputs.get("smiles") or "").strip()
    if not smi:
        raise InputError("A SMILES string is required.")
    if len(smi) > 500:
        raise InputError("SMILES longer than 500 characters are not accepted in this demo.")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise InputError(f"RDKit could not parse SMILES {smi!r}.")
    return mol


def depict_svg(mol, size=(320, 240)) -> str:
    from rdkit.Chem.Draw import rdMolDraw2D

    d = rdMolDraw2D.MolDraw2DSVG(*size)
    d.DrawMolecule(mol)
    d.FinishDrawing()
    return d.GetDrawingText()


def _canon(mol):
    from rdkit import Chem
    return Chem.MolToSmiles(mol)


class RDKitDescriptorsAdapter(Adapter):
    packages = ("rdkit",)

    def task_molecule_descriptors(self, inputs, params):
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

        mol = _mol(inputs)
        v = {
            "molecular_weight": (Descriptors.MolWt(mol), "g/mol"),
            "exact_mass": (Descriptors.ExactMolWt(mol), "Da"),
            "crippen_logp": (Crippen.MolLogP(mol), "log10 (octanol/water)"),
            "crippen_molar_refractivity": (Crippen.MolMR(mol), "cm³/mol"),
            "tpsa": (rdMolDescriptors.CalcTPSA(mol), "Å²"),
            "h_bond_donors": (Lipinski.NumHDonors(mol), "count"),
            "h_bond_acceptors": (Lipinski.NumHAcceptors(mol), "count"),
            "rotatable_bonds": (Lipinski.NumRotatableBonds(mol), "count"),
            "heavy_atoms": (mol.GetNumHeavyAtoms(), "count"),
            "aromatic_rings": (rdMolDescriptors.CalcNumAromaticRings(mol), "count"),
            "fraction_csp3": (rdMolDescriptors.CalcFractionCSP3(mol), "fraction"),
            "formal_charge": (sum(a.GetFormalCharge() for a in mol.GetAtoms()), "e"),
        }
        outs = {k: {"value": round(float(x), 4), "unit": u} for k, (x, u) in v.items()}
        lip = sum([v["molecular_weight"][0] > 500, v["crippen_logp"][0] > 5, v["h_bond_donors"][0] > 5, v["h_bond_acceptors"][0] > 10])
        outs["lipinski_violations"] = {"value": lip, "unit": "count"}
        outs["formula"] = rdMolDescriptors.CalcMolFormula(mol)
        outs["canonical_smiles"] = _canon(mol)
        outs["depiction_svg"] = depict_svg(mol)
        return {"outputs": outs}


class ESOLAdapter(Adapter):
    """Delaney (2004) ESOL linear model, re-implemented with RDKit descriptors.

    logS = 0.16 - 0.63*clogP - 0.0062*MW + 0.066*RB - 0.74*AP
    The original used Daylight clogP; RDKit's Crippen logP is substituted, so values
    deviate from the paper's. This is disclosed in every result.
    """

    packages = ("rdkit",)

    def task_molecule_solubility(self, inputs, params):
        from rdkit.Chem import Crippen, Descriptors, Lipinski

        mol = _mol(inputs)
        clogp = Crippen.MolLogP(mol)
        mw = Descriptors.MolWt(mol)
        rb = Lipinski.NumRotatableBonds(mol)
        heavy = mol.GetNumHeavyAtoms()
        ap = sum(a.GetIsAromatic() for a in mol.GetAtoms()) / heavy if heavy else 0.0
        logs = 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rb - 0.74 * ap
        return {
            "outputs": {
                "log_solubility": {"value": round(logs, 3), "unit": "log10(mol/L)", "definition": "aqueous solubility, 25 °C (Delaney training data)"},
                "solubility_mg_per_L": {"value": round((10 ** logs) * mw * 1000, 4), "unit": "mg/L"},
                "terms": {"clogP_crippen": round(clogp, 3), "MW": round(mw, 3), "rotatable_bonds": rb, "aromatic_proportion": round(ap, 3)},
                "canonical_smiles": _canon(mol),
                "depiction_svg": depict_svg(mol),
            },
            "warnings": ["ESOL re-implementation: Crippen logP (RDKit) replaces Daylight clogP used in the original paper; expect deviations from published ESOL values."],
        }


class QEDAdapter(Adapter):
    packages = ("rdkit",)

    def task_molecule_druglikeness(self, inputs, params):
        from rdkit.Chem import QED

        mol = _mol(inputs)
        p = QED.properties(mol)
        return {"outputs": {
            "qed": {"value": round(QED.qed(mol), 4), "unit": "dimensionless (0-1)"},
            "qed_properties": {k: round(float(getattr(p, k)), 3) for k in p._fields},
            "canonical_smiles": _canon(mol),
            "depiction_svg": depict_svg(mol),
        }}


class MorganFPAdapter(Adapter):
    packages = ("rdkit",)

    def task_molecule_embedding(self, inputs, params):
        from rdkit.Chem import rdFingerprintGenerator

        mol = _mol(inputs)
        radius = int(params.get("radius", 2))
        nbits = int(params.get("n_bits", 2048))
        if radius not in (1, 2, 3) or nbits not in (512, 1024, 2048, 4096):
            raise InputError("radius must be 1-3 and n_bits one of 512/1024/2048/4096.")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
        fp = gen.GetFingerprint(mol)
        on = list(fp.GetOnBits())
        return {"outputs": {
            "embedding_type": f"Morgan/ECFP{2*radius} bit vector",
            "length": nbits,
            "on_bits": on,
            "n_on_bits": len(on),
            "bitstring_hex": format(int(fp.ToBitString(), 2), "x") if on else "0",
            "canonical_smiles": _canon(mol),
        }}

    def task_molecule_similarity(self, inputs, params):
        from rdkit import DataStructs
        from rdkit.Chem import rdFingerprintGenerator

        a = _mol({"smiles": inputs.get("smiles")})
        b = _mol({"smiles": inputs.get("smiles_b")})
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        return {"outputs": {"tanimoto": {"value": round(DataStructs.TanimotoSimilarity(gen.GetFingerprint(a), gen.GetFingerprint(b)), 4), "unit": "dimensionless"}}}


class RDKitForceFieldAdapter(Adapter):
    """Classical force-field conformer generation + optimisation (MMFF94 or UFF) via RDKit."""

    packages = ("rdkit",)

    def task_molecule_conformer_optimization(self, inputs, params):
        from rdkit import Chem
        from rdkit.Chem import AllChem

        ff = self.config.get("forcefield", "MMFF94")
        mol = Chem.AddHs(_mol(inputs))
        n = max(1, min(int(params.get("n_conformers", 10)), 50))
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n, randomSeed=int(params.get("seed", 42))))
        if not cids:
            raise AdapterError("RDKit ETKDG could not embed any conformer.")
        if ff == "MMFF94":
            if not AllChem.MMFFHasAllMoleculeParams(mol):
                raise InputError("MMFF94 has no parameters for some atoms in this molecule; try UFF.")
            res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
            unit = "kcal/mol"
        else:
            if not AllChem.UFFHasAllMoleculeParams(mol):
                raise InputError("UFF has no parameters for some atoms in this molecule.")
            res = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000)
            unit = "kcal/mol"
        energies = [e for (_, e) in res]
        conv = [c == 0 for (c, _) in res]
        best = min(range(len(energies)), key=energies.__getitem__)
        emin = energies[best]
        xyz = Chem.MolToXYZBlock(mol, confId=cids[best])
        return {"outputs": {
            "forcefield": ff,
            "n_conformers": len(cids),
            "conformer_energies_relative": {"value": [round(e - emin, 4) for e in energies], "unit": unit},
            "lowest_energy": {"value": round(emin, 4), "unit": unit, "note": "force-field steric energy; not a thermochemical energy"},
            "all_converged": all(conv),
            "structure": {"xyz": xyz, "n_atoms": mol.GetNumAtoms(), "formula": Chem.rdMolDescriptors.CalcMolFormula(mol)},
            "canonical_smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        }}


class ADMETAIAdapter(Adapter):
    packages = ("admet-ai", "chemprop", "rdkit", "torch")

    # endpoint -> (group, unit/definition)
    CLASSIFICATION_NOTE = "predicted probability (0-1) of the positive class"

    def load(self):
        from admet_ai import ADMETModel
        self.model = ADMETModel(num_workers=0)

    def _predict(self, inputs):
        mol = _mol(inputs)
        smi = _canon(mol)
        try:
            p = self.model.predict(smiles=smi)
        except Exception as e:  # noqa: BLE001
            raise AdapterError(f"ADMET-AI prediction failed: {e}") from e
        return mol, smi, {k: float(v) for k, v in p.items()}

    def task_molecule_admet(self, inputs, params):
        mol, smi, p = self._predict(inputs)
        regression_units = {
            "Solubility_AqSolDB": "log10(mol/L)", "Lipophilicity_AstraZeneca": "logD (pH 7.4)",
            "Caco2_Wang": "log10(cm/s)", "HydrationFreeEnergy_FreeSolv": "kcal/mol", "LD50_Zhu": "-log10(mol/kg)",
            "PPBR_AZ": "% bound", "VDss_Lombardo": "L/kg", "Half_Life_Obach": "h",
            "Clearance_Hepatocyte_AZ": "µL/min/10⁶ cells", "Clearance_Microsome_AZ": "mL/min/g",
        }
        physchem = {"molecular_weight", "logP", "hydrogen_bond_acceptors", "hydrogen_bond_donors", "Lipinski", "QED", "stereo_centers", "tpsa"}
        alerts = {"PAINS_alert", "BRENK_alert", "NIH_alert"}
        pred, pct, phys = {}, {}, {}
        for k, v in p.items():
            if k.endswith("_drugbank_approved_percentile"):
                pct[k.replace("_drugbank_approved_percentile", "")] = round(v, 2)
            elif k in physchem or k in alerts:
                phys[k] = round(v, 4)
            else:
                pred[k] = {"value": round(v, 4), "unit": regression_units.get(k, self.CLASSIFICATION_NOTE),
                           "type": "regression" if k in regression_units else "classification"}
        return {"outputs": {
            "endpoints": pred,
            "rdkit_physchem": phys,
            "drugbank_approved_percentile": pct,
            "canonical_smiles": smi,
            "depiction_svg": depict_svg(mol),
        }, "warnings": ["Predictions are from models trained on TDC datasets (mostly drug-like molecules); reliability drops outside that chemical space."]}

    def task_molecule_toxicity(self, inputs, params):
        res = self.task_molecule_admet(inputs, params)
        tox_keys = ["AMES", "hERG", "DILI", "ClinTox", "Carcinogens_Lagunin", "Skin_Reaction", "LD50_Zhu",
                    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
                    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
        ep = res["outputs"]["endpoints"]
        res["outputs"]["endpoints"] = {k: ep[k] for k in tox_keys if k in ep}
        return res

    def task_molecule_solubility(self, inputs, params):
        mol, smi, p = self._predict(inputs)
        v = p["Solubility_AqSolDB"]
        mw = p.get("molecular_weight") or 0
        return {"outputs": {
            "log_solubility": {"value": round(v, 3), "unit": "log10(mol/L)", "definition": "aqueous solubility (AqSolDB training data)"},
            "solubility_mg_per_L": {"value": round((10 ** v) * mw * 1000, 4), "unit": "mg/L"},
            "canonical_smiles": smi,
            "depiction_svg": depict_svg(mol),
        }}


class DepictAdapter(Adapter):
    """Utility used by the UI for input previews (not a scientific model)."""
    packages = ("rdkit",)

    def task_util_depict(self, inputs, params):
        mol = _mol(inputs)
        return {"outputs": {"depiction_svg": depict_svg(mol), "canonical_smiles": _canon(mol)}}
