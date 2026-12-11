"""Task taxonomy.

A task defines the *scientific contract*: which inputs it accepts, what the
output means, and which output fields are comparable across models. Models are
never forced into one schema -- they declare which tasks they implement.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ComparableField:
    """An output field that may be compared between models on the same task."""
    path: str                 # dotted path into outputs, e.g. "energy_per_atom.value"
    label: str
    unit: str
    kind: str = "scalar"      # scalar | vector | category
    #: results only compare if these metadata keys match across runs
    requires_same: tuple[str, ...] = ()
    lower_is_better: bool | None = None
    note: str = ""


@dataclass(frozen=True)
class Task:
    id: str
    name: str
    category: str
    description: str
    input_schema: dict               # json-schema-ish: field -> {type, required, description}
    output_description: str
    comparable: tuple[ComparableField, ...] = ()
    comparison_caveat: str = ""
    keywords: tuple[str, ...] = field(default_factory=tuple)


SMILES_IN = {"smiles": {"type": "smiles", "required": True, "description": "Molecule as a SMILES string"}}
STRUCT_IN = {
    "structure": {"type": "text", "required": False, "description": "Structure file contents (CIF, XYZ, POSCAR or PDB)"},
    "format": {"type": "enum", "required": False, "enum": ["cif", "xyz", "poscar", "pdb"], "description": "Format of 'structure'; auto-detected when omitted"},
    "smiles": {"type": "smiles", "required": False, "description": "Alternative to 'structure' for molecules: a 3D conformer is generated with RDKit ETKDG+MMFF"},
}

STRUCT_ONLY = {k: v for k, v in STRUCT_IN.items() if k != "smiles"}

TASKS: dict[str, Task] = {}


def _t(t: Task) -> Task:
    TASKS[t.id] = t
    return t


_t(Task(
    id="atomistic.single_point",
    name="Single-point energy, forces and stress",
    category="Molecular simulation",
    description="Evaluate the potential energy surface at a fixed geometry: total energy, per-atom forces, and (for periodic cells) stress.",
    input_schema=STRUCT_IN,
    output_description="energy (eV), energy_per_atom (eV/atom), forces (eV/Å per atom), stress (GPa, Voigt) when periodic.",
    comparable=(
        ComparableField("max_force.value", "Max force", "eV/Å", requires_same=("geometry",), note="Same geometry required; a lower max force only means that geometry is closer to this model's own minimum."),
        ComparableField("forces.value", "Forces", "eV/Å", kind="vector", requires_same=("geometry",)),
    ),
    comparison_caveat=(
        "Total energies from different potentials are NOT comparable: each model has its own "
        "arbitrary reference (different DFT functional, pseudopotentials, isolated-atom offsets). "
        "Compare forces, or energy *differences* computed with the same model."
    ),
    keywords=("energy", "forces", "stress", "potential", "single point", "interatomic potential", "mlip"),
))

_t(Task(
    id="atomistic.relax",
    name="Geometry / cell optimisation",
    category="Molecular simulation",
    description="Relax atomic positions (and optionally the unit cell) on the model's potential energy surface using ASE optimisers.",
    input_schema={**STRUCT_IN,
                  "fmax": {"type": "number", "required": False, "description": "Force convergence threshold in eV/Å (default 0.05)", "param": True},
                  "max_steps": {"type": "integer", "required": False, "description": "Maximum optimiser steps (default 200)", "param": True},
                  "relax_cell": {"type": "boolean", "required": False, "description": "Also relax the cell (periodic inputs only)", "param": True}},
    output_description="Relaxed structure, relaxation energy (eV), convergence flag, step count, energy trajectory.",
    comparable=(
        ComparableField("relaxation_energy.value", "Relaxation energy", "eV", requires_same=("geometry", "fmax"), lower_is_better=None,
                        note="Energy drop from the same starting geometry, within one model. Depends strongly on the convergence threshold."),
        ComparableField("structure.volume_A3", "Relaxed cell volume", "Å³", requires_same=("geometry",), note="Comparable across models and against experiment."),
        ComparableField("structure.cell_lengths_angles", "Relaxed cell parameters", "Å, °", kind="vector", requires_same=("geometry",)),
        ComparableField("n_steps", "Optimiser steps", "count"),
    ),
    comparison_caveat="Relaxed geometries (volumes, bond lengths) are comparable; absolute energies are not.",
    keywords=("relax", "optimize", "optimisation", "geometry optimization", "minimise", "structure relaxation"),
))

_t(Task(
    id="atomistic.md",
    name="Molecular dynamics (short NVT)",
    category="Molecular simulation",
    description="Short Langevin NVT molecular dynamics run driven by the model's forces. Demonstration scale only on CPU.",
    input_schema={**STRUCT_IN,
                  "temperature_K": {"type": "number", "required": False, "description": "Thermostat temperature (K), default 300", "param": True},
                  "timestep_fs": {"type": "number", "required": False, "description": "Timestep in fs, default 1.0", "param": True},
                  "steps": {"type": "integer", "required": False, "description": "Number of MD steps (capped per model)", "param": True}},
    output_description="Trajectory log of step, time, potential/kinetic energy and instantaneous temperature; final structure.",
    comparable=(ComparableField("trajectory.temperature_K", "Temperature trace", "K", kind="vector", requires_same=("geometry", "temperature_K", "timestep_fs", "steps", "seed")),),
    comparison_caveat="MD trajectories are stochastic. Only compare runs with identical starting geometry, thermostat settings and seed, and never read a single short run as a converged property.",
    keywords=("molecular dynamics", "md", "nvt", "langevin", "simulation", "trajectory"),
))

_t(Task(
    id="materials.magmom",
    name="Site magnetic moments",
    category="Computational materials science",
    description="Predict per-site magnetic moments of a periodic crystal.",
    input_schema=STRUCT_IN,
    output_description="Magnetic moment per site in Bohr magnetons.",
    comparable=(ComparableField("magmoms.value", "Site magnetic moments", "μB", kind="vector", requires_same=("geometry",)),),
    keywords=("magnetic", "magmom", "spin", "magnetism"),
))

_t(Task(
    id="molecule.descriptors",
    name="Molecular descriptors",
    category="Molecular and chemical properties",
    description="Deterministic cheminformatics descriptors computed from the 2D molecular graph.",
    input_schema=SMILES_IN,
    output_description="Molecular weight, logP, TPSA, H-bond donors/acceptors, rotatable bonds, ring counts, Lipinski violations.",
    comparable=(
        ComparableField("molecular_weight.value", "Molecular weight", "g/mol"),
        ComparableField("crippen_logp.value", "logP", "log10", note="Crippen/Wildman estimate, not an experimental logP."),
        ComparableField("tpsa.value", "TPSA", "Å²"),
    ),
    keywords=("descriptor", "logp", "tpsa", "molecular weight", "lipinski", "physicochemical", "properties"),
))

_t(Task(
    id="molecule.solubility",
    name="Aqueous solubility",
    category="Molecular and chemical properties",
    description="Predict aqueous solubility of a small molecule as log10 of molar solubility.",
    input_schema=SMILES_IN,
    output_description="log_solubility in log10(mol/L) plus a mg/L conversion.",
    comparable=(ComparableField("log_solubility.value", "log S", "log10(mol/L)", requires_same=("smiles",),
                                note="Both models predict intrinsic aqueous solubility at ~25 °C, but were fit to different datasets (Delaney/ESOL vs AqSolDB)."),),
    comparison_caveat="Different training sets and solubility definitions (intrinsic vs buffered, measured vs curated) mean agreement is not evidence of accuracy.",
    keywords=("solubility", "logs", "esol", "aqueous", "dissolve", "water"),
))

_t(Task(
    id="molecule.druglikeness",
    name="Drug-likeness (QED)",
    category="Molecular and chemical properties",
    description="Quantitative Estimate of Drug-likeness, a desirability score over eight physicochemical properties.",
    input_schema=SMILES_IN,
    output_description="QED score in [0,1] with the underlying property values.",
    comparable=(ComparableField("qed.value", "QED", "0-1"),),
    keywords=("qed", "drug-likeness", "druglike", "desirability"),
))

_t(Task(
    id="molecule.admet",
    name="ADMET property panel",
    category="Molecular and chemical properties",
    description="Absorption, distribution, metabolism, excretion and toxicity endpoints predicted from SMILES.",
    input_schema=SMILES_IN,
    output_description="Per-endpoint values: regression endpoints in their own units, classification endpoints as probabilities, plus DrugBank-approved percentiles.",
    comparable=(ComparableField("endpoints", "Endpoint panel", "mixed", kind="category", requires_same=("smiles", "endpoint")),),
    comparison_caveat="Only compare the same named endpoint between models, and only when both were trained on the same assay definition.",
    keywords=("admet", "absorption", "metabolism", "cyp", "bioavailability", "herg", "clearance", "pharmacokinetics"),
))

_t(Task(
    id="molecule.toxicity",
    name="Toxicity endpoints",
    category="Molecular and chemical properties",
    description="Toxicity-related endpoints (Ames mutagenicity, hERG, DILI, ClinTox, Tox21 nuclear-receptor and stress-response panels, LD50).",
    input_schema=SMILES_IN,
    output_description="Classification probabilities per endpoint; LD50 as -log10(mol/kg).",
    comparable=(ComparableField("endpoints", "Toxicity endpoints", "probability", kind="category", requires_same=("smiles", "endpoint")),),
    comparison_caveat="A predicted probability is not a risk assessment and these models do not replace regulatory toxicology.",
    keywords=("toxicity", "toxic", "ames", "mutagenicity", "herg", "tox21", "ld50", "carcinogen", "safety"),
))

_t(Task(
    id="molecule.embedding",
    name="Molecular representation / fingerprint",
    category="Molecular and chemical properties",
    description="Produce a vector representation of a molecule for similarity search or downstream models.",
    input_schema={**SMILES_IN,
                  "radius": {"type": "integer", "required": False, "description": "Morgan radius (1-3)", "param": True},
                  "n_bits": {"type": "integer", "required": False, "description": "Fingerprint length", "param": True}},
    output_description="Bit vector / embedding with its length and set bits.",
    comparison_caveat="Embeddings from different models live in different spaces and cannot be compared numerically.",
    keywords=("embedding", "fingerprint", "representation", "ecfp", "morgan", "vector", "similarity"),
))

_t(Task(
    id="molecule.similarity",
    name="Molecular similarity",
    category="Molecular and chemical properties",
    description="Tanimoto similarity between two molecules over a fingerprint.",
    input_schema={**SMILES_IN, "smiles_b": {"type": "smiles", "required": True, "description": "Second molecule"}},
    output_description="Tanimoto coefficient in [0,1].",
    comparable=(ComparableField("tanimoto.value", "Tanimoto", "0-1", requires_same=("smiles", "smiles_b", "fingerprint")),),
    keywords=("similarity", "tanimoto", "compare molecules"),
))

_t(Task(
    id="molecule.conformer_optimization",
    name="Conformer generation and force-field optimisation",
    category="Molecular simulation",
    description="Generate 3D conformers with ETKDG and minimise them with a classical force field.",
    input_schema={**SMILES_IN,
                  "n_conformers": {"type": "integer", "required": False, "description": "Conformers to generate (1-50)", "param": True},
                  "seed": {"type": "integer", "required": False, "description": "Random seed", "param": True}},
    output_description="Relative conformer energies (kcal/mol), lowest-energy 3D coordinates as XYZ.",
    comparable=(ComparableField("conformer_energies_relative.value", "Relative conformer energies", "kcal/mol", kind="vector", requires_same=("smiles", "seed", "n_conformers")),),
    comparison_caveat="Force-field steric energies are only meaningful as differences between conformers of the same molecule, within the same force field.",
    keywords=("conformer", "3d", "embed", "mmff", "uff", "force field", "geometry"),
))

_t(Task(
    id="reaction.atom_mapping",
    name="Reaction atom mapping",
    category="Organic and synthetic chemistry",
    description="Assign atom-to-atom correspondence between reactants and products of a reaction SMILES.",
    input_schema={"reaction_smiles": {"type": "reaction_smiles", "required": True, "description": "Reaction SMILES, e.g. 'CCO.CC(=O)O>>CCOC(C)=O'"}},
    output_description="Mapped reaction SMILES with atom-map numbers plus a model confidence score.",
    comparable=(ComparableField("mapped_reaction_smiles", "Mapped reaction", "SMILES", kind="category", requires_same=("reaction_smiles",)),),
    keywords=("atom mapping", "reaction", "mechanism", "mapping", "rxn"),
))

_t(Task(
    id="reaction.forward_prediction",
    name="Forward reaction product prediction",
    category="Organic and synthetic chemistry",
    description="Predict the major product(s) of a reaction from its reactants and reagents.",
    input_schema={"reaction_smiles": {"type": "reaction_smiles", "required": True, "description": "Reactants (and agents) as SMILES"}},
    output_description="Ranked candidate products with model scores.",
    keywords=("forward prediction", "product", "reaction prediction", "what will this make"),
))

_t(Task(
    id="reaction.retrosynthesis",
    name="Retrosynthesis",
    category="Organic and synthetic chemistry",
    description="Propose synthetic routes or single-step disconnections towards a target molecule.",
    input_schema=SMILES_IN,
    output_description="Ranked precursor sets or multi-step routes.",
    keywords=("retrosynthesis", "synthesis", "route", "disconnection", "make this molecule", "precursors"),
))

_t(Task(
    id="reaction.yield_prediction",
    name="Reaction yield prediction",
    category="Organic and synthetic chemistry",
    description="Predict the yield of a reaction, typically within a studied reaction class / HTE dataset.",
    input_schema={"reaction_smiles": {"type": "reaction_smiles", "required": True, "description": "Full reaction SMILES including reagents"}},
    output_description="Predicted yield in percent.",
    comparable=(ComparableField("yield_percent.value", "Predicted yield", "%", requires_same=("reaction_smiles", "reaction_class")),),
    comparison_caveat="Yield models are fit to specific HTE datasets (e.g. Buchwald-Hartwig, Suzuki) and do not transfer across reaction classes.",
    keywords=("yield", "hte", "buchwald", "suzuki", "optimisation", "conditions"),
))

_t(Task(
    id="reaction.condition_prediction",
    name="Reaction condition recommendation",
    category="Organic and synthetic chemistry",
    description="Recommend catalysts, solvents, reagents and temperature for a given transformation.",
    input_schema={"reaction_smiles": {"type": "reaction_smiles", "required": True, "description": "Reaction SMILES"}},
    output_description="Ranked condition sets.",
    keywords=("conditions", "catalyst", "solvent", "reagent", "temperature", "recommend"),
))

_t(Task(
    id="materials.formation_energy",
    name="Formation energy prediction",
    category="Computational materials science",
    description="Predict the DFT formation energy per atom of a crystal directly from its structure.",
    input_schema=STRUCT_IN,
    output_description="Formation energy in eV/atom relative to elemental references.",
    comparable=(ComparableField("formation_energy_per_atom.value", "Formation energy", "eV/atom", requires_same=("geometry", "reference_dft"),
                                note="Comparable only between models trained to the same DFT reference (e.g. MP PBE/PBE+U)."),),
    comparison_caveat="Formation energies are defined against a set of elemental reference energies. Models trained on different DFT settings (PBE vs PBE+U vs r2SCAN) are not directly comparable.",
    keywords=("formation energy", "eform", "stability", "convex hull", "thermodynamic"),
))

_t(Task(
    id="materials.property_prediction",
    name="Crystal property prediction",
    category="Computational materials science",
    description="Predict a bulk property of a crystal (band gap, elastic moduli, dielectric constants, ...) from structure.",
    input_schema={**STRUCT_IN, "property": {"type": "string", "required": False, "description": "Which property, if the model supports several", "param": True}},
    output_description="Property value in its documented unit.",
    comparable=(ComparableField("property_value.value", "Property", "varies", requires_same=("geometry", "property", "reference_dft")),),
    comparison_caveat="Only compare the same property computed against the same reference level of theory.",
    keywords=("band gap", "elastic", "bulk modulus", "dielectric", "crystal property", "property prediction"),
))

_t(Task(
    id="materials.adsorption",
    name="Gas adsorption / porous material property prediction",
    category="Computational materials science",
    description="Predict gas uptake, heat of adsorption or related properties of porous frameworks (MOFs, zeolites, COFs).",
    input_schema={**STRUCT_ONLY,
                  "gas": {"type": "string", "required": True, "description": "Adsorbate, e.g. CO2, CH4, N2, H2", "param": True},
                  "pressure_bar": {"type": "number", "required": True, "description": "Pressure in bar", "param": True},
                  "temperature_K": {"type": "number", "required": True, "description": "Temperature in K", "param": True},
                  "cycles": {"type": "integer", "required": False, "description": "GCMC production cycles (default 1500)", "param": True}},
    output_description="Uptake (typically mol/kg or cm³STP/cm³) or heat of adsorption (kJ/mol) at stated conditions.",
    comparable=(ComparableField("uptake.value", "Uptake", "mol/kg", requires_same=("geometry", "gas", "pressure_bar", "temperature_K")),),
    comparison_caveat="Uptake is meaningless without the gas, pressure, temperature and whether it is absolute, excess or working capacity. Never compare across differing conditions.",
    keywords=("adsorption", "mof", "gas uptake", "co2 capture", "porous", "zeolite", "isotherm", "henry"),
))

_t(Task(
    id="materials.catalysis",
    name="Catalyst surface property prediction",
    category="Computational materials science",
    description="Predict adsorption energies and relaxed energies for catalyst surface + adsorbate systems.",
    input_schema=STRUCT_IN,
    output_description="Adsorption energy (eV) and/or relaxed slab energy.",
    comparable=(ComparableField("adsorption_energy.value", "Adsorption energy", "eV", requires_same=("geometry", "reference_dft", "adsorbate")),),
    comparison_caveat="Adsorption energy references (gas-phase species, clean slab) must match exactly.",
    keywords=("catalyst", "catalysis", "surface", "adsorbate", "oc20", "slab", "electrocatalysis"),
))

_t(Task(
    id="materials.structure_descriptors",
    name="Porous structure geometric descriptors",
    category="Computational materials science",
    description="Geometric characterisation of a porous crystal: pore-limiting diameter, largest cavity diameter, surface area, void fraction.",
    input_schema={**STRUCT_ONLY,
                  "probe_radius": {"type": "number", "required": False, "description": "Probe radius in Å (default 1.86, N2-sized)", "param": True}},
    output_description="PLD and LCD in Å, gravimetric surface area in m²/g, helium void fraction.",
    comparable=(ComparableField("pore_limiting_diameter.value", "PLD", "Å", requires_same=("geometry", "probe_radius")),),
    comparison_caveat="Geometric descriptors depend on the probe radius and atomic radii table used.",
    keywords=("pore", "pld", "lcd", "surface area", "void fraction", "zeo++", "geometry", "porosity"),
))

_t(Task(
    id="structure.inspect",
    name="Structure inspection",
    category="Structure tools",
    description="Parse a structure file and report composition, periodicity, cell, density, minimum interatomic distance and, for frameworks, the organic linkers found.",
    input_schema=STRUCT_IN,
    output_description="Formula, atom count, elements, cell parameters (Å, °), volume (Å³), density (g/cm³), minimum interatomic distance (Å), heuristic structure kind.",
    keywords=("inspect", "validate", "check structure", "composition", "density"),
))

_t(Task(
    id="structure.missing_linker",
    name="Missing-linker defect generation",
    category="Structure tools",
    description="Create a missing-linker defect in a metal-organic framework by deleting whole organic linkers identified from the bonding graph.",
    input_schema={**STRUCT_ONLY,
                  "n_remove": {"type": "integer", "required": False, "description": "Number of linkers to delete (default 1)", "param": True},
                  "seed": {"type": "integer", "required": False, "description": "Random seed for which linker is removed", "param": True},
                  "linker_formula": {"type": "string", "required": False, "description": "Formula of the linker type to remove (default: most common)", "param": True}},
    output_description="Defective structure, removed-atom formula, defect concentration and the number of exposed metal sites.",
    keywords=("defect", "missing linker", "linker vacancy", "remove linker"),
))

_t(Task(
    id="structure.supercell",
    name="Supercell construction",
    category="Structure tools",
    description="Repeat a periodic cell along its lattice vectors.",
    input_schema={**STRUCT_ONLY, "repeat": {"type": "array", "required": False, "description": "Repetitions along a, b, c (default [2,2,2])", "param": True}},
    output_description="Supercell structure.",
    keywords=("supercell", "repeat", "expand cell"),
))

_t(Task(
    id="util.depict",
    name="Structure depiction",
    category="Utility",
    description="Render a molecule to SVG (used for input previews).",
    input_schema=SMILES_IN,
    output_description="SVG string.",
    keywords=("draw", "depict", "render"),
))

CATEGORIES = sorted({t.category for t in TASKS.values()})
