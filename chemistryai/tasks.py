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


#: The scientific disciplines SciCore covers. A task belongs to exactly one; a model's
#: discipline is derived from the tasks it declares (see registry.Model.disciplines).
DISCIPLINES = {
    "chemistry": "Chemistry and materials: molecules, crystals, reactions, porous frameworks.",
    "physics": "Physics: continuum mechanics and transport, quantum dynamics, electromagnetism, "
               "astrophysics and scientific machine learning for PDEs.",
    "biology": "Biology: sequences, protein structure and design, systems biology, imaging and omics.",
}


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
    discipline: str = "chemistry"


SMILES_IN = {"smiles": {"type": "smiles", "required": True, "description": "Molecule as a SMILES string"}}
STRUCT_IN = {
    "structure": {"type": "text", "required": False, "description": "Structure file contents (CIF, XYZ, POSCAR or PDB)"},
    "format": {"type": "enum", "required": False, "enum": ["cif", "xyz", "poscar", "pdb"], "description": "Format of 'structure'; auto-detected when omitted"},
    "smiles": {"type": "smiles", "required": False, "description": "Alternative to 'structure' for molecules: a 3D conformer is generated with RDKit ETKDG+MMFF"},
}

STRUCT_ONLY = {k: v for k, v in STRUCT_IN.items() if k != "smiles"}

TASKS: dict[str, Task] = {}


def _t(t: Task) -> Task:
    if t.discipline not in DISCIPLINES:
        raise ValueError(f"task {t.id}: unknown discipline {t.discipline!r}")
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

# =============================================================================
# Physics
# =============================================================================
# Physics inputs are mostly a *problem specification* rather than a file: a named
# reference problem plus its parameters. Where a mesh or a geometry file is the
# natural input it is accepted as text (Gmsh .msh), exactly as structures are in
# chemistry. Reference problems have analytic solutions so that a solver's error,
# not just its output, can be reported and compared.

_PDE_PROBLEMS = ["poisson_1d", "poisson_2d_square", "heat_steady_1d"]

_t(Task(
    id="physics.pde_solve",
    name="Boundary-value PDE on a reference domain",
    category="Continuum mechanics and PDEs",
    discipline="physics",
    description=("Solve a named elliptic boundary-value problem whose exact solution is known, and report the "
                 "solution together with its error against that exact solution. The same problem can be given to a "
                 "mesh-based solver and to a physics-informed neural network, which makes the two directly comparable."),
    input_schema={
        "problem": {"type": "enum", "required": True, "enum": _PDE_PROBLEMS,
                    "description": ("poisson_1d: -u'' = pi^2 sin(pi x) on (0,1), u(0)=u(1)=0, exact u = sin(pi x). "
                                    "poisson_2d_square: -Laplace(u) = 2 pi^2 sin(pi x) sin(pi y) on the unit square, "
                                    "u = 0 on the boundary, exact u = sin(pi x) sin(pi y). "
                                    "heat_steady_1d: -k u'' = q on (0,1) with u(0)=u(1)=0, exact u = q x (1-x) / (2k).")},
        "conductivity": {"type": "number", "required": False, "param": True,
                         "description": "Thermal conductivity k in W/(m K), heat_steady_1d only (default 1.0)"},
        "source": {"type": "number", "required": False, "param": True,
                   "description": "Volumetric source q in W/m^3, heat_steady_1d only (default 1.0)"},
        "resolution": {"type": "integer", "required": False, "param": True,
                       "description": "Number of sample points per axis at which the solution is reported (default 41)"},
        "iterations": {"type": "integer", "required": False, "param": True,
                       "description": ("Optimiser iterations, for a solver that trains a network rather than assembling "
                                       "a matrix; ignored by mesh-based solvers (default 5000)")},
        "width": {"type": "integer", "required": False, "param": True,
                  "description": "Hidden width of the network, for a solver that trains one; ignored by mesh-based solvers (default 32)"},
        "depth": {"type": "integer", "required": False, "param": True,
                  "description": "Hidden layers in the network, for a solver that trains one; ignored by mesh-based solvers (default 3)"},
        "seed": {"type": "integer", "required": False, "param": True,
                 "description": "Random seed, for solvers whose answer depends on initialisation (default 0)"},
    },
    output_description=("Solution sampled on a fixed grid, L2 and L-infinity error against the exact solution, "
                        "the number of degrees of freedom or trainable parameters, and the method used."),
    comparable=(
        ComparableField("l2_error.value", "Relative L2 error vs exact solution", "dimensionless",
                        requires_same=("problem", "resolution"), lower_is_better=True,
                        note="Both solvers are scored against the same analytic solution on the same sample grid."),
        ComparableField("linf_error.value", "Max absolute error vs exact solution", "same as u",
                        requires_same=("problem", "resolution"), lower_is_better=True),
        ComparableField("solution.value", "Solution samples", "same as u", kind="vector",
                        requires_same=("problem", "resolution")),
        ComparableField("degrees_of_freedom.value", "Degrees of freedom / trainable parameters", "count",
                        note="A mesh degree of freedom and a network weight are not the same kind of unknown; this is a cost indicator, not an accuracy one."),
    ),
    comparison_caveat=("Errors are comparable because both solvers are measured against the same exact solution on the "
                       "same grid. Cost is not: a finite-element solve is deterministic and direct, a PINN is a "
                       "stochastic optimisation whose error depends on the seed, the network and the iteration count. "
                       "Do not read a single PINN run as the method's accuracy."),
    keywords=("pde", "poisson", "boundary value problem", "finite element", "pinn", "heat equation", "solver"),
))

_t(Task(
    id="physics.fem_static",
    name="Static finite-element analysis",
    category="Continuum mechanics and PDEs",
    discipline="physics",
    description=("Linear static finite-element analysis on a built-in or uploaded 2-D mesh: steady heat conduction "
                 "or plane-stress / plane-strain linear elasticity."),
    input_schema={
        "problem": {"type": "enum", "required": True, "enum": ["heat_conduction", "linear_elasticity"],
                    "description": "Which physics to solve on the mesh"},
        "mesh": {"type": "text", "required": False,
                 "description": "Triangular 2-D mesh as a Gmsh .msh file (ASCII 2.2 or 4.1). Omit to use 'geometry'."},
        "geometry": {"type": "enum", "required": False, "enum": ["unit_square", "lshape", "rectangle"],
                     "description": "Built-in domain, used when no mesh is uploaded (default unit_square)"},
        "refine": {"type": "integer", "required": False, "param": True,
                   "description": "Uniform refinements of the built-in domain, 0-6 (default 4)"},
        "aspect_ratio": {"type": "number", "required": False, "param": True,
                         "description": "Width/height for geometry='rectangle' (default 2.0)"},
        "conductivity": {"type": "number", "required": False, "param": True,
                         "description": "Thermal conductivity in W/(m K) (default 1.0)"},
        "source": {"type": "number", "required": False, "param": True,
                   "description": "Body source: heat in W/m^3, or body force in N/m^3 (default 1.0)"},
        "youngs_modulus": {"type": "number", "required": False, "param": True,
                           "description": "Young's modulus in Pa (default 2.1e11, structural steel)"},
        "poisson_ratio": {"type": "number", "required": False, "param": True,
                          "description": "Poisson's ratio, -1 < nu < 0.5 (default 0.3)"},
        "plane": {"type": "enum", "required": False, "enum": ["stress", "strain"], "param": True,
                  "description": "Plane stress or plane strain for elasticity (default stress)"},
    },
    output_description=("Peak and mean field value (temperature in K above the fixed boundary, or displacement "
                        "magnitude in m), strain energy or total heat flux, von Mises stress peak for elasticity, "
                        "mesh statistics and the number of degrees of freedom."),
    comparable=(
        ComparableField("peak_value.value", "Peak field value", "K or m",
                        requires_same=("problem", "mesh_hash", "material"),
                        note="Only meaningful between runs on the same mesh and the same material."),
        ComparableField("strain_energy.value", "Strain energy", "J", requires_same=("problem", "mesh_hash", "material")),
    ),
    comparison_caveat=("A finite-element answer depends on the mesh, the element type and the boundary conditions. "
                       "Comparisons are only valid at the same mesh and material; a finer mesh is not a different model."),
    keywords=("fem", "finite element", "elasticity", "stress", "heat conduction", "mesh", "structural"),
))

_t(Task(
    id="physics.transport",
    name="Transport PDE (finite volume)",
    category="Fluid and transport simulation",
    discipline="physics",
    description=("Time-dependent transport on a 1-D finite-volume grid: pure diffusion, convection-diffusion, or the "
                 "viscous Burgers equation. Reports the profile at the final time and the Peclet and Courant numbers "
                 "that say whether the discretisation is in a trustworthy regime."),
    input_schema={
        "problem": {"type": "enum", "required": True, "enum": ["diffusion", "convection_diffusion", "burgers"],
                    "description": "Which transport equation to integrate"},
        "length": {"type": "number", "required": False, "param": True, "description": "Domain length in m (default 1.0)"},
        "n_cells": {"type": "integer", "required": False, "param": True, "description": "Finite-volume cells, 10-2000 (default 100)"},
        "diffusivity": {"type": "number", "required": False, "param": True, "description": "Diffusion coefficient in m^2/s (default 1.0)"},
        "velocity": {"type": "number", "required": False, "param": True, "description": "Advection velocity in m/s (default 1.0)"},
        "t_end": {"type": "number", "required": False, "param": True, "description": "End time in s (default 0.1)"},
        "n_steps": {"type": "integer", "required": False, "param": True, "description": "Time steps, 1-20000 (default 200)"},
        "inlet_value": {"type": "number", "required": False, "param": True, "description": "Value held at the left boundary (default 1.0)"},
    },
    output_description=("Cell-centre coordinates and the solution profile at t_end, the profile's mass integral, "
                        "the cell Peclet and Courant numbers, and the analytic comparison where one exists."),
    comparable=(
        ComparableField("profile.value", "Profile at t_end", "field units", kind="vector",
                        requires_same=("problem", "n_cells", "t_end", "diffusivity", "velocity")),
        ComparableField("mass.value", "Integral of the field", "field units x m",
                        requires_same=("problem", "n_cells", "t_end", "diffusivity", "velocity")),
    ),
    comparison_caveat=("Transport solutions depend on the grid, the time step and the upwinding scheme. A cell Peclet "
                       "number above 2 makes central differencing oscillate; read the reported Peclet and Courant "
                       "numbers before trusting a profile."),
    keywords=("cfd", "transport", "diffusion", "advection", "convection", "burgers", "finite volume", "peclet"),
))

_t(Task(
    id="physics.quantum_dynamics",
    name="Quantum dynamics of a model system",
    category="Quantum and condensed matter physics",
    discipline="physics",
    description=("Time evolution of a small quantum system, closed (Schrodinger) or open (Lindblad master equation): "
                 "driven qubit, damped qubit, Jaynes-Cummings cavity QED, or a transverse-field Ising chain. Also "
                 "returns the Hamiltonian's low-lying spectrum."),
    input_schema={
        "system": {"type": "enum", "required": True,
                   "enum": ["driven_qubit", "damped_qubit", "jaynes_cummings", "transverse_field_ising"],
                   "description": "Which model Hamiltonian to evolve"},
        "drive": {"type": "number", "required": False, "param": True, "description": "Drive / Rabi frequency in units of 2*pi (default 0.1)"},
        "detuning": {"type": "number", "required": False, "param": True, "description": "Qubit-drive detuning in the same units (default 0.0)"},
        "coupling": {"type": "number", "required": False, "param": True, "description": "Qubit-cavity coupling g for jaynes_cummings (default 0.05)"},
        "decay_rate": {"type": "number", "required": False, "param": True, "description": "Collapse rate gamma; >0 switches to the Lindblad master equation (default 0.05)"},
        "n_levels": {"type": "integer", "required": False, "param": True, "description": "Cavity Fock-space cutoff for jaynes_cummings, 2-40 (default 10)"},
        "n_spins": {"type": "integer", "required": False, "param": True, "description": "Spins in the Ising chain, 2-10 (default 6)"},
        "field": {"type": "number", "required": False, "param": True, "description": "Transverse field h/J for transverse_field_ising (default 1.0, the critical point)"},
        "t_end": {"type": "number", "required": False, "param": True, "description": "Evolution time (default 10.0)"},
        "n_times": {"type": "integer", "required": False, "param": True, "description": "Output times, 5-2000 (default 101)"},
    },
    output_description=("Expectation-value traces over time for the system's natural observables, the final-state "
                        "purity, and the lowest eigenvalues of the Hamiltonian with the Hilbert-space dimension."),
    comparable=(
        ComparableField("expectations", "Expectation traces", "dimensionless", kind="category",
                        requires_same=("system", "t_end", "n_times", "drive", "decay_rate")),
        ComparableField("ground_state_energy.value", "Ground-state energy", "model units",
                        requires_same=("system", "n_spins", "field"), lower_is_better=None),
    ),
    comparison_caveat=("Model Hamiltonians use their own units (frequencies in units of 2*pi, energies in units of J). "
                       "Only compare runs of the same system with the same parameters; a truncated Fock space also "
                       "changes the answer, so n_levels must match."),
    keywords=("quantum", "qubit", "lindblad", "master equation", "cavity qed", "ising", "spin chain", "condensed matter"),
))

_t(Task(
    id="physics.em_modes",
    name="Waveguide cutoff modes",
    category="Electromagnetism",
    discipline="physics",
    description=("Cutoff wavenumbers and frequencies of the guided modes of a hollow metallic waveguide, from the "
                 "2-D Helmholtz eigenvalue problem on the guide cross-section. Rectangular guides have an analytic "
                 "answer, which is reported alongside the computed one."),
    input_schema={
        "cross_section": {"type": "enum", "required": True, "enum": ["rectangular", "circular", "lshape"],
                          "description": "Waveguide cross-section"},
        "polarization": {"type": "enum", "required": True, "enum": ["TE", "TM"],
                         "description": "TE modes solve the Neumann problem, TM modes the Dirichlet problem"},
        "width_mm": {"type": "number", "required": False, "param": True, "description": "Cross-section width a in mm (default 22.86, WR-90)"},
        "height_mm": {"type": "number", "required": False, "param": True, "description": "Cross-section height b in mm (default 10.16, WR-90)"},
        "radius_mm": {"type": "number", "required": False, "param": True, "description": "Radius in mm for cross_section='circular' (default 10.0)"},
        "n_modes": {"type": "integer", "required": False, "param": True, "description": "Number of modes to return, 1-12 (default 4)"},
        "refine": {"type": "integer", "required": False, "param": True, "description": "Mesh refinements, 1-7 (default 5)"},
    },
    output_description=("Cutoff wavenumbers in 1/m and cutoff frequencies in GHz for the lowest modes, the analytic "
                        "values where they exist with the relative error, and the mesh size used."),
    comparable=(
        ComparableField("cutoff_frequencies_GHz.value", "Cutoff frequencies", "GHz", kind="vector",
                        requires_same=("cross_section", "polarization", "dimensions")),
        ComparableField("fundamental_cutoff_GHz.value", "Fundamental mode cutoff", "GHz",
                        requires_same=("cross_section", "polarization", "dimensions")),
    ),
    comparison_caveat=("Cutoff frequencies depend on the cross-section dimensions and on the polarisation; comparing "
                       "TE with TM, or two different guides, compares different physics."),
    keywords=("electromagnetism", "waveguide", "cutoff", "helmholtz", "eigenmode", "microwave", "te", "tm"),
))

_t(Task(
    id="physics.operator_learning",
    name="Operator learning (neural operator)",
    category="Scientific machine learning",
    discipline="physics",
    description=("Train a neural operator to map an input function to the solution of an operator equation, and "
                 "report its error on held-out functions. The operator and its data are generated analytically, so "
                 "the reported error is measured, not quoted."),
    input_schema={
        "operator": {"type": "enum", "required": True, "enum": ["antiderivative", "diffusion_reaction"],
                     "description": "antiderivative: u(x) = integral of f from 0 to x. diffusion_reaction: the solution operator of a 1-D diffusion-reaction equation."},
        "n_train": {"type": "integer", "required": False, "param": True, "description": "Training functions, 10-2000 (default 100)"},
        "iterations": {"type": "integer", "required": False, "param": True, "description": "Optimiser iterations, 100-50000 (default 8000)"},
        "width": {"type": "integer", "required": False, "param": True, "description": "Hidden width of the branch and trunk networks (default 40)"},
        "depth": {"type": "integer", "required": False, "param": True, "description": "Hidden layers in each network, 1-5 (default 2)"},
        "seed": {"type": "integer", "required": False, "param": True, "description": "Random seed (default 0)"},
    },
    output_description=("Relative L2 error on held-out functions, the training-loss history, the number of trainable "
                        "parameters and the training wall time."),
    comparable=(
        ComparableField("test_relative_l2_error.value", "Relative L2 error on held-out functions", "dimensionless",
                        requires_same=("operator", "n_train", "seed"), lower_is_better=True),
        ComparableField("trainable_parameters.value", "Trainable parameters", "count"),
    ),
    comparison_caveat=("Operator-learning errors depend on the training set size, the iteration count and the seed. "
                       "Only compare runs that fix all three; a single run is one draw from a stochastic procedure."),
    keywords=("neural operator", "deeponet", "operator learning", "scientific machine learning", "surrogate", "sciml"),
))

_t(Task(
    id="physics.nbody",
    name="Gravitational N-body integration",
    category="Astrophysics",
    discipline="physics",
    description=("Integrate a gravitational N-body system forward in time and report the resulting orbits together "
                 "with the integrator's relative energy error, which is how a symplectic integration is judged."),
    input_schema={
        "system": {"type": "enum", "required": True, "enum": ["sun_earth", "sun_jupiter_saturn", "inner_solar_system", "custom"],
                   "description": "A built-in system (masses and osculating elements are literal constants, no ephemeris download) or 'custom'"},
        "bodies": {"type": "array", "required": False,
                   "description": "For system='custom': list of {m, a, e, inc, Omega, omega, f} in solar masses and au, or {m, x, y, z, vx, vy, vz}"},
        "integrator": {"type": "enum", "required": False, "enum": ["ias15", "whfast", "mercurius", "leapfrog"], "param": True,
                       "description": "REBOUND integrator (default ias15, an adaptive high-order scheme)"},
        "t_end_years": {"type": "number", "required": False, "param": True, "description": "Integration time in years (default 100)"},
        "timestep_days": {"type": "number", "required": False, "param": True, "description": "Fixed timestep in days for the fixed-step integrators (default 1/20 of the innermost period)"},
        "n_outputs": {"type": "integer", "required": False, "param": True, "description": "Trajectory samples to return, 2-2000 (default 100)"},
    },
    output_description=("Final osculating orbital elements per body, sampled positions, the wall time, and the "
                        "relative energy error |(E(t)-E(0))/E(0)| over the integration."),
    comparable=(
        ComparableField("relative_energy_error.value", "Relative energy error", "dimensionless",
                        requires_same=("system", "t_end_years"), lower_is_better=True,
                        note="The standard way to compare integrators on the same system over the same time span."),
        ComparableField("final_elements", "Final orbital elements", "au, dimensionless", kind="category",
                        requires_same=("system", "t_end_years")),
    ),
    comparison_caveat=("Energy error is only comparable at the same system and the same integration time. A fixed-step "
                       "integrator's error also depends on the timestep, so compare at equal timestep or equal wall time, "
                       "and say which."),
    keywords=("n-body", "orbit", "astrophysics", "celestial mechanics", "symplectic", "rebound", "planetary"),
))

_t(Task(
    id="physics.cosmology",
    name="Cosmological distances and times",
    category="Astrophysics",
    discipline="physics",
    description=("Evaluate the distance-redshift and age-redshift relations of a Friedmann-Lemaitre-Robertson-Walker "
                 "cosmology: comoving, luminosity and angular-diameter distances, lookback time, age and H(z)."),
    input_schema={
        "redshift": {"type": "array", "required": True, "description": "One redshift or a list of redshifts, z >= 0"},
        "cosmology": {"type": "enum", "required": False, "enum": ["Planck18", "Planck15", "WMAP9", "custom"],
                      "description": "A published parameter set, or 'custom' with H0 and Om0 (default Planck18)"},
        "H0": {"type": "number", "required": False, "param": True, "description": "Hubble constant in km/s/Mpc for cosmology='custom'"},
        "Om0": {"type": "number", "required": False, "param": True, "description": "Present-day matter density parameter for cosmology='custom'"},
    },
    output_description=("Per redshift: comoving, luminosity and angular-diameter distance in Mpc, distance modulus, "
                        "lookback time and age in Gyr, and H(z) in km/s/Mpc; plus the parameter set used."),
    comparable=(
        ComparableField("luminosity_distance_Mpc.value", "Luminosity distance", "Mpc", kind="vector",
                        requires_same=("redshift",),
                        note="Comparable between parameter sets at the same redshift: that difference is the point."),
        ComparableField("age_Gyr.value", "Age of the universe at z", "Gyr", kind="vector", requires_same=("redshift",)),
    ),
    comparison_caveat=("These are exact integrals of a stated cosmology, not predictions. Differences between runs are "
                       "differences between parameter sets, and only meaningful at the same redshift."),
    keywords=("cosmology", "redshift", "luminosity distance", "hubble", "lambda cdm", "astrophysics", "age of the universe"),
))


# =============================================================================
# Biology
# =============================================================================

SEQ_IN = {"sequence": {"type": "sequence", "required": True,
                       "description": "Nucleotide or amino-acid sequence, raw or in FASTA format"}}
PDB_IN = {"structure": {"type": "text", "required": True, "description": "Protein structure in PDB format"},
          "chain": {"type": "string", "required": False, "description": "Chain identifier; the first chain when omitted"}}

_t(Task(
    id="bio.sequence_analysis",
    name="Sequence analysis",
    category="Genomics and sequence analysis",
    discipline="biology",
    description=("Characterise a nucleotide or protein sequence: composition, GC content and melting temperature, "
                 "open reading frames and their translations for DNA/RNA, and molecular weight, isoelectric point, "
                 "GRAVY and instability index for proteins."),
    input_schema={**SEQ_IN,
                  "molecule": {"type": "enum", "required": False, "enum": ["auto", "dna", "rna", "protein"],
                               "description": "Sequence alphabet; inferred from the letters when omitted"},
                  "min_orf_length": {"type": "integer", "required": False, "param": True,
                                     "description": "Shortest ORF to report, in codons (default 30)"},
                  "genetic_code": {"type": "integer", "required": False, "param": True,
                                   "description": "NCBI translation table id (default 1, the standard code)"}},
    output_description=("Length, alphabet, residue composition; for nucleotides GC content, melting temperature and "
                        "the open reading frames with their peptides; for proteins molecular weight, pI, aromaticity, "
                        "GRAVY and the instability index."),
    comparable=(
        ComparableField("gc_content.value", "GC content", "%", requires_same=("sequence",)),
        ComparableField("molecular_weight.value", "Molecular weight", "Da", requires_same=("sequence",)),
    ),
    keywords=("sequence", "fasta", "dna", "rna", "protein", "orf", "gc content", "translation", "genomics"),
))

_t(Task(
    id="bio.sequence_alignment",
    name="Pairwise sequence alignment",
    category="Genomics and sequence analysis",
    discipline="biology",
    description=("Optimal global (Needleman-Wunsch) or local (Smith-Waterman) pairwise alignment of two sequences "
                 "with an explicit substitution matrix and gap penalties."),
    input_schema={
        "sequence_a": {"type": "sequence", "required": True, "description": "First sequence, raw or FASTA"},
        "sequence_b": {"type": "sequence", "required": True, "description": "Second sequence, raw or FASTA"},
        "mode": {"type": "enum", "required": False, "enum": ["global", "local"], "description": "Alignment mode (default global)"},
        "molecule": {"type": "enum", "required": False, "enum": ["auto", "dna", "rna", "protein"], "description": "Sequence alphabet"},
        "substitution_matrix": {"type": "string", "required": False, "param": True,
                                "description": "Named matrix, e.g. BLOSUM62 or PAM250 for protein (default BLOSUM62 for protein, match/mismatch scores for nucleotides)"},
        "open_gap_score": {"type": "number", "required": False, "param": True, "description": "Gap opening score, negative (default -11 protein, -7 nucleotide)"},
        "extend_gap_score": {"type": "number", "required": False, "param": True, "description": "Gap extension score, negative (default -1 protein, -2 nucleotide)"},
    },
    output_description=("Alignment score, percent identity and similarity, aligned length, gap count, and the "
                        "alignment itself as text."),
    comparable=(
        ComparableField("percent_identity.value", "Percent identity", "%", requires_same=("sequence_a", "sequence_b", "mode")),
        ComparableField("score.value", "Alignment score", "matrix units", requires_same=("sequence_a", "sequence_b", "mode", "substitution_matrix")),
    ),
    comparison_caveat=("Alignment scores are in the units of their substitution matrix and gap penalties, so scores "
                       "from different scoring schemes are not comparable. Percent identity is."),
    keywords=("alignment", "needleman-wunsch", "smith-waterman", "blosum", "identity", "homology", "pairwise"),
))

_t(Task(
    id="bio.structure_analysis",
    name="Protein structure analysis",
    category="Protein structure",
    discipline="biology",
    description=("Parse a protein structure and report its chains and sequence, backbone completeness, radius of "
                 "gyration, residue contacts, backbone dihedral angles and the secondary structure they imply, and "
                 "B-factor statistics."),
    input_schema=PDB_IN,
    output_description=("Chains with residue counts and one-letter sequences, radius of gyration in A, end-to-end "
                        "distance, contact-map density at an 8 A CB cutoff, phi/psi angles with the fraction of "
                        "residues in helical, extended and other regions, missing backbone atoms, and B-factor statistics."),
    comparable=(
        ComparableField("radius_of_gyration_A.value", "Radius of gyration", "A", requires_same=("geometry", "chain")),
        ComparableField("helix_fraction.value", "Fraction of residues in helical backbone geometry", "fraction",
                        requires_same=("geometry", "chain")),
    ),
    comparison_caveat=("Secondary structure here is assigned from backbone dihedral angles alone, not from hydrogen "
                       "bonds as DSSP does, so the fractions are an approximation and will differ from DSSP output."),
    keywords=("pdb", "protein structure", "radius of gyration", "contact map", "ramachandran", "secondary structure"),
))

_t(Task(
    id="bio.protein_design",
    name="Fixed-backbone protein sequence design",
    category="Protein design",
    discipline="biology",
    description=("Design amino-acid sequences for a fixed protein backbone: a graph neural network reads the "
                 "backbone geometry and samples sequences predicted to fold into it, with a per-residue confidence score."),
    input_schema={**PDB_IN,
                  "n_sequences": {"type": "integer", "required": False, "param": True, "description": "Sequences to sample, 1-32 (default 4)"},
                  "temperature": {"type": "number", "required": False, "param": True,
                                  "description": "Sampling temperature, 0.0001-1.0; lower is more conservative (default 0.1)"},
                  "fixed_positions": {"type": "array", "required": False, "param": True,
                                      "description": "1-based residue positions to keep at their input identity"},
                  "omit_amino_acids": {"type": "string", "required": False, "param": True,
                                       "description": "One-letter codes never to sample, e.g. 'C' to avoid cysteines"},
                  "seed": {"type": "integer", "required": False, "param": True, "description": "Random seed (default 0)"}},
    output_description=("Designed sequences with their negative log-probability score per residue, the recovery of "
                        "the input sequence where the input has one, and the amino-acid composition of the designs."),
    comparable=(
        ComparableField("mean_score.value", "Mean negative log-probability per residue", "nats/residue",
                        requires_same=("geometry", "chain", "temperature", "seed", "n_sequences"), lower_is_better=True,
                        note="Lower means the model finds the design more consistent with the backbone. It is the model's own confidence, not a measured stability."),
        ComparableField("sequence_recovery.value", "Native sequence recovery", "%",
                        requires_same=("geometry", "chain", "temperature", "seed", "n_sequences"),
                        note="Only meaningful when the input structure carries its native sequence."),
    ),
    comparison_caveat=("Design scores are each model's own likelihood, not an experimental measurement, and sampling is "
                       "stochastic: compare only at identical temperature, seed and sequence count. A sequence that "
                       "scores well has not been shown to fold or to be soluble."),
    keywords=("protein design", "inverse folding", "fixed backbone", "proteinmpnn", "sequence design", "de novo"),
))

_t(Task(
    id="bio.systems_simulation",
    name="Systems-biology model simulation",
    category="Systems biology",
    discipline="biology",
    description=("Integrate a kinetic model of a biochemical network given as SBML, or one of the built-in classical "
                 "models, and return the species time courses and the steady state where one exists."),
    input_schema={
        "sbml": {"type": "text", "required": False, "description": "The model as an SBML document. Leave empty to pick one of the built-in models below."},
        "model": {"type": "enum", "required": False, "enum": ["michaelis_menten", "lotka_volterra", "repressilator"],
                  "description": "A built-in model, used when no SBML is supplied (default michaelis_menten)"},
        "t_end": {"type": "number", "required": False, "param": True, "description": "End time in the model's time units (default 50)"},
        "n_points": {"type": "integer", "required": False, "param": True, "description": "Output points, 10-5000 (default 200)"},
        "parameters": {"type": "object", "required": False, "param": True,
                       "description": "Parameter overrides by SBML id, e.g. {\"k1\": 0.2}"},
        "steady_state": {"type": "boolean", "required": False, "param": True,
                         "description": "Also attempt a steady-state solve after the time course (default true)"},
    },
    output_description=("Time course per species, the final values, the steady state and its residual when the solve "
                        "converges, the model's species, reactions and parameters, and any conserved moieties."),
    comparable=(
        ComparableField("final_values", "Species values at t_end", "model concentration units", kind="category",
                        requires_same=("model_hash", "t_end", "parameters")),
        ComparableField("steady_state", "Steady state", "model concentration units", kind="category",
                        requires_same=("model_hash", "parameters")),
    ),
    comparison_caveat=("Concentrations are in whatever units the model declares; two models of the same biology with "
                       "different parameterisations are not comparable just because the species share names."),
    keywords=("sbml", "systems biology", "kinetics", "ode", "network", "steady state", "repressilator"),
))

_t(Task(
    id="bio.cell_segmentation",
    name="Cell and nucleus segmentation",
    category="Biological imaging",
    discipline="biology",
    description=("Segment cells or nuclei in a microscopy image and measure them: object count, area, eccentricity "
                 "and intensity per object."),
    input_schema={
        "image_base64": {"type": "image", "required": False,
                         "description": "Your microscopy image (PNG or TIFF). Leave empty to try the built-in example below."},
        "example_image": {"type": "enum", "required": False,
                          "enum": ["synthetic_nuclei", "human_mitosis", "cells3d_nuclei", "coins"],
                          "description": ("An example to try when you have no image of your own (the default is synthetic_nuclei, "
                                          "generated on the server). The others are scikit-image sample images fetched on first use.")},
        "method": {"type": "enum", "required": False, "enum": ["otsu_watershed", "otsu"], "param": True,
                   "description": "otsu_watershed splits touching objects with a distance-transform watershed (default)"},
        "min_area_px": {"type": "integer", "required": False, "param": True, "description": "Discard objects smaller than this, in pixels (default 25)"},
        "gaussian_sigma": {"type": "number", "required": False, "param": True, "description": "Gaussian smoothing before thresholding, in pixels (default 1.0)"},
    },
    output_description=("Number of objects, their area, eccentricity and mean-intensity distributions, the per-object "
                        "measurement table, the threshold used, and an overlay image of the segmentation."),
    comparable=(
        ComparableField("n_objects.value", "Objects detected", "count", requires_same=("image_hash",)),
        ComparableField("mean_area_px.value", "Mean object area", "px^2", requires_same=("image_hash",)),
    ),
    comparison_caveat=("Segmentation counts depend on the threshold, the smoothing and the minimum-area filter as much "
                       "as on the method. Compare only on the same image, and treat the count as a measurement of the "
                       "pipeline, not ground truth."),
    keywords=("segmentation", "microscopy", "cells", "nuclei", "imaging", "watershed", "cell counting"),
))

_t(Task(
    id="bio.single_cell",
    name="Single-cell expression analysis",
    category="Transcriptomics and single-cell",
    discipline="biology",
    description=("Standard single-cell RNA-seq pipeline on a count matrix: quality filtering, normalisation, "
                 "highly-variable gene selection, PCA, neighbourhood graph, Leiden clustering and marker genes."),
    input_schema={
        "counts_csv": {"type": "text", "required": False,
                       "description": "Count matrix as CSV with genes as rows and cells as columns (first column gene names, header cell names). Leave empty to try the built-in example dataset."},
        "example_dataset": {"type": "enum", "required": False, "enum": ["blobs"],
                            "description": "A synthetic dataset generated locally, used when no matrix is uploaded"},
        "min_genes": {"type": "integer", "required": False, "param": True, "description": "Drop cells with fewer detected genes (default 1)"},
        "min_cells": {"type": "integer", "required": False, "param": True, "description": "Drop genes detected in fewer cells (default 1)"},
        "n_top_genes": {"type": "integer", "required": False, "param": True, "description": "Highly-variable genes to keep, 0 for all (default 0)"},
        "n_pcs": {"type": "integer", "required": False, "param": True, "description": "Principal components, 2-100 (default 20)"},
        "n_neighbors": {"type": "integer", "required": False, "param": True, "description": "Neighbours in the kNN graph, 2-100 (default 15)"},
        "resolution": {"type": "number", "required": False, "param": True, "description": "Leiden resolution; higher gives more clusters (default 1.0)"},
        "seed": {"type": "integer", "required": False, "param": True, "description": "Random seed (default 0)"},
    },
    output_description=("Cells and genes kept after filtering, variance explained per principal component, the number "
                        "of Leiden clusters with their sizes, the top marker genes per cluster with their test "
                        "statistics, and the cluster label of every cell."),
    comparable=(
        ComparableField("n_clusters.value", "Clusters found", "count",
                        requires_same=("dataset_hash", "resolution", "n_neighbors", "n_pcs", "seed")),
        ComparableField("pc1_variance_ratio.value", "Variance explained by PC1", "fraction",
                        requires_same=("dataset_hash", "n_pcs")),
    ),
    comparison_caveat=("Cluster counts are a function of the resolution parameter, the neighbourhood size and the "
                       "preprocessing, not a property of the data. Compare only with every one of those fixed."),
    keywords=("single cell", "scrna-seq", "transcriptomics", "clustering", "leiden", "umap", "marker genes", "expression"),
))

_t(Task(
    id="bio.structure_prediction",
    name="Protein structure prediction",
    category="Protein structure",
    discipline="biology",
    description="Predict the three-dimensional structure of a protein from its amino-acid sequence.",
    input_schema={**SEQ_IN,
                  "n_recycles": {"type": "integer", "required": False, "param": True, "description": "Recycling iterations, where the model supports them"}},
    output_description="Predicted coordinates in PDB or mmCIF format with a per-residue confidence (pLDDT) and, for multimers, interface confidence.",
    comparable=(ComparableField("mean_plddt.value", "Mean pLDDT", "0-100", requires_same=("sequence",),
                                note="pLDDT is the model's own confidence, not an accuracy measurement."),),
    comparison_caveat=("Confidence scores from different predictors are calibrated differently and are not on a common "
                       "scale; a structural comparison needs a superposition metric (TM-score, RMSD) against an experimental structure."),
    keywords=("structure prediction", "folding", "alphafold", "esmfold", "plddt", "protein structure"),
))

_t(Task(
    id="bio.protein_embedding",
    name="Protein language-model embedding",
    category="Protein design",
    discipline="biology",
    description="Represent a protein sequence as a vector or per-residue matrix from a protein language model.",
    input_schema={**SEQ_IN,
                  "layer": {"type": "integer", "required": False, "param": True, "description": "Which transformer layer to read representations from"}},
    output_description="Per-residue and mean-pooled embeddings with their dimensionality, and per-position log-likelihoods where the model provides them.",
    comparison_caveat="Embeddings from different models live in different spaces and cannot be compared numerically.",
    keywords=("protein language model", "embedding", "esm", "representation", "plm"),
))

_t(Task(
    id="bio.docking",
    name="Molecular docking",
    category="Molecular docking and interactions",
    discipline="biology",
    description=("Dock a small molecule into a receptor binding site and score the resulting poses. The ligand is "
                 "built from SMILES, protonated, embedded in 3-D and typed automatically; the receptor is prepared "
                 "from the PDB file you supply."),
    input_schema={
        "receptor": {"type": "text", "required": True, "description": "Receptor structure in PDB format (a prepared PDBQT is also accepted)"},
        "smiles": {"type": "smiles", "required": True, "description": "Ligand as a SMILES string"},
        "center": {"type": "array", "required": False, "description": "Search-box centre [x, y, z] in A; the receptor centroid when omitted"},
        "box_size": {"type": "array", "required": False, "param": True, "description": "Search-box size [x, y, z] in A (default [22, 22, 22])"},
        "exhaustiveness": {"type": "integer", "required": False, "param": True, "description": "Search effort, 1-32 (default 8)"},
        "n_poses": {"type": "integer", "required": False, "param": True, "description": "Poses to return, 1-20 (default 5)"},
        "seed": {"type": "integer", "required": False, "param": True, "description": "Random seed (default 42)"},
    },
    output_description=("Predicted binding affinity in kcal/mol for each pose with its RMSD to the best pose, the "
                        "search box actually used, and the best pose as PDBQT."),
    comparable=(ComparableField("best_affinity.value", "Best predicted affinity", "kcal/mol",
                                requires_same=("receptor_hash", "smiles", "center", "box_size"), lower_is_better=True,
                                note="A docking score is an empirical scoring-function value, not a measured binding free energy."),),
    comparison_caveat=("Docking scores are only comparable within one scoring function, one receptor and one search "
                       "box. They correlate weakly with measured affinity and must not be reported as binding free energies."),
    keywords=("docking", "vina", "binding affinity", "pose", "virtual screening", "receptor", "ligand"),
))

_t(Task(
    id="bio.drug_target_interaction",
    name="Drug-target interaction prediction",
    category="Molecular docking and interactions",
    discipline="biology",
    description="Predict the binding affinity or interaction probability of a compound-protein pair from sequence and structure-free representations.",
    input_schema={"smiles": {"type": "smiles", "required": True, "description": "Compound as SMILES"},
                  "sequence": {"type": "sequence", "required": True, "description": "Target protein sequence"}},
    output_description="Predicted affinity (pKd, pKi or IC50) or an interaction probability, in the units of the training dataset.",
    comparable=(ComparableField("affinity.value", "Predicted affinity", "dataset units",
                                requires_same=("smiles", "sequence", "dataset")),),
    comparison_caveat=("DTI models are trained on different affinity measures (Kd, Ki, IC50) over different target "
                       "families; their numbers are not interchangeable even when the units match."),
    keywords=("drug target interaction", "dti", "binding affinity", "compound protein", "virtual screening"),
))


CATEGORIES = sorted({t.category for t in TASKS.values()})
