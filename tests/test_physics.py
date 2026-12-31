"""Physics execution tests.

These are REAL executions: every test here runs the model in its isolated environment, through
the same runner the API uses. Nothing is mocked. Where a reference problem has a closed-form
answer the test checks the number against it, so a stub adapter returning plausible-looking data
would fail.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai.comparison import compare  # noqa: E402
from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import env_available, get_runner  # noqa: E402

runner = get_runner()
reg = get_registry()

needs_physics = pytest.mark.skipif(not env_available("physics"),
                                   reason="the 'physics' environment is not installed; run scripts/setup_envs.sh")
needs_torch = pytest.mark.skipif(not env_available("torchsci"),
                                 reason="the 'torchsci' environment is not installed; run scripts/setup_envs.sh")

# Training-based models are slow on CPU; these counts keep the suite usable while still
# exercising the real training loop rather than a shortcut through it.
FAST_PINN = {"iterations": 400, "resolution": 11}
FAST_DEEPONET = {"iterations": 300, "n_train": 20}


# --------------------------------------------------------------------------- finite elements
@needs_physics
@pytest.mark.parametrize("problem", ["poisson_1d", "poisson_2d_square", "heat_steady_1d"])
def test_fem_matches_the_analytic_solution(problem):
    r = runner.run("scikit-fem", "physics.pde_solve", {"problem": problem}, {"resolution": 21})
    assert r.ok, r.error
    o = r.outputs
    assert o["l2_error"]["value"] < 5e-3, f"{problem}: finite elements should be close to exact here"
    assert len(o["solution"]["value"]) == len(o["exact_solution"]["value"])
    assert o["degrees_of_freedom"]["value"] > 0
    assert r.versions, "every run must report package versions"


@needs_physics
def test_fem_heat_conduction_peak_is_the_known_unit_square_value():
    """-laplace(u) = 1 on the unit square with u = 0 on the boundary peaks at ~0.0737."""
    r = runner.run("scikit-fem", "physics.fem_static",
                   {"problem": "heat_conduction", "geometry": "unit_square"}, {"refine": 4})
    assert r.ok, r.error
    assert abs(r.outputs["peak_value"]["value"] - 0.07367) < 2e-3
    assert r.outputs["material"]["conductivity_W_mK"] == 1.0


@needs_physics
def test_fem_elasticity_reports_stress_and_energy():
    r = runner.run("scikit-fem", "physics.fem_static",
                   {"problem": "linear_elasticity", "geometry": "rectangle"}, {"refine": 3})
    assert r.ok, r.error
    o = r.outputs
    assert o["peak_value"]["unit"] == "m" and o["peak_value"]["value"] > 0
    assert o["strain_energy"]["value"] > 0
    assert o["material"]["poisson_ratio"] == 0.3


@needs_physics
def test_fem_accepts_an_uploaded_gmsh_mesh():
    """A mesh the user uploads must take the same code path as a built-in geometry."""
    msh = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
5 0.5 0.5 0
$EndNodes
$Elements
4
1 2 2 0 1 1 2 5
2 2 2 0 1 2 3 5
3 2 2 0 1 3 4 5
4 2 2 0 1 4 1 5
$EndElements
"""
    r = runner.run("scikit-fem", "physics.fem_static", {"problem": "heat_conduction", "mesh": msh}, {})
    assert r.ok, r.error
    assert r.outputs["mesh"]["n_elements"] == 4
    assert r.outputs["domain"].startswith("uploaded mesh")


@needs_physics
def test_fem_rejects_a_mesh_it_cannot_read():
    r = runner.run("scikit-fem", "physics.fem_static", {"problem": "heat_conduction", "mesh": "not a mesh"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_physics
def test_fem_rejects_an_unknown_problem():
    r = runner.run("scikit-fem", "physics.pde_solve", {"problem": "navier_stokes"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"
    assert "poisson_1d" in r.error["message"]


# --------------------------------------------------------------------------- electromagnetism
@needs_physics
def test_waveguide_cutoff_matches_the_analytic_value():
    """WR-90 (22.86 x 10.16 mm) has a TE10 cutoff of 6.557 GHz."""
    r = runner.run("scikit-fem", "physics.em_modes",
                   {"cross_section": "rectangular", "polarization": "TE"}, {"n_modes": 3, "refine": 4})
    assert r.ok, r.error
    o = r.outputs
    assert abs(o["fundamental_cutoff_GHz"]["value"] - 6.557) < 0.05
    assert max(o["relative_error_vs_analytic"]["value"]) < 0.01
    assert len(o["cutoff_frequencies_GHz"]["value"]) == 3


@needs_physics
def test_circular_waveguide_matches_the_bessel_zero():
    """A 10 mm circular guide has a TM01 cutoff at j01 * c / (2 pi r) = 11.47 GHz."""
    r = runner.run("scikit-fem", "physics.em_modes",
                   {"cross_section": "circular", "polarization": "TM"}, {"n_modes": 2, "refine": 4})
    assert r.ok, r.error
    assert abs(r.outputs["fundamental_cutoff_GHz"]["value"] - 11.47) < 0.1


@needs_physics
def test_em_modes_without_an_analytic_reference_says_so():
    r = runner.run("scikit-fem", "physics.em_modes",
                   {"cross_section": "lshape", "polarization": "TM"}, {"n_modes": 2, "refine": 3})
    assert r.ok, r.error
    assert "analytic_cutoff_frequencies_GHz" not in r.outputs
    assert any("no closed-form solution" in w.lower() for w in r.warnings)


# --------------------------------------------------------------------------- transport
@needs_physics
def test_diffusion_matches_the_erfc_solution():
    r = runner.run("fipy", "physics.transport", {"problem": "diffusion"},
                   {"n_cells": 100, "n_steps": 200, "t_end": 0.005})
    assert r.ok, r.error
    o = r.outputs
    assert o["relative_l2_error"]["value"] < 0.02, "a step into a semi-infinite medium is an erfc profile"
    assert o["cell_peclet"]["value"] >= 0


@needs_physics
def test_burgers_steepens_and_decays():
    r = runner.run("fipy", "physics.transport", {"problem": "burgers"},
                   {"n_cells": 100, "n_steps": 200, "t_end": 0.2, "diffusivity": 0.01})
    assert r.ok, r.error
    profile = r.outputs["profile"]["value"]
    assert max(profile) < 1.0, "the sine initial condition must decay"
    assert abs(r.outputs["mass"]["value"]) < 1e-6, "the antisymmetric profile conserves zero net mass"


@needs_physics
def test_transport_rejects_zero_diffusivity_for_advection():
    r = runner.run("fipy", "physics.transport", {"problem": "convection_diffusion"}, {"diffusivity": 0})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_physics
def test_transport_warns_when_the_peclet_number_is_too_high():
    r = runner.run("fipy", "physics.transport", {"problem": "convection_diffusion"},
                   {"n_cells": 20, "velocity": 100.0, "diffusivity": 0.01, "t_end": 0.001, "n_steps": 10})
    assert r.ok, r.error
    assert r.outputs["cell_peclet"]["value"] > 2
    assert any("peclet" in w.lower() for w in r.warnings)


# --------------------------------------------------------------------------- quantum
@needs_physics
def test_driven_qubit_returns_to_its_initial_state_after_one_rabi_period():
    """For H = 2 pi * (drive/2) sigma_x the Rabi period is 1/drive, so <sz> = +1 at t = 1/drive."""
    r = runner.run("qutip", "physics.quantum_dynamics", {"system": "driven_qubit"},
                   {"drive": 0.1, "t_end": 10.0, "n_times": 11})
    assert r.ok, r.error
    sz = r.outputs["expectations"]["sigma_z"]["value"]
    assert abs(sz[0] - 1.0) < 1e-6
    assert abs(sz[-1] - 1.0) < 1e-3
    assert abs(r.outputs["final_state_purity"]["value"] - 1.0) < 1e-6, "closed evolution stays pure"


@needs_physics
def test_damped_qubit_loses_purity():
    r = runner.run("qutip", "physics.quantum_dynamics", {"system": "damped_qubit"},
                   {"decay_rate": 0.2, "t_end": 5.0, "n_times": 11})
    assert r.ok, r.error
    assert r.outputs["open_system"] is True
    assert r.outputs["final_state_purity"]["value"] < 0.999, "a Lindblad evolution must decohere"


@needs_physics
def test_damped_qubit_needs_a_decay_rate():
    r = runner.run("qutip", "physics.quantum_dynamics", {"system": "damped_qubit"}, {"decay_rate": 0.0})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_physics
def test_ising_chain_reports_its_spectrum():
    r = runner.run("qutip", "physics.quantum_dynamics", {"system": "transverse_field_ising"},
                   {"n_spins": 4, "field": 1.0, "t_end": 2.0, "n_times": 11})
    assert r.ok, r.error
    o = r.outputs
    assert o["hilbert_space_dimension"]["value"] == 16
    assert o["ground_state_energy"]["value"] < 0
    assert o["eigenenergies"]["value"] == sorted(o["eigenenergies"]["value"])


@needs_physics
def test_ising_chain_length_is_capped():
    r = runner.run("qutip", "physics.quantum_dynamics", {"system": "transverse_field_ising"}, {"n_spins": 40})
    assert not r.ok and r.error["kind"] == "invalid_input"


# --------------------------------------------------------------------------- astrophysics
@needs_physics
def test_nbody_conserves_energy_and_keeps_the_orbit():
    r = runner.run("rebound", "physics.nbody", {"system": "sun_earth"},
                   {"integrator": "ias15", "t_end_years": 20, "n_outputs": 10})
    assert r.ok, r.error
    o = r.outputs
    assert o["relative_energy_error"]["value"] < 1e-10, "IAS15 is machine-precision on this problem"
    assert abs(o["final_elements"]["Earth"]["a_au"] - 1.0) < 1e-4
    assert abs(o["final_elements"]["Earth"]["period_years"] - 1.0) < 1e-3


@needs_physics
def test_nbody_integrator_choice_changes_the_energy_error():
    """The comparison the registry advertises: two integrators, same system and time span."""
    a = runner.run("rebound", "physics.nbody", {"system": "sun_jupiter_saturn"},
                   {"integrator": "ias15", "t_end_years": 50, "n_outputs": 5})
    b = runner.run("rebound", "physics.nbody", {"system": "sun_jupiter_saturn"},
                   {"integrator": "leapfrog", "t_end_years": 50, "n_outputs": 5})
    assert a.ok and b.ok, (a.error, b.error)
    assert a.outputs["relative_energy_error"]["value"] < b.outputs["relative_energy_error"]["value"]
    out = compare("physics.nbody", [a, b])
    field = [f for f in out["fields"] if f["path"] == "relative_energy_error.value"][0]
    assert field["comparable"] is True, field.get("not_comparable_reason")


@needs_physics
def test_nbody_custom_system_and_its_validation():
    ok = runner.run("rebound", "physics.nbody",
                    {"system": "custom", "bodies": [{"m": 1.0, "name": "star"}, {"m": 1e-3, "a": 2.0, "e": 0.1, "name": "planet"}]},
                    {"t_end_years": 5, "n_outputs": 3})
    assert ok.ok, ok.error
    assert abs(ok.outputs["final_elements"]["planet"]["a_au"] - 2.0) < 1e-3

    unbound = runner.run("rebound", "physics.nbody",
                         {"system": "custom", "bodies": [{"m": 1.0}, {"m": 1e-3, "a": 2.0, "e": 1.5}]}, {})
    assert not unbound.ok and unbound.error["kind"] == "invalid_input"

    too_few = runner.run("rebound", "physics.nbody", {"system": "custom", "bodies": [{"m": 1.0}]}, {})
    assert not too_few.ok and too_few.error["kind"] == "invalid_input"


@needs_physics
def test_cosmology_reproduces_the_planck18_age():
    r = runner.run("astropy-cosmology", "physics.cosmology", {"redshift": [0, 1], "cosmology": "Planck18"}, {})
    assert r.ok, r.error
    o = r.outputs
    assert abs(o["age_today_Gyr"]["value"] - 13.787) < 0.01
    assert abs(o["luminosity_distance_Mpc"]["value"][1] - 6791.0) < 5.0
    assert o["parameters"]["flat"] is True


@needs_physics
def test_cosmology_rejects_a_negative_redshift():
    r = runner.run("astropy-cosmology", "physics.cosmology", {"redshift": [-1]}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_physics
def test_cosmologies_are_comparable_at_the_same_redshift():
    a = runner.run("astropy-cosmology", "physics.cosmology", {"redshift": [1.0], "cosmology": "Planck18"}, {})
    b = runner.run("astropy-cosmology", "physics.cosmology", {"redshift": [1.0], "cosmology": "WMAP9"}, {})
    out = compare("physics.cosmology", [a, b])
    field = [f for f in out["fields"] if f["path"] == "luminosity_distance_Mpc.value"][0]
    assert field["comparable"] is True
    assert field["values"][0]["value"] != field["values"][1]["value"]


# --------------------------------------------------------------------------- scientific ML
@needs_torch
def test_pinn_trains_and_measures_its_own_error():
    r = runner.run("deepxde-pinn", "physics.pde_solve", {"problem": "poisson_1d"}, FAST_PINN)
    assert r.ok, r.error
    o = r.outputs
    assert o["deterministic"] is False, "a PINN result depends on its seed and must say so"
    assert o["degrees_of_freedom"]["value"] > 100, "trainable parameters, not mesh degrees of freedom"
    assert o["training_time_s"]["value"] > 0
    assert 0 < o["l2_error"]["value"] < 1.0
    assert any("trained from scratch" in w.lower() for w in r.warnings)


@needs_torch
@needs_physics
def test_fem_and_pinn_are_comparable_on_the_same_problem():
    """The cross-method comparison this expansion exists to make possible."""
    fem = runner.run("scikit-fem", "physics.pde_solve", {"problem": "poisson_1d"}, {"resolution": 11})
    pinn = runner.run("deepxde-pinn", "physics.pde_solve", {"problem": "poisson_1d"}, FAST_PINN)
    assert fem.ok and pinn.ok, (fem.error, pinn.error)
    out = compare("physics.pde_solve", [fem, pinn])
    field = [f for f in out["fields"] if f["path"] == "l2_error.value"][0]
    assert field["comparable"] is True, field.get("not_comparable_reason")
    assert len(field["values"]) == 2
    assert fem.outputs["l2_error"]["value"] < pinn.outputs["l2_error"]["value"], (
        "on a problem a mesh handles well the finite-element solver should win, and the UI should show it")
    assert any("stochastic optimisation" in n for n in out["notes"])


@needs_torch
@needs_physics
def test_different_problems_are_not_compared():
    a = runner.run("scikit-fem", "physics.pde_solve", {"problem": "poisson_1d"}, {"resolution": 11})
    b = runner.run("scikit-fem", "physics.pde_solve", {"problem": "heat_steady_1d"}, {"resolution": 11})
    out = compare("physics.pde_solve", [a, b])
    field = [f for f in out["fields"] if f["path"] == "l2_error.value"][0]
    assert field["comparable"] is False
    assert "problem" in field["not_comparable_reason"]


@needs_torch
def test_deeponet_trains_on_locally_generated_data():
    r = runner.run("deepxde-deeponet", "physics.operator_learning", {"operator": "antiderivative"}, FAST_DEEPONET)
    assert r.ok, r.error
    o = r.outputs
    assert 0 < o["test_relative_l2_error"]["value"] < 10
    assert o["trainable_parameters"]["value"] > 100
    assert len(o["example"]["predicted"]) == len(o["example"]["reference"])


@needs_torch
def test_deeponet_refuses_the_operator_it_has_no_data_for():
    """An operator in the task schema that this deployment cannot serve must say so, not improvise."""
    r = runner.run("deepxde-deeponet", "physics.operator_learning", {"operator": "diffusion_reaction"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"
    assert "dataset" in r.error["message"]


# --------------------------------------------------------------------------- wiring
def test_physics_models_refuse_tasks_they_do_not_execute():
    r = runner.run("qutip", "physics.nbody", {"system": "sun_earth"}, {})
    assert not r.ok and r.error["kind"] == "unsupported_task"


def test_physics_catalogue_entries_cannot_be_run():
    for parked in ("openfoam", "fenicsx", "nvidia-physicsnemo", "fourier-neural-operator"):
        with pytest.raises(KeyError):
            runner.run(parked, "physics.pde_solve", {"problem": "poisson_1d"}, {})
