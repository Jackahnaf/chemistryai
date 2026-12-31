"""Systems biology: SBML kinetic models integrated with libRoadRunner.

Built-in models are written out as SBML here, so what runs is exactly what a user could have
uploaded: there is no hidden second code path for the examples.
"""
from __future__ import annotations

import hashlib

from .base import Adapter, AdapterError, InputError
from .physics_fem import _enum, _num

BUILTIN = ("michaelis_menten", "lotka_volterra", "repressilator")


def _sbml(species, parameters, reactions, name):
    """Minimal SBML L3V1 document from species, parameters and rate laws."""
    sp = "".join(
        f'<species id="{i}" compartment="c" initialConcentration="{v}" hasOnlySubstanceUnits="false" '
        f'boundaryCondition="false" constant="false"/>' for i, v in species)
    pa = "".join(f'<parameter id="{i}" value="{v}" constant="true"/>' for i, v in parameters)
    rx = ""
    for rid, reactants, products, law in reactions:
        r = "".join(f'<speciesReference species="{s}" stoichiometry="{n}" constant="true"/>' for s, n in reactants)
        p = "".join(f'<speciesReference species="{s}" stoichiometry="{n}" constant="true"/>' for s, n in products)
        rx += (f'<reaction id="{rid}" reversible="false">'
               + (f"<listOfReactants>{r}</listOfReactants>" if r else "")
               + (f"<listOfProducts>{p}</listOfProducts>" if p else "")
               + f'<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">{law}</math></kineticLaw></reaction>')
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">'
            f'<model id="{name}">'
            '<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>'
            f"<listOfSpecies>{sp}</listOfSpecies>"
            f"<listOfParameters>{pa}</listOfParameters>"
            f"<listOfReactions>{rx}</listOfReactions>"
            "</model></sbml>")


def _times(*factors):
    return "<apply><times/>" + "".join(factors) + "</apply>"


def _ci(x):
    return f"<ci>{x}</ci>"


def _cn(x):
    return f"<cn>{x}</cn>"


def builtin_sbml(model):
    if model == "michaelis_menten":
        # E + S <-> ES -> E + P, mass-action; the classic enzyme mechanism
        return _sbml(
            [("E", 1.0), ("S", 10.0), ("ES", 0.0), ("P", 0.0)],
            [("kon", 1.0), ("koff", 0.1), ("kcat", 0.5)],
            [("binding", [("E", 1), ("S", 1)], [("ES", 1)], _times(_ci("kon"), _ci("E"), _ci("S"))),
             ("unbinding", [("ES", 1)], [("E", 1), ("S", 1)], _times(_ci("koff"), _ci("ES"))),
             ("catalysis", [("ES", 1)], [("E", 1), ("P", 1)], _times(_ci("kcat"), _ci("ES")))],
            "michaelis_menten")
    if model == "lotka_volterra":
        return _sbml(
            [("prey", 10.0), ("predator", 5.0)],
            [("alpha", 1.0), ("beta", 0.1), ("delta", 0.075), ("gamma", 1.5)],
            [("growth", [], [("prey", 1)], _times(_ci("alpha"), _ci("prey"))),
             ("predation", [("prey", 1)], [], _times(_ci("beta"), _ci("prey"), _ci("predator"))),
             ("reproduction", [], [("predator", 1)], _times(_ci("delta"), _ci("prey"), _ci("predator"))),
             ("death", [("predator", 1)], [], _times(_ci("gamma"), _ci("predator")))],
            "lotka_volterra")
    # Elowitz & Leibler repressilator: three genes, each repressing the next (Hill n = 2).
    # Whether it oscillates or settles to a fixed point depends on beta and the Hill coefficient;
    # at the defaults below it settles, which is the correct behaviour for those parameters.
    def hill(rep):
        return ("<apply><divide/>" + _ci("beta")
                + "<apply><plus/><cn>1</cn><apply><power/>" + _ci(rep) + "<cn>2</cn></apply></apply></apply>")
    return _sbml(
        [("m1", 1.0), ("m2", 0.5), ("m3", 0.2)],
        [("beta", 10.0), ("mu", 1.0)],
        [("prod1", [], [("m1", 1)], hill("m3")), ("deg1", [("m1", 1)], [], _times(_ci("mu"), _ci("m1"))),
         ("prod2", [], [("m2", 1)], hill("m1")), ("deg2", [("m2", 1)], [], _times(_ci("mu"), _ci("m2"))),
         ("prod3", [], [("m3", 1)], hill("m2")), ("deg3", [("m3", 1)], [], _times(_ci("mu"), _ci("m3")))],
        "repressilator")


class RoadRunnerAdapter(Adapter):
    packages = ("libroadrunner", "numpy")

    def task_bio_systems_simulation(self, inputs, params):
        import numpy as np
        import roadrunner

        sbml = (inputs.get("sbml") or "").strip()
        if sbml:
            if "<sbml" not in sbml:
                raise InputError("'sbml' does not look like an SBML document (no <sbml> element). Upload the model "
                                 "exported from COPASI, Tellurium or BioModels.")
            source, model_name = sbml, "uploaded SBML"
        else:
            model_name = _enum(inputs, "model", BUILTIN, "michaelis_menten")
            source = builtin_sbml(model_name)
        t_end = _num(params, "t_end", 50.0, 1e-9, 1e9)
        n_points = _num(params, "n_points", 200, 10, 5000, int)
        want_ss = params.get("steady_state", True)

        roadrunner.Logger.setLevel(roadrunner.Logger.LOG_ERROR)
        try:
            rr = roadrunner.RoadRunner(source)
        except Exception as e:  # noqa: BLE001
            raise InputError(f"the model could not be loaded: {str(e)[:400]}") from None

        overrides = params.get("parameters") or {}
        if overrides and not isinstance(overrides, dict):
            raise InputError("'parameters' must be an object mapping SBML ids to numbers")
        applied = {}
        for key, val in overrides.items():
            if key not in rr.model.getGlobalParameterIds() and key not in rr.model.getFloatingSpeciesIds():
                raise InputError(f"'{key}' is not a parameter or species of this model; it has parameters "
                                 f"{rr.model.getGlobalParameterIds()} and species {rr.model.getFloatingSpeciesIds()}")
            try:
                rr[key] = float(val)
            except (TypeError, ValueError):
                raise InputError(f"parameter '{key}' must be a number, got {val!r}") from None
            applied[key] = float(val)

        species = list(rr.model.getFloatingSpeciesIds())
        try:
            result = rr.simulate(0.0, t_end, n_points)
        except Exception as e:  # noqa: BLE001
            raise AdapterError(f"the integration failed: {str(e)[:400]}") from None
        arr = np.asarray(result, float)
        if not np.all(np.isfinite(arr)):
            raise AdapterError("the integration produced non-finite values; the model may be stiff or badly scaled "
                               "at these parameters")
        times = [float(x) for x in arr[:, 0]]
        series = {s: [float(x) for x in arr[:, i + 1]] for i, s in enumerate(species)}

        steady, ss_residual = None, None
        if want_ss:
            try:
                rr.conservedMoietyAnalysis = True
                ss_residual = float(rr.steadyState())
                steady = {s: float(rr[f"[{s}]"]) for s in species}
            except Exception:  # noqa: BLE001
                steady, ss_residual = None, None

        return {
            "outputs": {
                "method": "SBML kinetic model integrated with libRoadRunner (CVODE stiff/non-stiff ODE solver)",
                "model": model_name,
                "model_hash": hashlib.sha256(source.encode()).hexdigest()[:16],
                "species": species,
                "reactions": list(rr.model.getReactionIds()),
                "parameters": {p: float(rr[p]) for p in rr.model.getGlobalParameterIds()},
                "parameter_overrides": applied,
                "times": {"value": times, "unit": "model time units"},
                "time_course": {s: {"value": v, "unit": "model concentration units"} for s, v in series.items()},
                "final_values": {s: {"value": v[-1], "unit": "model concentration units"} for s, v in series.items()},
                "steady_state": ({s: {"value": v, "unit": "model concentration units"} for s, v in steady.items()}
                                 if steady else None),
                "steady_state_residual": {"value": ss_residual, "unit": "dimensionless",
                                          "description": "Norm of the rate vector at the reported steady state; "
                                                         "null when no steady state was found"} if steady else None,
                "conserved_moieties": list(getattr(rr, "getConservedMoietyIds", lambda: [])()) or None,
                "deterministic": True,
            },
            "warnings": ["Concentrations and times are in whatever units the SBML model declares; nothing here "
                         "converts or checks them.",
                         "This is a deterministic ODE integration. It does not capture stochastic effects, which "
                         "matter at low molecule counts.",
                         "Built-in models are textbook formulations with illustrative parameters, not fits to any "
                         "particular organism or dataset."]
            + ([] if steady or not want_ss else ["No steady state was found: the model may be oscillatory at these "
                                                 "parameters, or the solver did not converge."]),
        }
