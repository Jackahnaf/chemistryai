"""Astrophysics: gravitational N-body integration (REBOUND) and FLRW cosmology (Astropy).

The built-in N-body systems carry literal masses and osculating elements, so no ephemeris
service is contacted; 'custom' takes the bodies you specify.
"""
from __future__ import annotations

from .base import Adapter, InputError
from .physics_fem import _enum, _num

SYSTEMS = ("sun_earth", "sun_jupiter_saturn", "inner_solar_system", "custom")
INTEGRATORS = ("ias15", "whfast", "mercurius", "leapfrog")

# Masses in solar masses and J2000 osculating elements (a in au, e, i in degrees).
# Source: IAU 2015 nominal values and the JPL planetary fact sheets, quoted in the registry record.
BUILTIN = {
    "sun_earth": [
        {"name": "Sun", "m": 1.0},
        {"name": "Earth", "m": 3.0034893e-6, "a": 1.00000011, "e": 0.01671022, "inc": 0.00005},
    ],
    "sun_jupiter_saturn": [
        {"name": "Sun", "m": 1.0},
        {"name": "Jupiter", "m": 9.5457937e-4, "a": 5.20336301, "e": 0.04839266, "inc": 1.30530},
        {"name": "Saturn", "m": 2.8581179e-4, "a": 9.53707032, "e": 0.05415060, "inc": 2.48446},
    ],
    "inner_solar_system": [
        {"name": "Sun", "m": 1.0},
        {"name": "Mercury", "m": 1.6601367e-7, "a": 0.38709893, "e": 0.20563069, "inc": 7.00487},
        {"name": "Venus", "m": 2.4478383e-6, "a": 0.72333199, "e": 0.00677323, "inc": 3.39471},
        {"name": "Earth", "m": 3.0034893e-6, "a": 1.00000011, "e": 0.01671022, "inc": 0.00005},
        {"name": "Mars", "m": 3.2271514e-7, "a": 1.52366231, "e": 0.09341233, "inc": 1.85061},
    ],
}


class ReboundAdapter(Adapter):
    packages = ("rebound", "numpy")

    def task_physics_nbody(self, inputs, params):
        import time

        import numpy as np
        import rebound

        system = _enum(inputs, "system", SYSTEMS)
        integrator = _enum(params, "integrator", INTEGRATORS, "ias15")
        t_end_years = _num(params, "t_end_years", 100.0, 1e-6, 1e9)
        n_outputs = _num(params, "n_outputs", 100, 2, 2000, int)

        if system == "custom":
            bodies = inputs.get("bodies")
            if not isinstance(bodies, list) or len(bodies) < 2:
                raise InputError("system='custom' needs 'bodies': a list of at least two objects, the first being the central mass")
            if len(bodies) > 50:
                raise InputError("this deployment integrates at most 50 bodies")
        else:
            bodies = BUILTIN[system]

        sim = rebound.Simulation()
        sim.units = ("yr", "AU", "Msun")
        sim.integrator = integrator
        for i, b in enumerate(bodies):
            if not isinstance(b, dict) or "m" not in b:
                raise InputError(f"body {i} must be an object with at least a mass 'm' in solar masses")
            try:
                kw = {k: float(v) for k, v in b.items() if k in ("m", "a", "e", "inc", "Omega", "omega", "f", "x", "y", "z", "vx", "vy", "vz")}
            except (TypeError, ValueError):
                raise InputError(f"body {i}: every orbital element must be a number") from None
            if i > 0 and "a" not in kw and "x" not in kw:
                raise InputError(f"body {i} ('{b.get('name', i)}') needs either a semi-major axis 'a' or Cartesian coordinates")
            if kw.get("e", 0.0) >= 1.0:
                raise InputError(f"body {i}: eccentricity must be below 1 for a bound orbit, got {kw['e']}")
            if "inc" in kw:
                kw["inc"] = np.radians(kw["inc"])
            for ang in ("Omega", "omega", "f"):
                if ang in kw:
                    kw[ang] = np.radians(kw[ang])
            sim.add(**kw)
        sim.move_to_com()

        if integrator in ("whfast", "leapfrog", "mercurius"):
            inner = min((p.P for p in sim.particles[1:] if p.P > 0), default=1.0)
            default_dt = inner / 20.0
            dt_days = params.get("timestep_days")
            sim.dt = float(dt_days) / 365.25 if dt_days else default_dt
            if sim.dt <= 0:
                raise InputError("'timestep_days' must be positive")

        e0 = sim.energy()
        t0 = time.time()
        sample_times = np.linspace(0.0, t_end_years, n_outputs)
        traj, energies = [], []
        for t in sample_times:
            sim.integrate(float(t))
            traj.append([[float(p.x), float(p.y), float(p.z)] for p in sim.particles])
            energies.append(float(sim.energy()))
        wall = time.time() - t0

        rel_err = [abs((e - e0) / e0) for e in energies] if e0 != 0 else [float("nan")] * len(energies)
        names = [b.get("name", f"body_{i}") for i, b in enumerate(bodies)]
        final = []
        for i, p in enumerate(sim.particles[1:], start=1):
            final.append({"name": names[i], "a_au": float(p.a), "e": float(p.e),
                          "inc_deg": float(np.degrees(p.inc)), "period_years": float(p.P)})

        return {
            "outputs": {
                "method": f"REBOUND {integrator} integration in heliocentric units (yr, au, Msun)",
                "system": system,
                "bodies": names,
                "n_bodies": len(bodies),
                "timestep_days": float(sim.dt * 365.25) if integrator != "ias15" else None,
                "integration_time_years": t_end_years,
                "final_elements": {n["name"]: {k: v for k, v in n.items() if k != "name"} for n in final},
                "relative_energy_error": {"value": float(max(rel_err)), "unit": "dimensionless",
                                          "description": "max |(E(t) - E(0)) / E(0)| over the sampled times"},
                "energy_error_trace": {"value": rel_err, "unit": "dimensionless"},
                "times_years": {"value": [float(t) for t in sample_times], "unit": "yr"},
                "positions_au": {"value": traj, "unit": "au",
                                 "description": "Sampled positions, [time][body][x, y, z], barycentric"},
                "wall_time_s": {"value": round(wall, 3), "unit": "s"},
                "deterministic": True,
            },
            "warnings": ["Newtonian point masses only: no general-relativistic precession, no tides, no radiation "
                         "forces and no non-gravitational accelerations.",
                         "Built-in systems use literal J2000 osculating elements from the JPL fact sheets, not a "
                         "fetched ephemeris, so they are a model of the system rather than its actual state today."],
        }


class AstropyCosmologyAdapter(Adapter):
    packages = ("astropy", "numpy", "scipy")

    def task_physics_cosmology(self, inputs, params):
        import astropy.units as u
        import numpy as np
        from astropy import cosmology as cosmo

        name = _enum(inputs, "cosmology", ("Planck18", "Planck15", "WMAP9", "custom"), "Planck18")
        z_in = inputs.get("redshift")
        if z_in is None:
            raise InputError("'redshift' is required: one value or a list of values")
        zs = z_in if isinstance(z_in, (list, tuple)) else [z_in]
        try:
            zs = [float(z) for z in zs]
        except (TypeError, ValueError):
            raise InputError("every redshift must be a number") from None
        if not zs or len(zs) > 500:
            raise InputError("give between 1 and 500 redshifts")
        bad = [z for z in zs if z < 0 or z > 1500]
        if bad:
            raise InputError(f"redshift must be between 0 and 1500, got {bad[:3]}")

        if name == "custom":
            H0 = _num(params, "H0", 70.0, 1.0, 500.0)
            Om0 = _num(params, "Om0", 0.3, 0.0, 1.5)
            model = cosmo.FlatLambdaCDM(H0=H0 * u.km / u.s / u.Mpc, Om0=Om0)
            source = "user-specified flat LambdaCDM"
        else:
            model = getattr(cosmo, name)
            source = f"{name} ({model.meta.get('reference', 'see astropy.cosmology')})"

        za = np.asarray(zs)
        rows = []
        for z in zs:
            rows.append({
                "z": z,
                "comoving_distance_Mpc": float(model.comoving_distance(z).to_value(u.Mpc)),
                "luminosity_distance_Mpc": float(model.luminosity_distance(z).to_value(u.Mpc)),
                "angular_diameter_distance_Mpc": float(model.angular_diameter_distance(z).to_value(u.Mpc)),
                "distance_modulus_mag": float(model.distmod(z).to_value(u.mag)) if z > 0 else None,
                "age_Gyr": float(model.age(z).to_value(u.Gyr)),
                "lookback_time_Gyr": float(model.lookback_time(z).to_value(u.Gyr)),
                "H_z_km_s_Mpc": float(model.H(z).to_value(u.km / u.s / u.Mpc)),
            })
        col = lambda k: [r[k] for r in rows]  # noqa: E731
        return {
            "outputs": {
                "method": "Exact numerical integration of the FLRW metric (astropy.cosmology)",
                "cosmology": name,
                "parameters": {"H0_km_s_Mpc": float(model.H0.to_value(u.km / u.s / u.Mpc)),
                               "Om0": float(model.Om0), "Ode0": float(model.Ode0),
                               "flat": bool(abs(float(model.Ok0)) < 1e-9), "source": source},
                "redshift": {"value": zs, "unit": "dimensionless"},
                "comoving_distance_Mpc": {"value": col("comoving_distance_Mpc"), "unit": "Mpc"},
                "luminosity_distance_Mpc": {"value": col("luminosity_distance_Mpc"), "unit": "Mpc"},
                "angular_diameter_distance_Mpc": {"value": col("angular_diameter_distance_Mpc"), "unit": "Mpc"},
                "distance_modulus_mag": {"value": col("distance_modulus_mag"), "unit": "mag"},
                "age_Gyr": {"value": col("age_Gyr"), "unit": "Gyr",
                            "description": "Age of the universe at that redshift"},
                "lookback_time_Gyr": {"value": col("lookback_time_Gyr"), "unit": "Gyr"},
                "H_z_km_s_Mpc": {"value": col("H_z_km_s_Mpc"), "unit": "km/s/Mpc"},
                "age_today_Gyr": {"value": float(model.age(0).to_value(u.Gyr)), "unit": "Gyr"},
                "table": rows,
                "deterministic": True,
            },
            "warnings": ["These are exact integrals of the stated cosmology, not fits to data. Changing the parameter "
                         "set changes the answer; it does not make one answer more accurate than another.",
                         f"Redshifts span {min(zs)} to {max(zs)}; the published parameter sets are constrained by data "
                         "over a limited range and extrapolate beyond it."],
        }
