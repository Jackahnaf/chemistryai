"""Finite-volume transport: diffusion, convection-diffusion and the viscous Burgers equation.

Backed by FiPy. Besides the profile, the adapter reports the cell Peclet and Courant numbers,
because a transport result read without them can be numerical noise rather than physics.
"""
from __future__ import annotations

import math

from .base import Adapter, InputError
from .physics_fem import _enum, _num

PROBLEMS = ("diffusion", "convection_diffusion", "burgers")


class FiPyAdapter(Adapter):
    packages = ("fipy", "numpy", "scipy")

    def task_physics_transport(self, inputs, params):
        import numpy as np
        from fipy import (CellVariable, ConvectionTerm, DiffusionTerm, Grid1D, TransientTerm)

        problem = _enum(inputs, "problem", PROBLEMS)
        length = _num(params, "length", 1.0, 1e-9, 1e9)
        n = _num(params, "n_cells", 100, 10, 2000, int)
        d = _num(params, "diffusivity", 1.0, 0.0, 1e9)
        vel = _num(params, "velocity", 1.0, -1e9, 1e9)
        t_end = _num(params, "t_end", 0.1, 1e-12, 1e9)
        steps = _num(params, "n_steps", 200, 1, 20000, int)
        inlet = _num(params, "inlet_value", 1.0, -1e9, 1e9)
        if problem != "diffusion" and d == 0.0:
            raise InputError("a zero diffusivity makes convection_diffusion and burgers purely hyperbolic, which this "
                             "cell-centred scheme does not solve stably; use a positive 'diffusivity'")

        dx = length / n
        dt = t_end / steps
        mesh = Grid1D(nx=n, dx=dx)
        phi = CellVariable(name="phi", mesh=mesh, value=0.0, hasOld=True)

        if problem == "diffusion":
            phi.constrain(inlet, mesh.facesLeft)
            phi.constrain(0.0, mesh.facesRight)
            eq = TransientTerm() == DiffusionTerm(coeff=d)
        elif problem == "convection_diffusion":
            phi.constrain(inlet, mesh.facesLeft)
            phi.faceGrad.constrain([0.0], mesh.facesRight)
            eq = TransientTerm() == DiffusionTerm(coeff=d) - ConvectionTerm(coeff=((vel,),))
        else:
            x = mesh.cellCenters[0]
            phi.setValue(inlet * np.sin(2.0 * np.pi * x / length))
            phi.constrain(0.0, mesh.facesLeft)
            phi.constrain(0.0, mesh.facesRight)
            eq = None

        peclet = abs(vel) * dx / d if d > 0 else float("inf")
        courant = abs(vel) * dt / dx
        fourier = d * dt / dx ** 2

        for _ in range(steps):
            phi.updateOld()
            if problem == "burgers":
                # u_t + u u_x = d u_xx, with the nonlinear flux linearised about the previous iterate
                eq_b = TransientTerm() == DiffusionTerm(coeff=d) - ConvectionTerm(coeff=phi.old.faceValue * [[1.0]])
                eq_b.solve(var=phi, dt=dt)
            else:
                eq.solve(var=phi, dt=dt)

        xs = np.asarray(mesh.cellCenters[0])
        vals = np.asarray(phi.value, float)
        if not np.all(np.isfinite(vals)):
            raise InputError("the solution diverged: with these parameters the scheme is unstable. Reduce 'n_steps' x "
                             f"timestep or the velocity (cell Peclet {peclet:.1f}, Courant {courant:.2f}, Fourier {fourier:.2f}).")

        out = {
            "method": "Cell-centred finite volume (FiPy), implicit Euler in time, power-law convection scheme",
            "problem": problem,
            "x": {"value": [float(v) for v in xs], "unit": "m", "description": "Cell-centre coordinates"},
            "profile": {"value": [float(v) for v in vals], "unit": "field units",
                        "description": f"Solution at t = {t_end} s"},
            "mass": {"value": float(np.sum(vals) * dx), "unit": "field units x m",
                     "description": "Integral of the field over the domain"},
            "cell_peclet": {"value": peclet, "unit": "dimensionless",
                            "description": "|u| dx / D; above about 2 a central scheme oscillates"},
            "courant": {"value": courant, "unit": "dimensionless", "description": "|u| dt / dx"},
            "fourier": {"value": fourier, "unit": "dimensionless", "description": "D dt / dx^2"},
            "grid": {"n_cells": n, "dx_m": dx, "dt_s": dt, "n_steps": steps},
            "deterministic": True,
        }
        warnings = []
        if problem == "diffusion":
            # erfc solution of a step into a semi-infinite medium, valid while the front has not reached the far end
            from scipy.special import erfc
            analytic = inlet * erfc(xs / (2.0 * math.sqrt(d * t_end)))
            reached = float(analytic[-1]) / max(abs(inlet), 1e-30)
            if reached < 0.01:
                err = float(np.sqrt(np.sum((vals - analytic) ** 2) / np.sum(analytic ** 2)))
                out["analytic_profile"] = {"value": [float(v) for v in analytic], "unit": "field units",
                                           "description": "erfc solution for a step change at the inlet of a semi-infinite medium"}
                out["relative_l2_error"] = {"value": err, "unit": "dimensionless"}
            else:
                warnings.append("The diffusion front has reached the far boundary, so the semi-infinite erfc solution "
                                "no longer applies and no analytic comparison is reported.")
        if peclet > 2:
            warnings.append(f"The cell Peclet number is {peclet:.1f}. Above about 2 the convection term is "
                            "advection-dominated at this grid spacing; refine 'n_cells' before trusting the profile.")
        warnings.append("One-dimensional transport on a uniform grid. This is not a Navier-Stokes solver: there is no "
                        "momentum equation, no pressure coupling and no turbulence model.")
        return {"outputs": out, "warnings": warnings}
