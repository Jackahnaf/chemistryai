"""Finite-element physics: reference boundary-value problems, static FEA, waveguide modes.

Backed by scikit-fem. Every reference problem in ``physics.pde_solve`` has a closed-form
solution, so the adapter reports the solver's error against it rather than only the field
itself -- that is what makes a finite-element solve and a physics-informed neural network
comparable on the same task.
"""
from __future__ import annotations

import hashlib
import math

from .base import Adapter, InputError

PDE_PROBLEMS = ("poisson_1d", "poisson_2d_square", "heat_steady_1d")
GEOMETRIES = ("unit_square", "lshape", "rectangle")


def _num(params, key, default, lo=None, hi=None, cast=float):
    v = params.get(key, default)
    if v is None:
        return default
    try:
        v = cast(v)
    except (TypeError, ValueError):
        raise InputError(f"'{key}' must be a number, got {v!r}") from None
    if lo is not None and v < lo or hi is not None and v > hi:
        raise InputError(f"'{key}' must be between {lo} and {hi} in this deployment, got {v}")
    return v


def _enum(inputs, key, allowed, default=None):
    v = inputs.get(key) or default
    if v not in allowed:
        raise InputError(f"'{key}' must be one of {', '.join(allowed)}, got {v!r}")
    return v


def _errors(numeric, exact):
    import numpy as np
    numeric, exact = np.asarray(numeric, float), np.asarray(exact, float)
    denom = float(np.sqrt(np.sum(exact ** 2)))
    l2 = float(np.sqrt(np.sum((numeric - exact) ** 2)) / denom) if denom > 0 else float("nan")
    return l2, float(np.max(np.abs(numeric - exact)))


class ScikitFEMAdapter(Adapter):
    """scikit-fem: reference PDEs, static heat/elasticity, and Helmholtz eigenmodes."""

    packages = ("scikit-fem", "numpy", "scipy", "meshio")

    # ------------------------------------------------------------------ reference PDEs
    def task_physics_pde_solve(self, inputs, params):
        import numpy as np
        from skfem import Basis, ElementLineP1, ElementTriP1, MeshLine, MeshTri, asm, condense, solve
        from skfem.models.poisson import laplace

        problem = _enum(inputs, "problem", PDE_PROBLEMS)
        res = _num(params, "resolution", 41, 5, 401, int)
        k = _num(params, "conductivity", 1.0, 1e-9, 1e9)
        q = _num(params, "source", 1.0, -1e9, 1e9)

        from skfem import LinearForm
        from skfem.helpers import dot  # noqa: F401  (kept for readability of forms below)

        if problem in ("poisson_1d", "heat_steady_1d"):
            n_el = 200
            mesh = MeshLine(np.linspace(0.0, 1.0, n_el + 1))
            basis = Basis(mesh, ElementLineP1())
            if problem == "poisson_1d":
                @LinearForm
                def load(v, w):
                    return (np.pi ** 2) * np.sin(np.pi * w.x[0]) * v
                stiffness = asm(laplace, basis)
                exact = lambda x: np.sin(np.pi * x)  # noqa: E731
            else:
                @LinearForm
                def load(v, w):
                    return q * v
                stiffness = k * asm(laplace, basis)
                exact = lambda x: q * x * (1.0 - x) / (2.0 * k)  # noqa: E731
            f = asm(load, basis)
            u = solve(*condense(stiffness, f, D=basis.get_dofs()))
            xs = np.linspace(0.0, 1.0, res)
            vals = np.interp(xs, mesh.p[0], u[basis.nodal_dofs[0]])
            exact_vals = exact(xs)
            sample_points = [[float(x)] for x in xs]
        else:
            refine = 6
            mesh = MeshTri().refined(refine)
            basis = Basis(mesh, ElementTriP1())

            @LinearForm
            def load(v, w):
                return 2.0 * (np.pi ** 2) * np.sin(np.pi * w.x[0]) * np.sin(np.pi * w.x[1]) * v

            u = solve(*condense(asm(laplace, basis), asm(load, basis), D=basis.get_dofs()))
            g = np.linspace(0.0, 1.0, res)
            gx, gy = np.meshgrid(g, g, indexing="ij")
            pts = np.vstack([gx.ravel(), gy.ravel()])
            vals = np.asarray(basis.interpolator(u)(pts), float)
            exact_vals = (np.sin(np.pi * pts[0]) * np.sin(np.pi * pts[1]))
            sample_points = [[float(a), float(b)] for a, b in zip(pts[0], pts[1])]

        l2, linf = _errors(vals, exact_vals)
        return {
            "outputs": {
                "method": "Continuous Galerkin finite elements (P1), direct sparse solve",
                "problem": problem,
                "solution": {"value": [float(v) for v in vals], "unit": "K" if problem == "heat_steady_1d" else "dimensionless",
                             "description": "Solution sampled at the reported sample points"},
                "sample_points": sample_points,
                "exact_solution": {"value": [float(v) for v in exact_vals], "unit": "same as solution",
                                   "description": "Closed-form solution of the stated problem, evaluated at the same points"},
                "l2_error": {"value": l2, "unit": "dimensionless", "description": "||u_h - u||_2 / ||u||_2 over the sample points"},
                "linf_error": {"value": linf, "unit": "same as solution", "description": "max |u_h - u| over the sample points"},
                "degrees_of_freedom": {"value": int(basis.N), "unit": "count"},
                "mesh": {"n_elements": int(mesh.t.shape[1]), "n_vertices": int(mesh.p.shape[1]),
                         "element": "P1 line" if mesh.p.shape[0] == 1 else "P1 triangle"},
                "deterministic": True,
            },
            "warnings": ["The error is measured against the analytic solution of the stated reference problem, "
                         "not against experiment, and says nothing about accuracy on your own geometry."]
            + (["In one dimension the P1 Galerkin solution of this equation is exact at the mesh nodes, so the "
                "reported error is dominated by linear interpolation between nodes and is far smaller than a "
                "general finite-element error estimate would suggest."]
               if problem in ("poisson_1d", "heat_steady_1d") else []),
        }

    # ------------------------------------------------------------------ static FEA
    def _domain(self, inputs, params):
        import numpy as np
        from skfem import MeshTri
        mesh_text = (inputs.get("mesh") or "").strip()
        if mesh_text:
            mesh = self._load_mesh(mesh_text)
            return mesh, f"uploaded mesh ({mesh.t.shape[1]} triangles)", hashlib.sha256(mesh_text.encode()).hexdigest()[:16]
        geometry = _enum(inputs, "geometry", GEOMETRIES, "unit_square")
        refine = _num(params, "refine", 4, 0, 6, int)
        if geometry == "unit_square":
            mesh = MeshTri().refined(refine)
        elif geometry == "lshape":
            mesh = MeshTri.init_lshaped().refined(refine)
        else:
            ar = _num(params, "aspect_ratio", 2.0, 0.05, 20.0)
            mesh = MeshTri.init_tensor(np.linspace(0.0, ar, 2 * 2 ** refine + 1), np.linspace(0.0, 1.0, 2 ** refine + 1))
        return mesh, f"{geometry}, {refine} uniform refinements", f"{geometry}:{refine}"

    @staticmethod
    def _load_mesh(text):
        import os
        import tempfile

        import meshio
        import numpy as np
        from skfem import MeshTri
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mesh.msh")
            with open(path, "w") as fh:
                fh.write(text)
            try:
                m = meshio.read(path)
            except (Exception, SystemExit) as e:  # meshio calls sys.exit() on an unreadable file
                raise InputError(f"the uploaded mesh could not be read as a Gmsh .msh file: {e}") from None
        tri = [c for c in m.cells if c.type == "triangle"]
        if not tri:
            raise InputError("the uploaded mesh contains no triangles; this deployment solves on 2-D triangular meshes")
        p = np.ascontiguousarray(m.points[:, :2].T)
        t = np.ascontiguousarray(np.vstack([c.data for c in tri]).T)
        if p.shape[1] < 3:
            raise InputError("the uploaded mesh has fewer than three vertices")
        return MeshTri(p, t)

    @staticmethod
    def _dump_mesh(mesh) -> str:
        """The mesh as a Gmsh 2.2 ASCII file: the same vertices and the same triangles, in metres."""
        import numpy as np
        p = np.asarray(mesh.p)
        if p.shape[0] == 1:                               # a 1-D mesh is not a triangular mesh
            return ""
        t = np.asarray(mesh.t)
        lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", str(p.shape[1])]
        for i in range(p.shape[1]):
            z = float(p[2, i]) if p.shape[0] > 2 else 0.0
            # 17 significant digits round-trips a double exactly, so the mesh is passed on bit for bit
            lines.append(f"{i + 1} {float(p[0, i]):.17g} {float(p[1, i]):.17g} {z:.17g}")
        lines += ["$EndNodes", "$Elements", str(t.shape[1])]
        for e in range(t.shape[1]):
            nodes = " ".join(str(int(t[k, e]) + 1) for k in range(t.shape[0]))
            lines.append(f"{e + 1} 2 2 0 1 {nodes}")      # element type 2 = 3-node triangle
        lines += ["$EndElements", ""]
        return "\n".join(lines)

    def task_physics_fem_static(self, inputs, params):
        import numpy as np
        from skfem import (Basis, ElementTriP1, ElementVector, LinearForm, asm, condense, solve)

        problem = _enum(inputs, "problem", ("heat_conduction", "linear_elasticity"))
        mesh, domain_desc, mesh_hash = self._domain(inputs, params)
        source = _num(params, "source", 1.0, -1e12, 1e12)

        if problem == "heat_conduction":
            from skfem.models.poisson import laplace
            k = _num(params, "conductivity", 1.0, 1e-9, 1e9)
            basis = Basis(mesh, ElementTriP1())

            @LinearForm
            def load(v, w):
                return source * v

            u = solve(*condense(k * asm(laplace, basis), asm(load, basis), D=basis.get_dofs()))
            energy = 0.5 * float(u @ (k * asm(laplace, basis)) @ u)
            outputs = {
                "problem": "steady heat conduction, -k*laplace(T) = Q, T = 0 on the whole boundary",
                "peak_value": {"value": float(np.max(np.abs(u))), "unit": "K",
                               "description": "Largest temperature rise above the fixed boundary temperature"},
                "mean_value": {"value": float(np.mean(u)), "unit": "K"},
                "strain_energy": {"value": energy, "unit": "J",
                                  "description": "0.5 * T^T K T, the thermal analogue of strain energy"},
                "material": {"conductivity_W_mK": k, "source_W_m3": source},
            }
        else:
            from skfem.helpers import ddot, sym_grad
            from skfem.models.elasticity import lame_parameters, linear_elasticity, linear_stress
            E = _num(params, "youngs_modulus", 2.1e11, 1.0, 1e14)
            nu = _num(params, "poisson_ratio", 0.3, -0.99, 0.499)
            plane = _enum(params, "plane", ("stress", "strain"), "stress")
            if plane == "stress":   # plane stress reduces to plane strain with modified constants
                E_eff, nu_eff = E / (1 - nu ** 2), nu / (1 - nu)
            else:
                E_eff, nu_eff = E, nu
            lam, mu = lame_parameters(E_eff, nu_eff)
            basis = Basis(mesh, ElementVector(ElementTriP1()))

            @LinearForm
            def body(v, w):
                return -source * v[1]      # body force in -y

            K = asm(linear_elasticity(lam, mu), basis)
            f = asm(body, basis)
            left = basis.get_dofs(lambda x: x[0] < mesh.p[0].min() + 1e-10)
            if len(left.flatten()) == 0:
                raise InputError("no nodes were found on the left edge of this mesh to clamp; supply a mesh whose left boundary is planar")
            u = solve(*condense(K, f, D=left))
            disp = u[basis.nodal_dofs]
            mag = np.sqrt(disp[0] ** 2 + disp[1] ** 2)
            C = linear_stress(lam, mu)

            @LinearForm
            def vm(v, w):
                s = C(sym_grad(w["disp"]))
                dev = s - (1.0 / 3.0) * (s[0, 0] + s[1, 1]) * np.eye(2)[:, :, None, None]
                return np.sqrt(1.5 * ddot(dev, dev)) * v

            p1 = Basis(mesh, ElementTriP1())
            mass = asm(__import__("skfem.models.poisson", fromlist=["mass"]).mass, p1)
            vm_nodal = np.asarray(np.linalg.solve(mass.toarray(), asm(vm, p1, disp=basis.interpolate(u)))) \
                if mass.shape[0] <= 4000 else None
            outputs = {
                "problem": f"linear elasticity, plane {plane}, left edge clamped, body force {source} N/m^3 in -y",
                "peak_value": {"value": float(np.max(mag)), "unit": "m",
                               "description": "Largest displacement magnitude"},
                "mean_value": {"value": float(np.mean(mag)), "unit": "m"},
                "strain_energy": {"value": 0.5 * float(u @ K @ u), "unit": "J"},
                "material": {"youngs_modulus_Pa": E, "poisson_ratio": nu, "plane": plane,
                             "lame_lambda_Pa": float(lam), "lame_mu_Pa": float(mu)},
            }
            if vm_nodal is not None:
                outputs["peak_von_mises_stress"] = {
                    "value": float(np.max(vm_nodal)), "unit": "Pa",
                    "description": "Peak nodal von Mises stress, L2-projected from the element stresses"}
        outputs.update({
            "method": "Continuous Galerkin finite elements (P1), direct sparse solve",
            "domain": domain_desc,
            "mesh_hash": mesh_hash,
            "mesh": {"n_elements": int(mesh.t.shape[1]), "n_vertices": int(mesh.p.shape[1])},
            "degrees_of_freedom": {"value": int(basis.N), "unit": "count"},
            "deterministic": True,
        })
        # The mesh this solve actually used, written back out. It is the same object, re-serialised,
        # so a second solve that reads it works on identical elements and vertices -- which is what
        # makes two fields on one geometry comparable, and what a later reader needs to repeat the run.
        if mesh.t.shape[1] <= 20000 and (dumped := self._dump_mesh(mesh)):
            outputs["mesh_gmsh"] = dumped
        else:
            outputs["mesh_note"] = (f"The mesh has {int(mesh.t.shape[1])} elements, above the 20,000 this "
                                    "deployment writes out; it is not included in the result files.")
        return {"outputs": outputs,
                "warnings": ["Linear, small-strain, single-material analysis with the boundary conditions stated in "
                             "'problem'. It is not a substitute for a validated engineering model."]}

    # ------------------------------------------------------------------ waveguide modes
    def task_physics_em_modes(self, inputs, params):
        import numpy as np
        import scipy.sparse.linalg as spl
        from skfem import Basis, ElementTriP1, MeshTri, asm, condense
        from skfem.models.poisson import laplace, mass

        section = _enum(inputs, "cross_section", ("rectangular", "circular", "lshape"))
        pol = _enum(inputs, "polarization", ("TE", "TM"))
        n_modes = _num(params, "n_modes", 4, 1, 12, int)
        refine = _num(params, "refine", 5, 1, 7, int)
        a = _num(params, "width_mm", 22.86, 0.01, 10000.0) * 1e-3
        b = _num(params, "height_mm", 10.16, 0.01, 10000.0) * 1e-3
        r = _num(params, "radius_mm", 10.0, 0.01, 10000.0) * 1e-3

        if section == "rectangular":
            nx = max(2, int(round(2 ** refine * max(1.0, a / b))))
            ny = max(2, 2 ** refine)
            mesh = MeshTri.init_tensor(np.linspace(0.0, a, nx + 1), np.linspace(0.0, b, ny + 1))
            dims = {"width_m": a, "height_m": b}
        elif section == "circular":
            mesh = MeshTri.init_circle(min(refine, 5))
            mesh = mesh.scaled([r, r])
            dims = {"radius_m": r}
        else:
            mesh = MeshTri.init_lshaped().refined(refine).scaled([a, a])
            dims = {"side_m": a}

        basis = Basis(mesh, ElementTriP1())
        A, M = asm(laplace, basis), asm(mass, basis)
        want = n_modes + (1 if pol == "TE" else 0)
        if pol == "TM":
            A, M, _, _ = condense(A, M, D=basis.get_dofs())
        k = min(want + 2, A.shape[0] - 2)
        if k < 1:
            raise InputError("the mesh is too coarse for this many modes; increase 'refine'")
        vals = spl.eigsh(A.tocsc(), k=k, M=M.tocsc(), sigma=0.0, which="LM", return_eigenvectors=False)
        vals = np.sort(np.real(vals))
        vals = vals[vals > 1e-6 * max(1.0, float(np.max(vals)))]   # drop the TE constant mode
        kc = np.sqrt(vals[:n_modes])
        c = 299792458.0
        fc = kc * c / (2.0 * np.pi) / 1e9

        analytic, rel_err = None, None
        if section == "rectangular":
            exact = []
            for m_ in range(0, 8):
                for n_ in range(0, 8):
                    if pol == "TM" and (m_ == 0 or n_ == 0):
                        continue
                    if pol == "TE" and m_ == 0 and n_ == 0:
                        continue
                    exact.append(np.pi * math.hypot(m_ / a, n_ / b))
            exact = np.sort(np.asarray(exact))[:n_modes]
            analytic = [float(x * c / (2 * np.pi) / 1e9) for x in exact]
            rel_err = [float(abs(x - y) / y) for x, y in zip(kc, exact)]
        elif section == "circular":
            from scipy.special import jn_zeros, jnp_zeros
            zeros = []
            for order in range(0, 5):
                z = jn_zeros(order, 4) if pol == "TM" else jnp_zeros(order, 4)
                zeros += [float(x) / r for x in z] * (1 if order == 0 else 2)
            exact = np.sort(np.asarray(zeros))[:n_modes]
            analytic = [float(x * c / (2 * np.pi) / 1e9) for x in exact]
            rel_err = [float(abs(x - y) / y) for x, y in zip(kc, exact)]

        out = {
            "method": f"2-D Helmholtz eigenvalue problem on the cross-section, P1 elements, {'Dirichlet (TM)' if pol == 'TM' else 'Neumann (TE)'} boundary condition",
            "cross_section": section,
            "polarization": pol,
            "dimensions": dims,
            "cutoff_wavenumbers": {"value": [float(x) for x in kc], "unit": "1/m"},
            "cutoff_frequencies_GHz": {"value": [float(x) for x in fc], "unit": "GHz",
                                       "description": "Cutoff frequency of each mode in a vacuum-filled guide"},
            "fundamental_cutoff_GHz": {"value": float(fc[0]), "unit": "GHz"},
            "mesh": {"n_elements": int(mesh.t.shape[1]), "n_vertices": int(mesh.p.shape[1])},
            "degrees_of_freedom": {"value": int(basis.N), "unit": "count"},
            "deterministic": True,
        }
        warnings = ["Hollow, perfectly conducting, vacuum-filled guide. Dielectric filling, losses and finite "
                    "conductivity are not modelled."]
        if analytic is not None:
            out["analytic_cutoff_frequencies_GHz"] = {
                "value": analytic, "unit": "GHz",
                "description": ("Closed-form cutoff frequencies for this cross-section "
                                + ("(pi*sqrt((m/a)^2+(n/b)^2))" if section == "rectangular" else "(Bessel-function zeros / radius)"))}
            out["relative_error_vs_analytic"] = {"value": rel_err, "unit": "dimensionless"}
        else:
            warnings.append("No closed-form solution exists for this cross-section, so the computed modes are not "
                            "checked against an analytic reference here; refine the mesh to see them converge.")
        return {"outputs": out, "warnings": warnings}
