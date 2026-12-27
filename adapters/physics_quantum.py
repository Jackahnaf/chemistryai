"""Quantum dynamics of small model systems, closed and open, with QuTiP.

Closed systems are integrated with the Schrodinger equation; a non-zero decay rate switches
to the Lindblad master equation. The low-lying spectrum of the same Hamiltonian is returned
with the dynamics, because the two together are how such a model is usually read.
"""
from __future__ import annotations

from .base import Adapter, InputError
from .physics_fem import _enum, _num

SYSTEMS = ("driven_qubit", "damped_qubit", "jaynes_cummings", "transverse_field_ising")


class QuTiPAdapter(Adapter):
    packages = ("qutip", "numpy", "scipy")

    def task_physics_quantum_dynamics(self, inputs, params):
        import numpy as np
        import qutip as qt

        system = _enum(inputs, "system", SYSTEMS)
        drive = _num(params, "drive", 0.1, 0.0, 1e6)
        detuning = _num(params, "detuning", 0.0, -1e6, 1e6)
        g = _num(params, "coupling", 0.05, 0.0, 1e6)
        gamma = _num(params, "decay_rate", 0.05, 0.0, 1e6)
        n_levels = _num(params, "n_levels", 10, 2, 40, int)
        n_spins = _num(params, "n_spins", 6, 2, 10, int)
        field = _num(params, "field", 1.0, -1e3, 1e3)
        t_end = _num(params, "t_end", 10.0, 1e-9, 1e6)
        n_times = _num(params, "n_times", 101, 5, 2000, int)
        times = np.linspace(0.0, t_end, n_times)

        collapse: list = []
        if system in ("driven_qubit", "damped_qubit"):
            H = 2 * np.pi * (0.5 * detuning * qt.sigmaz() + 0.5 * drive * qt.sigmax())
            psi0 = qt.basis(2, 0)
            e_ops = {"sigma_z": qt.sigmaz(), "sigma_x": qt.sigmax(), "sigma_y": qt.sigmay()}
            if system == "damped_qubit":
                if gamma <= 0:
                    raise InputError("'damped_qubit' needs a positive 'decay_rate'; use 'driven_qubit' for unitary evolution")
                collapse = [np.sqrt(gamma) * qt.sigmam()]
            description = ("Two-level system driven at Rabi frequency 'drive' with detuning 'detuning'"
                           + (", relaxing at rate 'decay_rate' through sigma-minus" if collapse else ", unitary evolution"))
        elif system == "jaynes_cummings":
            a = qt.tensor(qt.destroy(n_levels), qt.qeye(2))
            sm = qt.tensor(qt.qeye(n_levels), qt.destroy(2))
            H = 2 * np.pi * (detuning * sm.dag() * sm + g * (a.dag() * sm + a * sm.dag()))
            psi0 = qt.tensor(qt.basis(n_levels, 0), qt.basis(2, 1))   # excited atom, empty cavity
            e_ops = {"cavity_photons": a.dag() * a, "atom_excitation": sm.dag() * sm}
            if gamma > 0:
                collapse = [np.sqrt(gamma) * a]
            description = (f"Jaynes-Cummings model, cavity truncated at {n_levels} Fock states, coupling g = {g}, "
                           "initial state |0, e>" + (", cavity decaying at 'decay_rate'" if collapse else ""))
        else:
            sx = [qt.tensor([qt.sigmax() if j == i else qt.qeye(2) for j in range(n_spins)]) for i in range(n_spins)]
            sz = [qt.tensor([qt.sigmaz() if j == i else qt.qeye(2) for j in range(n_spins)]) for i in range(n_spins)]
            H = -sum(sz[i] * sz[i + 1] for i in range(n_spins - 1)) - field * sum(sx)
            psi0 = qt.tensor([qt.basis(2, 0)] * n_spins)              # all spins up along z
            e_ops = {"magnetization_z": sum(sz) / n_spins, "magnetization_x": sum(sx) / n_spins}
            description = (f"Transverse-field Ising chain of {n_spins} spins, open boundaries, J = 1, "
                           f"h/J = {field} (h/J = 1 is the critical point), quenched from the all-up state")

        names = list(e_ops)
        ops = [e_ops[k] for k in names]
        if collapse:
            res = qt.mesolve(H, psi0, times, c_ops=collapse, e_ops=ops)
            final = qt.mesolve(H, psi0, [0.0, t_end], c_ops=collapse).states[-1]
        else:
            res = qt.sesolve(H, psi0, times, e_ops=ops)
            final = qt.sesolve(H, psi0, [0.0, t_end]).states[-1]
        purity = float(np.real((final * final.dag()).tr())) if final.type == "ket" else float(np.real((final * final).tr()))

        dim = int(np.prod(H.dims[0]))
        n_eig = min(6, dim)
        eig = np.sort(np.real(H.eigenenergies(eigvals=n_eig))) if dim <= 4096 else None

        out = {
            "method": ("Lindblad master equation (qutip.mesolve)" if collapse else "Schrodinger equation (qutip.sesolve)"),
            "system": system,
            "description": description,
            "times": {"value": [float(t) for t in times], "unit": "model time units"},
            "expectations": {k: {"value": [float(x) for x in v], "unit": "dimensionless"}
                             for k, v in zip(names, res.expect)},
            "final_state_purity": {"value": purity, "unit": "dimensionless",
                                   "description": "Tr(rho^2); 1 for a pure state, 1/d for a maximally mixed one"},
            "hilbert_space_dimension": {"value": dim, "unit": "count"},
            "open_system": bool(collapse),
            "deterministic": True,
        }
        if eig is not None:
            out["eigenenergies"] = {"value": [float(x) for x in eig], "unit": "model energy units",
                                    "description": f"Lowest {n_eig} eigenvalues of the Hamiltonian"}
            out["ground_state_energy"] = {"value": float(eig[0]), "unit": "model energy units"}
        warnings = ["Frequencies are in units of 2*pi and energies in units of J; these are model units, not SI."]
        if system == "jaynes_cummings":
            warnings.append(f"The cavity Fock space is truncated at {n_levels} levels. If the photon number approaches "
                            "that cutoff the result is truncation error, not physics.")
        if system == "transverse_field_ising":
            warnings.append(f"Exact diagonalisation of {dim} states. The chain is short, so finite-size effects "
                            "dominate near the critical point; this is not a thermodynamic-limit result.")
        return {"outputs": out, "warnings": warnings}
