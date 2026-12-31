"""Scientific machine learning for PDEs: physics-informed neural networks and neural operators.

Backed by DeepXDE on the PyTorch backend. Nothing here is pretrained: each run trains a small
network from scratch on the problem you asked for, which is why the error it reports is a
measurement rather than a quoted figure. It is also why the result depends on the seed.
"""
from __future__ import annotations

import os
import time

from .base import Adapter, InputError
from .physics_fem import PDE_PROBLEMS, _enum, _errors, _num

os.environ.setdefault("DDE_BACKEND", "pytorch")


def _threads():
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


class DeepXDEPINNAdapter(Adapter):
    """Physics-informed neural network: the PDE residual itself is the loss."""

    packages = ("deepxde", "torch", "numpy")

    def task_physics_pde_solve(self, inputs, params):
        import deepxde as dde
        import numpy as np
        import torch

        problem = _enum(inputs, "problem", PDE_PROBLEMS)
        res = _num(params, "resolution", 41, 5, 401, int)
        k = _num(params, "conductivity", 1.0, 1e-9, 1e9)
        q = _num(params, "source", 1.0, -1e9, 1e9)
        iterations = _num(params, "iterations", 5000, 100, 60000, int)
        width = _num(params, "width", 32, 4, 256, int)
        depth = _num(params, "depth", 3, 1, 8, int)
        seed = _num(params, "seed", 0, 0, 2 ** 31 - 1, int)

        _threads()
        dde.config.set_random_seed(seed)
        t0 = time.time()

        if problem == "poisson_1d":
            def pde(x, y):
                return -dde.grad.hessian(y, x) - (np.pi ** 2) * torch.sin(np.pi * x)
            geom = dde.geometry.Interval(0.0, 1.0)
            exact_fn = lambda x: np.sin(np.pi * x[:, 0:1])  # noqa: E731
            n_domain, n_boundary = 64, 2
        elif problem == "heat_steady_1d":
            def pde(x, y):
                return -k * dde.grad.hessian(y, x) - q
            geom = dde.geometry.Interval(0.0, 1.0)
            exact_fn = lambda x: q * x[:, 0:1] * (1.0 - x[:, 0:1]) / (2.0 * k)  # noqa: E731
            n_domain, n_boundary = 64, 2
        else:
            def pde(x, y):
                dyy_x = dde.grad.hessian(y, x, i=0, j=0)
                dyy_y = dde.grad.hessian(y, x, i=1, j=1)
                return -(dyy_x + dyy_y) - 2.0 * (np.pi ** 2) * torch.sin(np.pi * x[:, 0:1]) * torch.sin(np.pi * x[:, 1:2])
            geom = dde.geometry.Rectangle([0.0, 0.0], [1.0, 1.0])
            exact_fn = lambda x: np.sin(np.pi * x[:, 0:1]) * np.sin(np.pi * x[:, 1:2])  # noqa: E731
            n_domain, n_boundary = 400, 80

        bc = dde.icbc.DirichletBC(geom, lambda x: np.zeros((len(x), 1)), lambda _, on_boundary: on_boundary)
        data = dde.data.PDE(geom, pde, [bc], num_domain=n_domain, num_boundary=n_boundary, num_test=200)
        dim = 1 if problem != "poisson_2d_square" else 2
        net = dde.nn.FNN([dim] + [width] * depth + [1], "tanh", "Glorot uniform")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3)
        history, _ = model.train(iterations=iterations, display_every=max(1, iterations))
        train_s = time.time() - t0

        if problem == "poisson_2d_square":
            g = np.linspace(0.0, 1.0, res)
            gx, gy = np.meshgrid(g, g, indexing="ij")
            pts = np.vstack([gx.ravel(), gy.ravel()]).T
        else:
            pts = np.linspace(0.0, 1.0, res)[:, None]
        pred = model.predict(pts)[:, 0]
        exact = exact_fn(pts)[:, 0]
        l2, linf = _errors(pred, exact)
        n_params = int(sum(p.numel() for p in net.parameters()))
        losses = [float(np.sum(s)) for s in history.loss_train] if getattr(history, "loss_train", None) is not None else []

        return {
            "outputs": {
                "method": f"Physics-informed neural network, fully-connected {dim}-{width}x{depth}-1 tanh, Adam for {iterations} iterations",
                "problem": problem,
                "solution": {"value": [float(v) for v in pred], "unit": "K" if problem == "heat_steady_1d" else "dimensionless",
                             "description": "Network output sampled at the reported sample points"},
                "sample_points": [[float(c) for c in p] for p in pts],
                "exact_solution": {"value": [float(v) for v in exact], "unit": "same as solution",
                                   "description": "Closed-form solution of the stated problem, evaluated at the same points"},
                "l2_error": {"value": l2, "unit": "dimensionless", "description": "||u_net - u||_2 / ||u||_2 over the sample points"},
                "linf_error": {"value": linf, "unit": "same as solution", "description": "max |u_net - u| over the sample points"},
                "degrees_of_freedom": {"value": n_params, "unit": "count",
                                       "description": "Trainable network parameters (not mesh degrees of freedom)"},
                "final_training_loss": {"value": losses[-1] if losses else None, "unit": "dimensionless"},
                "training_loss_history": {"value": losses[-20:], "unit": "dimensionless"},
                "training_time_s": {"value": round(train_s, 2), "unit": "s"},
                "seed": seed,
                "deterministic": False,
            },
            "warnings": ["Trained from scratch on this problem: no pretrained weights are involved, and the result is "
                         "one draw from a stochastic optimisation. Change the seed and the error changes.",
                         "A PINN is not a replacement for a mesh-based solver on a problem a mesh can handle: here it "
                         "is slower and less accurate, and it is shown on the same problem so that fact is visible."],
        }


class DeepXDEDeepONetAdapter(Adapter):
    """DeepONet: learn a mapping between function spaces rather than a single solution."""

    packages = ("deepxde", "torch", "numpy")

    def task_physics_operator_learning(self, inputs, params):
        import deepxde as dde
        import numpy as np

        operator = _enum(inputs, "operator", ("antiderivative", "diffusion_reaction"))
        if operator == "diffusion_reaction":
            raise InputError("the 'diffusion_reaction' operator needs a precomputed dataset that this deployment does "
                             "not ship; use operator='antiderivative', whose data is generated here from a Gaussian "
                             "random field")
        n_train = _num(params, "n_train", 100, 10, 2000, int)
        iterations = _num(params, "iterations", 8000, 100, 50000, int)
        width = _num(params, "width", 40, 4, 256, int)
        depth = _num(params, "depth", 2, 1, 5, int)
        seed = _num(params, "seed", 0, 0, 2 ** 31 - 1, int)

        _threads()
        dde.config.set_random_seed(seed)
        t0 = time.time()

        m = 100                                   # sensor points for the input function
        space = dde.data.GRF(length_scale=0.2)
        data = dde.data.TripleCartesianProd(*_antiderivative_dataset(space, m, n_train, 200, seed))
        net = dde.nn.DeepONetCartesianProd(
            [m] + [width] * depth, [1] + [width] * depth, "relu", "Glorot normal")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, metrics=["mean l2 relative error"])
        history, _ = model.train(iterations=iterations, display_every=max(1, iterations))
        train_s = time.time() - t0

        x_test, y_test = data.test_x, data.test_y
        pred = model.predict(x_test)
        num = np.linalg.norm(pred - y_test, axis=1)
        den = np.linalg.norm(y_test, axis=1)
        rel = float(np.mean(num / np.maximum(den, 1e-12)))
        n_params = int(sum(p.numel() for p in net.parameters()))
        losses = [float(np.sum(s)) for s in history.loss_train] if getattr(history, "loss_train", None) is not None else []

        return {
            "outputs": {
                "method": (f"DeepONet (branch {m}->{width}x{depth}, trunk 1->{width}x{depth}, ReLU), Adam for "
                           f"{iterations} iterations on {n_train} Gaussian-random-field input functions"),
                "operator": "u(x) = integral from 0 to x of f(s) ds, learned as a map from f to u",
                "test_relative_l2_error": {"value": rel, "unit": "dimensionless",
                                           "description": "Mean relative L2 error over 200 held-out input functions"},
                "trainable_parameters": {"value": n_params, "unit": "count"},
                "n_train": n_train,
                "sensor_points": m,
                "final_training_loss": {"value": losses[-1] if losses else None, "unit": "dimensionless"},
                "training_loss_history": {"value": losses[-20:], "unit": "dimensionless"},
                "training_time_s": {"value": round(train_s, 2), "unit": "s"},
                "example": {"input_function_sensors": [float(v) for v in np.asarray(x_test[0])[0][:20]],
                            "predicted": [float(v) for v in np.asarray(pred)[0][:20]],
                            "reference": [float(v) for v in np.asarray(y_test)[0][:20]],
                            "note": "First 20 of the trunk evaluation points for the first held-out function"},
                "seed": seed,
                "deterministic": False,
            },
            "warnings": ["Trained from scratch on analytically generated data; the error is measured on held-out "
                         "functions from the same Gaussian random field, so it says nothing about functions drawn "
                         "from a different distribution.",
                         "The antiderivative operator is the standard smoke test for operator learning, not a "
                         "scientific application. It demonstrates the method, not a solved problem."],
        }


def _antiderivative_dataset(space, m, n_train, n_test, seed):
    """Generate (train_x, train_y), (test_x, test_y) for the antiderivative operator.

    The input functions are samples of a Gaussian random field evaluated at m sensors; the
    targets are their antiderivatives, obtained by cumulative trapezoidal integration of the
    same samples. Nothing is downloaded.
    """
    import numpy as np
    from scipy.integrate import cumulative_trapezoid

    rng = np.random.default_rng(seed)
    sensors = np.linspace(0.0, 1.0, m)[:, None]
    trunk = np.linspace(0.0, 1.0, m)[:, None]

    def batch(n):
        features = space.random(n)
        f = space.eval_batch(features, sensors)           # (n, m)
        u = cumulative_trapezoid(f, sensors[:, 0], initial=0.0, axis=1)
        return (f.astype(np.float32), trunk.astype(np.float32)), u.astype(np.float32)

    _ = rng  # the random field carries its own generator; the seed is set globally by deepxde
    (ftr, tr), utr = batch(n_train)
    (fte, te), ute = batch(n_test)
    return (ftr, tr), utr, (fte, te), ute
