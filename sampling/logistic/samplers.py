"""
Uniform samplers for a logistic regression slice

    K = {beta in [-1, 1]^p : loglik(beta) >= level},
    loglik(beta) = sum_i y_i eta_i - log(1 + exp(eta_i)),  eta = X beta.

All return the same record as the entropic samplers. The ball walk and the
barrier walk use the shared doubling warm-up (10, 20, ..., 5120 = 10,230
iterations, 0.25-0.75 acceptance band); hit-and-run discards the same number
of burn-in iterations.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np


def _load(name, path):
    """Import a module by path under a unique name (both experiment folders
    have a samplers.py / summarize.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_entropic = _load("entropic_samplers",
                  Path(__file__).resolve().parent.parent / "entropic" / "samplers.py")
WARMUP_SCHEDULE = _entropic.WARMUP_SCHEDULE
run_with_doubling_warmup = _entropic.run_with_doubling_warmup


def _sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


class Slice:
    def __init__(self, X, y, level):
        self.X, self.y, self.level = X, y, level

    def contains(self, beta):
        if np.any(np.abs(beta) > 1):
            return False
        eta = self.X @ beta
        return np.sum(self.y * eta - np.logaddexp(0, eta)) >= self.level

    def line(self, x, d):
        """g(t) = loglik(x + t d) - level and g'(t), with eta = a + t b."""
        a, b, y, level = self.X @ x, self.X @ d, self.y, self.level

        def g(t):
            eta = a + t * b
            return (np.sum(y * eta - np.logaddexp(0, eta)) - level,
                    np.sum((y - _sigmoid(eta)) * b))
        return g


# --------------------------------------------------------------------------- #
# Ball walk
# --------------------------------------------------------------------------- #
def ball_walk(body, x0, num_samples, rng, r0=0.1):
    """Uniform proposal in B(x, r); move if the proposal is in K, else stay."""
    n = x0.shape[0]

    def step(x, state, r, rng):
        g = rng.standard_normal(n)
        y = x + r * g / np.linalg.norm(g) * rng.random() ** (1.0 / n)
        if body.contains(y):
            return y, state, True
        return x, state, False

    return run_with_doubling_warmup(step, x0, r0, num_samples, rng)


# --------------------------------------------------------------------------- #
# Hit and run
# --------------------------------------------------------------------------- #
def _newton_end(g, t_edge, tol=1e-10, max_iters=100):
    """Root of the concave g between 0 (g >= 0) and the box edge t_edge.

    If g(t_edge) >= 0 the edge is the endpoint. Otherwise Newton from the edge
    moves monotonically towards the root without overshooting (the tangent of
    a concave function lies above it)."""
    t = t_edge
    val, dval = g(t)
    for _ in range(max_iters):
        if val >= -tol:
            break
        t = t - val / dval
        val, dval = g(t)
    return t


def hit_and_run(body, x0, num_samples, rng, burn_in=sum(WARMUP_SCHEDULE)):
    """Hit-and-run for the uniform distribution on K: random direction, exact
    box chord by ratio test, slice boundary by Newton, uniform on the chord."""
    n = x0.shape[0]

    def step(x, rng):
        g = rng.standard_normal(n)
        d = g / np.linalg.norm(g)
        with np.errstate(divide="ignore"):
            t_lo, t_hi = (-1 - x) / d, (1 - x) / d
        t_max = np.min(np.maximum(t_lo, t_hi))
        t_min = np.max(np.minimum(t_lo, t_hi))
        line = body.line(x, d)
        hi = _newton_end(line, t_max)
        lo = _newton_end(line, t_min)
        return x + (lo + rng.random() * (hi - lo)) * d

    x = x0.copy()
    t0 = time.perf_counter()
    for _ in range(burn_in):
        x = step(x, rng)
    warmup_seconds = time.perf_counter() - t0

    samples = np.empty((num_samples, n))
    t0 = time.perf_counter()
    for i in range(num_samples):
        x = step(x, rng)
        samples[i] = x
    sample_seconds = time.perf_counter() - t0

    return {
        "samples": samples, "accept_rate": 1.0, "r": None, "r_history": [],
        "warmup_iters": burn_in, "warmup_seconds": warmup_seconds,
        "sample_seconds": sample_seconds,
    }


# --------------------------------------------------------------------------- #
# Barrier walk
# --------------------------------------------------------------------------- #
def _barrier_state(body, beta):
    """Cholesky factor L of the Hessian of the slice barrier
        phi(beta) = -log g(beta),  g(beta) = loglik(beta) - level,
        grad^2 phi = H / g + grad g grad g^T / g^2,
    with H = X^T diag(s (1 - s)) X the Hessian of the negative log likelihood
    (so grad^2 g = -H), and log det of grad^2 phi."""
    X, y = body.X, body.y
    eta = X @ beta
    s = _sigmoid(eta)
    g = np.sum(y * eta - np.logaddexp(0, eta)) - body.level
    grad = X.T @ (y - s)
    Xw = X * np.sqrt(s * (1 - s))[:, None]
    M = Xw.T @ Xw / g + np.outer(grad, grad) / g**2
    L = np.linalg.cholesky(M)
    return L, 2 * np.sum(np.log(np.diag(L)))


def _gauss_log_q(L, logdet, diff, r):
    """log N(diff; 0, r^2 (L L^T)^-1) up to a constant shared by all points."""
    Lt_diff = L.T @ diff
    return 0.5 * logdet - 0.5 * (Lt_diff @ Lt_diff) / r**2


def barrier_walk(body, x0, num_samples, rng, r0=0.5):
    """Dikin-style walk on the slice: Metropolis-Hastings with proposal
    y ~ N(x, r^2 M(x)^-1), M the Hessian of the slice barrier -log(loglik -
    level). The target is uniform on K, so the acceptance probability is
    min(1, q(x | y) / q(y | x)) if y is in K, and 0 otherwise; the ratio
    includes the log-determinant terms. The box constraints have no barrier:
    proposals outside the box are rejected."""
    n = x0.shape[0]

    def step(x, state, r, rng):
        if state is None:
            state = _barrier_state(body, x)
        L, logdet = state
        y = x + r * np.linalg.solve(L.T, rng.standard_normal(n))   # cov r^2 (L L^T)^-1
        if not body.contains(y):
            return x, state, False
        L_y, logdet_y = _barrier_state(body, y)
        diff = y - x
        log_alpha = (_gauss_log_q(L_y, logdet_y, -diff, r)
                     - _gauss_log_q(L, logdet, diff, r))
        if np.log(rng.random()) < log_alpha:
            return y, (L_y, logdet_y), True
        return x, state, False

    return run_with_doubling_warmup(step, x0, r0, num_samples, rng)


# Order matters: job ids (and so random seeds) follow BASE_SAMPLERS first, then
# EXTRA_SAMPLERS, so adding a sampler never changes earlier jobs.
BASE_SAMPLERS = {"ball_walk": ball_walk, "hit_and_run": hit_and_run}
EXTRA_SAMPLERS = {"barrier": barrier_walk}
SAMPLERS = {**BASE_SAMPLERS, **EXTRA_SAMPLERS}
