"""
Samplers for pi(x) proportional to exp(<theta, x>) on the polytope
K = {x : A x <= 1}.

All samplers run a single chain from x0 and return
    {"samples": (iters, n) array, "accept_rate": float, ...}
Ball walk and Dikin walk tune their step size r with the doubling scheme
(10, 20, ..., 5120 iterations, 10,230 in total); hit-and-run has no tuning
parameter and instead discards the same number of burn-in iterations.
"""

import time

import numpy as np

WARMUP_SCHEDULE = [10 * 2**k for k in range(10)]   # 10, ..., 5120: 10,230 in total
LOW_ACCEPT, HIGH_ACCEPT = 0.25, 0.75


# --------------------------------------------------------------------------- #
# Shared driver
# --------------------------------------------------------------------------- #
def run_with_doubling_warmup(step, x0, r0, num_samples, rng):
    """Warm up r by doubling/halving, then sample with r fixed.

    step(x, state, r, rng) -> (x, state, accepted)
    """
    x, state = x0.copy(), None
    r = r0
    r_history = []

    t0 = time.perf_counter()
    for k in WARMUP_SCHEDULE:
        accepted = 0
        for _ in range(k):
            x, state, acc = step(x, state, r, rng)
            accepted += acc
        rate = accepted / k
        r_history.append({"iters": k, "r": r, "accept_rate": rate})
        if rate < LOW_ACCEPT:
            r /= 2
        elif rate > HIGH_ACCEPT:
            r *= 2
    warmup_seconds = time.perf_counter() - t0

    samples = np.empty((num_samples, x0.shape[0]))
    accepted = 0
    t0 = time.perf_counter()
    for i in range(num_samples):
        x, state, acc = step(x, state, r, rng)
        accepted += acc
        samples[i] = x
    sample_seconds = time.perf_counter() - t0

    return {
        "samples": samples,
        "accept_rate": accepted / num_samples,
        "r": r,
        "r_history": r_history,
        "warmup_iters": sum(WARMUP_SCHEDULE),
        "warmup_seconds": warmup_seconds,
        "sample_seconds": sample_seconds,
    }


# --------------------------------------------------------------------------- #
# Ball walk
# --------------------------------------------------------------------------- #
def ball_walk(A, theta, x0, num_samples, rng, r0=None):
    """Metropolised ball walk: propose uniformly from B(x, r), accept with
    probability min(1, exp(<theta, y - x>)) if y in K, else stay.

    r0 defaults to the radius of the largest ball around x0 inside K.
    """
    n = x0.shape[0]
    if r0 is None:
        r0 = float(np.min((1 - A @ x0) / np.linalg.norm(A, axis=1)))

    def step(x, state, r, rng):
        g = rng.standard_normal(n)
        u = g / np.linalg.norm(g) * rng.random() ** (1.0 / n)
        y = x + r * u
        if np.all(A @ y < 1) and np.log(rng.random()) < theta @ (y - x):
            return y, state, True
        return x, state, False

    return run_with_doubling_warmup(step, x0, r0, num_samples, rng)


# --------------------------------------------------------------------------- #
# Dikin walk (Gaussian proposal, log-barrier)
# --------------------------------------------------------------------------- #
def _dikin_state(A, x):
    """Cholesky factor L of the log-barrier Hessian H(x) = A^T diag(1/s^2) A,
    s = 1 - A x, and log det H(x)."""
    s = 1 - A @ x
    As = A / s[:, None]
    L = np.linalg.cholesky(As.T @ As)
    return L, 2 * np.sum(np.log(np.diag(L)))


def _dikin_log_q(L, logdet, diff, r):
    """log N(diff; 0, r^2 H^-1) up to a constant shared by all points."""
    Lt_diff = L.T @ diff
    return 0.5 * logdet - 0.5 * (Lt_diff @ Lt_diff) / r**2


def dikin_walk(A, theta, x0, num_samples, rng, r0=0.5):
    """Dikin walk: propose y ~ N(x, r^2 H(x)^-1), accept with probability
    min(1, pi(y) q(x|y) / (pi(x) q(y|x))) if y in K, else stay."""
    n = x0.shape[0]

    def step(x, state, r, rng):
        if state is None:
            state = _dikin_state(A, x)
        L, logdet = state
        z = rng.standard_normal(n)
        y = x + r * np.linalg.solve(L.T, z)        # cov r^2 (L L^T)^-1
        if not np.all(A @ y < 1):
            return x, state, False
        L_y, logdet_y = _dikin_state(A, y)
        diff = y - x
        log_alpha = (theta @ diff
                     + _dikin_log_q(L_y, logdet_y, -diff, r)
                     - _dikin_log_q(L, logdet, diff, r))
        if np.log(rng.random()) < log_alpha:
            return y, (L_y, logdet_y), True
        return x, state, False

    return run_with_doubling_warmup(step, x0, r0, num_samples, rng)


# --------------------------------------------------------------------------- #
# Hit and run (exact)
# --------------------------------------------------------------------------- #
def hit_and_run(A, theta, x0, num_samples, rng, burn_in=sum(WARMUP_SCHEDULE)):
    """Hit-and-run with exact chords and exact 1D sampling.

    The chord {t : A (x + t d) <= 1} is found by a ratio test, and along it
    the density is proportional to exp(lambda t), lambda = <theta, d>, a
    truncated exponential sampled by inverting its CDF. Every step moves.
    """
    n = x0.shape[0]

    def step(x, rng):
        g = rng.standard_normal(n)
        d = g / np.linalg.norm(g)
        slack = 1 - A @ x
        c = A @ d
        with np.errstate(divide="ignore"):
            ratio = slack / c
        t_max = np.min(ratio[c > 0])
        t_min = np.max(ratio[c < 0])
        length = t_max - t_min

        lam = theta @ d
        a = abs(lam)
        u = rng.random()
        if a * length < 1e-12:
            t = t_min + u * length
        else:
            # Distance from the high-density end, density prop. to exp(-a tau)
            tau = -np.log1p(u * np.expm1(-a * length)) / a
            t = t_max - tau if lam > 0 else t_min + tau
        return x + t * d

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
        "samples": samples,
        "accept_rate": 1.0,
        "r": None,
        "r_history": [],
        "warmup_iters": burn_in,
        "warmup_seconds": warmup_seconds,
        "sample_seconds": sample_seconds,
    }


SAMPLERS = {
    "ball_walk": ball_walk,
    "hit_and_run": hit_and_run,
    "dikin": dikin_walk,
}
