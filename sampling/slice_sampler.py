"""
Generic slice sampler code - generic slice sampler

The slice sampler alternates between
  1. sampling a height uniformly under the density at the current point, and
  2. sampling uniformly from the slice (super-level set) at that height.
For a log-concave target the slice is convex, so step 2 is delegated to a
drop-in uniform sampler for convex bodies (here: hit-and-run).

Everything is batched over independent chains: points have shape (C, p).
"""

import argparse
import csv
import time
from pathlib import Path

import torch

SEED = 2026
RESULTS_DIR = Path(__file__).parent / "results"
torch.set_default_dtype(torch.float64)


# --------------------------------------------------------------------------- #
# Slice sampler
# --------------------------------------------------------------------------- #
def slice_sampler(oracle, x0, uniform_sampler, num_iters, gen):
    """Generic slice sampler.

    oracle:          first order oracle for the log density on its support,
                     (..., p) -> (value (...), grad (..., p))
    x0:              (C, p) initial points in the support
    uniform_sampler: f(x, level, gen) -> (C, p) approximately uniform on the
                     slice {y : log p(y) >= level} (per chain), started from x
    num_iters:       T, number of slice iterations
    Returns samples of shape (T, C, p).
    """
    x = x0.clone()
    samples = []
    for _ in range(num_iters):
        # Sample u ~ U(0, p(x)), i.e. log u = log p(x) - Exp(1)
        exp1 = torch.empty(x.shape[0]).exponential_(1.0, generator=gen)
        level = oracle(x)[0] - exp1
        x = uniform_sampler(x, level, gen)
        samples.append(x.clone())
    return torch.stack(samples)


# --------------------------------------------------------------------------- #
# Chord finding: endpoints of {t : log p(x + t d) >= level} inside the box
# --------------------------------------------------------------------------- #
def line_function(oracle, x, d, t, level):
    """g(t) = log p(x + t d) - level and g'(t), for t of shape (C, k)."""
    val, grad = oracle(x[:, None, :] + t[..., None] * d[:, None, :])
    return val - level[:, None], (grad * d[:, None, :]).sum(-1)


def chord_bisect(oracle, x, d, level, t_edge, iters=30):
    """Binary search between t = 0 (inside) and each box edge (0th order)."""
    inside = torch.zeros_like(t_edge)
    outside = t_edge.clone()
    for _ in range(iters):
        mid = 0.5 * (inside + outside)
        ok = line_function(oracle, x, d, mid, level)[0] >= 0
        inside = torch.where(ok, mid, inside)
        outside = torch.where(ok, outside, mid)
    return inside


def chord_newton(oracle, x, d, level, t_edge, tol=1e-10, max_iters=100):
    """Newton's method on g(t) = 0, started at each box edge (1st order).

    g is concave with g(0) >= 0, so started from an edge with g < 0 the
    tangent lies above g and each Newton step lands between the current
    iterate and the root: the iterates move monotonically towards the root
    and never overshoot into the slice. If g(edge) >= 0 the edge is the
    endpoint.
    """
    t = t_edge.clone()
    g, dg = line_function(oracle, x, d, t, level)
    for _ in range(max_iters):
        active = g < -tol
        if not active.any():
            break
        t = torch.where(active, t - g / dg, t)
        g, dg = line_function(oracle, x, d, t, level)
    return t


CHORD_METHODS = {"newton": chord_newton, "bisect": chord_bisect}


# --------------------------------------------------------------------------- #
# Hit and run
# --------------------------------------------------------------------------- #
def hit_and_run(x, oracle, level, lower, upper, num_steps, gen, chord=chord_newton):
    """Hit-and-run for the uniform distribution on a slice of a log-concave
    density restricted to a box.

    x:           (C, p) starting points in the slice
    oracle:      first order oracle for the log density (smooth, concave)
    level:       (C,) slice level per chain
    lower/upper: (p,) rectangular bounding box (the support)
    chord:       chord_newton or chord_bisect
    """
    x = x.clone()
    for _ in range(num_steps):
        # Random direction: gaussian scaled to the unit sphere
        d = torch.randn(x.shape, generator=gen)
        d = d / d.norm(dim=-1, keepdim=True)

        # Intersection of the line x + t d with the bounding box
        t_lo = (lower - x) / d
        t_hi = (upper - x) / d
        t_max = torch.maximum(t_lo, t_hi).min(dim=-1).values
        t_min = torch.minimum(t_lo, t_hi).max(dim=-1).values

        # Edges of the slice along the line; log-concave so it is one interval
        ends = chord(oracle, x, d, level, torch.stack([t_max, t_min], dim=-1))
        hi, lo = ends[:, 0], ends[:, 1]

        # Uniformly sample on the chord
        u = torch.rand(x.shape[0], generator=gen)
        t = lo + u * (hi - lo)
        x = x + t[:, None] * d
    return x


# --------------------------------------------------------------------------- #
# Bayesian logistic regression with U(-1, 1) priors
# --------------------------------------------------------------------------- #
def make_log_likelihood(X, y):
    """First order oracle for the logistic log likelihood.

    With a uniform prior the log posterior is this plus a constant on the
    box [-1, 1]^p, and -inf outside; the box is handled by hit_and_run.
    """

    def oracle(beta):
        eta = beta @ X.T                                   # (..., N)
        val = (y * eta - torch.nn.functional.softplus(eta)).sum(-1)
        grad = (y - torch.sigmoid(eta)) @ X                # (..., p)
        return val, grad

    return oracle


def load_trial(dim, trial):
    """Load (X, y) for one trial from generate.py's output.

    X gets a leading column of ones for the intercept beta_0.
    """
    X, y = [], []
    with open(RESULTS_DIR / f"logistic_d{dim}.csv") as f:
        for row in csv.DictReader(f):
            if int(row["trial"]) != trial:
                continue
            y.append(float(row["y"]))
            X.append([1.0] + [float(row[f"x{j}"]) for j in range(1, dim + 1)])
    return torch.tensor(X), torch.tensor(y)


def load_true_coefficients(dim, trial):
    coefs = {}
    with open(RESULTS_DIR / "logistic_coefficients.csv") as f:
        for row in csv.DictReader(f):
            if int(row["dim"]) == dim and int(row["trial"]) == trial:
                coefs[int(row["index"])] = float(row["value"])
    return torch.tensor([coefs[j] for j in range(dim + 1)])


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--iters", type=int, default=100, help="slice iterations T")
    parser.add_argument("--chains", type=int, default=20)
    parser.add_argument("--hr-steps", type=int, default=1000)
    parser.add_argument("--chord", choices=CHORD_METHODS, default="newton")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    gen = torch.Generator().manual_seed(args.seed)
    X, y = load_trial(args.dim, args.trial)
    p = X.shape[1]
    lower, upper = -torch.ones(p), torch.ones(p)
    oracle = make_log_likelihood(X, y)
    chord = CHORD_METHODS[args.chord]

    def uniform_sampler(x, level, gen):
        return hit_and_run(x, oracle, level, lower, upper, args.hr_steps, gen, chord)

    x0 = torch.zeros(args.chains, p)
    start = time.time()
    samples = slice_sampler(oracle, x0, uniform_sampler, args.iters, gen)
    elapsed = time.time() - start

    out = RESULTS_DIR / f"slice_hr_d{args.dim}_t{args.trial}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "chain"] + [f"beta{j}" for j in range(p)])
        for i in range(samples.shape[0]):
            for c in range(samples.shape[1]):
                w.writerow([i + 1, c + 1] + samples[i, c].tolist())

    flat = samples.reshape(-1, p)
    truth = load_true_coefficients(args.dim, args.trial)
    print(f"{args.iters} iters x {args.chains} chains x {args.hr_steps} HR steps "
          f"({args.chord}) in {elapsed:.1f}s -> {out.name}")
    print(f"{'coef':>6} {'true':>8} {'mean':>8} {'sd':>8}")
    for j in range(p):
        print(f"{'beta' + str(j):>6} {truth[j]:8.3f} {flat[:, j].mean():8.3f} "
              f"{flat[:, j].std():8.3f}")


if __name__ == "__main__":
    main()
