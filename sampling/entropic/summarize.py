"""
Summarize phase for the entropic barrier experiment (run after sample.py).

Reads every raw chain in results/entropic/samples/ and writes small files to
copy back for plotting:

  summary.csv / summary.json   one row per job:
      sampler, n, m, s_min, t, accept_rate, r, sample_seconds, num_samples,
      min_ess (minimum ESS over coordinates), min_ess_per_sec,
      min_ess_per_step, and for each test function f:
        f_mean, f_mcse, f_ci_lo, f_ci_hi   (95% interval for E[f]: mean +- 1.96 MCSE)
        f_q025, f_q975                     (95% credible interval of f(x))
        f_ess, f_ess_per_sec, f_ess_per_step
  trajectories.json  per job: samples T, ..., T + len - 1 of the chain
      (default T = N // 2, the midpoint, i.e. 50,000 for
      100k samples; 20 samples), projected to 2D
  chains.json  per job with n in --full-dims (default 2, 10): the projected
      chain thinned by --thin (default every 100th sample), for heat maps
  Both use scaled coordinates (the geometry the sampler sees) and both
  include, per dimension, the projection matrix and the projected bounding
  box (its shadow, a polygon) for each s_min.
  test_functions.json  the random test functions used, per dimension.

Test functions are evaluated in unscaled coordinates x = x' / s, so they are
the same functions of the same distribution for every s_min:
  coord:       x_j                for a random coordinate j
  interaction: x_i x_j            for a random pair i != j
  sin_proj:    sin(<v, x>)        for a random unit vector v
ESS uses Geyer's initial monotone sequence estimator. ESS is invariant to
per-coordinate scaling, so min ESS is the same in either coordinate system.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEED = 2026
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "results" / "entropic"
TEST_FUNCTIONS = ("coord", "interaction", "sin_proj")


# --------------------------------------------------------------------------- #
# ESS
# --------------------------------------------------------------------------- #
def autocorrelation(x):
    """Autocorrelation of each column of x (N, k) via FFT."""
    N = x.shape[0]
    x = x - x.mean(axis=0)
    size = 1 << (2 * N - 1).bit_length()
    f = np.fft.rfft(x, n=size, axis=0)
    acov = np.fft.irfft(f * np.conj(f), n=size, axis=0)[:N] / N
    with np.errstate(invalid="ignore", divide="ignore"):
        return acov / acov[0]


def ess(x):
    """ESS of each column of x (N, k), Geyer's initial monotone sequence.

    A constant column (e.g. a chain that never moved) gets ESS 1.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    N, k = x.shape
    rho = autocorrelation(x)
    out = np.empty(k)
    for j in range(k):
        r = rho[:, j]
        if not np.isfinite(r[0]):
            out[j] = 1.0
            continue
        num_pairs = (N - 1) // 2
        pairs = r[0:2 * num_pairs:2] + r[1:2 * num_pairs:2]
        # initial positive sequence
        neg = np.flatnonzero(pairs <= 0)
        pairs = pairs[: neg[0] if neg.size else num_pairs]
        # initial monotone sequence
        pairs = np.minimum.accumulate(pairs)
        tau = -1 + 2 * pairs.sum()
        out[j] = N / max(tau, 1.0 / N)
    return out


# --------------------------------------------------------------------------- #
# Test functions and projections (fixed per dimension)
# --------------------------------------------------------------------------- #
def make_test_functions(n, seed):
    rng = np.random.default_rng([seed, n, 1])
    j = int(rng.integers(n))
    i, k = (int(a) for a in rng.choice(n, size=2, replace=False))
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    return {"coord": {"j": j}, "interaction": {"i": i, "j": k},
            "sin_proj": {"v": v.tolist()}}


def eval_test_functions(x, spec):
    """x: (N, n) unscaled samples -> {name: (N,) values}."""
    v = np.array(spec["sin_proj"]["v"])
    return {
        "coord": x[:, spec["coord"]["j"]],
        "interaction": x[:, spec["interaction"]["i"]] * x[:, spec["interaction"]["j"]],
        "sin_proj": np.sin(x @ v),
    }


def make_projection(n, seed):
    """2 x n matrix with orthonormal rows (identity for n = 2)."""
    if n == 2:
        return np.eye(2)
    rng = np.random.default_rng([seed, n, 2])
    q, _ = np.linalg.qr(rng.standard_normal((n, 2)))
    return q.T


def convex_hull(points):
    """Andrew's monotone chain; returns hull vertices counter-clockwise."""
    pts = sorted(map(tuple, np.round(points, 12)))
    if len(pts) <= 2:
        return pts

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h

    lower, upper = half(pts), half(reversed(pts))
    return lower[:-1] + upper[:-1]


def projected_box(P, half_widths):
    """Shadow of the box prod [-w_i, w_i] under P (2 x n): a zonotope with
    generators 2 w_i P[:, i]. Its vertices are found by sweeping generator
    directions, so this is O(n log n) rather than 2^n."""
    G = P * half_widths[None, :]                  # generators (2, n)
    flip = (G[1] < 0) | ((G[1] == 0) & (G[0] < 0))
    G = np.where(flip, -G, G)                     # point all into upper half
    G = G[:, np.abs(G).sum(axis=0) > 0]           # drop zero generators
    order = np.argsort(np.arctan2(G[1], G[0]))
    G = G[:, order]
    start = -G.sum(axis=1)                        # lowest vertex
    verts = [start]
    for g in G.T:
        verts.append(verts[-1] + 2 * g)
    for g in G.T:
        verts.append(verts[-1] - 2 * g)
    return np.array(convex_hull(np.array(verts)))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--window-start", type=int, default=None,
                        help="T (default: midpoint of the chain, N // 2)")
    parser.add_argument("--window-len", type=int, default=20)
    parser.add_argument("--full-dims", type=int, nargs="+", default=[2, 10],
                        help="dims for which the thinned projected chain is saved")
    parser.add_argument("--thin", type=int, default=100,
                        help="keep every thin-th sample of the full chain")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    with open(args.dir / "problems.json") as f:
        spec = json.load(f)

    test_fns = {p["n"]: make_test_functions(p["n"], args.seed) for p in spec["problems"]}
    projections = {p["n"]: make_projection(p["n"], args.seed) for p in spec["problems"]}

    rows, trajectories, chains = [], [], []
    files = sorted((args.dir / "samples").glob("*.json"))
    for path in files:
        with open(path) as f:
            rec = json.load(f)
        n, s = rec["n"], np.array(rec["s"])
        xs = np.array(rec["samples"])                  # scaled coordinates
        x = xs / s                                      # unscaled coordinates
        N = xs.shape[0]

        coord_ess = ess(xs)
        min_ess = float(coord_ess.min())
        row = {
            "sampler": rec["sampler"], "n": n, "m": rec["m"], "s_min": rec["s_min"], "t": rec["t"],
            "job_id": rec["job_id"], "num_samples": N,
            "accept_rate": rec["accept_rate"], "r": rec["r"],
            "warmup_seconds": rec["warmup_seconds"],
            "sample_seconds": rec["sample_seconds"],
            "min_ess": min_ess,
            "min_ess_per_sec": min_ess / rec["sample_seconds"],
            "min_ess_per_step": min_ess / N,
            "argmin_ess_coord": int(coord_ess.argmin()),
        }
        for name, vals in eval_test_functions(x, test_fns[n]).items():
            f_ess = float(ess(vals)[0])
            mean = float(vals.mean())
            mcse = float(vals.std(ddof=1) / np.sqrt(f_ess))
            row.update({
                f"{name}_mean": mean,
                f"{name}_mcse": mcse,
                f"{name}_ci_lo": mean - 1.96 * mcse,
                f"{name}_ci_hi": mean + 1.96 * mcse,
                f"{name}_q025": float(np.quantile(vals, 0.025)),
                f"{name}_q975": float(np.quantile(vals, 0.975)),
                f"{name}_ess": f_ess,
                f"{name}_ess_per_sec": f_ess / rec["sample_seconds"],
                f"{name}_ess_per_step": f_ess / N,
            })
        rows.append(row)

        proj = xs @ projections[n].T                    # (N, 2)
        lo = N // 2 if args.window_start is None else args.window_start
        hi = lo + args.window_len
        ids = {k: row[k] for k in ("sampler", "n", "m", "s_min", "t", "job_id")}
        trajectories.append({**ids, "window_start": lo,
                             "window": proj[lo:hi].tolist()})
        if n in args.full_dims:
            chains.append({**ids, "thin": args.thin,
                           "chain": proj[::args.thin].tolist()})
        print(f"{path.name}: min ESS {min_ess:8.1f}  "
              f"({row['min_ess_per_sec']:9.1f}/s)", flush=True)

    # Projection matrices and projected bounding boxes, per (n, s_min);
    # theta_0 and the scalings are shared by all matrices of one dimension
    box = spec["box"]
    geometry = []
    first_of_dim = {p["n"]: p for p in reversed(spec["problems"])}
    for p in first_of_dim.values():
        P = projections[p["n"]]
        geometry.append({
            "n": p["n"],
            "projection": P.tolist(),
            "boxes": [
                {"s_min": sc["s_min"],
                 "polygon": projected_box(P, box * np.array(sc["s"])).tolist()}
                for sc in p["scalings"]
            ],
        })

    with open(args.dir / "summary.json", "w") as f:
        json.dump(rows, f, indent=1)
    with open(args.dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    note = ("2D projections of scaled coordinates x' = S x; projected point "
            "= P @ x'. Box polygons are the shadow of the scaled bounding box "
            "under P.")
    with open(args.dir / "trajectories.json", "w") as f:
        json.dump({"note": note, "geometry": geometry,
                   "trajectories": trajectories}, f)
    with open(args.dir / "chains.json", "w") as f:
        json.dump({"note": note + f" Chains keep every {args.thin}th sample.",
                   "geometry": geometry, "chains": chains}, f)
    with open(args.dir / "test_functions.json", "w") as f:
        json.dump({str(n): fn for n, fn in test_fns.items()}, f, indent=1)

    print(f"{len(rows)} jobs summarized -> {args.dir}/summary.csv, "
          "trajectories.json, chains.json, test_functions.json")


if __name__ == "__main__":
    main()
