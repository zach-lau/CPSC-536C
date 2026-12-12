"""
Summarize phase for the logistic regression slice experiment (run after
sample.py). Writes small files to copy back for plotting:

  summary.csv / summary.json   one row per job:
      sampler, d, p, trial, level_name, level, accept_rate, r,
      warmup_seconds, sample_seconds, num_samples,
      min_ess (minimum ESS over coordinates), min_ess_per_sec, min_ess_per_step,
      and for each test function f (coord, interaction, sin_proj):
        f_mean, f_mcse, f_ci_lo, f_ci_hi  (95% interval for E[f]: mean +- 1.96 MCSE)
        f_q025, f_q975                    (95% credible interval of f(beta))
        f_ess, f_ess_per_sec, f_ess_per_step
  cross_sections.json  for each (d, trial) in --plane-dims x --plane-trials,
      a random 2D plane through the MAP; points are projected onto it as
      u = E (beta - MAP), E with orthonormal rows. Contains:
        - box_shadow: the exact projection (shadow) of the prior box, a polygon
        - shadow_hull, per level: convex hull of every projected sample from
          both samplers, an inner approximation of the slice's shadow
        - per sampler and level: the 20 samples from T = N // 2 (the
          midpoint), and the whole chain thinned by --thin (default 100)
        - the log likelihood on a grid in the plane (the cross-section, which
          is smaller than the shadow), null outside the prior box
  test_functions.json  the random test functions used, per p.

Test functions, ESS and the window match ../entropic/summarize.py.
"""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "results" / "logistic_slices"
SEED = 2026

_spec = importlib.util.spec_from_file_location(
    "entropic_summarize", HERE.parent / "entropic" / "summarize.py")
common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(common)


def plane_basis(p, d, trial, seed):
    """2 x p matrix with orthonormal rows, fixed per (d, trial)."""
    rng = np.random.default_rng([seed, d, trial, 3])
    q, _ = np.linalg.qr(rng.standard_normal((p, 2)))
    return q.T


def loglik_grid(X, y, beta_map, E, radius, size):
    u = np.linspace(-radius, radius, size)
    U1, U2 = np.meshgrid(u, u, indexing="ij")
    B = beta_map + U1[..., None] * E[0] + U2[..., None] * E[1]   # (size, size, p)
    eta = B @ X.T
    ll = np.sum(y * eta - np.logaddexp(0, eta), axis=-1)
    inside = np.all(np.abs(B) <= 1, axis=-1)
    return u, np.where(inside, ll, np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--window-start", type=int, default=None,
                        help="T (default: midpoint of the chain, N // 2)")
    parser.add_argument("--window-len", type=int, default=20)
    parser.add_argument("--plane-dims", type=int, nargs="+", default=[10])
    parser.add_argument("--plane-trials", type=int, nargs="+", default=[1])
    parser.add_argument("--grid-size", type=int, default=301)
    parser.add_argument("--thin", type=int, default=100,
                        help="keep every thin-th sample of the projected chain")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    with open(args.dir / "problems.json") as f:
        spec = json.load(f)
    problems = {(p["d"], p["trial"]): p for p in spec["problems"]}
    test_fns = {p["p"]: common.make_test_functions(p["p"], args.seed)
                for p in spec["problems"]}

    planes = {}
    for key in problems:
        if key[0] in args.plane_dims and key[1] in args.plane_trials:
            prob = problems[key]
            planes[key] = {"E": plane_basis(prob["p"], *key, args.seed),
                           "max_abs_u": 0.0, "windows": [], "hull_points": {}}

    rows = []
    for path in sorted((args.dir / "samples").glob("*.json")):
        with open(path) as f:
            rec = json.load(f)
        x = np.array(rec["samples"])
        N = x.shape[0]

        coord_ess = common.ess(x)
        min_ess = float(coord_ess.min())
        row = {
            "sampler": rec["sampler"], "d": rec["d"], "p": rec["p"],
            "trial": rec["trial"], "level_name": rec["level_name"], "level": rec["level"],
            "job_id": rec["job_id"], "num_samples": N,
            "accept_rate": rec["accept_rate"], "r": rec["r"],
            "warmup_seconds": rec["warmup_seconds"],
            "sample_seconds": rec["sample_seconds"],
            "min_ess": min_ess,
            "min_ess_per_sec": min_ess / rec["sample_seconds"],
            "min_ess_per_step": min_ess / N,
            "argmin_ess_coord": int(coord_ess.argmin()),
        }
        for name, vals in common.eval_test_functions(x, test_fns[rec["p"]]).items():
            f_ess = float(common.ess(vals)[0])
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

        key = (rec["d"], rec["trial"])
        if key in planes:
            plane = planes[key]
            beta_map = np.array(problems[key]["beta_map"])
            u = (x - beta_map) @ plane["E"].T
            plane["max_abs_u"] = max(plane["max_abs_u"], float(np.abs(u).max()))
            lo = N // 2 if args.window_start is None else args.window_start
            hi = lo + args.window_len
            plane["windows"].append({"sampler": rec["sampler"],
                                     "level_name": rec["level_name"],
                                     "window_start": lo, "u": u[lo:hi].tolist(),
                                     "thin": args.thin,
                                     "chain": u[::args.thin].tolist()})
            plane["hull_points"].setdefault(rec["level_name"], []).append(
                np.array(common.convex_hull(u)))
        print(f"{path.name}: min ESS {min_ess:9.1f} ({row['min_ess_per_sec']:9.1f}/s)",
              flush=True)

    sections = []
    for (d, trial), plane in planes.items():
        prob = problems[(d, trial)]
        radius = 1.25 * plane["max_abs_u"] if plane["max_abs_u"] > 0 else 2.0
        u, ll = loglik_grid(np.array(prob["X"]), np.array(prob["y"]),
                            np.array(prob["beta_map"]), plane["E"], radius, args.grid_size)
        sections.append({
            "d": d, "trial": trial, "levels": prob["levels"],
            "beta_map": prob["beta_map"], "basis": plane["E"].tolist(),
            "u_grid": u.tolist(),
            "loglik": [[None if np.isnan(v) else float(v) for v in r] for r in ll],
            "windows": plane["windows"],
            "box_shadow": (common.projected_box(plane["E"], np.ones(prob["p"]))
                           - plane["E"] @ np.array(prob["beta_map"])).tolist(),
            "shadow_hull": {lv: np.array(common.convex_hull(np.vstack(pts))).tolist()
                            for lv, pts in plane["hull_points"].items()},
        })

    with open(args.dir / "summary.json", "w") as f:
        json.dump(rows, f, indent=1)
    with open(args.dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(args.dir / "cross_sections.json", "w") as f:
        json.dump({"note": "Projection onto the plane: u = basis @ (beta - beta_map). "
                           "box_shadow (exact) and shadow_hull (convex hull of all "
                           "projected samples, an inner approximation) are shadows, "
                           "matching the projected window and chain samples. "
                           "loglik[i][j] at beta_map + u_grid[i] basis[0] + "
                           "u_grid[j] basis[1] is the cross-section (smaller than "
                           "the shadow), null outside the prior box.",
                   "sections": sections}, f)
    with open(args.dir / "test_functions.json", "w") as f:
        json.dump({str(p): fn for p, fn in test_fns.items()}, f, indent=1)
    print(f"{len(rows)} jobs summarized -> {args.dir}")


if __name__ == "__main__":
    main()
