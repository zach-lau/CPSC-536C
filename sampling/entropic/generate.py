"""
Generate phase for the entropic barrier experiment.

For each dimension n:
  - a base theta_0 ~ N(0, I_n); the experiment uses theta = t * theta_0.
  - for each s_min, a scaling vector s with s_i ~ U(s_min, 1).
  - for each m_ratio, a Gaussian constraint matrix A (m x n, m = m_ratio * n),
    stacked with the bounding box [-box, box]^n written as 2n rows +-e_i / box,
    so the whole body is {x : A_full x <= 1}. This is the body *before* scaling.
theta_0 and the scaling vectors are shared by the matrices of the same
dimension, so results for different m differ only in A.

With the defaults (n in {2, 5, 10}, m in {3n, 4n, 5n}, 4 values of s_min)
this gives 9 matrices and 12 scaling vectors.

Output: results/entropic/problems.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 2026
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "results" / "entropic"


def box_rows(n, box):
    """Rows +-e_i / box, so that rows @ x <= 1 <=> x in [-box, box]^n."""
    eye = np.eye(n) / box
    return np.vstack([eye, -eye])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10])
    parser.add_argument("--m-ratios", type=int, nargs="+", default=[3, 4, 5],
                        help="m = m_ratio * n")
    parser.add_argument("--box", type=float, default=10.0)
    parser.add_argument("--s-mins", type=float, nargs="+", default=[1, 1e-1, 1e-2, 1e-3])
    parser.add_argument("--ts", type=float, nargs="+", default=[0.1, 1, 10])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    problems = []
    for n in args.dims:
        theta0 = rng.standard_normal(n)
        scalings = [
            {"s_min": s_min, "s": rng.uniform(s_min, 1.0, size=n).tolist()}
            for s_min in args.s_mins
        ]
        for m_ratio in args.m_ratios:
            m = m_ratio * n
            A = rng.standard_normal((m, n))
            A_full = np.vstack([A, box_rows(n, args.box)])
            problems.append({
                "n": n,
                "m": m,
                "m_ratio": m_ratio,
                "A_full": A_full.tolist(),
                "theta0": theta0.tolist(),
                "scalings": scalings,
            })

    out = {
        "description": (
            "Body {x : A_full x <= 1} before scaling; the first m rows are "
            "Gaussian constraints, the last 2n rows the bounding box. Scaled "
            "problem: x' = S x, A' = A_full S^-1, theta' = S^-1 theta, "
            "with theta = t * theta0 and S = diag(s)."
        ),
        "seed": args.seed,
        "m_ratios": args.m_ratios,
        "box": args.box,
        "ts": args.ts,
        "problems": problems,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "problems.json"
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"{len(problems)} matrices, "
          f"{len(args.dims) * len(args.s_mins)} scaling vectors -> {path}")


if __name__ == "__main__":
    main()
