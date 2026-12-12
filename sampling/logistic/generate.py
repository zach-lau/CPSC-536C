"""
Generate phase for the logistic regression slice experiment.

Packs everything the sample phase needs into one self-contained file, so only
that file has to be copied to the cluster. For each dimension d and trial:
  - the data (X with a leading column of ones for the intercept, and y) from
    results/logistic_d{d}.csv (made by ../generate.py)
  - the true coefficients from results/logistic_coefficients.csv
  - the three slice levels (log-density 25th, 50th, 75th percentiles) from
    results/density_levels.csv (made by ../density_levels.py)
  - the MAP on the prior box [-1, 1]^p, which lies in every slice and is the
    starting point for every sampler

Each slice is K = {beta in [-1, 1]^p : loglik(beta) >= level}, p = d + 1.

Output: results/logistic_slices/problems.json
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
DEFAULT_OUT = RESULTS / "logistic_slices"
LEVELS = ("q25", "q50", "q75")


def loglik(beta, X, y):
    eta = X @ beta
    return float(np.sum(y * eta - np.logaddexp(0, eta)))


def find_map(X, y, iters=20000, tol=1e-12):
    """MAP on the box [-1, 1]^p by projected gradient ascent with step 1/L,
    L = lambda_max(X^T X) / 4 bounding the log likelihood's curvature."""
    L = 0.25 * np.linalg.eigvalsh(X.T @ X).max()
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta
        grad = (y - 0.5 * (1 + np.tanh(eta / 2))) @ X
        new = np.clip(beta + grad / L, -1, 1)
        if np.max(np.abs(new - beta)) < tol:
            return new
        beta = new
    return beta


def read_data(dim):
    X, y = defaultdict(list), defaultdict(list)
    with open(RESULTS / f"logistic_d{dim}.csv") as f:
        for row in csv.DictReader(f):
            t = int(row["trial"])
            y[t].append(float(row["y"]))
            X[t].append([1.0] + [float(row[f"x{j}"]) for j in range(1, dim + 1)])
    return {t: (np.array(X[t]), np.array(y[t])) for t in X}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    coefs = defaultdict(dict)
    with open(RESULTS / "logistic_coefficients.csv") as f:
        for row in csv.DictReader(f):
            coefs[(int(row["dim"]), int(row["trial"]))][int(row["index"])] = float(row["value"])

    levels = {}
    with open(RESULTS / "density_levels.csv") as f:
        for row in csv.DictReader(f):
            levels[(int(row["dim"]), int(row["trial"]))] = {
                q: float(row[f"log_{q}"]) for q in LEVELS}

    problems = []
    for dim, trial in sorted(levels):
        X, y = read_data(dim)[trial]
        beta_map = find_map(X, y)
        map_ll = loglik(beta_map, X, y)
        assert all(map_ll >= lv for lv in levels[(dim, trial)].values()), \
            f"MAP not in every slice for d={dim} trial={trial}"
        c = coefs[(dim, trial)]
        problems.append({
            "d": dim, "trial": trial, "p": dim + 1,
            "X": X.tolist(), "y": y.tolist(),
            "beta_true": [c[j] for j in range(dim + 1)],
            "beta_map": beta_map.tolist(), "map_loglik": map_ll,
            "levels": levels[(dim, trial)],
        })
        print(f"d={dim:2d} trial={trial:2d}: MAP loglik {map_ll:9.3f}, "
              f"levels " + " ".join(f"{q} {v:8.3f}" for q, v in levels[(dim, trial)].items()))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "problems.json"
    with open(path, "w") as f:
        json.dump({
            "description": (
                "Slices K = {beta in [-1,1]^p : sum(y*eta - log(1+exp(eta))) >= level}, "
                "eta = X beta, X has a leading column of ones (intercept). "
                "Level names: q25/q50/q75 = 25th/50th/75th percentile of the "
                "log posterior, so q75 is the smallest (top 25%) slice."),
            "levels": list(LEVELS),
            "problems": problems,
        }, f)
    print(f"{len(problems)} datasets x {len(LEVELS)} levels -> {path}")


if __name__ == "__main__":
    main()
