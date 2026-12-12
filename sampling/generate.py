"""Logistic regression data generating process.

For each dimension d = 1, ..., n and each trial t = 1, ..., m:
  - sample true coefficients beta_0 and beta uniformly on [-1, 1]
  - sample x_i ~ N(0, I_d) for i = 1, ..., N
  - sample y_i ~ Bernoulli(sigmoid(beta_0 + <x_i, beta>))

Outputs (in results/):
  - logistic_d{d}.csv: columns trial, y, x1, ..., xd
  - logistic_coefficients.csv: columns dim, trial, index, value
    (index 0 is the intercept beta_0, index j is beta_j)
"""

import argparse
import csv
from pathlib import Path

import torch

SEED = 2026
RESULTS_DIR = Path(__file__).parent / "results"


def generate_trial(d, num_samples, gen):
    """Sample one logistic regression dataset in dimension d."""
    beta0 = torch.empty(1).uniform_(-1, 1, generator=gen)
    beta = torch.empty(d).uniform_(-1, 1, generator=gen)
    x = torch.randn(num_samples, d, generator=gen)
    prob = torch.sigmoid(beta0 + x @ beta)
    y = torch.bernoulli(prob, generator=gen)
    return beta0, beta, x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-dim", type=int, default=10, help="n: largest dimension")
    parser.add_argument("--trials", type=int, default=10, help="m: trials per dimension")
    parser.add_argument("--samples", type=int, default=100, help="data points per trial")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    gen = torch.Generator().manual_seed(args.seed)
    RESULTS_DIR.mkdir(exist_ok=True)

    with open(RESULTS_DIR / "logistic_coefficients.csv", "w", newline="") as fcoef:
        coef_writer = csv.writer(fcoef)
        coef_writer.writerow(["dim", "trial", "index", "value"])

        for d in range(1, args.max_dim + 1):
            with open(RESULTS_DIR / f"logistic_d{d}.csv", "w", newline="") as fdata:
                data_writer = csv.writer(fdata)
                data_writer.writerow(["trial", "y"] + [f"x{j}" for j in range(1, d + 1)])

                for t in range(1, args.trials + 1):
                    beta0, beta, x, y = generate_trial(d, args.samples, gen)

                    coefs = torch.cat([beta0, beta]).tolist()
                    for j, value in enumerate(coefs):
                        coef_writer.writerow([d, t, j, value])

                    for yi, xi in zip(y.int().tolist(), x.tolist()):
                        data_writer.writerow([t, yi] + xi)

    print(f"Wrote data for dims 1..{args.max_dim}, {args.trials} trials each, to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
