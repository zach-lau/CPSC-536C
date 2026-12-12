"""
Reference log-density levels for the logistic regression posteriors.

For each dimension (and trial) run the hit-and-run slice sampler, collect
`--samples` posterior samples after burn-in (chains start at the MAP), and record the 25th, 50th and
75th percentiles of the log posterior (unnormalised: the log likelihood,
since the prior is uniform on the box) evaluated at those samples.

Output: results/density_levels.csv with columns
    dim, trial, samples, log_q25, log_q50, log_q75
"""

import argparse
import csv
import time

import torch

from slice_sampler import (
    CHORD_METHODS,
    RESULTS_DIR,
    SEED,
    hit_and_run,
    load_trial,
    make_log_likelihood,
    slice_sampler,
)


def find_map(oracle, X, iters=5000):
    """MAP on the box [-1, 1]^p by projected gradient ascent with step 1/L,
    where L = lambda_max(X^T X) / 4 bounds the log likelihood's curvature."""
    L = 0.25 * torch.linalg.eigvalsh(X.T @ X).max()
    beta = torch.zeros(X.shape[1])
    for _ in range(iters):
        beta = (beta + oracle(beta)[1] / L).clamp(-1, 1)
    return beta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-dim", type=int, default=10)
    parser.add_argument("--trials", type=int, default=10, help="trials 1..m per dim")
    parser.add_argument("--samples", type=int, default=1000, help="kept samples")
    parser.add_argument("--chains", type=int, default=100)
    parser.add_argument("--burn-in", type=int, default=20, help="slice iters dropped")
    parser.add_argument("--hr-steps", type=int, default=1000)
    parser.add_argument("--chord", choices=CHORD_METHODS, default="newton")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    assert args.samples % args.chains == 0, "--samples must be a multiple of --chains"
    kept_iters = args.samples // args.chains
    gen = torch.Generator().manual_seed(args.seed)
    chord = CHORD_METHODS[args.chord]
    q = torch.tensor([0.25, 0.50, 0.75])

    out = RESULTS_DIR / "density_levels.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dim", "trial", "samples", "log_q25", "log_q50", "log_q75"])

        for dim in range(1, args.max_dim + 1):
            for trial in range(1, args.trials + 1):
                X, y = load_trial(dim, trial)
                p = X.shape[1]
                lower, upper = -torch.ones(p), torch.ones(p)
                oracle = make_log_likelihood(X, y)

                def uniform_sampler(x, level, gen):
                    return hit_and_run(x, oracle, level, lower, upper,
                                       args.hr_steps, gen, chord)

                start = time.time()
                x0 = find_map(oracle, X).repeat(args.chains, 1)
                samples = slice_sampler(oracle, x0,
                                        uniform_sampler,
                                        args.burn_in + kept_iters, gen)
                kept = samples[args.burn_in:].reshape(-1, p)
                levels = torch.quantile(oracle(kept)[0], q).tolist()

                w.writerow([dim, trial, kept.shape[0]] + levels)
                f.flush()
                print(f"dim {dim:2d} trial {trial:2d}: "
                      f"q25 {levels[0]:9.3f}  q50 {levels[1]:9.3f}  "
                      f"q75 {levels[2]:9.3f}  ({time.time() - start:.1f}s)",
                      flush=True)

    print(f"-> {out}")


if __name__ == "__main__":
    main()
