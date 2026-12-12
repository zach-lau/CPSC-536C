"""
Sample phase for the entropic barrier experiment.

One job = (matrix, s_min, t, sampler). With the defaults this is
9 matrices (n in {2, 5, 10}, m in {3n, 4n, 5n}) x 4 s_min x 3 t x 3 samplers
= 324 jobs. Each job:
  - builds the scaled problem x' = S x, A' = A_full S^-1, theta' = S^-1 (t theta0)
  - runs the sampler from the origin (always strictly feasible)
  - writes the raw chain and metadata to
    results/entropic/samples/{sampler}_n{n}_m{m}_smin{s_min}_t{t}.json

Samples are stored in the *scaled* coordinates x' the sampler worked in;
recover the unscaled coordinates with x = x' / s.

Usage:
  python sample.py --list                 # print the job table
  python sample.py --job 17               # run one job
  python sample.py                        # run job $SLURM_ARRAY_TASK_ID
  python sample.py --all                  # run every job serially
Jobs whose output file already exists are skipped unless --overwrite.
"""

import os

# One thread per job so timings are comparable and array tasks don't contend.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse          # noqa: E402
import json              # noqa: E402
import platform          # noqa: E402
import socket            # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from samplers import SAMPLERS  # noqa: E402

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "results" / "entropic"


def job_table(spec):
    """Deterministic list of all jobs."""
    jobs = []
    for p_idx, prob in enumerate(spec["problems"]):
        for s_idx, scaling in enumerate(prob["scalings"]):
            for t in spec["ts"]:
                for sampler in SAMPLERS:
                    jobs.append({
                        "problem": p_idx, "scaling": s_idx, "t": t,
                        "sampler": sampler, "n": prob["n"], "m": prob["m"],
                        "s_min": scaling["s_min"],
                    })
    return jobs


def output_path(out_dir, job):
    return out_dir / "samples" / (
        f"{job['sampler']}_n{job['n']}_m{job['m']}_smin{job['s_min']:g}_t{job['t']:g}.json")


def run_job(spec, job_id, job, out_dir, num_samples, overwrite):
    path = output_path(out_dir, job)
    if path.exists() and not overwrite:
        print(f"[job {job_id}] exists, skipping: {path.name}")
        return

    prob = spec["problems"][job["problem"]]
    s = np.array(prob["scalings"][job["scaling"]]["s"])
    A = np.array(prob["A_full"]) / s[None, :]           # A' = A S^-1
    theta = job["t"] * np.array(prob["theta0"]) / s     # theta' = S^-1 theta
    x0 = np.zeros(prob["n"])

    # Independent, reproducible stream per job
    rng = np.random.default_rng([spec["seed"], job_id])

    start = time.perf_counter()
    result = SAMPLERS[job["sampler"]](A, theta, x0, num_samples, rng)
    total_seconds = time.perf_counter() - start

    record = {
        **job,
        "job_id": job_id,
        "num_constraints": A.shape[0],
        "s": s.tolist(),
        "theta_scaled": theta.tolist(),
        "coordinates": "scaled (x' = S x); unscale with x = x' / s",
        "num_samples": num_samples,
        "accept_rate": result["accept_rate"],
        "r": result["r"],
        "r_history": result["r_history"],
        "warmup_iters": result["warmup_iters"],
        "warmup_seconds": result["warmup_seconds"],
        "sample_seconds": result["sample_seconds"],
        "total_seconds": total_seconds,
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "samples": result["samples"].tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f)
    tmp.replace(path)          # atomic, so a killed job never leaves half a file
    print(f"[job {job_id}] {job['sampler']:12s} n={job['n']:<3d} m={job['m']:<3d} "
          f"s_min={job['s_min']:<6g} t={job['t']:<4g} "
          f"accept={result['accept_rate']:.2f} r={result['r']} "
          f"sample {result['sample_seconds']:.1f}s -> {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                        help="directory containing problems.json")
    parser.add_argument("--samples", type=int, default=10_000)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--job", type=int)
    group.add_argument("--all", action="store_true")
    group.add_argument("--list", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(args.dir / "problems.json") as f:
        spec = json.load(f)
    jobs = job_table(spec)

    if args.list:
        for i, job in enumerate(jobs):
            print(i, job["sampler"], f"n={job['n']}", f"m={job['m']}", f"s_min={job['s_min']:g}",
                  f"t={job['t']:g}")
        print(f"{len(jobs)} jobs (array range 0-{len(jobs) - 1})")
        return

    if args.all:
        ids = range(len(jobs))
    elif args.job is not None:
        ids = [args.job]
    elif "SLURM_ARRAY_TASK_ID" in os.environ:
        ids = [int(os.environ["SLURM_ARRAY_TASK_ID"])]
    else:
        parser.error("give --job, --all or --list, or run as a SLURM array task")

    for i in ids:
        run_job(spec, i, jobs[i], args.dir, args.samples, args.overwrite)


if __name__ == "__main__":
    main()
