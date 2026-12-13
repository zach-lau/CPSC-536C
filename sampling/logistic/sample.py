"""
Sample phase for the logistic regression slice experiment.

One job = (dimension d, trial, slice level, sampler). With the defaults this
is 10 dims x 10 trials x 3 levels x 3 samplers = 900 jobs: ball walk and
hit-and-run are jobs 0-599, the barrier walk 600-899. Each job samples
uniformly from K = {beta in [-1,1]^p : loglik(beta) >= level}, starting at
the MAP, and writes the raw chain and metadata to
    results/logistic_slices/samples/{sampler}_d{d}_trial{trial}_{level}.json

Usage:
  python logistic/sample.py --list        # print the job table
  python logistic/sample.py --job 17      # run one job
  python logistic/sample.py --all         # run every job serially
  python logistic/sample.py --all --samplers barrier   # only the barrier walk
  python logistic/sample.py               # run job $SLURM_ARRAY_TASK_ID
Jobs whose output file already exists are skipped unless --overwrite.
"""

import os

# One thread so timings are comparable.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse            # noqa: E402
import importlib.util      # noqa: E402
import json                # noqa: E402
import platform            # noqa: E402
import socket              # noqa: E402
import time                # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np         # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "results" / "logistic_slices"
SEED = 2026

_spec = importlib.util.spec_from_file_location("logistic_samplers", HERE / "samplers.py")
samplers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(samplers)


def job_table(spec):
    """Base samplers first (job ids 0-599 as in the original run), then each
    extra sampler appended, so earlier job ids and seeds never change."""
    jobs = []
    for group in (samplers.BASE_SAMPLERS, *({k: v} for k, v in samplers.EXTRA_SAMPLERS.items())):
        for p_idx, prob in enumerate(spec["problems"]):
            for level in spec["levels"]:
                for sampler in group:
                    jobs.append({"problem": p_idx, "d": prob["d"], "trial": prob["trial"],
                                 "level_name": level, "sampler": sampler})
    return jobs


def output_path(out_dir, job):
    return out_dir / "samples" / (
        f"{job['sampler']}_d{job['d']}_trial{job['trial']}_{job['level_name']}.json")


def run_job(spec, job_id, job, out_dir, num_samples, overwrite):
    path = output_path(out_dir, job)
    if path.exists() and not overwrite:
        print(f"[job {job_id}] exists, skipping: {path.name}")
        return

    prob = spec["problems"][job["problem"]]
    X, y = np.array(prob["X"]), np.array(prob["y"])
    level = prob["levels"][job["level_name"]]
    body = samplers.Slice(X, y, level)
    x0 = np.array(prob["beta_map"])
    rng = np.random.default_rng([SEED, job_id])

    start = time.perf_counter()
    result = samplers.SAMPLERS[job["sampler"]](body, x0, num_samples, rng)
    total_seconds = time.perf_counter() - start

    record = {
        **job,
        "job_id": job_id,
        "p": prob["p"],
        "level": level,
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
    tmp.replace(path)
    print(f"[job {job_id}] {job['sampler']:12s} d={job['d']:<3d} trial={job['trial']:<3d} "
          f"{job['level_name']} accept={result['accept_rate']:.2f} r={result['r']} "
          f"sample {result['sample_seconds']:.1f}s -> {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                        help="directory containing problems.json")
    parser.add_argument("--samples", type=int, default=100_000)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--job", type=int)
    group.add_argument("--all", action="store_true")
    group.add_argument("--list", action="store_true")
    parser.add_argument("--samplers", nargs="+", choices=list(samplers.SAMPLERS),
                        help="with --all or --list: only these samplers")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(args.dir / "problems.json") as f:
        spec = json.load(f)
    jobs = job_table(spec)

    if args.list:
        shown = [(i, job) for i, job in enumerate(jobs)
                 if args.samplers is None or job["sampler"] in args.samplers]
        for i, job in shown:
            print(i, job["sampler"], f"d={job['d']}", f"trial={job['trial']}", job["level_name"])
        print(f"{len(shown)} of {len(jobs)} jobs")
        return

    if args.all:
        ids = [i for i, job in enumerate(jobs)
               if args.samplers is None or job["sampler"] in args.samplers]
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
