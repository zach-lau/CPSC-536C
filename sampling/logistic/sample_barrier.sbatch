#!/bin/bash
# SLURM job for the barrier walk on the logistic regression slices: runs only
# the barrier walk jobs (600-899), then re-summarizes everything.
#
# summarize.py reads every raw chain in results/logistic_slices/samples/, so
# the ball walk and hit-and-run raw files from the first run must still be
# there. Raw files from the old Hessian walk (hessian_*.json) are moved to
# samples/old_hessian/ so they are left out of the summary.
#
# Submit from the sampling/ directory:
#   mkdir -p logs && sbatch logistic/sample_barrier.sbatch
# Copy back results/logistic_slices/{summary.csv,summary.json,
# cross_sections.json,test_functions.json}.
#
# Fill in the account/partition lines for your cluster.

#SBATCH --job-name=logistic_barrier
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/logistic_barrier_%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_PARTITION

set -euo pipefail
module load python/3.13.2
module load scipy-stack/2025a

SAMPLES=results/logistic_slices/samples
if compgen -G "$SAMPLES/hessian_*.json" > /dev/null; then
    mkdir -p "$SAMPLES/old_hessian"
    mv "$SAMPLES"/hessian_*.json "$SAMPLES/old_hessian/"
fi

python logistic/sample.py --all --samplers barrier --samples 100000
python logistic/summarize.py
