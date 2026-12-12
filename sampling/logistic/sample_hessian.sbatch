#!/bin/bash
# SLURM job for the Hessian walk on the logistic regression slices: runs only
# the Hessian walk jobs (600-899), then re-summarizes everything.
#
# summarize.py reads every raw chain in results/logistic_slices/samples/, so
# the ball walk and hit-and-run raw files from the first run must still be
# there; otherwise the new summary will only contain the Hessian walk.
#
# Submit from the sampling/ directory:
#   mkdir -p logs && sbatch logistic/sample_hessian.sbatch
# Copy back results/logistic_slices/{summary.csv,summary.json,
# cross_sections.json,test_functions.json}.
#
# Fill in the account/partition lines for your cluster.

#SBATCH --job-name=logistic_hessian
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/logistic_hessian_%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_PARTITION

set -euo pipefail
module load python/3.13.2
module load scipy-stack/2025a

python logistic/sample.py --all --samplers hessian --samples 100000
python logistic/summarize.py
