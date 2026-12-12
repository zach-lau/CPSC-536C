#!/bin/bash
# SLURM array for the entropic barrier sample phase: one job per task.
# Run the generate phase first:  python entropic/generate.py
# Check the job count with:       python entropic/sample.py --list
# Then submit from the sampling/ directory:  sbatch entropic/sample.sbatch
#
# Fill in the account/partition lines for your cluster.

#SBATCH --job-name=entropic
#SBATCH --array=0-179
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=logs/entropic_%A_%a.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_PARTITION

set -euo pipefail
# Activate your environment here, e.g.
# source .env/bin/activate

python entropic/sample.py
