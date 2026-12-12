#!/bin/bash
# SLURM job for the entropic barrier sample phase: runs every job serially,
# then summarizes. Copy back results/entropic/{summary.csv,summary.json,
# trajectories.json,test_functions.json} (not the raw samples/) for plotting.
# Run the generate phase first:  python entropic/generate.py
# Then submit from the sampling/ directory:
#   mkdir -p logs && sbatch entropic/sample.sbatch
#
# Fill in the account/partition lines for your cluster.

#SBATCH --job-name=entropic
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/entropic_%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_PARTITION

set -euo pipefail
module load python/3.13.2
module load scipy-stack/2025a
source .env/bin/activate

python entropic/sample.py --all --samples 100000
python entropic/summarize.py
