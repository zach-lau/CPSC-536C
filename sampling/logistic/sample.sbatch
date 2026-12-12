#!/bin/bash
# SLURM job for the logistic regression slice experiment: runs every job
# serially, then summarizes. Copy back results/logistic_slices/{summary.csv,
# summary.json,cross_sections.json,test_functions.json} (not the raw
# samples/) for plotting.
#
# Run the generate phase locally (it reads the CSVs in results/) and copy
# results/logistic_slices/problems.json to the same path on the cluster:
#   python logistic/generate.py
# Then submit from the sampling/ directory:
#   mkdir -p logs && sbatch logistic/sample.sbatch
#
# Fill in the account/partition lines for your cluster.

#SBATCH --job-name=logistic_slices
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/logistic_slices_%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_PARTITION

set -euo pipefail
module load python/3.13.2
module load scipy-stack/2025a

python logistic/sample.py --all --samples 100000
python logistic/summarize.py
