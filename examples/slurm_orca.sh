#!/bin/bash
#SBATCH --job-name=fukuimap
#SBATCH --nodes=1
#SBATCH --ntasks=8            # must match "%pal nprocs" in the inputs (fukuimap orca-inputs --nprocs 8)
#SBATCH --mem-per-cpu=2500M   # a bit above "%maxcore" (default 2000 MB)
#SBATCH --time=24:00:00
# Example SLURM script for a folder written by `fukuimap orca-inputs`.
# Adjust module names / paths for your cluster.

module load orca/6.0.1 openmpi   # site-specific
export ORCA=$(command -v orca)   # ORCA needs its full path for parallel runs

cd "$SLURM_SUBMIT_DIR"
bash run_fukui.sh

# Optional: build the report on the cluster (needs `pip install fukuimap`)
# fukuimap orca neutral.out anion.out cation.out --html fukui_report.html --csv fukui.csv
