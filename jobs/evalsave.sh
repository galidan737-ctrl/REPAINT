#!/bin/bash
#SBATCH --job-name=evalsave
#SBATCH --partition=course
#SBATCH --qos=course_interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:40:00
#SBATCH --exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12
#SBATCH --output=evalsave_%j.out
#SBATCH --error=evalsave_%j.err
# Measure the runs of the saving experiment, then print the comparison.
#   sbatch jobs/evalsave.sh          all runs
#   sbatch jobs/evalsave.sh check    only the two-image check run
set -e
IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
RUN="/usr/bin/apptainer exec --nv --bind /truenas $IMAGE python"
cd "$SLURM_SUBMIT_DIR"
if [ "$1" = check ]; then
  $RUN eval2.py check_r3 && cp results.csv results_check.csv
  $RUN compare_save.py check
  exit
fi
$RUN compare_save.py complete
for m in thin thick; do
  $RUN eval2.py h_${m}_late3 h_${m}_r2 && cp results.csv results_save_h_${m}.csv
  $RUN eval2.py t_${m}_late3 && cp results.csv results_save_t_${m}.csv
done
$RUN compare_save.py
