#!/bin/bash
#SBATCH --job-name=analyze3
#SBATCH --partition=course
#SBATCH --qos=course_interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12
#SBATCH --output=analyze3_%j.out
#SBATCH --error=analyze3_%j.err
set -e
IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
RUN="/usr/bin/apptainer exec --nv --bind /truenas $IMAGE python"
cd "$SLURM_SUBMIT_DIR"
$RUN eval2.py v_thin_r3_log && cp results.csv results_log3_thin.csv
$RUN eval2.py v_thick_r3_log && cp results.csv results_log3_thick.csv
git checkout results.csv
$RUN export_r3.py > r3_table.csv
