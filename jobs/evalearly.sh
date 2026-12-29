#!/bin/bash
#SBATCH --job-name=evalearly
#SBATCH --partition=course
#SBATCH --qos=course_interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12
#SBATCH --output=evalearly_%j.out
#SBATCH --error=evalearly_%j.err
IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
RUN="/usr/bin/apptainer exec --nv --bind /truenas $IMAGE python"
cd "$SLURM_SUBMIT_DIR"
$RUN eval2.py v_thin_early && cp results.csv results_early_thin.csv
$RUN eval2.py v_thick_early && cp results.csv results_early_thick.csv
