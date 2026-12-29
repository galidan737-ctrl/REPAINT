#!/bin/bash
#SBATCH --job-name=evalctrl
#SBATCH --partition=course
#SBATCH --qos=course_interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:40:00
#SBATCH --exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12
#SBATCH --output=evalctrl_%j.out
#SBATCH --error=evalctrl_%j.err
IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
RUN="/usr/bin/apptainer exec --nv --bind /truenas $IMAGE python"
cd "$SLURM_SUBMIT_DIR"
for s in h_thin h_thick t_thin t_thick; do
  $RUN eval2.py ${s}_ctrl && cp results.csv results_ctrl_${s}.csv
done
