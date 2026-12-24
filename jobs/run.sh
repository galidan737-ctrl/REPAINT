#!/bin/bash
#SBATCH --job-name=repaint_run
#SBATCH --partition=course
#SBATCH --qos=course_interactive
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=03:00:00
#SBATCH --exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12
#SBATCH --output=run_%j.out
#SBATCH --error=run_%j.err
set -e
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:$PATH
IMAGE=/truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name --format=csv
for c in "$@"; do
  echo "===== c=$c start: $(date) ====="
  START=$(date +%s)
  /usr/bin/apptainer exec --nv --bind /truenas $IMAGE \
    python test.py --conf_path confs/$c.yml
  END=$(date +%s)
  echo "===== c=$c done: $((END-START)) seconds ====="
done
