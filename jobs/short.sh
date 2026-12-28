#!/bin/bash
# Run a short Python script on a compute node, from the repo folder:
#   bash jobs/short.sh check_masks.py h_thin_static h_thick_static
srun -p course --qos=course_interactive --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:20:00 --exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12 apptainer exec --bind /truenas /truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif python "$@"
