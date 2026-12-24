
# Adaptive compute for RePaint (course project)



Goal: RePaint gives every image the same compute (resampling count r).

We adapt the budget per image/mask and compare, at equal average cost:

1. Baseline: fixed r

2. Static estimator: choose r before sampling, from mask shape

3. Dynamic controller: decide during sampling, from the change of the predicted x0 inside the hole

Optional axis: number of steps (timestep_respacing, e.g. 100 vs 250).



## Cost (network evaluations per image, T=250, j=10)

| r | NFE |

|---|-----|

| 1 | 250 |

| 5 | 2170 |

| 10 | 4570 |



## Getting started on ECE-HPC (each member with their own account)

1. Portal: https://ece-hpc.bgu.ac.il (VPN off campus) -> Clusters -> ECE HPC Cluster Shell Access

2. Clone:

   mkdir -p ~/projects && cd ~/projects

   git clone https://github.com/galidan737-ctrl/REPAINT.git && cd REPAINT

3. Copy data (model, images, masks) instead of downloading:

   cp -r /truenas/home/idanai/projects/RePaint/data .

4. Python libs (once):

   pip install --user gdown pyyaml tqdm blobfile lpips scikit-image



## Cluster rules we learned the hard way

- Course accounts: partition `course`, `--qos=course_interactive`. shared_a5000 is not available to us.

- One job per user at a time. Max 4 hours per job.

- Memory max 29500 MiB per GPU, use `--mem=28G`.

- GTX 1080 Ti nodes fail ("no kernel image"). Always add:

  `--exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12`

- No apptainer on the login node: run Python through srun or sbatch.

- sbatch jobs keep running if the browser disconnects. srun jobs do not.

- The web terminal sometimes inserts blank lines when pasting. They break `\` line continuations.

- Speed: RTX A5000 (hpc-node4) ~10-18 it/s, Quadro RTX 6000 (hpc-node8) ~6-11 it/s.



## Running

Long runs (from the repo folder):

   sbatch --time=04:00:00 jobs/run.sh v_thin_r1 v_thin_r5

Each argument is a config name in confs/. Output: run_<jobid>.out / .err in the repo folder.

Monitor:

   squeue -u $USER

   tail -f run_<jobid>.err

Short scripts:

   srun -p course --qos=course_interactive --gres=gpu:1 --cpus-per-task=2 --mem=8G --time=00:05:00 \

     --exclude=hpc-adrian1,hpc-node5,hpc-node7,hpc-node10,hpc-node12 \

     apptainer exec --bind /truenas /truenas/sif_images/pytorch_cuda12.6_ngc_conda_vscode.sif python <script>.py



Configs: confs/face_example.yml is the correct base (the original test_c256_*.yml point to the authors' paths).

The number of images in gt_path must equal the number of masks in mask_path.



## Data

- data/datasets/gts/c256: 100 CelebA-HQ validation faces (000000-000099), 256x256

- data/datasets/gts/c30: the first 30

- data/datasets/gt_keep_masks/{thin30,thick30}: masks for c30

- Images 000030-000059 are held out for validation.



## Scripts

- eval.py: whole-image PSNR / SSIM / LPIPS

- eval2.py: per-image PSNR and LPIPS inside the hole only

- mask_features.py, features_v.py: mask shape features and their correlation with the gain from more resampling

- policy_sim.py: offline test of static policies at equal cost

- make_grid.py: comparison images in grids/ (masked | r=1 | r=5 | original)



## Results so far (30 faces, in-hole metrics, r=1 vs r=5)

- Thin masks: PSNR +4.02 dB, all 30 images improved. Thick masks: PSNR +2.05 dB, 83% improved.

- Best shape predictor of the gain: max distance from a hole pixel to the known region (Spearman -0.47).

- Static policy at 50% budget (1210 NFE): PSNR 20.18 vs random 19.71 vs oracle 20.71.

- Within one mask type, shape barely predicts the gain: image content matters. This motivates the dynamic controller.

- Primary metric: LPIPS in the hole. Secondary: PSNR.

