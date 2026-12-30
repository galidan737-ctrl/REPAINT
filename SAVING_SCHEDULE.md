# Saving compute: no early resampling

Question: experiment 9 suggested that late resampling matters most for thin masks. Can we
skip the early resampling (r=1 for the early half, r=3 for the late half, called `late3`)
and save a third of the compute, with quality close to fixed r=3?

**Answer: no.** `late3` is clearly worse than r=3, and no better than fixed r=2, which
costs the same.

## Method

- `late3` is `jump_n_sample: 3` with `start_resampling: 120`. It costs 490 network
  evaluations per image, the same as fixed r=2. Fixed r=3 costs 730.
- Images 30-99, each with a thin and a thick mask (140 masks), same seeds as before.
- New runs: `late3` on all images, and r=2 on images 30-59. The other r=2 and r=3 results
  are from version 2 (experiments 5 and 6).
- Comparisons are paired by image. The 95% intervals are a bootstrap over faces.
- Two criteria were fixed before the runs, on all 140 masks:
  1. Better than r=2: the whole interval of the LPIPS difference is below 0.
  2. Close to r=3: the whole interval is below 0.009, half of what r=2 loses to r=3 on
     images 60-99.

## Results

Inside the hole. LPIPS: lower is better. PSNR: higher is better.

| Masks | n | late3 (490) | r=2 (490) | r=3 (730) |
|---|---|---|---|---|
| thin | 70 | 0.0786 / 21.42 | 0.0780 / 21.52 | 0.0709 / 22.21 |
| thick | 70 | 0.2228 / 16.47 | 0.2223 / 16.69 | 0.2014 / 16.94 |
| **all** | 140 | **0.1507 / 18.95** | **0.1502 / 19.10** | **0.1362 / 19.57** |

LPIPS difference, positive = `late3` is worse:

| Masks | late3 minus r=2 | 95% interval | late3 minus r=3 | 95% interval |
|---|---|---|---|---|
| thin | +0.0005 | -0.0027 to +0.0040 | +0.0076 | +0.0036 to +0.0119 |
| thick | +0.0004 | -0.0119 to +0.0130 | +0.0214 | +0.0080 to +0.0350 |
| **all** | **+0.0005** | -0.0056 to +0.0066 | **+0.0145** | +0.0077 to +0.0214 |

- Criterion 1 (better than r=2): not met. It is a tie.
- Criterion 2 (close to r=3): not met. The loss is significant for both mask types.
- PSNR agrees: 0.63 dB below r=3 (interval -1.01 to -0.25), no clear difference from r=2.

## What it means

- Experiment 9 moved the resampling to the late half at the same total cost. Here the early
  resampling was removed, which lowers the total cost, and quality dropped.
- At 490 evaluations it made no measurable difference whether the resampling was spread
  evenly (r=2) or placed only in the late half (`late3`).
- Fixed r=3 remains the baseline to beat. The goal of saving 20-30% at similar quality was
  not reached with this schedule.

## Limits

- One run per image and method. The intervals for thick masks are wide, so a small
  difference between `late3` and r=2 cannot be ruled out.
- Only one split point (t=120) was tested. Faces only.

## Files

| File | Content |
|---|---|
| `confs/*_late3.yml`, `confs/h_*_r2.yml` | configs of the new runs |
| `confs/check_r3.yml` | two-image check that r=3 gives the same results as before |
| `check_setup.py` | checks libraries, data, masks and costs before running |
| `compare_save.py` | the comparison and the two criteria |
| `jobs/evalsave.sh` | measures the runs and prints the comparison |
| `results_save_*.csv` | PSNR and LPIPS per image |
| `eval_save.txt` | full output of the comparison |
| `log/*/budget.csv` | r, network evaluations and time per image (`late3` is listed as r=3, with 490 evaluations) |

## Run again

The comparison only, from the repo root:

    python compare_save.py

Everything, on the cluster (about 3 hours):

    bash jobs/short.sh check_setup.py
    sbatch --time=04:00:00 jobs/run.sh h_thin_late3 h_thick_late3 t_thin_late3 t_thick_late3 h_thin_r2 h_thick_r2
    sbatch jobs/evalsave.sh
