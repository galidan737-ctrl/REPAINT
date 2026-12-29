# Budget from the image content around the hole

Question: do edges and texture around the hole predict which images gain from more
resampling, and can a rule based on them beat fixed r=3 at the same average cost
(730 network evaluations)?

**Answer: no, it is a tie.** This is an offline simulation. It reuses the per-image
results of the earlier runs, and no new images were sampled.

## Method

- 100 faces, each with a thin and a thick mask. Only known pixels are used.
- Images are reduced to 128x128. Five features (gradient, edge density, high-frequency
  energy, entropy, contrast) are measured in a narrow and a wide band around the hole.
- A rule ranks the masks by one feature. A share of them gets a higher r, an equal share
  gets a lower r, and the rest stay at r=3.
- 240 rules were tried on images 0-29. The best one was then tested on images 30-99.

## Results

LPIPS inside the hole, both mask types together. Negative = better than r=3.

| Images | r=3 | Rule minus r=3 | 95% interval |
|---|---|---|---|
| 30-59 | 0.1328 | -0.0016 | -0.0056 to +0.0016 |
| 60-99 | 0.1387 | +0.0004 | -0.0039 to +0.0048 |

- None of the 60 correlations between a feature and the LPIPS gain was significant (p < 0.05).
- A perfect choice made in hindsight between r=2, 3 and 4 on images 60-99 gives 0.1217, so
  there is room in theory. Part of that gap is luck of a single run.

## Limits

- r=2 and r=4 were not run on images 0-59. There they are estimated between r=1, 3 and 5,
  with the same factor as in `simulate_rules.py`. On images 60-99 all values are measured.
- On images 0-29 the runs had no fixed seed, so differences between r values include noise.
- Faces only.

## Files

| File | Content |
|---|---|
| `context_rule.py` | features, rules, test and ceiling |
| `results_context.csv` | features, LPIPS and the r chosen by the rule, per image and mask |
| `eval_context.txt` | full output |

## Run again

From the repo root, with `data/` in place (see README). No GPU is needed for the computation:

    python context_rule.py

On the cluster:

    bash jobs/short.sh context_rule.py
