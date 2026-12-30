"""The saving experiment: r=1 early + r=3 late ("late3", 490 network evaluations)
against fixed r=3 (730) and fixed r=2 (490), paired by image, images 30-99.
Metrics are inside the hole. LPIPS is primary, lower is better.

    python compare_save.py            the comparison (after jobs/evalsave.sh)
    python compare_save.py complete   are all the runs finished?
    python compare_save.py check      did check_r3 reproduce the existing r=3 results?

Decision rule, fixed before the runs, on all 140 masks:
  1. better than r=2 at the same cost: the 95% interval of late3 - r2 is below 0
  2. close to r=3: the 95% interval of late3 - r3 is below MARGIN
MARGIN is half of the LPIPS lost by going from r=3 to r=2 on images 60-99 (0.0178).
A difference that is only "not significant" does not count as close to r=3.
"""
import csv
import os
import sys

import numpy as np

MARGIN = 0.009
SIZE = {'h': 30, 't': 40}      # images 30-59 and 60-99
MASKS = ('thin', 'thick')


def read(path):
    if not os.path.isfile(path):
        sys.exit(f'missing file: {path}')
    with open(path) as f:
        return {r['image']: r for r in csv.DictReader(f)}


def check_complete():
    left = 0
    for run, n in [(f'{g}_{m}_late3', SIZE[g]) for g in SIZE for m in MASKS] + \
                  [(f'h_{m}_r2', SIZE['h']) for m in MASKS]:
        path = f'log/{run}/budget.csv'
        rows = read(path) if os.path.isfile(path) else {}
        done = [i for i in rows if os.path.isfile(f'log/{run}/inpainted/{i}')]
        wrong = [i for i in rows if int(rows[i]['nfe']) != 490]
        print(f'{run:<14}{len(done):>3} of {n} images' + (f'  WRONG COST: {wrong}' if wrong else ''))
        left += len(done) != n or bool(wrong)
    if left:
        sys.exit('Not finished. Submit the same sbatch command again, it continues where it stopped.')


def check_reproduction():
    new, old = read('results_check.csv'), read('results_h_thin.csv')
    worst = 0
    for i, row in new.items():
        a, b = float(row['check_r3_lpips']), float(old[i]['h_thin_r3_lpips'])
        worst = max(worst, abs(a - b))
        print(f"{i}: LPIPS now {a:.4f}, before {b:.4f} | PSNR now {row['check_r3_psnr']}, before {old[i]['h_thin_r3_psnr']}")
    print('SAME as the existing r=3 results.' if worst <= 0.002 else
          'DIFFERENT from the existing r=3 results. Stop here and ask before the long run.')


def load():
    """rows of (group, mask, face), values[method] = [[LPIPS, PSNR], ...]"""
    keys, values = [], {'late3': [], 'r3': [], 'r2': []}
    for g, n in SIZE.items():
        for m in MASKS:
            new, old = read(f'results_save_{g}_{m}.csv'), read(f'results_{g}_{m}.csv')
            if not len(new) == n or set(new) != set(old):
                sys.exit(f'results_save_{g}_{m}.csv has {len(new)} images, expected {n}')
            for i in sorted(new):
                if new[i]['hole_percent'] != old[i]['hole_percent']:
                    sys.exit(f'{g}_{m} {i}: the mask is not the one used for r=3')
                keys.append((g, m, i))
                for method, src in (('late3', new), ('r3', old), ('r2', new if g == 'h' else old)):
                    values[method].append([float(src[i][f'{g}_{m}_{method}_{k}']) for k in ('lpips', 'psnr')])
    return keys, {k: np.array(v) for k, v in values.items()}


def interval(diff, faces, rng):
    """95% bootstrap interval. Resamples faces, because the thin and the thick
    mask of one face are not independent."""
    names, idx = np.unique(faces, return_inverse=True)
    total, count = np.bincount(idx, diff), np.bincount(idx)
    pick = rng.integers(0, len(names), (20000, len(names)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def main():
    keys, v = load()
    faces = np.array([k[2] for k in keys])
    rng = np.random.default_rng(0)
    groups = [('30-59 thin', 'h', ['thin']), ('30-59 thick', 'h', ['thick']), ('60-99 thin', 't', ['thin']),
              ('60-99 thick', 't', ['thick']), ('all thin', 'ht', ['thin']), ('all thick', 'ht', ['thick']), ('ALL', 'ht', MASKS)]
    sel = {name: np.array([k[0] in g and k[1] in m for k in keys])
           for name, g, m in groups}
    print('Mean LPIPS / PSNR inside the hole. late3 and r=2 cost 490 network evaluations, r=3 costs 730.')
    print(f"{'group':<13}{'n':>4}{'late3':>16}{'r=2':>16}{'r=3':>16}")
    for name, s in sel.items():
        print(f'{name:<13}{s.sum():>4}' + ''.join(
            f'{v[k][s, 0].mean():>9.4f} /{v[k][s, 1].mean():>5.2f}' for k in ('late3', 'r2', 'r3')))
    final = {}
    for other in ('r2', 'r3'):
        print(f'\nlate3 minus {other}, paired (LPIPS: below 0 means late3 is better, PSNR: above 0)')
        print(f"{'group':<13}{'LPIPS diff':>11}{'95% interval':>21}{'late3 better':>14}{'PSNR diff':>11}{'95% interval':>17}")
        for name, s in sel.items():
            d = (v['late3'] - v[other])[s]
            lo, hi = interval(d[:, 0], faces[s], rng)
            plo, phi = interval(d[:, 1], faces[s], rng)
            final[other] = lo, hi        # the last group is ALL
            print(f'{name:<13}{d[:, 0].mean():>+11.4f}    [{lo:+.4f}, {hi:+.4f}]{(d[:, 0] < 0).mean() * 100:>13.0f}%'
                  f'{d[:, 1].mean():>+11.2f}   [{plo:+.2f}, {phi:+.2f}]')
    beats, close = final['r2'][1] < 0, final['r3'][1] < MARGIN
    print(f'\n1. better than r=2 at the same cost: {"YES" if beats else "NOT SHOWN"}')
    print(f'2. close to r=3 (loses less than {MARGIN}): {"YES" if close else "NOT SHOWN"}')
    print('Conclusion: ' + ('a third of the compute saved, with quality close to r=3.' if beats and close else
                            'better use of 490 evaluations than r=2, but not shown to be as good as r=3.' if beats else
                            'close to r=3, but not shown to be better than simply using r=2.' if close else
                            'no advantage shown for this schedule.'))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    {'complete': check_complete, 'check': check_reproduction, '': main}[mode]()
