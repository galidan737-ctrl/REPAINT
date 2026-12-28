"""
Compare methods on the same images: quality inside the hole against real cost.

First run eval2.py once per mask type and keep each output:
    python eval2.py h_thin_r3 h_thin_static   && cp results.csv results_h_thin.csv
    python eval2.py h_thick_r3 h_thick_static && cp results.csv results_h_thick.csv
Then:
    python compare_static.py r3 static

The first method is the baseline. Differences are paired. The 95% interval
resamples faces, because a face appears once with each mask type.
"""

import csv
import sys

import numpy as np

MASKS = ('thin', 'thick')


def read(path):
    with open(path) as f:
        return {r['image']: r for r in csv.DictReader(f)}


def main(methods):
    data = {}  # (method, mask) -> array [face, (psnr, lpips, nfe, seconds)]
    faces = None
    for m in MASKS:
        res = read(f'results_h_{m}.csv')
        faces = faces or sorted(res)
        assert sorted(res) == faces, f'different images in results_h_{m}.csv'
        for k in methods:
            run = f'h_{m}_{k}'
            cost = read(f'log/{run}/budget.csv')
            data[k, m] = np.array([[
                float(res[i][f'{run}_psnr']), float(res[i][f'{run}_lpips']),
                float(cost[i]['nfe']), float(cost[i]['seconds'])] for i in faces])

    print(f"{'masks':<8}{'method':<10}{'PSNR':>8}{'LPIPS':>9}{'NFE':>7}{'sec':>7}")
    for m in MASKS + ('both',):
        for k in methods:
            x = np.concatenate([data[k, q] for q in (MASKS if m == 'both' else (m,))])
            p, l, n, s = x.mean(0)
            print(f'{m:<8}{k:<10}{p:>8.2f}{l:>9.4f}{n:>7.0f}{s:>7.0f}')

    base, rng = methods[0], np.random.default_rng(0)
    pick = rng.integers(0, len(faces), (10000, len(faces)))
    print(f'\nDifference from {base}, both mask types (PSNR: + is better, LPIPS: - is better)')
    for k in methods[1:]:
        d = np.mean([data[k, m] - data[base, m] for m in MASKS], axis=0)
        for j, name, digits in ((0, 'PSNR', 2), (1, 'LPIPS', 4), (2, 'NFE', 0)):
            lo, hi = np.percentile(d[pick, j].mean(1), [2.5, 97.5])
            print(f'{k:<10}{name:<6}{d[:, j].mean():+.{digits}f}  95% [{lo:+.{digits}f}, {hi:+.{digits}f}]')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
