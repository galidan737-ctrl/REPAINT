"""
Final test of the improved static rule on images 60-99 (runs t_*).

The rule uses the mask only and was fixed before these images were run:
  * thick masks: r = 3.
  * masks made of thin strokes (hole pixels per border pixel < 10) are ranked
    by missing area. Smallest third: r = 2, largest third: r = 4, rest: r = 3.
As many masks go down as go up, so the average cost is exactly that of r = 3.

Every image has a fixed seed, so running the rule would give exactly the images
of the fixed-r runs. The rule therefore needs no run of its own.

Needs results_t_thin.csv and results_t_thick.csv (from eval2.py). Then:
    python final_test.py
"""

import csv

import numpy as np

MASKS = ('thin', 'thick')
PIXELS = 256 * 256
THIN_STROKE = 10
RS = (2, 3, 4)


def read(path):
    with open(path) as f:
        return {row['image']: row for row in csv.DictReader(f)}


def choose_r(area, border):
    """area in percent and border in pixels, one value per mask."""
    r = np.full(len(area), 3)
    thin = np.where(area / 100 * PIXELS / border < THIN_STROKE)[0]
    order = thin[np.argsort(area[thin], kind='stable')]
    third = len(order) // 3
    r[order[:third]] = 2
    r[order[len(order) - third:]] = 4
    return r


def main():
    values = {r: [] for r in RS}   # rows of (LPIPS, PSNR, NFE), thin then thick
    area, border, faces = [], [], None
    for m in MASKS:
        res = read(f'results_t_{m}.csv')
        faces = faces or sorted(res)
        assert sorted(res) == faces, 'thin and thick must have the same images'
        for r in RS:
            run = f't_{m}_r{r}'
            cost = read(f'log/{run}/budget.csv')
            values[r] += [[float(res[i][f'{run}_lpips']), float(res[i][f'{run}_psnr']),
                           float(cost[i]['nfe'])] for i in faces]
        area += [float(cost[i]['area']) for i in faces]
        border += [float(cost[i]['border']) for i in faces]
    values = {r: np.array(v) for r, v in values.items()}
    picked = choose_r(np.array(area), np.array(border))
    values['rule'] = np.array([values[r][i] for i, r in enumerate(picked)])

    n = len(faces)
    print(f'{n} faces, each with a thin and a thick mask')
    for r in RS:
        print(f'rule gives r={r}: {np.sum(picked[:n] == r)} thin, {np.sum(picked[n:] == r)} thick')

    print(f"\n{'masks':<8}{'method':<8}{'LPIPS':>8}{'PSNR':>8}{'NFE':>7}")
    for m, part in (('thin', slice(0, n)), ('thick', slice(n, None)), ('both', slice(None))):
        for k, v in values.items():
            name = k if k == 'rule' else f'r={k}'
            print(f'{m:<8}{name:<8}{v[part, 0].mean():>8.4f}{v[part, 1].mean():>8.2f}{v[part, 2].mean():>7.0f}')

    pick = np.random.default_rng(0).integers(0, n, (10000, n))
    print('\nDifference from r=3, both mask types (LPIPS: - is better, PSNR: + is better)')
    for k in ('rule', 2, 4):
        d = (values[k] - values[3]).reshape(2, n, 3).mean(0)
        name = k if k == 'rule' else f'r={k}'
        for j, metric, digits in ((0, 'LPIPS', 4), (1, 'PSNR', 2)):
            lo, hi = np.percentile(d[pick, j].mean(1), [2.5, 97.5])
            print(f'{name:<6}{metric:<6}{d[:, j].mean():+.{digits}f}  95% [{lo:+.{digits}f}, {hi:+.{digits}f}]')


if __name__ == '__main__':
    main()
