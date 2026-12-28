"""
Simulate mask rules on images 30-59 from the fixed-r runs of experiment 5.
Runs in seconds, without a GPU:
    python simulate_rules.py

Part 1: the rules of experiment 4, half of the masks at r=1 and half at r=5,
next to a random choice, a perfect choice and fixed r=3.
Part 2: 48 rules that cost the same as r=3 on average. A share of the masks goes
down, an equal share goes up, the rest stay at r=3. r=2 and r=4 were not run on
these images, so they are estimated between their neighbours.

Every image has a fixed seed, so a rule gives exactly the fixed-r images.
"""

import csv

import numpy as np

PIXELS = 256 * 256
STEP = 0.74  # assumed part of the r=1 to r=3 (or r=3 to r=5) change reached halfway


def read(path):
    with open(path) as f:
        return {row['image']: row for row in csv.DictReader(f)}


def load():
    lpips, psnr = ({r: [] for r in (1, 3, 5)} for _ in range(2))
    area, border, max_dist = [], [], []
    for m in ('thin', 'thick'):
        res = read(f'results_h_{m}.csv')
        shape = read(f'log/h_{m}_r3/budget.csv')
        for i in sorted(res):
            for r in (1, 3, 5):
                lpips[r].append(float(res[i][f'h_{m}_r{r}_lpips']))
                psnr[r].append(float(res[i][f'h_{m}_r{r}_psnr']))
            area.append(float(shape[i]['area']))
            border.append(float(shape[i]['border']))
            max_dist.append(float(shape[i]['max_dist']))
    lpips = {r: np.array(v) for r, v in lpips.items()}
    psnr = {r: np.array(v) for r, v in psnr.items()}
    area, border = np.array(area), np.array(border)
    features = {'area': area, 'border': border, 'max_dist': np.array(max_dist),
                'thickness': area / 100 * PIXELS / border}
    return lpips, psnr, features


def half_and_half(lpips, psnr, features):
    n = len(lpips[1])

    def show(name, score):  # the masks with the highest score get r=5
        up = np.argsort(-score, kind='stable')[:n // 2]
        l, p = lpips[1].copy(), psnr[1].copy()
        l[up], p[up] = lpips[5][up], psnr[5][up]
        print(f'{name:<28}{l.mean():>8.4f}{p.mean():>8.2f}')

    print(f"{'who gets r=5':<28}{'LPIPS':>8}{'PSNR':>8}")
    print(f"{'random':<28}{(lpips[1] + lpips[5]).mean() / 2:>8.4f}"
          f"{(psnr[1] + psnr[5]).mean() / 2:>8.2f}")
    show('small max distance first', -features['max_dist'])
    show('large area first', features['area'])
    show('perfect choice by LPIPS', lpips[1] - lpips[5])
    show('perfect choice by PSNR', psnr[5] - psnr[1])
    print(f"{'fixed r=3 for all':<28}{lpips[3].mean():>8.4f}{psnr[3].mean():>8.2f}")


def equal_cost_rules(lpips, features):
    l = dict(lpips)
    l[2] = l[1] - (l[1] - l[3]) * STEP
    l[4] = l[3] - (l[3] - l[5]) * STEP
    n, rows = len(l[1]), []
    for name, value in features.items():
        for sign, side in ((1, 'high'), (-1, 'low')):
            order = np.argsort(sign * value, kind='stable')
            for low, high in ((1, 5), (2, 4)):
                for share in (0.2, 0.33, 0.5):
                    k = round(share * n)
                    down, up = order[:k], order[-k:]
                    diff = ((l[low] - l[3])[down].sum() + (l[high] - l[3])[up].sum()) / n
                    rows.append((diff, f'{name} {side} gets r={high}, other side r={low}, share {share}'))
    rows.sort()
    print(f'\n{len(rows)} rules, {sum(d < 0 for d, _ in rows)} better than r=3 on LPIPS. The best five:')
    for d, name in rows[:5]:
        print(f'{d:+.4f}  {name}')


if __name__ == '__main__':
    data = load()
    half_and_half(*data)
    equal_cost_rules(data[0], data[2])
