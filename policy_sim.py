
import csv

import numpy as np



COST = {1: 250, 5: 2170}



rows = []

with open('features_v.csv') as f:

    for r in csv.DictReader(f):

        rows.append(r)



for m in ['thin', 'thick']:

    with open(f'results_v_{m}.csv') as f:

        res = {r['image']: r for r in csv.DictReader(f)}

    for r in rows:

        if r['mask'] == m:

            x = res[r['image']]

            r['p1'] = float(x[f'v_{m}_r1_psnr']); r['p5'] = float(x[f'v_{m}_r5_psnr'])

            r['l1'] = float(x[f'v_{m}_r1_lpips']); r['l5'] = float(x[f'v_{m}_r5_lpips'])



n = len(rows)

p1 = np.array([r['p1'] for r in rows]); p5 = np.array([r['p5'] for r in rows])

l1 = np.array([r['l1'] for r in rows]); l5 = np.array([r['l5'] for r in rows])



def score(order, k):

    chosen = np.zeros(n, bool)

    chosen[order[:k]] = True

    psnr = np.where(chosen, p5, p1).mean()

    lp = np.where(chosen, l5, l1).mean()

    cost = (COST[5] * k + COST[1] * (n - k)) / n

    return psnr, lp, cost



feat = lambda name: np.array([float(r[name]) for r in rows])

policies = {

    'max_dist (small first)': np.argsort(feat('max_dist')),

    'mean_dist (small first)': np.argsort(feat('mean_dist')),

    'border_ratio (high first)': np.argsort(-feat('border_ratio')),

    'area (large first)': np.argsort(-feat('area')),

    'ORACLE psnr': np.argsort(-(p5 - p1)),

    'ORACLE lpips': np.argsort(-(l1 - l5)),

}



rng = np.random.default_rng(0)

fracs = [0, 0.25, 0.5, 0.75, 1.0]

print(f"{'policy':<28}" + ''.join(f'   {int(fr*100):>3}% r=5 (PSNR / LPIPS)' for fr in fracs))

for name, order in policies.items():

    line = f'{name:<28}'

    for fr in fracs:

        p, l, c = score(order, int(round(fr * n)))

        line += f'      {p:6.2f} / {l:.4f}      '

    print(line)

line = f"{'RANDOM (mean of 2000)':<28}"

for fr in fracs:

    k = int(round(fr * n))

    vals = np.array([score(rng.permutation(n), k)[:2] for _ in range(2000)])

    line += f'      {vals[:,0].mean():6.2f} / {vals[:,1].mean():.4f}      '

print(line)

print()

print('average cost (network evaluations per image):', '  '.join(f'{int(fr*100)}%={score(np.arange(n), int(round(fr*n)))[2]:.0f}' for fr in fracs))

