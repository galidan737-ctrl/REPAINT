
import csv

import numpy as np

from PIL import Image

from scipy import ndimage



groups = [('thin', 'v_thin_r1', 'v_thin_r5'), ('thick', 'v_thick_r1', 'v_thick_r5')]

rows = []

for m, lo, hi in groups:

    with open(f'results_v_{m}.csv') as f:

        for r in csv.DictReader(f):

            name = r['image']

            keep = np.array(Image.open(f'log/{lo}/gt_keep_mask/{name}').convert('L'))

            hole = keep < 128

            border = hole & ndimage.binary_dilation(~hole)

            dist = ndimage.distance_transform_edt(hole)

            labels, ncomp = ndimage.label(hole)

            rows.append({

                'mask': m, 'image': name,

                'area': round(hole.mean() * 100, 1),

                'border': int(border.sum()),

                'border_ratio': round(border.sum() / max(int(hole.sum()), 1), 3),

                'max_dist': round(float(dist.max()), 1),

                'mean_dist': round(float(dist[hole].mean()) if hole.any() else 0.0, 2),

                'components': ncomp,

                'psnr_gain': round(float(r[f'{hi}_psnr']) - float(r[f'{lo}_psnr']), 2),

                'lpips_gain': round(float(r[f'{lo}_lpips']) - float(r[f'{hi}_lpips']), 4),

            })



with open('features_v.csv', 'w', newline='') as f:

    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

    w.writeheader()

    w.writerows(rows)



print('SUMMARY PER MASK TYPE (gain from r=1 to r=5)')

for m, lo, hi in groups:

    sub = [r for r in rows if r['mask'] == m]

    pg = np.array([r['psnr_gain'] for r in sub])

    lg = np.array([r['lpips_gain'] for r in sub])

    print(f'{m:>6}: n={len(sub)}  PSNR gain mean={pg.mean():+.2f} std={pg.std():.2f} improved={np.mean(pg > 0)*100:.0f}%   LPIPS gain mean={lg.mean():+.4f} improved={np.mean(lg > 0)*100:.0f}%')



def spearman(a, b):

    ra = np.argsort(np.argsort(a))

    rb = np.argsort(np.argsort(b))

    return np.corrcoef(ra, rb)[0, 1]



feats = ['area', 'border', 'border_ratio', 'max_dist', 'mean_dist', 'components']

for title, subset in [('ALL 60', rows), ('THIN ONLY 30', [r for r in rows if r['mask'] == 'thin']), ('THICK ONLY 30', [r for r in rows if r['mask'] == 'thick'])]:

    print()

    print(f'CORRELATION WITH GAIN (Spearman), {title}')

    pg = np.array([r['psnr_gain'] for r in subset])

    lg = np.array([r['lpips_gain'] for r in subset])

    for ft in feats:

        x = np.array([r[ft] for r in subset], dtype=float)

        if x.std() == 0:

            print(f'{ft:>14}:  constant')

            continue

        print(f'{ft:>14}:  vs PSNR gain {spearman(x, pg):+.2f}   vs LPIPS gain {spearman(x, lg):+.2f}')

