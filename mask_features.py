
import csv

import numpy as np

from PIL import Image

from scipy import ndimage



rows = []

for m in ['thin', 'thick', 'ex64']:

    with open(f'results_{m}.csv') as f:

        for r in csv.DictReader(f):

            name = r['image']

            keep = np.array(Image.open(f'log/{m}_r1/gt_keep_mask/{name}').convert('L'))

            hole = keep < 128

            known = ~hole

            area = hole.mean() * 100

            border = hole & ndimage.binary_dilation(known)

            border_px = int(border.sum())

            ratio = border_px / max(int(hole.sum()), 1)

            dist = ndimage.distance_transform_edt(hole)

            max_d = float(dist.max())

            mean_d = float(dist[hole].mean()) if hole.any() else 0.0

            labels, ncomp = ndimage.label(hole)

            psnr_gain = float(r[f'{m}_r10_psnr']) - float(r[f'{m}_r1_psnr'])

            lpips_gain = float(r[f'{m}_r1_lpips']) - float(r[f'{m}_r10_lpips'])

            rows.append({

                'mask': m, 'image': name,

                'area': round(area, 1), 'border': border_px,

                'border_ratio': round(ratio, 3),

                'max_dist': round(max_d, 1), 'mean_dist': round(mean_d, 2),

                'components': ncomp,

                'psnr_gain': round(psnr_gain, 2), 'lpips_gain': round(lpips_gain, 4),

            })



with open('features.csv', 'w', newline='') as f:

    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

    w.writeheader()

    w.writerows(rows)



cols = list(rows[0].keys())

print('  '.join(f'{c:>12}' for c in cols))

for r in rows:

    print('  '.join(f'{str(r[c]):>12}' for c in cols))



def spearman(a, b):

    ra = np.argsort(np.argsort(a))

    rb = np.argsort(np.argsort(b))

    return np.corrcoef(ra, rb)[0, 1]



feats = ['area', 'border', 'border_ratio', 'max_dist', 'mean_dist', 'components']

for title, subset in [('ALL 24 MASKS', rows), ('THIN + THICK ONLY (16)', [r for r in rows if r['mask'] != 'ex64'])]:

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

