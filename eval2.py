
import sys, glob, os, csv

import numpy as np

import torch

import lpips

from PIL import Image



runs = sys.argv[1:]

loss_fn = lpips.LPIPS(net='alex', spatial=True)



def load(path):

    return np.array(Image.open(path).convert('RGB')).astype(np.float64)



def to_tensor(img):

    return torch.tensor(img).permute(2, 0, 1)[None].float() / 127.5 - 1



names = sorted(os.listdir(f'log/{runs[0]}/inpainted'))

rows = []



for name in names:

    gt = load(f'log/{runs[0]}/gt/{name}')

    keep = np.array(Image.open(f'log/{runs[0]}/gt_keep_mask/{name}').convert('L'))

    hole = keep < 128

    area = hole.mean() * 100

    row = {'image': name, 'hole_percent': round(area, 1)}

    for run in runs:

        out = load(f'log/{run}/inpainted/{name}')

        mse = ((out - gt) ** 2)[hole].mean()

        psnr = 10 * np.log10(255.0 ** 2 / mse)

        with torch.no_grad():

            lp_map = loss_fn(to_tensor(out), to_tensor(gt))[0, 0].numpy()

        lp = lp_map[hole].mean()

        row[f'{run}_psnr'] = round(psnr, 2)

        row[f'{run}_lpips'] = round(float(lp), 4)

    rows.append(row)



with open('results.csv', 'w', newline='') as f:

    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

    writer.writeheader()

    writer.writerows(rows)



print('PER IMAGE (metrics inside the hole only)')

header = 'image        hole%  ' + '  '.join(f'{r}_psnr {r}_lpips' for r in runs)

print(header)

for row in rows:

    vals = '  '.join(f"{row[f'{r}_psnr']:>10} {row[f'{r}_lpips']:>11}" for r in runs)

    print(f"{row['image']}  {row['hole_percent']:>5}  {vals}")



print()

print('MEAN')

for r in runs:

    p = np.mean([row[f'{r}_psnr'] for row in rows])

    l = np.mean([row[f'{r}_lpips'] for row in rows])

    print(f'{r}: PSNR_hole={p:.2f}  LPIPS_hole={l:.4f}')



print()

print('GAIN FROM FIRST TO LAST BUDGET (per image)')

for row in rows:

    dp = row[f'{runs[-1]}_psnr'] - row[f'{runs[0]}_psnr']

    dl = row[f'{runs[0]}_lpips'] - row[f'{runs[-1]}_lpips']

    print(f"{row['image']}  hole={row['hole_percent']}%  PSNR gain={dp:+.2f}  LPIPS gain={dl:+.4f}")

