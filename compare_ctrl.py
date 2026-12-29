"""Controller (version 3) vs fixed r=3 on images 30-99, paired by image.
Needs results_ctrl_{h,t}_{thin,thick}.csv (eval2.py on the controller runs)
and Lee's results_h_*.csv / results_t_*.csv (r=3 columns)."""
import csv
import numpy as np


def read(path):
    with open(path) as f:
        return {r['image']: r for r in csv.DictReader(f)}


rows = []
for g in ('h', 't'):
    for m in ('thin', 'thick'):
        base, ctrl = read(f'results_{g}_{m}.csv'), read(f'results_ctrl_{g}_{m}.csv')
        for img in sorted(set(base) & set(ctrl)):
            rows.append((g, m,
                         float(base[img][f'{g}_{m}_r3_lpips']), float(ctrl[img][f'{g}_{m}_ctrl_lpips']),
                         float(base[img][f'{g}_{m}_r3_psnr']), float(ctrl[img][f'{g}_{m}_ctrl_psnr'])))
rng = np.random.default_rng(0)
print(f"{'group':<14}{'n':>4}{'LPIPS r3':>10}{'ctrl':>8}{'diff':>9}{'95% CI':>20}{'better':>8}{'PSNR r3':>9}{'ctrl':>7}{'diff':>7}")
for name, keep in (('30-59 thin', lambda r: r[0] == 'h' and r[1] == 'thin'), ('30-59 thick', lambda r: r[0] == 'h' and r[1] == 'thick'),
                   ('60-99 thin', lambda r: r[0] == 't' and r[1] == 'thin'), ('60-99 thick', lambda r: r[0] == 't' and r[1] == 'thick'),
                   ('all thin', lambda r: r[1] == 'thin'), ('all thick', lambda r: r[1] == 'thick'), ('ALL', lambda r: True)):
    x = np.array([r[2:] for r in rows if keep(r)])
    if not len(x):
        continue
    d = x[:, 1] - x[:, 0]
    lo, hi = np.percentile(d[rng.integers(0, len(d), (20000, len(d)))].mean(1), [2.5, 97.5])
    print(f"{name:<14}{len(x):>4}{x[:, 0].mean():>10.4f}{x[:, 1].mean():>8.4f}{d.mean():>+9.4f}   [{lo:+.4f},{hi:+.4f}]"
          f"{(d < 0).mean() * 100:>7.0f}%{x[:, 2].mean():>9.2f}{x[:, 3].mean():>7.2f}{(x[:, 3] - x[:, 2]).mean():>+7.2f}")
print('LPIPS diff < 0 means the controller is better.')
