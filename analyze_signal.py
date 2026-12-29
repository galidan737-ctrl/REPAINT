import csv, glob, os
import numpy as np
from scipy.stats import spearmanr
MASKS = ('thin', 'thick')
def read(path):
    with open(path) as f:
        return {row['image']: row for row in csv.DictReader(f)}
def signal_features(path):
    visits = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            visits.setdefault(int(row['t']), []).append(float(row['d']))
    rounds = {t: v[1:] for t, v in visits.items() if len(v) > 1}
    first = {t: v[0] for t, v in visits.items()}
    r1 = lambda ts: np.mean([rounds[t][0] for t in ts])
    return {
        'first_early': np.mean([first[t] for t in first if t >= 150]),
        'round1_early': r1([t for t in rounds if t >= 150]),
        'round1_mid': r1([t for t in rounds if 80 <= t < 150]),
        'round1_late': r1([t for t in rounds if t < 80]),
        'round1_all': r1(list(rounds)),
        'decay': np.mean([rounds[t][-1] / max(rounds[t][0], 1e-8) for t in rounds]),
    }, rounds
rows, curves = [], {m: [] for m in MASKS}
for m in MASKS:
    base = read(f'results_v_{m}.csv')
    new = read(f'results_log_{m}.csv')
    for path in sorted(glob.glob(f'log/v_{m}_r5_log/signal/*.csv')):
        img = os.path.splitext(os.path.basename(path))[0] + '.png'
        if img not in base or img not in new:
            continue
        f, rounds = signal_features(path)
        curves[m].append(np.mean([rounds[t] for t in rounds], axis=0))
        f.update(mask=m, image=img,
                 gain_lpips=float(base[img][f'v_{m}_r1_lpips']) - float(new[img][f'v_{m}_r5_log_lpips']),
                 gain_psnr=float(new[img][f'v_{m}_r5_log_psnr']) - float(base[img][f'v_{m}_r1_psnr']))
        rows.append(f)
feats = [k for k in rows[0] if k not in ('mask', 'image', 'gain_lpips', 'gain_psnr')]
with open('signal_features.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('Average change inside the hole after resampling rounds 1..4')
for m in MASKS:
    c = np.mean(curves[m], axis=0)
    print(f'  {m:<6}' + '  '.join(f'{x:.4f}' for x in c) + f'   (last/first = {c[-1] / c[0]:.2f})')
print('\nSpearman correlation with the gain from r=1 to r=5')
print(f"{'feature':<14}" + ''.join(f'{g + "/" + m:>18}' for m in MASKS + ('both',) for g in ('LPIPS', 'PSNR')))
for k in feats:
    line = f'{k:<14}'
    for m in MASKS + ('both',):
        sub = [r for r in rows if m == 'both' or r['mask'] == m]
        for g in ('gain_lpips', 'gain_psnr'):
            rho, p = spearmanr([r[k] for r in sub], [r[g] for r in sub])
            line += f'{rho:+.2f} p={p:.2f}'.rjust(18)
    print(line)
print(f'\n{len(rows)} masks. Saved to signal_features.csv')
