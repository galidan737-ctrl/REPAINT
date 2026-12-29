import csv, glob, os
import numpy as np
def read(p):
    with open(p) as f:
        return {r['image']: r for r in csv.DictReader(f)}
print('mask,image,l3,p3,mid1,mid,late1,late')
for m in ('thin', 'thick'):
    res = read(f'results_log3_{m}.csv')
    for path in sorted(glob.glob(f'log/v_{m}_r3_log/signal/*.csv')):
        img = os.path.splitext(os.path.basename(path))[0] + '.png'
        v = {}
        for row in csv.DictReader(open(path)):
            v.setdefault(int(row['t']), []).append(float(row['d']))
        R = {t: x[1:] for t, x in v.items() if len(x) > 1}
        mid = [t for t in R if 80 <= t < 150]; late = [t for t in R if t < 80]
        f = lambda ts, k: np.mean([R[t][0] for t in ts]) if k else np.mean([np.mean(R[t]) for t in ts])
        r = res[img]
        print(f"{m},{img[:-4]},{float(r[f'v_{m}_r3_log_lpips']):.4f},{float(r[f'v_{m}_r3_log_psnr']):.2f},"
              f"{f(mid,1):.4f},{f(mid,0):.4f},{f(late,1):.4f},{f(late,0):.4f}")
