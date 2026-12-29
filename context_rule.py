"""
Offline simulation: does the image content around the hole predict who gains from
more resampling, and can a content-based budget beat fixed r=3 at the same average
cost (730 network evaluations)? Uses the per-image results of the earlier runs.
No GPU and no new sampling. From the repo root, with data/ in place:

    python context_rule.py

Writes results_context.csv (one row per image and mask).
"""
import csv
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr

MASKS = 'data/datasets/gt_keep_masks'   # thin/ and thick/
IMAGES = 'data/datasets/gts/c256'       # 000000.png to 000099.png
S = 128
KINDS = ('thin', 'thick')
rng = np.random.default_rng(0)

def table(p):
    with open(p) as f:
        return {r['image']: r for r in csv.DictReader(f)}

def hole_mask(kind, i):
    m = np.array(Image.open(f'{MASKS}/{kind}/{i:06d}.png').convert('L')) < 128
    return m, m.reshape(S, 2, S, 2).any((1, 3))

def picture(i):
    im = Image.open(f'{IMAGES}/{i:06d}.png').convert('RGB').resize((S, S))
    return np.asarray(im, float)

def context(rgb, hole):
    """Only known pixels are used: a derivative that touches the hole is ignored."""
    g = rgb @ [.299, .587, .114]
    dist = ndimage.distance_transform_edt(~hole)
    gx, gy = ndimage.sobel(g, 1) / 8, ndimage.sobel(g, 0) / 8
    grad = np.hypot(gx, gy)
    hf = np.abs(g - ndimage.gaussian_filter(g, 1.0, truncate=2))
    out = {}
    for w in (6, 16):
        band = (dist > 2) & (dist <= w + 5)   # resizing blurs hole pixels up to 2 px out
        inner = band & (dist > 4.9)           # plus the reach of a 5x5 filter
        v = g[band]
        h = np.histogram(v, 32, (0, 256))[0] / len(v)
        out[f'gradient_{w}'] = grad[inner].mean()
        out[f'edges_{w}'] = (grad[inner] > 10).mean()
        out[f'highfreq_{w}'] = hf[inner].mean()
        out[f'entropy_{w}'] = -(h[h > 0] * np.log2(h[h > 0])).sum()
        out[f'contrast_{w}'] = v.std()
    return out

SETS = {'0-29': (range(0, 30), (1, 3, 5)), '30-59': (range(30, 60), (1, 3, 5)),
        '60-99': (range(60, 100), (2, 3, 4))}

def load(name):
    idx, rs = SETS[name]
    L, F, kind = {r: [] for r in rs}, [], []
    extra = []
    for k in KINDS:
        if name == '0-29':
            a, b, c = table(f'results_v_{k}.csv'), table(f'results_log3_{k}.csv'), table(f'results_log_{k}.csv')
            col = {1: (a, f'v_{k}_r1'), 3: (b, f'v_{k}_r3_log'), 5: (a, f'v_{k}_r5')}
        else:
            p = 'h' if name == '30-59' else 't'
            a = table(f'results_{p}_{k}.csv')
            col = {r: (a, f'{p}_{k}_r{r}') for r in rs}
        for i in idx:
            n = f'{i:06d}.png'
            full, hole = hole_mask(k, i)
            t, _ = next(iter(col.values()))
            assert abs(full.mean() * 100 - float(t[n]['hole_percent'])) < .11, (k, n)
            for r in rs:
                L[r].append(float(col[r][0][n][col[r][1] + '_lpips']))
            if name == '0-29':
                extra.append(float(c[n][f'v_{k}_r5_log_lpips']))
            F.append(context(picture(i), hole))
            kind.append(k)
    L = {r: np.array(v) for r, v in L.items()}
    F = {f: np.array([x[f] for x in F]) for f in F[0]}
    return L, F, np.array(kind), np.array(extra)

def ci(d):
    """Mean difference; bootstrap over faces (each has a thin and a thick mask)."""
    d = d.reshape(2, -1).mean(0)
    b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return f'{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]'

def oracle(L):
    """Best choice per image with average r = 3 exactly (dynamic programming)."""
    rs = sorted(L); n = len(L[3]); best = {0: 0.}
    for j in range(n):
        new = {}
        for s, v in best.items():
            for r in rs:
                x = v + L[r][j]; q = s + r - 3
                if x < new.get(q, 9e9): new[q] = x
        best = new
    return best[0] / n

def rules(F):
    return [(f, sg, sh, sc, st) for f in F for sg in (1, -1) for sh in (.2, .33, .5) for sc in ('all', 'within') for st in ('strong', 'mild')]

def pick(F, kind, rule, lo, hi):
    """Share sh with the highest score goes up to hi, an equal share down to lo."""
    f, sg, sh, sc, _ = rule
    r = np.full(len(kind), 3)
    for g in ([np.ones(len(kind), bool)] if sc == 'all' else [kind == k for k in KINDS]):
        j = np.where(g)[0]; o = j[np.argsort(sg * F[f][j], kind='stable')]
        m = int(round(sh * len(j) - 1e-9))
        r[o[:m]] = lo; r[o[len(o) - m:]] = hi
    return r

def apply(L, r):
    return np.array([L[x][j] for j, x in enumerate(r)])

data = {n: load(n) for n in SETS}
print('CEILING (in-hole LPIPS, lower is better, average cost 730)')
for n, (L, *_ , extra) in data.items():
    lo, hi = min(L), max(L); N = len(L[3])
    o = np.argsort(L[hi] - L[lo]); two = (L[hi][o[:N // 2]].sum() + L[lo][o[N // 2:]].sum()) / N
    print(f'{n}: ' + '  '.join(f'r={r} {L[r].mean():.4f}' for r in L)
          + f'  random {lo}/{hi} {(L[lo] + L[hi]).mean() / 2:.4f}  perfect {lo}/{hi} {two:.4f}  perfect {lo}/3/{hi} {oracle(L):.4f}')

L, F, kind, r5b = data['0-29']
print('\nNOISE, images 0-29: r=5 was run twice with different random noise')
for k in KINDS:
    m = kind == k
    print(f'  {k}: Spearman of the gain in run A and run B {spearmanr((L[1] - L[5])[m], (L[1] - r5b)[m])[0]:+.2f}'
          f' | mean |r5 A - r5 B| {np.abs(L[5] - r5b)[m].mean():.4f}, mean gain {(L[1] - L[5])[m].mean():.4f}')

print('\nCORRELATION of context with the LPIPS gain (Spearman, p)')
for n, (L, F, kind, extra) in data.items():
    lo, hi = min(L), max(L)
    gain = L[lo] - ((L[5] + extra) / 2 if len(extra) else L[hi])
    print(f'{n}, r={lo} to r={hi}')
    for f in F:
        print(f'  {f:<13}' + ''.join('  %s %+.2f p=%.2f' % ((k,) + tuple(spearmanr(F[f][kind == k], gain[kind == k]))) for k in KINDS))

L, F, kind, _ = data['0-29']
R = rules(F)
def score(L, F, kind, rule):
    # strong = r 1/3/5, mild = r 2/3/4. Images 0-59 have no r=2 or r=4 runs, so these
    # are interpolated with Li's factor 0.74; images 60-99 have only the mild runs.
    L = dict(L)
    if 1 in L:
        L[2], L[4] = L[1] - .74 * (L[1] - L[3]), L[3] - .74 * (L[3] - L[5])
    lo, hi = (1, 5) if rule[4] == 'strong' else (2, 4)
    return apply(L, pick(F, kind, rule, lo, hi)) - L[3]
tr = sorted((score(L, F, kind, q).mean(), i) for i, q in enumerate(R))
print(f'\nRULES: {len(R)} tried on images 0-29, {sum(d < 0 for d, _ in tr)} better than r=3 there. Best three:')
for st in ('strong', 'mild'):
    t = [(d, i) for d, i in tr if R[i][4] == st]
    print(f'  {st}: {sum(d < 0 for d, _ in t)} of {len(t)} better')
    for d, i in t[:3]: print(f'    {ci(score(L, F, kind, R[i]))} {R[i]}')

# within 0-29: choose the rule on some faces, test on the others
diffs = []
for rep in range(200):
    p = rng.permutation(30); A, B = p[:15], p[15:]
    for a, b in ((A, B), (B, A)):
        a2, b2 = np.r_[a, a + 30], np.r_[b, b + 30]
        sub = lambda j: ({r: v[j] for r, v in L.items()}, {f: v[j] for f, v in F.items()}, kind[j])
        best = min(R, key=lambda q: score(*sub(a2), q).mean())
        diffs.append(score(*sub(b2), best).mean())
print(f'  Split 0-29 in half, 200 times: chosen rule on the unseen half is {np.mean(diffs):+.4f} vs r=3, better in {np.mean(np.array(diffs) < 0) * 100:.0f}% of splits')

print('\nTEST of the rule chosen on 0-29, minus r=3 (negative = better)')
for n, sts in (('30-59', ('strong', 'mild')), ('60-99', ('mild',))):
    L2, F2, k2, _ = data[n]
    R = [q for q in rules(F2) if q[4] in sts]
    best = min(R, key=lambda q: score(L, F, kind, q).mean())
    print(f'  {best}')
    allr = [score(L2, F2, k2, q).mean() for q in R]
    print(f'  {n}: {ci(score(L2, F2, k2, best))} | any of the {len(R)} rules, best {min(allr):+.4f}, share better than r=3 {np.mean(np.array(allr) < 0) * 100:.0f}%')

# one row per image and mask. rule_r: the budget the mild rule chosen on 0-29 gives
with open('results_context.csv', 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['set', 'mask', 'image', *F, *(f'lpips_r{r}' for r in range(1, 6)), 'rule_r'])
    for n, (idx, _) in SETS.items():
        L2, F2, k2, _ = data[n]
        r = pick(F2, k2, best, 2, 4)
        for j in range(len(k2)):
            w.writerow([n, k2[j], f'{idx[j % len(idx)]:06d}.png', *(f'{F2[q][j]:.4f}' for q in F2),
                        *(L2[x][j] if x in L2 else '' for x in range(1, 6)), r[j]])
print('\nsaved results_context.csv')
