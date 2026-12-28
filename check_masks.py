"""
What will the static rule decide for a set of masks? Runs in seconds, without a
GPU and without looking at any result.

    python check_masks.py h_thin_static h_thick_static
    python check_masks.py h_thin_static h_thick_static --match-nfe 730 --write

--match-nfe finds the threshold that makes the average cost of all these masks
together as close as possible to the target. --write saves it in the configs.
"""

import argparse
import re

import numpy as np

from guided_diffusion.image_datasets import load_data_inpa
from guided_diffusion.mask_budget import (
    choose_r, hole_from_keep_mask, mask_features, schedule_nfe)
from utils import yamlread


def load_masks(conf):
    ds, = conf['data']['eval'].values()
    for batch in load_data_inpa(**ds):
        keep = batch['gt_keep_mask'][0, 0].numpy()
        yield batch['GT_name'][0], mask_features(hole_from_keep_mask(keep))


def best_threshold(values, favor, share):
    """Threshold that gives r_high to `share` of the masks (ties stay together)."""
    v = np.unique(values)
    cuts = np.concatenate([[v[0] - 1], (v[:-1] + v[1:]) / 2, [v[-1] + 1]])
    got = [np.mean(values > c if favor == 'high' else values < c) for c in cuts]
    return float(cuts[np.argmin(np.abs(np.array(got) - share))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('confs', nargs='+')
    ap.add_argument('--match-nfe', type=float)
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    if args.write and args.match_nfe is None:
        ap.error('--write needs --match-nfe')

    confs = {c: yamlread(f'confs/{c}.yml') for c in args.confs}
    policy = dict(next(iter(confs.values()))['static_budget'])
    if any(c['static_budget'] != policy for c in confs.values()):
        ap.error('all configs must have the same static_budget')
    sched = next(iter(confs.values()))['schedule_jump_params']
    cost = {r: schedule_nfe({**sched, 'jump_n_sample': r})
            for r in (policy['r_low'], policy['r_high'])}

    rows = [(c, name, f) for c, conf in confs.items() for name, f in load_masks(conf)]
    if args.match_nfe is not None:
        lo, hi = cost[policy['r_low']], cost[policy['r_high']]
        if not lo <= args.match_nfe <= hi:
            ap.error(f'target must be between {lo} and {hi}')
        values = np.array([f[policy['feature']] for _, _, f in rows], dtype=float)
        policy['threshold'] = best_threshold(
            values, policy['favor'], (args.match_nfe - lo) / (hi - lo))

    nfes = []
    print(f"{'config':<18}{'image':<14}{'border':>7}{'area%':>7}{'max_dist':>9}{'r':>4}{'NFE':>6}")
    for c, name, f in rows:
        r = choose_r(f, policy)
        nfes.append(cost[r])
        print(f"{c:<18}{name:<14}{f['border']:>7}{f['area']:>7.1f}{f['max_dist']:>9.1f}{r:>4}{cost[r]:>6}")
    print(f"\n{policy['feature']} threshold = {policy['threshold']}")
    print(f'average NFE = {np.mean(nfes):.0f} over {len(nfes)} masks')

    if args.write:
        for c in confs:
            path = f'confs/{c}.yml'
            with open(path) as fh:
                text = fh.read()
            text, n = re.subn(r'(?m)^  threshold: .*$', f"  threshold: {policy['threshold']}", text)
            assert n == 1, path
            with open(path, 'w') as fh:
                fh.write(text)
            print('updated', path)


if __name__ == '__main__':
    main()
