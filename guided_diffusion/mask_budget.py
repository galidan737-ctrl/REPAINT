"""
Static, mask-based budget: choose the resampling count r of one image before
sampling, from the shape of its mask only.

Rule: r = r_high if the feature is on the favoured side of the threshold,
otherwise r = r_low. The features are defined exactly as in features_v.py.
"""

import numpy as np
from scipy import ndimage

from .scheduler import get_schedule_jump

FEATURES = ('border', 'area', 'max_dist')


def hole_from_keep_mask(keep):
    """keep: [H, W] array in [0, 1], 1 = known pixel. Returns True inside the hole."""
    return np.rint(np.asarray(keep) * 255) < 128


def mask_features(hole):
    if not hole.any():
        return {'border': 0, 'area': 0.0, 'max_dist': 0.0}
    border = hole & ndimage.binary_dilation(~hole)
    return {
        'border': int(border.sum()),            # hole pixels that touch the known region
        'area': float(hole.mean() * 100),       # percent of the image
        'max_dist': float(ndimage.distance_transform_edt(hole).max()),
    }


def choose_r(features, policy):
    name, side = policy['feature'], policy['favor']
    if name not in FEATURES:
        raise ValueError(f'unknown feature {name}, expected one of {FEATURES}')
    if side not in ('high', 'low'):
        raise ValueError(f"favor must be 'high' or 'low', got {side}")
    value, threshold = features[name], policy['threshold']
    favoured = value > threshold if side == 'high' else value < threshold
    return int(policy['r_high'] if favoured else policy['r_low'])


def schedule_nfe(schedule_jump_params):
    """Network evaluations of a schedule: only steps down in t call the network."""
    times = get_schedule_jump(**schedule_jump_params)
    return sum(cur < last for last, cur in zip(times[:-1], times[1:]))
