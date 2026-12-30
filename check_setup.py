"""Is everything ready for the saving experiment? No GPU needed, about a minute.

    bash jobs/short.sh check_setup.py
"""
import csv
import importlib
import os

bad = 0


def report(ok, text):
    global bad
    bad += not ok
    print(('OK    ' if ok else 'ERROR ') + text)


for lib in ('torch', 'numpy', 'scipy', 'yaml', 'PIL', 'tqdm', 'blobfile', 'lpips'):
    try:
        importlib.import_module(lib)
        report(True, f'library {lib}')
    except Exception as e:
        report(False, f'library {lib}: {e}')

import numpy as np
import yaml
from PIL import Image
from guided_diffusion.mask_budget import mask_features, schedule_nfe

for name, nfe in [(f'{g}_{m}_late3', 490) for g in 'ht' for m in ('thin', 'thick')] + \
                 [('h_thin_r2', 490), ('h_thick_r2', 490), ('check_r3', 730)]:
    try:
        with open(f'confs/{name}.yml') as f:
            conf = yaml.safe_load(f)
        got = schedule_nfe(conf['schedule_jump_params'])
        report(got == nfe and conf['name'] == name, f'config {name}: {got} network evaluations')
    except Exception as e:
        report(False, f'config {name}: {e}')

model = 'data/pretrained/celeba256_250000.pt'
size = os.path.getsize(model) / 1e9 if os.path.isfile(model) else 0
report(size > 1, f'model {model}: {size:.1f} GB')

folders = {'images': 'data/datasets/gts/c256', 'thin': 'data/datasets/gt_keep_masks/thin',
           'thick': 'data/datasets/gt_keep_masks/thick'}
files = {}
for key, path in folders.items():
    files[key] = sorted(f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif'))) \
        if os.path.isdir(path) else []
    report(len(files[key]) == 100, f'{path}: {len(files[key])} files, expected 100')

# The masks must be the ones the r=3 results were measured on.
for m in ('thin', 'thick'):
    if len(files[m]) != 100 or len(files['images']) != 100:
        continue
    wrong = []
    for g in 'ht':
        with open(f'log/{g}_{m}_r3/budget.csv') as f:
            for row in csv.DictReader(f):
                i = [os.path.splitext(x)[0] + '.png' for x in files['images']].index(row['image'])
                hole = np.array(Image.open(os.path.join(folders[m], files[m][i])).convert('RGB'))[..., 0] < 128
                ft = mask_features(hole)
                if ft['border'] != int(row['border']) or abs(ft['area'] - float(row['area'])) > 0.06:
                    wrong.append(row['image'])
    report(not wrong, f'{m} masks are the same as in the r=3 runs'
           + (f', except {len(wrong)}: {wrong[:5]}' if wrong else ''))

print('\nALL GOOD, you can submit the runs.' if not bad else f'\n{bad} problem(s). Fix them before running.')
