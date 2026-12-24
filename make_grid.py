
import os

from PIL import Image

S = 128

os.makedirs('grids', exist_ok=True)

for m in ['thin', 'thick']:

    a, b = f'log/v_{m}_r1', f'log/v_{m}_r5'

    names = sorted(os.listdir(f'{a}/inpainted'))

    cols = [f'{a}/gt_masked', f'{a}/inpainted', f'{b}/inpainted', f'{a}/gt']

    grid = Image.new('RGB', (S * 4 + 30, S * len(names) + 5 * len(names)), 'white')

    for i, n in enumerate(names):

        for j, c in enumerate(cols):

            im = Image.open(f'{c}/{n}').convert('RGB').resize((S, S))

            grid.paste(im, (j * (S + 10), i * (S + 5)))

    grid.save(f'grids/{m}.png')

    print('saved', f'grids/{m}.png', len(names), 'images')

