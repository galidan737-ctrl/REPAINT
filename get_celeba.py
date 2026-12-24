
import os

from datasets import load_dataset



out_dir = 'data/datasets/gts/c256'

os.makedirs(out_dir, exist_ok=True)



ds = load_dataset('mattymchen/celeba-hq', split='validation', streaming=True)



for i, item in enumerate(ds):

    if i >= 100:

        break

    if i == 0:

        print('fields:', list(item.keys()))

    img = item['image'].convert('RGB').resize((256, 256))

    img.save(os.path.join(out_dir, f'{i:06d}.png'))

    if i % 10 == 0:

        print('saved', i)



print('done')

