
import sys, glob, os

import numpy as np

import torch

import lpips

from PIL import Image

from skimage.metrics import peak_signal_noise_ratio, structural_similarity



loss_fn = lpips.LPIPS(net='alex')



def load(path):

    return np.array(Image.open(path).convert('RGB'))



def to_tensor(img):

    return torch.tensor(img).permute(2, 0, 1)[None].float() / 127.5 - 1



for run in sys.argv[1:]:

    files = sorted(glob.glob(f'log/{run}/inpainted/*.png'))

    psnrs, ssims, lpipss = [], [], []

    for f in files:

        name = os.path.basename(f)

        out = load(f)

        gt = load(f'log/{run}/gt/{name}')

        psnrs.append(peak_signal_noise_ratio(gt, out, data_range=255))

        ssims.append(structural_similarity(gt, out, channel_axis=2, data_range=255))

        with torch.no_grad():

            lpipss.append(loss_fn(to_tensor(out), to_tensor(gt)).item())

    print(f'{run}: images={len(files)}  PSNR={np.mean(psnrs):.2f}  SSIM={np.mean(ssims):.4f}  LPIPS={np.mean(lpipss):.4f}')

