# Copyright (c) 2022 Huawei Technologies Co., Ltd.
# Licensed under CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike 4.0 International) (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
#
# The code is released for academic research use only. For commercial use, please contact Huawei Technologies Co., Ltd.
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This repository was forked from https://github.com/openai/guided-diffusion, which is under the MIT license

"""
Like image_sample.py, but use a noisy image classifier to guide the sampling
process towards more realistic images.
"""

import csv
import os
import argparse
import torch as th
import torch.nn.functional as F
import time
import conf_mgt
from utils import yamlread
from guided_diffusion import dist_util
from guided_diffusion.mask_budget import (
    choose_r, hole_from_keep_mask, mask_features, schedule_nfe)

# Workaround
try:
    import ctypes
    libgcc_s = ctypes.CDLL('libgcc_s.so.1')
except:
    pass


from guided_diffusion.script_util import (
    NUM_CLASSES,
    model_and_diffusion_defaults,
    classifier_defaults,
    create_model_and_diffusion,
    create_classifier,
    select_args,
)  # noqa: E402

def toU8(sample):
    if sample is None:
        return sample

    sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
    sample = sample.permute(0, 2, 3, 1)
    sample = sample.contiguous()
    sample = sample.detach().cpu().numpy()
    return sample


BUDGET_COLUMNS = ['image', 'border', 'area', 'max_dist', 'r', 'nfe', 'seconds']


def finished_images(budget_path, out_dir):
    """{image: r} for images with both an output and a row in budget.csv."""
    if not os.path.isfile(budget_path):
        return {}
    with open(budget_path) as f:
        return {row['image']: int(row['r']) for row in csv.DictReader(f)
                if os.path.isfile(os.path.join(out_dir, row['image']))}


def main(conf: conf_mgt.Default_Conf):

    print("Start", conf['name'])

    device = dist_util.dev(conf.get('device'))


    model, diffusion = create_model_and_diffusion(
        **select_args(conf, model_and_diffusion_defaults().keys()), conf=conf
    )
    model.load_state_dict(
        dist_util.load_state_dict(os.path.expanduser(
            conf.model_path), map_location="cpu")
    )
    model.to(device)
    if conf.use_fp16:
        model.convert_to_fp16()
    model.eval()

    show_progress = conf.show_progress

    if conf.classifier_scale > 0 and conf.classifier_path:
        print("loading classifier...")
        classifier = create_classifier(
            **select_args(conf, classifier_defaults().keys()))
        classifier.load_state_dict(
            dist_util.load_state_dict(os.path.expanduser(
                conf.classifier_path), map_location="cpu")
        )

        classifier.to(device)
        if conf.classifier_use_fp16:
            classifier.convert_to_fp16()
        classifier.eval()

        def cond_fn(x, t, y=None, gt=None, **kwargs):
            assert y is not None
            with th.enable_grad():
                x_in = x.detach().requires_grad_(True)
                logits = classifier(x_in, t)
                log_probs = F.log_softmax(logits, dim=-1)
                selected = log_probs[range(len(logits)), y.view(-1)]
                return th.autograd.grad(selected.sum(), x_in)[0] * conf.classifier_scale
    else:
        cond_fn = None

    nfe = 0  # network evaluations of the current image

    def model_fn(x, t, y=None, gt=None, **kwargs):
        nonlocal nfe
        nfe += 1
        assert y is not None
        return model(x, t, y if conf.class_cond else None, gt=gt)

    print("sampling...")
    all_images = []

    dset = 'eval'

    eval_name = conf.get_default_eval_name()

    dl = conf.get_dataloader(dset=dset, dsName=eval_name)

    # Optional keys in the config: `seed` and `static_budget`.
    # budget.csv records r, the real NFE and the runtime of every image.
    ds_conf = conf['data'][dset][eval_name]
    policy = conf.get('static_budget')
    seed = conf.get('seed')
    if (policy or seed is not None) and ds_conf['batch_size'] != 1:
        raise ValueError('static_budget and seed need batch_size: 1')
    base_schedule = conf['schedule_jump_params']

    out_dir = os.path.expanduser(ds_conf['paths']['srs'])
    budget_path = os.path.join(os.path.dirname(out_dir), 'budget.csv')
    os.makedirs(os.path.dirname(budget_path), exist_ok=True)
    # With a seed every image is reproducible on its own, so a job that was
    # stopped by the time limit can continue from where it ended.
    done = finished_images(budget_path, out_dir) if seed is not None else {}
    if not done:
        with open(budget_path, 'w', newline='') as f:
            csv.writer(f).writerow(BUDGET_COLUMNS)

    for idx, batch in enumerate(dl):

        out_name = os.path.splitext(batch['GT_name'][0])[0] + '.png'
        features = mask_features(
            hole_from_keep_mask(batch['gt_keep_mask'][0, 0].numpy()))
        if policy:
            conf['schedule_jump_params'] = {
                **base_schedule, 'jump_n_sample': choose_r(features, policy)}
        r = conf['schedule_jump_params']['jump_n_sample']

        if done.get(out_name) == r:
            print(f'{out_name}: already done with r={r}, skipping')
            continue

        for k in batch.keys():
            if isinstance(batch[k], th.Tensor):
                batch[k] = batch[k].to(device)

        model_kwargs = {}

        model_kwargs["gt"] = batch['GT']

        gt_keep_mask = batch.get('gt_keep_mask')
        if gt_keep_mask is not None:
            model_kwargs['gt_keep_mask'] = gt_keep_mask

        batch_size = model_kwargs["gt"].shape[0]

        if conf.cond_y is not None:
            classes = th.ones(batch_size, dtype=th.long, device=device)
            model_kwargs["y"] = classes * conf.cond_y
        else:
            classes = th.randint(
                low=0, high=NUM_CLASSES, size=(batch_size,), device=device
            )
            model_kwargs["y"] = classes

        sample_fn = (
            diffusion.p_sample_loop if not conf.use_ddim else diffusion.ddim_sample_loop
        )


        # Same image index -> same starting noise in every method.
        if seed is not None:
            th.manual_seed(seed + ds_conf.get('offset', 0) + idx)

        nfe = 0
        start = time.time()
        calls = [0]  # real network evaluations of this image

        def counted_fn(*args, **kwargs):
            calls[0] += 1
            return model_fn(*args, **kwargs)

        result = sample_fn(
            counted_fn,
            (batch_size, 3, conf.image_size, conf.image_size),
            clip_denoised=conf.clip_denoised,
            model_kwargs=model_kwargs,
            cond_fn=cond_fn,
            device=device,
            progress=show_progress,
            return_all=True,
            conf=conf
        )
        if conf.get('log_signal'):
            sig_dir = os.path.join('log', conf['name'], 'signal')
            os.makedirs(sig_dir, exist_ok=True)
            name = os.path.splitext(batch['GT_name'][0])[0]
            with open(os.path.join(sig_dir, name + '.csv'), 'w') as f:
                f.write('step,t,d\n')
                for st, t, d in diffusion.signal_log:
                    f.write(f'{st},{t},{d:.6f}\n')
        if conf.get('controller'):
            ctrl = diffusion.controller
            sp = conf['schedule_jump_params']
            ts = sorted(ctrl.decisions, reverse=True)
            expected = sp['t_T'] + sp['jump_length'] * sum(ctrl.decisions.values())
            assert calls[0] == expected, (calls[0], expected)
            path = os.path.join('log', conf['name'], 'controller.csv')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            new = not os.path.isfile(path)
            with open(path, 'a') as f:
                if new:
                    f.write('image,nfe,' + ','.join(f't{t}' for t in ts) + '\n')
                f.write(batch['GT_name'][0] + f',{calls[0]},' + ','.join(str(ctrl.decisions[t]) for t in ts) + '\n')
            print(f"{batch['GT_name'][0]}: controller nfe={calls[0]}")
        srs = toU8(result['sample'])
        gts = toU8(result['gt'])
        lrs = toU8(result.get('gt') * model_kwargs.get('gt_keep_mask') + (-1) *
                   th.ones_like(result.get('gt')) * (1 - model_kwargs.get('gt_keep_mask')))

        gt_keep_masks = toU8((model_kwargs.get('gt_keep_mask') * 2 - 1))

        conf.eval_imswrite(
            srs=srs, gts=gts, lrs=lrs, gt_keep_masks=gt_keep_masks,
            img_names=batch['GT_name'], dset=dset, name=eval_name, verify_same=False)

        seconds = time.time() - start
        assert nfe == schedule_nfe(conf['schedule_jump_params'])
        with open(budget_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                out_name, features['border'], round(features['area'], 1),
                round(features['max_dist'], 1), r, nfe, round(seconds, 1)])
        print(f"{out_name}: border={features['border']} r={r} nfe={nfe} {seconds:.0f}s")

    print("sampling complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--conf_path', type=str, required=False, default=None)
    args = vars(parser.parse_args())

    conf_arg = conf_mgt.conf_base.Default_Conf()
    conf_arg.update(yamlread(args.get('conf_path')))
    main(conf_arg)
