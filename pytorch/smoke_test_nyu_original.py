import argparse
import importlib
import itertools
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
from torchvision.models import DenseNet161_Weights

from bts import (
    BtsModel,
    local_planar_guidance,
    silog_loss,
    weights_init_xavier,
)
from bts_dataloader import BtsDataLoader


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Run one real NYU train step and one official-split evaluation '
            'sample; no checkpoints are written.'
        )
    )
    parser.add_argument('config', help='NYU Original training config')
    options = parser.parse_args()
    if not os.path.isfile(options.config):
        raise FileNotFoundError(
            'Training config not found: {}'.format(options.config)
        )

    sys.argv = ['bts_main.py', options.config]
    training = importlib.import_module('bts_main')
    args = training.args
    if args.encoder != 'densenet161_bts' or args.dataset != 'nyu':
        raise ValueError('Smoke test requires DenseNet-161 NYU config')
    if (args.input_height, args.input_width) != (416, 544):
        raise ValueError('Smoke test requires 416x544 training crops')
    if args.multiprocessing_distributed:
        print('Smoke test runs one GPU; disabling DDP for this short check')
    args.distributed = False
    args.multiprocessing_distributed = False
    args.batch_size = 1
    args.num_threads = 1

    if not torch.cuda.is_available():
        raise RuntimeError('Real NYU smoke test requires a CUDA GPU')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)

    train_loader = BtsDataLoader(args, 'train')
    eval_loader = BtsDataLoader(args, 'online_eval')
    model = BtsModel(args)
    model.decoder.apply(weights_init_xavier)
    training.set_misc(model)
    model = nn.DataParallel(model).to(device)
    model.train()

    pretrained_path = os.path.join(
        torch.hub.get_dir(),
        'checkpoints',
        os.path.basename(DenseNet161_Weights.IMAGENET1K_V1.url),
    )
    if not os.path.isfile(pretrained_path):
        raise RuntimeError(
            'DenseNet-161 pretrained weights were not cached at {}'.format(
                pretrained_path
            )
        )
    print(
        'ImageNet-1K DenseNet-161 weights loaded from {} ({} bytes)'.format(
            pretrained_path, os.path.getsize(pretrained_path)
        )
    )
    print(
        'Model: DenseNet-161 + original BTS decoder + LPG scales 8x8, 4x4, 2x2'
    )
    if hasattr(model.module, 'gcg_fusion'):
        raise RuntimeError('Unexpected non-original experiment component')
    for name in ('lpg8x8', 'lpg4x4', 'lpg2x2'):
        if not isinstance(
            getattr(model.module.decoder, name), local_planar_guidance
        ):
            raise RuntimeError('Missing original LPG module {}'.format(name))
    if model.module.encoder.feat_out_channels != [96, 96, 192, 384, 2208]:
        raise RuntimeError('Unexpected encoder feature channels')

    optimizer = torch.optim.AdamW(
        [
            {
                'params': model.module.encoder.parameters(),
                'weight_decay': args.weight_decay,
            },
            {'params': model.module.decoder.parameters(), 'weight_decay': 0},
        ],
        lr=args.learning_rate,
        eps=args.adam_eps,
    )
    criterion = silog_loss(variance_focus=args.variance_focus)
    sample = next(iter(train_loader.data))
    image = sample['image'].to(device, non_blocking=True)
    depth_gt = sample['depth'].to(device, non_blocking=True)
    focal = sample['focal'].to(device, non_blocking=True)
    if tuple(image.shape) != (1, 3, 416, 544):
        raise RuntimeError(
            'Unexpected train image shape {}'.format(tuple(image.shape))
        )
    if tuple(depth_gt.shape) != (1, 1, 416, 544):
        raise RuntimeError(
            'Unexpected train depth shape {}'.format(tuple(depth_gt.shape))
        )

    parameter = next(
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    before = parameter.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(image, focal)
    loss = criterion(outputs[-1], depth_gt, depth_gt > 0.1)
    if not torch.isfinite(loss):
        raise RuntimeError('Training SILog loss is non-finite')
    loss.backward()
    if not any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum().item() > 0
        for parameter in model.parameters()
    ):
        raise RuntimeError('No finite nonzero training gradient found')
    optimizer.step()
    if torch.equal(before, parameter.detach()):
        raise RuntimeError('Optimizer step did not update a trainable parameter')
    print('Train step passed: loss={:.6f}'.format(loss.item()))

    model.eval()
    limited_eval_loader = SimpleNamespace(
        data=itertools.islice(eval_loader.data, 1)
    )
    metrics = training.online_eval(
        model, limited_eval_loader, gpu=0, ngpus=1
    )
    if metrics is None or not torch.isfinite(metrics).all():
        raise RuntimeError('One-sample official NYU evaluation failed')
    print('One-sample official evaluation passed; metrics:', metrics.tolist())
    print('No checkpoint or training output file was written.')


if __name__ == '__main__':
    main()
