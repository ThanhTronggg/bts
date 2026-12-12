import argparse
import os
import shlex
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import timm
from torch.nn.parallel import DistributedDataParallel

from bts import (
    BtsModel,
    SWIN_LARGE_22K_MODEL,
    cache_swin_large_22k_checkpoint,
    silog_loss,
    weights_init_xavier,
)


EXPECTED_FEATURES = [
    (48, 208, 272),
    (192, 104, 136),
    (384, 52, 68),
    (768, 26, 34),
    (1536, 13, 17),
]
EXPECTED_PLANES = [
    (4, 52, 68),
    (4, 104, 136),
    (4, 208, 272),
]
EXPECTED_TIMM_VERSION = '1.0.15'


def read_config(config_path):
    options = {}
    flags = set()
    for line in Path(config_path).read_text().splitlines():
        parts = shlex.split(line)
        if not parts:
            continue
        if len(parts) == 1:
            flags.add(parts[0])
        elif len(parts) == 2:
            options[parts[0]] = parts[1]
        else:
            raise ValueError('Unexpected config line: {}'.format(line))

    required = (
        '--mode', '--model_name', '--encoder', '--guidance_type',
        '--batch_size', '--input_height', '--input_width', '--max_depth',
        '--bts_size', '--dataset', '--dist_url',
    )
    missing = [key for key in required if key not in options]
    if missing:
        raise ValueError('Missing config values: {}'.format(missing))
    if options['--mode'] != 'train':
        raise ValueError('Preflight requires a training config')
    if options['--encoder'] != 'swin_large_bts':
        raise ValueError('Preflight requires the Swin-Large BTS encoder')
    if options['--guidance_type'] not in ('lpg', 'aspp'):
        raise ValueError('Expected LPG or ASPP guidance')
    if int(options['--batch_size']) != 4:
        raise ValueError('Expected global batch size 4')
    if (int(options['--input_height']), int(options['--input_width'])) != (
        416, 544
    ):
        raise ValueError('Expected 416x544 inputs')
    if options['--dataset'] != 'nyu':
        raise ValueError('Preflight expects the NYU configuration')
    if '--amp' not in flags or '--multiprocessing_distributed' not in flags:
        raise ValueError('Config must enable AMP and multiprocessing DDP')
    if '--checkpoint_path' in options and options['--checkpoint_path']:
        raise ValueError('Preflight must not resume or modify a checkpoint')
    return options, flags


def _worker(rank, config_path, checkpoint_path, rendezvous_url):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend='nccl',
        init_method=rendezvous_url,
        world_size=2,
        rank=rank,
    )
    try:
        sys.argv = ['bts_main.py', str(config_path)]
        import bts_main as training

        args = training.args
        args.swin_large_checkpoint = checkpoint_path
        args.load_pretrained_swin = True
        model = BtsModel(args)
        model.train()
        model.decoder.apply(weights_init_xavier)
        training.set_misc(model)

        report = model.encoder.swin_large.pretrained_report
        if not report or report['loaded_tensors'] <= 0:
            raise RuntimeError('ImageNet-22K encoder weights were not loaded')
        if report['missing_keys']:
            raise RuntimeError(
                'Pretrained encoder has missing keys: {}'.format(
                    report['missing_keys']
                )
            )

        model = model.cuda(rank)
        model = DistributedDataParallel(
            model, device_ids=[rank], find_unused_parameters=True
        )
        global_batch_size = int(args.batch_size)
        if global_batch_size % dist.get_world_size():
            raise ValueError('Global batch size must divide evenly over ranks')
        local_batch_size = global_batch_size // dist.get_world_size()
        if local_batch_size != 2:
            raise ValueError(
                'Expected local batch size 2, got {}'.format(local_batch_size)
            )

        plane_shapes = []
        guidance_shapes = []
        encoder_shapes = []
        module = model.module

        def capture_features(_module, _inputs, outputs):
            encoder_shapes.extend(
                tuple(feature.shape[1:]) for feature in outputs
            )

        encoder_hook = module.encoder.register_forward_hook(capture_features)
        guidance_hooks = []
        if args.guidance_type == 'aspp':
            for index, guidance in enumerate(module.decoder.aspp_guidance):
                def capture_aspp(_module, inputs, output, idx=index):
                    plane_shapes.append(tuple(inputs[0].shape[1:]))
                    guidance_shapes.append(tuple(output.shape[1:]))
                guidance_hooks.append(
                    guidance.register_forward_hook(capture_aspp)
                )
        else:
            for index, guidance in enumerate((
                module.decoder.lpg8x8,
                module.decoder.lpg4x4,
                module.decoder.lpg2x2,
            )):
                def capture_lpg(_module, inputs, output, idx=index):
                    plane_shapes.append(tuple(inputs[0].shape[1:]))
                    guidance_shapes.append(
                        tuple(output.unsqueeze(1).shape[1:])
                    )
                guidance_hooks.append(
                    guidance.register_forward_hook(capture_lpg)
                )

        optimizer = torch.optim.AdamW(
            [
                {
                    'params': model.module.encoder.parameters(),
                    'weight_decay': args.weight_decay,
                },
                {
                    'params': model.module.decoder.parameters(),
                    'weight_decay': 0,
                },
            ],
            lr=args.learning_rate,
            eps=args.adam_eps,
        )
        trainable_ids = {
            id(parameter)
            for parameter in model.parameters()
            if parameter.requires_grad
        }
        optimizer_ids = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group['params']
        }
        if not trainable_ids.issubset(optimizer_ids):
            raise RuntimeError('Optimizer omits trainable model parameters')

        scaler = torch.cuda.amp.GradScaler(enabled=True)
        torch.cuda.reset_peak_memory_stats(rank)
        image = torch.randn(
            local_batch_size, 3, 416, 544, device=rank
        )
        focal = torch.full((local_batch_size,), 518.8579, device=rank)
        target = torch.rand(
            local_batch_size, 1, 416, 544, device=rank
        ) * 9.9 + 0.1
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type='cuda', dtype=torch.float16, enabled=True
        ):
            outputs = model(image, focal)
        encoder_hook.remove()
        for hook in guidance_hooks:
            hook.remove()

        if encoder_shapes != EXPECTED_FEATURES:
            raise RuntimeError(
                'Unexpected encoder features: {}'.format(encoder_shapes)
            )
        if plane_shapes != EXPECTED_PLANES:
            raise RuntimeError(
                'Unexpected guidance inputs: {}'.format(plane_shapes)
            )
        if guidance_shapes != [(1, 416, 544)] * 3:
            raise RuntimeError(
                'Unexpected guidance output shapes: {}'.format(guidance_shapes)
            )
        if tuple(outputs[-1].shape) != (local_batch_size, 1, 416, 544):
            raise RuntimeError(
                'Unexpected depth output shape: {}'.format(
                    tuple(outputs[-1].shape)
                )
            )
        if not all(torch.isfinite(output).all() for output in outputs):
            raise RuntimeError('Model produced non-finite outputs')

        loss = silog_loss(variance_focus=args.variance_focus)(
            outputs[-1].float(), target, target > 0.1
        )
        if not torch.isfinite(loss):
            raise RuntimeError('SILog loss is non-finite')
        scaler.scale(loss).backward()

        def finite_nonzero_gradient(parameters):
            return any(
                parameter.grad is not None
                and torch.isfinite(parameter.grad).all()
                and parameter.grad.abs().sum().item() > 0
                for parameter in parameters
            )

        if not finite_nonzero_gradient(model.module.encoder.parameters()):
            raise RuntimeError('No finite nonzero encoder gradient')
        if not finite_nonzero_gradient(model.module.decoder.parameters()):
            raise RuntimeError('No finite nonzero decoder gradient')
        if args.guidance_type == 'aspp':
            for guidance in model.module.decoder.aspp_guidance:
                if not finite_nonzero_gradient(guidance.parameters()):
                    raise RuntimeError(
                        'No finite nonzero gradient in ASPP guidance'
                    )

        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize(rank)
        local_memory = torch.tensor(
            [
                torch.cuda.max_memory_allocated(rank),
                torch.cuda.max_memory_reserved(rank),
            ],
            dtype=torch.float64,
            device=rank,
        )
        all_memory = [
            torch.zeros_like(local_memory)
            for _ in range(dist.get_world_size())
        ]
        dist.all_gather(all_memory, local_memory)

        if rank == 0:
            print('Preflight passed:', args.model_name)
            print('  timm version:', timm.__version__)
            print('  timm model:', SWIN_LARGE_22K_MODEL)
            print('  loaded encoder tensors:', report['loaded_tensors'])
            print('  DDP ranks:', dist.get_world_size())
            print('  global/local batch:', global_batch_size, local_batch_size)
            print('  encoder features:', encoder_shapes)
            print('  guidance planes:', plane_shapes)
            print('  guidance outputs:', guidance_shapes)
            print('  depth output:', tuple(outputs[-1].shape))
            print('  AMP SILog:', loss.item())
            for gpu_index, memory in enumerate(all_memory):
                print(
                    '  GPU {} ({}): peak allocated/reserved MiB: {:.1f}/{:.1f}'
                    .format(
                        gpu_index, torch.cuda.get_device_name(gpu_index),
                        memory[0].item() / 2**20,
                        memory[1].item() / 2**20
                    )
                )
            print('  checkpoint files written: none')
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        description='Kaggle-only Swin-Large BTS CUDA/DDP preflight; no training'
    )
    parser.add_argument('config', help='one Swin-Large training config file')
    parser.add_argument(
        '--checkpoint',
        default=os.environ.get('SWIN_LARGE_CHECKPOINT', ''),
        help='local official ImageNet-22K checkpoint path',
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    options, _ = read_config(config_path)
    if timm.__version__ != EXPECTED_TIMM_VERSION:
        raise RuntimeError(
            'Expected timm {}, found {}'.format(
                EXPECTED_TIMM_VERSION, timm.__version__
            )
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError(
            'Preflight requires exactly two visible CUDA GPUs; found {}'.format(
                torch.cuda.device_count()
            )
        )

    checkpoint_path = cache_swin_large_22k_checkpoint(args.checkpoint)
    rendezvous_url = options['--dist_url']
    if not rendezvous_url.startswith('tcp://127.0.0.1:'):
        raise ValueError('Expected a local TCP rendezvous URL')
    print('Using config:', config_path)
    print('Using ImageNet-22K weights:', checkpoint_path)
    print('DDP rendezvous:', rendezvous_url)
    mp.spawn(
        _worker,
        args=(str(config_path), checkpoint_path, rendezvous_url),
        nprocs=2,
        join=True,
    )


if __name__ == '__main__':
    main()
