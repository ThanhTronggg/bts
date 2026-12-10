import argparse

import torch

from bts import BtsModel, set_misc, silog_loss, weights_init_xavier
from bts_dataloader import BtsDataLoader


def convert_arg_line_to_args(line):
    return line.split()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Run one BTS ConvNeXt-Tiny NYU training step without saving '
            'a checkpoint.'
        ),
        fromfile_prefix_chars='@',
    )
    parser.convert_arg_line_to_args = convert_arg_line_to_args
    parser.add_argument('--encoder', default='convnext_tiny_bts')
    parser.add_argument('--dataset', default='nyu')
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--gt_path', required=True)
    parser.add_argument('--filenames_file', required=True)
    parser.add_argument('--input_height', type=int, default=416)
    parser.add_argument('--input_width', type=int, default=544)
    parser.add_argument('--max_depth', type=float, default=10.0)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_threads', type=int, default=1)
    parser.add_argument('--degree', type=float, default=2.5)
    parser.add_argument('--do_random_rotate', action='store_true')
    parser.add_argument('--do_kb_crop', action='store_true')
    parser.add_argument('--use_right', action='store_true')
    parser.add_argument('--fix_first_conv_blocks', action='store_true')
    parser.add_argument('--fix_first_conv_block', action='store_true')
    parser.add_argument('--bn_no_track_stats', action='store_true')
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--adam_eps', type=float, default=1e-3)
    parser.add_argument('--optimizer', choices=('adam', 'adamw'), default='adam')
    parser.add_argument('--variance_focus', type=float, default=0.85)
    parser.add_argument('--bts_size', type=int, default=512)
    args, ignored_args = parser.parse_known_args()
    ignored_options = sorted({
        value for value in ignored_args if value.startswith('--')
    })
    if ignored_options:
        print(
            'Ignoring config options not used by this smoke test: {}'.format(
                ', '.join(ignored_options)
            )
        )
    return args


def check_gradients(module, name):
    parameters = [
        parameter for parameter in module.parameters()
        if parameter.requires_grad
    ]
    missing = [
        index for index, parameter in enumerate(parameters)
        if parameter.grad is None
    ]
    if missing:
        raise RuntimeError(
            '{} has trainable parameters without gradients: {}'.format(
                name, missing[:10]
            )
        )

    gradients = [parameter.grad for parameter in parameters]
    if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
        raise RuntimeError('{} has non-finite gradients'.format(name))

    magnitude = sum(
        gradient.detach().abs().sum().item() for gradient in gradients
    )
    if magnitude <= 0:
        raise RuntimeError('{} gradients are all zero'.format(name))
    return magnitude


def update_probe(module, name):
    for parameter in module.parameters():
        if (parameter.requires_grad and parameter.grad is not None
                and parameter.grad.detach().abs().sum().item() > 0):
            return parameter, parameter.detach().clone()
    raise RuntimeError('{} has no parameter with a non-zero gradient'.format(name))


def main():
    args = parse_args()
    if args.encoder != 'convnext_tiny_bts' or args.dataset != 'nyu':
        raise ValueError(
            'This smoke test requires convnext_tiny_bts and the NYU dataset'
        )
    if args.optimizer != 'adam':
        raise ValueError('This smoke test expects the configured Adam optimizer')

    args.distributed = False
    torch.set_num_threads(max(1, args.num_threads))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataloader = BtsDataLoader(args, 'train')
    try:
        batch = next(iter(dataloader.data))
    except StopIteration as error:
        raise RuntimeError(
            'The NYU training filename list yielded no samples'
        ) from error

    image = batch['image'].to(device, non_blocking=True)
    focal = batch['focal'].to(device, non_blocking=True)
    depth_gt = batch['depth'].to(device, non_blocking=True)
    expected_image_shape = (3, args.input_height, args.input_width)
    if tuple(image.shape[1:]) != expected_image_shape:
        raise RuntimeError(
            'Data loader produced image shape {}; expected batch items {}'.format(
                tuple(image.shape[1:]), expected_image_shape
            )
        )
    expected_depth_shape = (
        image.shape[0], 1, args.input_height, args.input_width
    )
    if tuple(depth_gt.shape) != expected_depth_shape:
        raise RuntimeError(
            'Data loader produced depth shape {}; expected {}'.format(
                tuple(depth_gt.shape), expected_depth_shape
            )
        )
    if not torch.isfinite(focal).all().item() or (focal <= 0).any().item():
        raise RuntimeError('The NYU batch contains invalid focal lengths')
    if not torch.isfinite(depth_gt).all().item():
        raise RuntimeError('The NYU batch contains non-finite depth values')

    model = BtsModel(args)
    model.decoder.apply(weights_init_xavier)
    set_misc(model, args)
    model.to(device)
    model.train()

    optimizer = torch.optim.Adam(
        [
            {
                'params': model.encoder.parameters(),
                'weight_decay': args.weight_decay,
            },
            {
                'params': model.decoder.parameters(),
                'weight_decay': args.weight_decay,
            },
        ],
        lr=args.learning_rate,
        eps=args.adam_eps,
    )
    optimizer.zero_grad()

    depth_est = model(image, focal)[-1]
    if depth_est.shape != depth_gt.shape:
        raise RuntimeError(
            'Prediction shape {} does not match target shape {}'.format(
                tuple(depth_est.shape), tuple(depth_gt.shape)
            )
        )
    if not torch.isfinite(depth_est).all().item():
        raise RuntimeError('BTS produced non-finite depth predictions')
    valid_mask = depth_gt > 0.1
    if not valid_mask.any().item():
        raise ValueError('The NYU batch contains no valid depth pixels')

    loss = silog_loss(args.variance_focus)(
        depth_est, depth_gt, valid_mask
    )
    if not torch.isfinite(loss).item():
        raise RuntimeError('BTS SILog loss is non-finite: {}'.format(loss.item()))
    loss.backward()

    encoder_gradient = check_gradients(model.encoder, 'ConvNeXt encoder')
    decoder_gradient = check_gradients(model.decoder, 'BTS decoder')
    encoder_probe, encoder_before = update_probe(
        model.encoder, 'ConvNeXt encoder'
    )
    decoder_probe, decoder_before = update_probe(
        model.decoder, 'BTS decoder'
    )
    optimizer.step()
    if torch.equal(encoder_before, encoder_probe.detach()):
        raise RuntimeError('Adam did not update the encoder parameter')
    if torch.equal(decoder_before, decoder_probe.detach()):
        raise RuntimeError('Adam did not update the decoder parameter')

    print('Smoke test passed on {}.'.format(device))
    print('Batch image shape: {}'.format(tuple(image.shape)))
    print('Depth prediction shape: {}'.format(tuple(depth_est.shape)))
    print('BTS SILog loss: {:.6f}'.format(loss.item()))
    print('Encoder gradient L1 sum: {:.6f}'.format(encoder_gradient))
    print('Decoder gradient L1 sum: {:.6f}'.format(decoder_gradient))
    print('Adam updated encoder and decoder; no checkpoint was written.')


if __name__ == '__main__':
    main()
