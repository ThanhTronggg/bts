import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models

import bts


def original_params(**overrides):
    params = dict(
        encoder='densenet161_bts',
        dataset='nyu',
        max_depth=10.0,
        bts_size=512,
    )
    params.update(overrides)
    return SimpleNamespace(**params)


class BtsOriginalNyuTests(unittest.TestCase):
    def test_encoder_requests_imagenet_dense161_and_decoder_has_three_lpgs(self):
        original_factory = torchvision.models.densenet161
        calls = []

        def no_download_factory(*, pretrained):
            calls.append(pretrained)
            return original_factory(weights=None)

        with patch.object(
            torchvision.models,
            'densenet161',
            side_effect=no_download_factory,
        ):
            model = bts.BtsModel(original_params())

        self.assertEqual(calls, [True])
        self.assertEqual(
            model.encoder.feat_out_channels,
            [96, 96, 192, 384, 2208]
        )
        self.assertIsInstance(model.encoder.base_model, nn.Module)
        self.assertIsInstance(
            model.decoder.lpg8x8, bts.local_planar_guidance
        )
        self.assertIsInstance(
            model.decoder.lpg4x4, bts.local_planar_guidance
        )
        self.assertIsInstance(
            model.decoder.lpg2x2, bts.local_planar_guidance
        )
        self.assertFalse(hasattr(model, 'gcg_fusion'))
        self.assertFalse(hasattr(model.decoder, 'aspp_guidance'))
        model.encoder.eval()
        with torch.no_grad():
            features = model.encoder(torch.randn(1, 3, 64, 96))
        self.assertEqual(
            [tuple(feature.shape[1:]) for feature in features],
            [
                (96, 32, 48),
                (96, 16, 24),
                (192, 8, 12),
                (384, 4, 6),
                (2208, 2, 3),
            ]
        )

    def test_original_lpg_uses_input_device_and_preserves_plane_math(self):
        planes = torch.zeros(2, 4, 3, 4, requires_grad=True)
        planes.data[:, 2] = 1.0
        planes.data[:, 3] = 2.0
        guidance = bts.local_planar_guidance(8)

        depth = guidance(planes, torch.tensor([518.8579, 518.8579]))
        self.assertEqual(tuple(depth.shape), (2, 24, 32))
        self.assertEqual(depth.device, planes.device)
        torch.testing.assert_close(depth, torch.full_like(depth, 2.0))
        depth.mean().backward()
        self.assertTrue(torch.isfinite(planes.grad).all())

    def test_complete_original_model_synthetic_forward_backward(self):
        original_factory = torchvision.models.densenet161

        with patch.object(
            torchvision.models,
            'densenet161',
            side_effect=lambda **_kwargs: original_factory(weights=None),
        ):
            model = bts.BtsModel(original_params(bts_size=128))
        model.train()
        image = torch.randn(2, 3, 64, 96)
        target = torch.rand(2, 1, 64, 96) * 9.0 + 0.5
        output = model(image, torch.full((2,), 518.8579))[-1]
        self.assertEqual(tuple(output.shape), (2, 1, 64, 96))
        self.assertTrue(torch.isfinite(output).all())
        loss = bts.silog_loss(0.85)(output, target, target > 0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for component in (model.encoder, model.decoder):
            self.assertTrue(any(
                parameter.grad is not None
                and torch.isfinite(parameter.grad).all()
                and parameter.grad.abs().sum().item() > 0
                for parameter in component.parameters()
            ))

    def test_silog_loss_matches_original_formula_and_has_gradients(self):
        prediction = torch.tensor([[[[2.0, 4.0]]]], requires_grad=True)
        target = torch.tensor([[[[1.0, 2.0]]]])
        mask = torch.ones_like(target, dtype=torch.bool)
        actual = bts.silog_loss(variance_focus=0.85)(
            prediction, target, mask
        )
        difference = torch.log(prediction[mask]) - torch.log(target[mask])
        expected = torch.sqrt(
            difference.square().mean()
            - 0.85 * difference.mean().square()
        ) * 10.0
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_training_config_uses_official_split_silog_and_isolated_outputs(self):
        config_path = Path(__file__).parent / 'arguments_train_nyu_original.txt'
        with patch.object(sys, 'argv', [
            'bts_main.py', '--data_path', '.', '--gt_path', '.',
            '--filenames_file', 'unused.txt',
        ]):
            import bts_main as training

        args = training.parser.parse_args(['@' + str(config_path)])
        self.assertEqual(args.encoder, 'densenet161_bts')
        self.assertEqual(args.dataset, 'nyu')
        self.assertEqual((args.input_height, args.input_width), (416, 544))
        self.assertEqual(args.max_depth, 10.0)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.num_epochs, 50)
        self.assertEqual(args.learning_rate, 1e-4)
        self.assertEqual(args.weight_decay, 1e-2)
        self.assertEqual(args.adam_eps, 1e-3)
        self.assertEqual(args.save_freq, 500)
        self.assertEqual(args.eval_freq, 500)
        self.assertIn('nyudepthv2_official_train_files_with_gt.txt',
                      args.filenames_file)
        self.assertIn('nyudepthv2_official_test_files_with_gt.txt',
                      args.filenames_file_eval)
        root = config_path.parent.parent / 'train_test_inputs'
        self.assertEqual(
            len((root / 'nyudepthv2_official_train_files_with_gt.txt')
                .read_text().splitlines()),
            795
        )
        self.assertEqual(
            len((root / 'nyudepthv2_official_test_files_with_gt.txt')
                .read_text().splitlines()),
            654
        )
        self.assertEqual(
            args.log_directory, '/kaggle/working/bts_nyu_original/'
        )
        resumed_args = training.parser.parse_args([
            '@' + str(config_path),
            '--checkpoint_path',
            '/kaggle/working/bts_nyu_original/bts_nyu_original',
        ])
        self.assertEqual(
            resumed_args.checkpoint_path,
            '/kaggle/working/bts_nyu_original/bts_nyu_original'
        )
        self.assertNotIn('berhu_loss', Path(training.__file__).read_text())

    def test_checkpoint_loader_restores_training_checkpoint_payload(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.zero_grad()
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as output_dir:
            path = os.path.join(output_dir, 'model-500')
            torch.save({
                'global_step': 500,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, path)
            checkpoint = bts.load_bts_checkpoint(path)
        self.assertEqual(checkpoint['global_step'], 500)
        self.assertIn('optimizer', checkpoint)

    def test_latest_checkpoint_failure_does_not_remove_previous_checkpoint(self):
        with patch.object(sys, 'argv', [
            'bts_main.py', '--data_path', '.', '--gt_path', '.',
            '--filenames_file', 'unused.txt',
        ]):
            import bts_main as training

        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        with tempfile.TemporaryDirectory() as output_dir:
            model_directory = os.path.join(output_dir, 'bts_nyu_original')
            os.makedirs(model_directory)
            previous = os.path.join(model_directory, 'model-500')
            with open(previous, 'wb') as checkpoint_file:
                checkpoint_file.write(b'previous checkpoint')
            args = SimpleNamespace(
                log_directory=output_dir,
                model_name='bts_nyu_original',
            )
            with patch.object(training, 'args', args):
                with patch.object(
                    training.torch, 'save',
                    side_effect=OSError('simulated interrupted save'),
                ):
                    with self.assertRaises(OSError):
                        training.save_latest_checkpoint(
                            model, optimizer, 1000, torch.zeros(3),
                            torch.ones(6), [0] * 9
                        )
            with open(previous, 'rb') as checkpoint_file:
                self.assertEqual(
                    checkpoint_file.read(), b'previous checkpoint'
                )
            with patch.object(training, 'args', args):
                training.save_latest_checkpoint(
                    model, optimizer, 1000, torch.zeros(3),
                    torch.ones(6), [0] * 9
                )
            latest = os.path.join(model_directory, 'model-1000')
            self.assertEqual(
                training.resolve_checkpoint_path(model_directory), latest
            )
            self.assertFalse(os.path.exists(previous))
            checkpoint = bts.load_bts_checkpoint(latest)
            clone = nn.Linear(2, 1)
            clone.load_state_dict(checkpoint['model'], strict=True)
            clone_optimizer = torch.optim.AdamW(clone.parameters())
            clone_optimizer.load_state_dict(checkpoint['optimizer'])
            self.assertEqual(checkpoint['global_step'], 1000)
            self.assertEqual(len(clone_optimizer.state), len(optimizer.state))


if __name__ == '__main__':
    unittest.main()
