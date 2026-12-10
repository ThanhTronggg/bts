import unittest
from io import BytesIO
import importlib
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torchvision.models as torchvision_models

import bts

ORIGINAL_CONVNEXT_TINY = torchvision_models.convnext_tiny


def make_params(**overrides):
    params = dict(
        encoder='convnext_tiny_bts',
        dataset='nyu',
        max_depth=10.0,
        bts_size=128,
        variance_focus=0.85,
        use_gcg_fusion=False,
    )
    params.update(overrides)
    return SimpleNamespace(**params)


class ConvNeXtTinyBtsTests(unittest.TestCase):
    def test_failed_checkpoint_save_preserves_previous_latest(self):
        with patch.object(sys, 'argv', [
            'bts_main.py',
            '--data_path', '.',
            '--gt_path', '.',
            '--filenames_file', 'unused.txt',
        ]):
            training = importlib.import_module('bts_main')

        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters())
        best_higher = torch.zeros(3)
        best_lower = torch.zeros(6)
        best_steps = [0] * 9

        with tempfile.TemporaryDirectory() as output_dir:
            checkpoint_args = SimpleNamespace(
                log_directory=output_dir,
                model_name='convnext_checkpoint_test',
                use_gcg_fusion=False,
                gcg_channels=128,
                gcg_gate_type='spatial',
                gcg_beta=4.0,
                gcg_ablation='consistency',
                use_geometry_aux_loss=False,
                lambda_geo=0.1,
            )
            model_dir = os.path.join(
                output_dir, checkpoint_args.model_name
            )
            os.makedirs(model_dir)
            previous_path = os.path.join(model_dir, 'model-500')
            previous_contents = b'previous valid checkpoint'
            with open(previous_path, 'wb') as checkpoint_file:
                checkpoint_file.write(previous_contents)
            legacy_path = os.path.join(model_dir, 'model-latest')
            with open(legacy_path, 'wb') as checkpoint_file:
                checkpoint_file.write(b'legacy checkpoint')

            with patch.object(training, 'args', checkpoint_args):
                with patch.object(
                    training.torch, 'save',
                    side_effect=OSError('simulated checkpoint write failure')
                ):
                    with self.assertRaises(OSError):
                        training.save_latest_checkpoint(
                            model, optimizer, 1000, best_higher,
                            best_lower, best_steps
                        )
                with open(previous_path, 'rb') as checkpoint_file:
                    self.assertEqual(
                        checkpoint_file.read(), previous_contents
                    )
                self.assertTrue(os.path.isfile(legacy_path))

                training.save_latest_checkpoint(
                    model, optimizer, 1000, best_higher,
                    best_lower, best_steps
                )

            latest_path = os.path.join(model_dir, 'model-1000')
            self.assertTrue(os.path.isfile(latest_path))
            self.assertFalse(os.path.exists(previous_path))
            self.assertFalse(os.path.exists(legacy_path))
            saved = torch.load(
                latest_path, map_location='cpu', weights_only=False
            )
            self.assertEqual(saved['global_step'], 1000)

    def build_model_without_download(self, params):
        def build_random_model(*, weights):
            return ORIGINAL_CONVNEXT_TINY(weights=None)

        with patch.object(
            torchvision_models, 'convnext_tiny',
            side_effect=build_random_model
        ):
            return bts.BtsModel(params)

    def test_pretrained_weight_selection_and_feature_shapes(self):
        expected_weights = (
            torchvision_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        )
        # Avoid downloading weights in the routine unit suite; the constructor
        # call verifies the selected weights enum.
        with patch.object(
            torchvision_models, 'convnext_tiny',
            side_effect=lambda *, weights: ORIGINAL_CONVNEXT_TINY(
                weights=None
            )
        ) as constructor:
            model = bts.encoder(make_params())
        self.assertEqual(
            model.feat_out_channels, [48, 96, 192, 384, 768]
        )
        self.assertEqual(
            constructor.call_args.kwargs['weights'], expected_weights
        )

        features = model(torch.randn(2, 3, 416, 544))
        self.assertEqual(
            [tuple(feature.shape) for feature in features],
            [
                (2, 48, 208, 272),
                (2, 96, 104, 136),
                (2, 192, 52, 68),
                (2, 384, 26, 34),
                (2, 768, 13, 17),
            ]
        )

    def test_full_depth_loss_backward_and_checkpoint_round_trip(self):
        model = self.build_model_without_download(make_params())
        self.assertIsNone(model.gcg_fusion)
        self.assertFalse(any(
            key.startswith('gcg_fusion.') for key in model.state_dict()
        ))
        image = torch.randn(1, 3, 416, 544)
        focal = torch.full((1,), 518.8579)
        target = torch.full((1, 1, 416, 544), 2.0)
        target[:, :, ::7, ::7] = 0.0

        outputs = model(image, focal)
        depth = outputs[-1]
        self.assertEqual(tuple(depth.shape), (1, 1, 416, 544))
        self.assertTrue(torch.isfinite(depth).all())

        valid = target > 0.1
        loss = bts.silog_loss(variance_focus=0.85)(depth, target, valid)
        loss.backward()
        for module in (model.encoder, model.decoder):
            gradients = [
                parameter.grad for parameter in module.parameters()
                if parameter.requires_grad
            ]
            self.assertTrue(gradients)
            self.assertTrue(all(gradient is not None for gradient in gradients))
            self.assertTrue(all(
                torch.isfinite(gradient).all() for gradient in gradients
            ))
            self.assertGreater(
                sum(gradient.abs().sum().item() for gradient in gradients),
                0.0
            )

        model.eval()
        with torch.no_grad():
            expected = model(image, focal)[-1]
            eval_depth = model(torch.randn(1, 3, 480, 640), focal)[-1]
        self.assertEqual(tuple(eval_depth.shape), (1, 1, 480, 640))
        self.assertTrue(torch.isfinite(eval_depth).all())
        checkpoint = BytesIO()
        torch.save({'model': model.state_dict()}, checkpoint)
        checkpoint.seek(0)
        clone = self.build_model_without_download(make_params())
        clone.load_state_dict(
            torch.load(checkpoint, map_location='cpu', weights_only=False)['model'],
            strict=True
        )
        clone.eval()
        with torch.no_grad():
            actual = clone(image, focal)[-1]
        torch.testing.assert_close(actual, expected)

    def test_lpg_uses_input_device_and_dtype(self):
        guidance = bts.local_planar_guidance(2)
        plane = torch.zeros(1, 4, 2, 3, dtype=torch.float64)
        plane[:, 2] = 1.0
        plane[:, 3] = 2.0
        depth = guidance(plane, torch.ones(1, dtype=torch.float64))
        self.assertEqual(depth.dtype, torch.float64)
        self.assertEqual(tuple(depth.shape), (1, 4, 6))
        self.assertTrue(torch.isfinite(depth).all())

    def test_model_parameter_counts_and_adam_step(self):
        model = self.build_model_without_download(make_params(bts_size=512))
        encoder_count = sum(parameter.numel() for parameter in model.encoder.parameters())
        decoder_count = sum(parameter.numel() for parameter in model.decoder.parameters())
        print('ConvNeXt encoder parameters: {}'.format(encoder_count))
        print('BTS decoder parameters: {}'.format(decoder_count))

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2, eps=1e-3)
        parameter = next(model.encoder.parameters())
        before = parameter.detach().clone()
        image = torch.randn(1, 3, 64, 96)
        target = torch.full((1, 1, 64, 96), 2.0)
        depth = model(image, torch.ones(1))[-1]
        loss = bts.silog_loss(0.85)(depth, target, target > 0.1)
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.equal(parameter.detach(), before))


if __name__ == '__main__':
    unittest.main()
