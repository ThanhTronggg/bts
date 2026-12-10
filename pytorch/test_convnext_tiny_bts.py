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
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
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

                with patch.object(
                    training.os, 'replace',
                    side_effect=OSError('simulated atomic replace failure')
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
            saved = bts.load_checkpoint(latest_path)
            self.assertEqual(saved['global_step'], 1000)
            self.assertEqual(
                training.resolve_checkpoint_path(model_dir), latest_path
            )
            restored_model = torch.nn.Linear(2, 1)
            restored_optimizer = torch.optim.Adam(restored_model.parameters())
            restored_optimizer.load_state_dict(saved['optimizer'])
            self.assertEqual(len(restored_optimizer.state), 2)

    def test_checkpoint_loader_supports_both_torch_load_signatures(self):
        legacy_calls = []

        def legacy_load(path, map_location=None):
            legacy_calls.append((path, map_location))
            return {'global_step': 7}

        with patch.object(bts.torch, 'load', legacy_load):
            self.assertEqual(
                bts.load_checkpoint('legacy-checkpoint'),
                {'global_step': 7}
            )
        self.assertEqual(
            legacy_calls, [('legacy-checkpoint', 'cpu')]
        )

        modern_calls = []

        def modern_load(path, map_location=None, weights_only=True):
            modern_calls.append((path, map_location, weights_only))
            return {'global_step': 8}

        with patch.object(bts.torch, 'load', modern_load):
            self.assertEqual(
                bts.load_checkpoint('modern-checkpoint'),
                {'global_step': 8}
            )
        self.assertEqual(
            modern_calls, [('modern-checkpoint', 'cpu', False)]
        )

    def test_checkpoint_directory_resolution_ignores_temporary_files(self):
        with tempfile.TemporaryDirectory() as output_dir:
            legacy_path = os.path.join(output_dir, 'model-latest')
            older_path = os.path.join(output_dir, 'model-500')
            newest_path = os.path.join(output_dir, 'model-1000')
            temporary_path = newest_path + '.tmp'
            for path in (legacy_path, older_path, newest_path, temporary_path):
                with open(path, 'wb') as checkpoint_file:
                    checkpoint_file.write(b'checkpoint')

            self.assertEqual(
                bts.resolve_checkpoint_path(output_dir), newest_path
            )
            os.remove(newest_path)
            self.assertEqual(
                bts.resolve_checkpoint_path(output_dir), older_path
            )
            os.remove(older_path)
            self.assertEqual(
                bts.resolve_checkpoint_path(output_dir), legacy_path
            )
            os.remove(legacy_path)
            self.assertEqual(
                bts.resolve_checkpoint_path(output_dir), output_dir
            )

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

    def test_set_misc_freezes_only_the_convnext_stem_by_default(self):
        model = self.build_model_without_download(make_params())
        training_args = SimpleNamespace(
            encoder='convnext_tiny_bts',
            fix_first_conv_blocks=False,
            fix_first_conv_block=False,
            bn_no_track_stats=False,
        )

        bts.set_misc(model, training_args)

        frozen = {
            name for name, parameter in model.encoder.named_parameters()
            if not parameter.requires_grad
        }
        self.assertIn('base_model.0.0.weight', frozen)
        self.assertIn('base_model.0.1.weight', frozen)
        self.assertFalse(any(name.startswith('base_model.1.') for name in frozen))
        self.assertTrue(model.encoder.convnext_h2_adapter.weight.requires_grad)
        self.assertTrue(model.encoder.base_model[1][0].block[0].weight.requires_grad)

    def test_set_misc_convnext_explicit_block_freezing(self):
        for flags, expected_frozen, expected_trainable in (
            (
                {'fix_first_conv_block': True},
                'base_model.1.0.block.0.weight',
                'base_model.1.1.block.0.weight',
            ),
            (
                {'fix_first_conv_blocks': True},
                'base_model.1.1.block.0.weight',
                'base_model.1.2.block.0.weight',
            ),
        ):
            model = self.build_model_without_download(make_params())
            training_args = SimpleNamespace(
                encoder='convnext_tiny_bts',
                fix_first_conv_blocks=False,
                fix_first_conv_block=False,
                bn_no_track_stats=False,
            )
            for name, value in flags.items():
                setattr(training_args, name, value)

            bts.set_misc(model, training_args)

            parameters = dict(model.encoder.named_parameters())
            self.assertFalse(parameters[expected_frozen].requires_grad)
            self.assertTrue(parameters[expected_trainable].requires_grad)

    def test_set_misc_preserves_densenet_resnet_swin_and_gcg_behavior(self):
        class BottleneckFixture(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(2, 2, 1)
                self.bn1 = torch.nn.BatchNorm2d(2)

        class EncoderFixture(torch.nn.Module):
            def __init__(self, encoder_name):
                super().__init__()
                self.base_model = torch.nn.Module()
                if encoder_name == 'densenet161_bts':
                    self.base_model.conv0 = torch.nn.Conv2d(3, 2, 1)
                    self.base_model.norm0 = torch.nn.BatchNorm2d(2)
                    self.base_model.denseblock1 = torch.nn.Module()
                    self.base_model.denseblock1.denselayer1 = torch.nn.Module()
                    self.base_model.denseblock1.denselayer1.norm1 = (
                        torch.nn.BatchNorm2d(2)
                    )
                    self.base_model.transition1 = torch.nn.Conv2d(2, 2, 1)
                elif encoder_name == 'resnet50_bts':
                    self.base_model.conv1 = torch.nn.Conv2d(3, 2, 1)
                    self.base_model.bn1 = torch.nn.BatchNorm2d(2)
                    self.base_model.layer1 = torch.nn.Sequential(
                        BottleneckFixture()
                    )
                    self.base_model.layer2 = torch.nn.Sequential(
                        BottleneckFixture()
                    )
                else:
                    self.base_model.features = torch.nn.Module()
                    self.base_model.features.norm = torch.nn.LayerNorm(2)
                    self.base_model.features.projection = torch.nn.Linear(2, 2)

        class ModelFixture(torch.nn.Module):
            def __init__(self, encoder_name):
                super().__init__()
                self.encoder = EncoderFixture(encoder_name)
                self.gcg_fusion = torch.nn.Linear(2, 2)

        expected_frozen = {
            'densenet161_bts': (
                'base_model.conv0.weight',
                'base_model.denseblock1.denselayer1.norm1.weight',
            ),
            'resnet50_bts': (
                'base_model.conv1.weight',
                'base_model.layer1.0.bn1.weight',
            ),
            'swin_tiny_bts': ('base_model.features.norm.weight',),
        }

        for encoder_name, frozen_names in expected_frozen.items():
            model = ModelFixture(encoder_name)
            training_args = SimpleNamespace(
                encoder=encoder_name,
                fix_first_conv_blocks=False,
                fix_first_conv_block=False,
                bn_no_track_stats=False,
            )

            bts.set_misc(model, training_args)

            parameters = dict(model.encoder.named_parameters())
            for name in frozen_names:
                self.assertFalse(parameters[name].requires_grad)
            if encoder_name == 'densenet161_bts':
                self.assertTrue(
                    parameters['base_model.transition1.weight'].requires_grad
                )
            elif encoder_name == 'resnet50_bts':
                self.assertTrue(
                    parameters['base_model.layer1.0.conv1.weight'].requires_grad
                )
            else:
                self.assertTrue(
                    parameters['base_model.features.projection.weight'].requires_grad
                )
            self.assertTrue(all(
                parameter.requires_grad
                for parameter in model.gcg_fusion.parameters()
            ))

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
            bts.load_checkpoint(checkpoint)['model'],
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
