import importlib
import os
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

import bts

try:
    import timm
except ImportError:
    timm = None


class StageDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(StageDownsample, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=2
        )

    def forward(self, feature):
        feature = feature.permute(0, 3, 1, 2).contiguous()
        feature = self.conv(feature)
        return feature.permute(0, 2, 3, 1).contiguous()


class PatchEmbedFixture(nn.Module):
    def __init__(self):
        super(PatchEmbedFixture, self).__init__()
        self.proj = nn.Conv2d(3, 192, kernel_size=4, stride=4)

    def forward(self, image):
        return self.proj(image).permute(0, 2, 3, 1).contiguous()


class FixtureSwinLarge(nn.Module):
    def __init__(self):
        super(FixtureSwinLarge, self).__init__()
        self.patch_embed = PatchEmbedFixture()
        self.pos_drop = nn.Identity()
        self.layers = nn.ModuleList([
            nn.Identity(),
            StageDownsample(192, 384),
            StageDownsample(384, 768),
            StageDownsample(768, 1536),
        ])
        self.norm = nn.LayerNorm(1536)

    def forward_features(self, image):
        feature = self.patch_embed(image)
        feature = self.pos_drop(feature)
        for layer in self.layers:
            feature = layer(feature)
        return self.norm(feature)


def make_params(**overrides):
    values = dict(
        encoder='swin_large_bts',
        dataset='nyu',
        max_depth=10.0,
        bts_size=128,
        variance_focus=0.85,
        use_gcg_fusion=False,
        guidance_type='lpg',
        load_pretrained_swin=False,
        swin_large_checkpoint='',
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def build_model(params):
    with patch.object(
        timm, 'create_model',
        side_effect=lambda *args, **kwargs: FixtureSwinLarge()
    ):
        return bts.BtsModel(params)


def cpu_lpg_forward(_module, plane_eq, _focal):
    ratio = int(_module.upratio)
    expanded = plane_eq.repeat_interleave(ratio, dim=2).repeat_interleave(
        ratio, dim=3
    )
    height, width = plane_eq.shape[-2:]
    device = plane_eq.device
    dtype = plane_eq.dtype
    u = torch.arange(ratio, device=device, dtype=dtype).view(1, 1, ratio)
    u = u.repeat(plane_eq.shape[0], height * ratio, width)
    v = torch.arange(ratio, device=device, dtype=dtype).view(1, ratio, 1)
    v = v.repeat(plane_eq.shape[0], height, width * ratio)
    u = (u - (ratio - 1) * 0.5) / ratio
    v = (v - (ratio - 1) * 0.5) / ratio
    return expanded[:, 3] / (
        expanded[:, 0] * u + expanded[:, 1] * v + expanded[:, 2]
    )


@unittest.skipIf(timm is None, 'Swin-Large support requires timm')
class SwinLargeBtsTests(unittest.TestCase):
    def test_training_configs_share_protocol_and_isolate_outputs(self):
        config_directory = Path(__file__).parent
        configurations = []
        for variant in ('lpg', 'aspp'):
            config_path = config_directory / (
                'arguments_train_nyu_official_swin_large_{}.txt'.format(
                    variant
                )
            )
            options = {}
            flags = set()
            tokens = [
                line.split()
                for line in config_path.read_text().splitlines()
                if line.strip()
            ]
            for parts in tokens:
                if len(parts) == 1:
                    flags.add(parts[0])
                else:
                    options[parts[0]] = parts[1]
            configurations.append((variant, options, flags))

        lpg, aspp = configurations
        for key in (
            '--encoder', '--dataset', '--data_path', '--gt_path',
            '--filenames_file', '--batch_size', '--num_epochs',
            '--learning_rate', '--weight_decay', '--adam_eps',
            '--input_height', '--input_width', '--max_depth', '--degree',
            '--save_freq', '--eval_freq', '--data_path_eval',
            '--gt_path_eval', '--filenames_file_eval',
        ):
            self.assertEqual(lpg[1][key], aspp[1][key], key)
        self.assertEqual(lpg[1]['--encoder'], 'swin_large_bts')
        self.assertEqual(lpg[1]['--guidance_type'], 'lpg')
        self.assertEqual(aspp[1]['--guidance_type'], 'aspp')
        self.assertEqual(lpg[1]['--batch_size'], '4')
        self.assertEqual(lpg[1]['--num_epochs'], '500')
        self.assertEqual(lpg[1]['--save_freq'], '500')
        self.assertIn('--amp', lpg[2])
        self.assertIn('--amp', aspp[2])
        self.assertNotEqual(
            lpg[1]['--model_name'], aspp[1]['--model_name']
        )
        self.assertNotEqual(
            lpg[1]['--log_directory'], aspp[1]['--log_directory']
        )
        self.assertNotEqual(
            lpg[1]['--dist_url'], aspp[1]['--dist_url']
        )

    def test_swin_large_factory_and_multiscale_shapes(self):
        calls = []

        def fake_factory(model_name, **kwargs):
            calls.append((model_name, kwargs))
            return FixtureSwinLarge()

        with patch.object(timm, 'create_model', side_effect=fake_factory):
            model_encoder = bts.swin_large_encoder(make_params())
        self.assertEqual(
            calls[0][0], 'swin_large_patch4_window7_224.ms_in22k'
        )
        self.assertFalse(calls[0][1]['pretrained'])
        self.assertEqual(calls[0][1]['num_classes'], 0)
        features = model_encoder(torch.randn(1, 3, 416, 544))
        self.assertEqual(
            [tuple(feature.shape[1:]) for feature in features],
            [
                (48, 208, 272),
                (192, 104, 136),
                (384, 52, 68),
                (768, 26, 34),
                (1536, 13, 17),
            ]
        )

    def test_actual_timm_swin_large_feature_dimensions(self):
        params = make_params()
        model_encoder = bts.swin_large_encoder(params).eval()
        with torch.no_grad():
            features = model_encoder(torch.randn(1, 3, 64, 96))
        self.assertEqual(
            [tuple(feature.shape[1:]) for feature in features],
            [
                (48, 32, 48),
                (192, 16, 24),
                (384, 8, 12),
                (768, 4, 6),
                (1536, 2, 3),
            ]
        )

    def test_official_checkpoint_filter_loads_and_reports_head_mismatch(self):
        class CheckpointFixture(nn.Module):
            def __init__(self):
                super(CheckpointFixture, self).__init__()
                self.patch_embed = nn.Module()
                self.patch_embed.proj = nn.Conv2d(1, 1, 1)
                self.layers = nn.ModuleList([
                    nn.Identity(), nn.Identity(), nn.Module()
                ])
                self.layers[2].downsample = nn.Linear(1, 1, bias=False)

        model = CheckpointFixture()
        state = {
            'module.patch_embed.proj.weight': torch.full((1, 1, 1, 1), 2.0),
            'module.patch_embed.proj.bias': torch.full((1,), 3.0),
            'module.layers.1.downsample.weight': torch.full((1, 1), 4.0),
            'module.head.weight': torch.zeros(21841, 1),
        }
        with patch.object(
            torch.hub, 'load_state_dict_from_url',
            return_value={'model': state}
        ) as download:
            report = bts.load_swin_large_22k_weights(model)
        download.assert_called_once_with(
            bts.SWIN_LARGE_22K_URL,
            map_location='cpu',
            progress=True,
            check_hash=False,
        )
        self.assertEqual(report['loaded_tensors'], 3)
        self.assertIn('head.fc.weight', report['unexpected_keys'])
        self.assertTrue(torch.all(model.patch_embed.proj.weight == 2.0))
        self.assertTrue(torch.all(model.layers[2].downsample.weight == 4.0))
        self.assertEqual(
            bts.SWIN_LARGE_22K_URL,
            'https://github.com/SwinTransformer/storage/releases/download/'
            'v1.0.0/swin_large_patch4_window7_224_22k.pth'
        )

    def test_incomplete_pretrained_load_fails_instead_of_random_fallback(self):
        model = nn.Linear(2, 2)
        with patch.object(
            torch.hub, 'load_state_dict_from_url',
            return_value={'weight': torch.ones_like(model.weight)}
        ):
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                bts.load_swin_large_22k_weights(model)

    def test_lpg_variant_runs_bts_and_preserves_original_lpg_calls(self):
        model = build_model(make_params(guidance_type='lpg'))
        self.assertIsNone(model.decoder.aspp_guidance)
        self.assertTrue(all(
            isinstance(getattr(model.decoder, name), bts.local_planar_guidance)
            for name in ('lpg8x8', 'lpg4x4', 'lpg2x2')
        ))
        calls = []

        def observed_lpg(module, plane_eq, focal):
            calls.append((module.upratio, tuple(plane_eq.shape)))
            return cpu_lpg_forward(module, plane_eq, focal)

        image = torch.randn(1, 3, 64, 96)
        with patch.object(bts.local_planar_guidance, 'forward', observed_lpg):
            outputs = model(image, torch.tensor([518.8579]))
            loss = outputs[-1].mean()
            loss.backward()
        self.assertEqual([call[0] for call in calls], [8.0, 4.0, 2.0])
        self.assertEqual(tuple(outputs[-1].shape), (1, 1, 64, 96))
        self.assertTrue(torch.isfinite(outputs[-1]).all())
        self.assertGreater(outputs[-1].min().item(), 0.0)
        self.assertLessEqual(outputs[-1].max().item(), 10.0)
        self.assertTrue(any(
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all()
            and parameter.grad.abs().sum().item() > 0
            for parameter in model.encoder.parameters()
        ))
        self.assertTrue(any(
            parameter.grad is not None
            and parameter.grad.abs().sum().item() > 0
            for parameter in model.decoder.parameters()
        ))

    def test_aspp_replaces_all_lpg_calls_and_backpropagates(self):
        model = build_model(make_params(guidance_type='aspp'))
        self.assertIsNone(model.decoder.lpg8x8)
        self.assertIsNone(model.decoder.lpg4x4)
        self.assertIsNone(model.decoder.lpg2x2)
        self.assertEqual(len(model.decoder.aspp_guidance), 3)
        self.assertFalse(any(
            isinstance(module, bts.local_planar_guidance)
            for module in model.decoder.modules()
        ))

        calls = []
        hooks = [
            module.register_forward_hook(
                lambda _module, inputs, output, index=index:
                calls.append((index, tuple(inputs[0].shape), tuple(output.shape)))
            )
            for index, module in enumerate(model.decoder.aspp_guidance)
        ]
        image = torch.randn(1, 3, 64, 96)
        outputs = model(image, torch.tensor([518.8579]))
        for hook in hooks:
            hook.remove()

        self.assertEqual([call[0] for call in calls], [0, 1, 2])
        self.assertEqual(
            [call[1][1:] for call in calls],
            [(4, 8, 12), (4, 16, 24), (4, 32, 48)]
        )
        self.assertTrue(all(call[2] == (1, 1, 64, 96) for call in calls))
        self.assertEqual(tuple(outputs[-1].shape), (1, 1, 64, 96))
        self.assertTrue(torch.isfinite(outputs[-1]).all())
        self.assertGreater(outputs[-1].min().item(), 0.0)
        self.assertLessEqual(outputs[-1].max().item(), 10.0)
        self.assertTrue(all(
            torch.isfinite(value).all()
            for value in outputs[:3]
        ))

        loss = outputs[-1].float().mean()
        loss.backward()
        for module in (model.encoder, model.decoder, model.decoder.aspp_guidance):
            self.assertTrue(any(
                parameter.grad is not None
                and torch.isfinite(parameter.grad).all()
                and parameter.grad.abs().sum().item() > 0
                for parameter in module.parameters()
            ))

    def test_aspp_checkpoint_save_resume_round_trip(self):
        model = build_model(make_params(guidance_type='aspp')).eval()
        image = torch.randn(1, 3, 64, 96)
        focal = torch.tensor([518.8579])
        with torch.no_grad():
            expected = model(image, focal)[-1]

        stream = BytesIO()
        torch.save({'model': model.state_dict(), 'global_step': 12}, stream)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
        clone = build_model(make_params(guidance_type='aspp')).eval()
        clone.load_state_dict(checkpoint['model'], strict=True)
        with torch.no_grad():
            actual = clone(image, focal)[-1]
        torch.testing.assert_close(actual, expected)

    def test_checkpoint_helpers_keep_previous_step_until_atomic_save(self):
        with patch.object(sys, 'argv', [
            'bts_main.py', '--data_path', '.', '--gt_path', '.',
            '--filenames_file', 'unused.txt',
        ]):
            training = importlib.import_module('bts_main')

        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        best_higher = torch.zeros(3)
        best_lower = torch.zeros(6)
        best_steps = [0] * 9
        with tempfile.TemporaryDirectory() as output_dir:
            training_args = SimpleNamespace(
                log_directory=output_dir,
                model_name='swin_large_checkpoint_test',
                use_gcg_fusion=False,
                gcg_channels=128,
                gcg_gate_type='spatial',
                gcg_beta=4.0,
                gcg_ablation='consistency',
                use_geometry_aux_loss=False,
                lambda_geo=0.1,
                guidance_type='aspp',
                swin_large_checkpoint='',
            )
            model_directory = os.path.join(
                output_dir, training_args.model_name
            )
            os.makedirs(model_directory)
            old_path = os.path.join(model_directory, 'model-500')
            with open(old_path, 'wb') as checkpoint_file:
                checkpoint_file.write(b'old checkpoint')

            with patch.object(training, 'args', training_args):
                with patch.object(
                    training.os, 'replace',
                    side_effect=OSError('replace failed')
                ):
                    with self.assertRaises(OSError):
                        training.save_latest_checkpoint(
                            model, optimizer, 1000, best_higher,
                            best_lower, best_steps
                        )
                with open(old_path, 'rb') as checkpoint_file:
                    self.assertEqual(checkpoint_file.read(), b'old checkpoint')

                training.save_latest_checkpoint(
                    model, optimizer, 1000, best_higher,
                    best_lower, best_steps
                )

            latest_path = os.path.join(model_directory, 'model-1000')
            self.assertEqual(
                training.resolve_checkpoint_path(model_directory), latest_path
            )
            self.assertFalse(os.path.exists(old_path))
            saved = bts.load_bts_checkpoint(latest_path)
            self.assertEqual(saved['global_step'], 1000)
            self.assertEqual(saved['gcg_config']['guidance_type'], 'aspp')


if __name__ == '__main__':
    unittest.main()
