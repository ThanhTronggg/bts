import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

import bts

try:
    import torchvision.models as torchvision_models
except ImportError:
    torchvision_models = None


class DummyEncoder(nn.Module):
    def __init__(self, params):
        super(DummyEncoder, self).__init__()
        self.feat_out_channels = [48, 96, 192, 384, 768]
        self.stage1 = nn.Conv2d(3, 96, kernel_size=4, stride=4)
        self.stage2 = nn.Conv2d(96, 192, kernel_size=2, stride=2)
        self.stage3 = nn.Conv2d(192, 384, kernel_size=2, stride=2)
        self.stage4 = nn.Conv2d(384, 768, kernel_size=2, stride=2)
        self.swin_h2_adapter = nn.ConvTranspose2d(96, 48, 2, 2)

    def forward(self, image):
        stage1 = self.stage1(image)
        stage2 = self.stage2(stage1)
        stage3 = self.stage3(stage2)
        stage4 = self.stage4(stage3)
        return [
            self.swin_h2_adapter(stage1), stage1, stage2, stage3, stage4
        ]


class DummyDecoder(nn.Module):
    def __init__(self, params, feat_out_channels, num_features):
        super(DummyDecoder, self).__init__()

    def forward(self, features, focal):
        return tuple(features)


def make_params(**overrides):
    params = dict(
        encoder='swin_tiny_bts',
        dataset='nyu',
        max_depth=10.0,
        bts_size=16,
        variance_focus=0.85,
        use_gcg_fusion=False,
        gcg_channels=16,
        gcg_gate_type='spatial',
        gcg_beta=4.0,
        gcg_ablation='consistency',
    )
    params.update(overrides)
    return SimpleNamespace(**params)


class GeometryConsistencyFusionTests(unittest.TestCase):
    def build_model(self, params):
        with patch.object(bts, 'encoder', DummyEncoder), \
                patch.object(bts, 'bts', DummyDecoder):
            return bts.BtsModel(params)

    def test_gcg_forward_shapes_finite_and_gradients(self):
        model = self.build_model(make_params(use_gcg_fusion=True))
        image = torch.randn(2, 3, 64, 96)
        focal = torch.ones(2)
        depth_gt = torch.full((2, 1, 64, 96), 2.0)

        outputs, geometry_depths, diagnostics = model(
            image, focal, return_geometry=True, return_diagnostics=True
        )

        expected = [(32, 48), (16, 24), (8, 12), (4, 6), (2, 3)]
        self.assertEqual([tuple(value.shape[-2:]) for value in outputs], expected)
        self.assertEqual(
            [value.shape[1] for value in outputs], [48, 96, 192, 384, 768]
        )
        self.assertTrue(all(torch.isfinite(value).all() for value in outputs))
        self.assertEqual(len(geometry_depths), 4)
        gate_weights = diagnostics['gate_weights']
        self.assertEqual(tuple(gate_weights.shape), (2, 4, 16, 24))
        torch.testing.assert_close(
            gate_weights.sum(dim=1), torch.ones(2, 16, 24)
        )

        loss = sum(value.mean() for value in outputs)
        loss = loss + bts.geometry_auxiliary_silog_loss(
            geometry_depths, depth_gt, make_params()
        )
        loss.backward()
        missing_gradients = [
            name for name, parameter in model.gcg_fusion.named_parameters()
            if parameter.grad is None or not torch.isfinite(parameter.grad).all()
        ]
        self.assertEqual(missing_gradients, [])

    def test_residual_fusion_preserves_each_original_scale(self):
        model = self.build_model(make_params(use_gcg_fusion=True))
        image = torch.randn(1, 3, 64, 96)
        original_features = model.encoder(image)[1:]
        corrections = {}
        hooks = [
            head.register_forward_hook(
                lambda _module, _inputs, output, index=index:
                corrections.__setitem__(index, output)
            )
            for index, head in enumerate(model.gcg_fusion.output_heads)
        ]
        outputs = model(image, torch.ones(1))
        for hook in hooks:
            hook.remove()

        for index, (base, output) in enumerate(zip(original_features, outputs[1:])):
            expected = (
                base
                + model.gcg_fusion.residual_scales[index] * corrections[index]
            )
            torch.testing.assert_close(output, expected)
            self.assertGreater((output - base).abs().max().item(), 0)
        self.assertTrue(torch.all(model.gcg_fusion.residual_scales == 1e-3))

    def test_baseline_path_keeps_decoder_interface_and_strict_state_loading(self):
        model = self.build_model(make_params())
        outputs = model(torch.randn(1, 3, 64, 96), torch.ones(1))
        self.assertIsNone(model.gcg_fusion)
        self.assertEqual(len(outputs), 5)
        self.assertFalse(any(key.startswith('gcg_fusion.') for key in model.state_dict()))
        clone = self.build_model(make_params())
        clone.load_state_dict(model.state_dict(), strict=True)

    def test_gcg_checkpoint_roundtrip_and_parameter_delta(self):
        baseline = self.build_model(make_params())
        config = {
            'use_gcg_fusion': True,
            'gcg_channels': 128,
            'gcg_gate_type': 'spatial',
            'gcg_beta': 4.0,
            'gcg_ablation': 'consistency',
            'use_geometry_aux_loss': True,
            'lambda_geo': 0.1,
        }
        params = make_params(**config)
        model = self.build_model(params)
        baseline_params = sum(value.numel() for value in baseline.parameters())
        model_params = sum(value.numel() for value in model.parameters())
        self.assertEqual(model_params - baseline_params, 371112)

        checkpoint = BytesIO()
        torch.save(
            {'model': model.state_dict(), 'gcg_config': config}, checkpoint
        )
        checkpoint.seek(0)
        loaded = torch.load(checkpoint, weights_only=False)
        inference_params = make_params()
        bts.load_gcg_config(inference_params, loaded)
        clone = self.build_model(inference_params)
        clone.load_state_dict(loaded['model'], strict=True)
        self.assertIsNotNone(clone.gcg_fusion)

    def test_global_gate_and_auxiliary_masking(self):
        model = self.build_model(make_params(
            use_gcg_fusion=True, gcg_gate_type='global'
        ))
        outputs, geometry_depths = model(
            torch.randn(1, 3, 64, 96), torch.ones(1), return_geometry=True
        )
        self.assertTrue(all(torch.isfinite(value).all() for value in outputs))

        depth_gt = torch.zeros(1, 1, 64, 96)
        depth_gt[:, :, :32] = 2.0
        depth_gt[:, :, 32:] = 20.0
        loss = bts.geometry_auxiliary_silog_loss(
            geometry_depths, depth_gt, make_params()
        )
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            bts.geometry_auxiliary_silog_loss(
                geometry_depths, torch.zeros_like(depth_gt), make_params()
            )

    @unittest.skipIf(
        torchvision_models is None, 'TorchVision is unavailable'
    )
    def test_actual_swin_tiny_feature_shapes(self):
        original_swin_t = torchvision_models.swin_t
        with patch.object(
            torchvision_models, 'swin_t',
            side_effect=lambda weights=None: original_swin_t(weights=None)
        ):
            model_encoder = bts.encoder(
                SimpleNamespace(encoder='swin_tiny_bts')
            )
        with torch.no_grad():
            features = model_encoder(torch.randn(1, 3, 416, 544))
        self.assertEqual(
            [tuple(feature.shape[1:]) for feature in features],
            [
                (48, 208, 272),
                (96, 104, 136),
                (192, 52, 68),
                (384, 26, 34),
                (768, 13, 17),
            ]
        )

    def test_actual_bts_decoder_integration_e5_and_e6(self):
        params = make_params(
            use_gcg_fusion=True, gcg_channels=16, bts_size=128
        )
        with patch.object(bts, 'encoder', DummyEncoder), \
                patch.object(
                    bts.local_planar_guidance, 'forward',
                    lambda lpg, plane, focal: plane[:, 3].repeat_interleave(
                        int(lpg.upratio), dim=1
                    ).repeat_interleave(int(lpg.upratio), dim=2)
                ):
            for use_aux in (False, True):
                with self.subTest(use_aux=use_aux):
                    params.use_geometry_aux_loss = use_aux
                    params.gcg_ablation = 'consistency'
                    model = bts.BtsModel(params)
                    image = torch.randn(1, 3, 64, 96)
                    depth_gt = torch.full((1, 1, 64, 96), 2.0)
                    if use_aux:
                        outputs, geometry_depths = model(
                            image, torch.ones(1), return_geometry=True
                        )
                    else:
                        outputs, diagnostics = model(
                            image, torch.ones(1), return_diagnostics=True
                        )
                        geometry_depths = None
                        self.assertIsNotNone(diagnostics['gate_weights'])
                    self.assertEqual(tuple(outputs[-1].shape), (1, 1, 64, 96))
                    self.assertTrue(
                        all(torch.isfinite(output).all() for output in outputs)
                    )

                    loss = outputs[-1].mean()
                    if use_aux:
                        loss = loss + 0.1 * bts.geometry_auxiliary_silog_loss(
                            geometry_depths, depth_gt, params
                        )
                    loss.backward()
                    self.assertTrue(all(
                        parameter.grad is not None
                        and torch.isfinite(parameter.grad).all()
                        for parameter in model.gcg_fusion.parameters()
                    ))


if __name__ == '__main__':
    unittest.main()
