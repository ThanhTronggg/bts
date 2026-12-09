import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

import bts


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

        outputs, geometry_depths = model(image, focal, return_geometry=True)

        expected = [(32, 48), (16, 24), (8, 12), (4, 6), (2, 3)]
        self.assertEqual([tuple(value.shape[-2:]) for value in outputs], expected)
        self.assertEqual(
            [value.shape[1] for value in outputs], [48, 96, 192, 384, 768]
        )
        self.assertTrue(all(torch.isfinite(value).all() for value in outputs))
        self.assertEqual(len(geometry_depths), 4)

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
        params = make_params(use_gcg_fusion=True, gcg_channels=128)
        model = self.build_model(params)
        baseline_params = sum(value.numel() for value in baseline.parameters())
        model_params = sum(value.numel() for value in model.parameters())
        self.assertEqual(model_params - baseline_params, 371108)

        checkpoint = BytesIO()
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)
        clone = self.build_model(params)
        clone.load_state_dict(torch.load(checkpoint), strict=True)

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


if __name__ == '__main__':
    unittest.main()
