# Copyright (C) 2019 Jin Han Lee
#
# This file is a part of BTS.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>

import torch
import torch.nn as nn
import torch.nn.functional as torch_nn_func
import math
import os
import inspect

from collections import namedtuple


# This sets the batch norm layers in pytorch as if {'is_training': False, 'scale': True} in tensorflow
def bn_init_as_tf(m):
    if isinstance(m, nn.BatchNorm2d):
        m.track_running_stats = True  # These two lines enable using stats (moving mean and var) loaded from pretrained model
        m.eval()                      # or zero mean and variance of one if the batch norm layer has no pretrained values
        m.affine = True
        m.requires_grad = True


def weights_init_xavier(m):
    if isinstance(m, nn.Conv2d):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)
            

class silog_loss(nn.Module):
    def __init__(self, variance_focus):
        super(silog_loss, self).__init__()
        self.variance_focus = variance_focus

    def forward(self, depth_est, depth_gt, mask):
        d = torch.log(depth_est[mask]) - torch.log(depth_gt[mask])
        return torch.sqrt((d ** 2).mean() - self.variance_focus * (d.mean() ** 2)) * 10.0


def geometry_auxiliary_silog_loss(geometry_depths, depth_gt, params):
    min_depth = 0.1 if params.dataset == 'nyu' else 1.0
    max_depth = params.max_depth
    losses = []
    for prediction in geometry_depths:
        target = torch_nn_func.interpolate(
            depth_gt, size=prediction.shape[-2:], mode='nearest'
        )
        valid = (target > min_depth) & (target <= max_depth)
        if not valid.any():
            raise ValueError('Geometry SILog loss requires valid depth pixels')
        predicted_depth = prediction.clamp(min=min_depth, max=max_depth)
        difference = (
            torch.log(predicted_depth[valid]) - torch.log(target[valid])
        )
        silog = (
            difference.square().mean()
            - params.variance_focus * difference.mean().square()
        ).clamp_min(torch.finfo(difference.dtype).tiny).sqrt() * 10.0
        losses.append(silog)
    if not losses:
        raise ValueError('Geometry SILog loss requires geometry predictions')
    return torch.stack(losses).mean()


def load_gcg_config(params, checkpoint):
    for name, value in checkpoint.get('gcg_config', {}).items():
        setattr(params, name, value)
    return params


class atrous_conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation, apply_bn_first=True):
        super(atrous_conv, self).__init__()
        self.atrous_conv = torch.nn.Sequential()
        if apply_bn_first:
            self.atrous_conv.add_module('first_bn', nn.BatchNorm2d(in_channels, momentum=0.01, affine=True, track_running_stats=True, eps=1.1e-5))
        
        self.atrous_conv.add_module('aconv_sequence', nn.Sequential(nn.ReLU(),
                                                                    nn.Conv2d(in_channels=in_channels, out_channels=out_channels*2, bias=False, kernel_size=1, stride=1, padding=0),
                                                                    nn.BatchNorm2d(out_channels*2, momentum=0.01, affine=True, track_running_stats=True),
                                                                    nn.ReLU(),
                                                                    nn.Conv2d(in_channels=out_channels * 2, out_channels=out_channels, bias=False, kernel_size=3, stride=1,
                                                                              padding=(dilation, dilation), dilation=dilation)))

    def forward(self, x):
        return self.atrous_conv.forward(x)
    

class upconv(nn.Module):
    def __init__(self, in_channels, out_channels, ratio=2):
        super(upconv, self).__init__()
        self.elu = nn.ELU()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, bias=False, kernel_size=3, stride=1, padding=1)
        self.ratio = ratio
        
    def forward(self, x):
        up_x = torch_nn_func.interpolate(x, scale_factor=self.ratio, mode='nearest')
        out = self.conv(up_x)
        out = self.elu(out)
        return out


class reduction_1x1(nn.Sequential):
    def __init__(self, num_in_filters, num_out_filters, max_depth, is_final=False):
        super(reduction_1x1, self).__init__()        
        self.max_depth = max_depth
        self.is_final = is_final
        self.sigmoid = nn.Sigmoid()
        self.reduc = torch.nn.Sequential()
        
        while num_out_filters >= 4:
            if num_out_filters < 8:
                if self.is_final:
                    self.reduc.add_module('final', torch.nn.Sequential(nn.Conv2d(num_in_filters, out_channels=1, bias=False,
                                                                                 kernel_size=1, stride=1, padding=0),
                                                                       nn.Sigmoid()))
                else:
                    self.reduc.add_module('plane_params', torch.nn.Conv2d(num_in_filters, out_channels=3, bias=False,
                                                                          kernel_size=1, stride=1, padding=0))
                break
            else:
                self.reduc.add_module('inter_{}_{}'.format(num_in_filters, num_out_filters),
                                      torch.nn.Sequential(nn.Conv2d(in_channels=num_in_filters, out_channels=num_out_filters,
                                                                    bias=False, kernel_size=1, stride=1, padding=0),
                                                          nn.ELU()))

            num_in_filters = num_out_filters
            num_out_filters = num_out_filters // 2
    
    def forward(self, net):
        net = self.reduc.forward(net)
        if not self.is_final:
            theta = self.sigmoid(net[:, 0, :, :]) * math.pi / 3
            phi = self.sigmoid(net[:, 1, :, :]) * math.pi * 2
            dist = self.sigmoid(net[:, 2, :, :]) * self.max_depth
            n1 = torch.mul(torch.sin(theta), torch.cos(phi)).unsqueeze(1)
            n2 = torch.mul(torch.sin(theta), torch.sin(phi)).unsqueeze(1)
            n3 = torch.cos(theta).unsqueeze(1)
            n4 = dist.unsqueeze(1)
            net = torch.cat([n1, n2, n3, n4], dim=1)
        
        return net

class local_planar_guidance(nn.Module):
    def __init__(self, upratio):
        super(local_planar_guidance, self).__init__()
        self.upratio = upratio
        self.u = torch.arange(self.upratio).reshape([1, 1, self.upratio]).float()
        self.v = torch.arange(int(self.upratio)).reshape([1, self.upratio, 1]).float()
        self.upratio = float(upratio)

    def forward(self, plane_eq, focal):
        plane_eq_expanded = torch.repeat_interleave(plane_eq, int(self.upratio), 2)
        plane_eq_expanded = torch.repeat_interleave(plane_eq_expanded, int(self.upratio), 3)
        n1 = plane_eq_expanded[:, 0, :, :]
        n2 = plane_eq_expanded[:, 1, :, :]
        n3 = plane_eq_expanded[:, 2, :, :]
        n4 = plane_eq_expanded[:, 3, :, :]
        
        u = self.u.repeat(plane_eq.size(0), plane_eq.size(2) * int(self.upratio), plane_eq.size(3)).cuda()
        u = (u - (self.upratio - 1) * 0.5) / self.upratio
        
        v = self.v.repeat(plane_eq.size(0), plane_eq.size(2), plane_eq.size(3) * int(self.upratio)).cuda()
        v = (v - (self.upratio - 1) * 0.5) / self.upratio

        return n4 / (n1 * u + n2 * v + n3)


class ASPPGuidance(nn.Module):
    def __init__(self, input_channels, max_depth, min_depth=0.1,
                 hidden_channels=32):
        super(ASPPGuidance, self).__init__()
        self.max_depth = float(max_depth)
        self.min_depth = float(min_depth)
        if not 0 < self.min_depth < self.max_depth:
            raise ValueError('ASPP depth bounds must satisfy 0 < min < max')

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    input_channels, hidden_channels, kernel_size=3,
                    padding=dilation, dilation=dilation, bias=False
                ),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True),
            )
            for dilation in (1, 2, 4, 8)
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_channels * len(self.branches), hidden_channels,
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.predict = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)

    def forward(self, feature, output_size):
        contextual = torch.cat(
            [branch(feature) for branch in self.branches], dim=1
        )
        logits = self.predict(self.fuse(contextual))
        logits = torch_nn_func.interpolate(
            logits, size=output_size, mode='bilinear', align_corners=False
        )
        return self.min_depth + torch.sigmoid(logits) * (
            self.max_depth - self.min_depth
        )


SWIN_LARGE_22K_URL = (
    'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/'
    'swin_large_patch4_window7_224_22k.pth'
)
SWIN_LARGE_22K_MODEL = 'swin_large_patch4_window7_224.ms_in22k'


def cache_swin_large_22k_checkpoint(checkpoint_path=''):
    if checkpoint_path:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                'Swin-Large ImageNet-22K checkpoint not found: {}'.format(
                    checkpoint_path
                )
            )
        return checkpoint_path
    torch.hub.load_state_dict_from_url(
        SWIN_LARGE_22K_URL,
        map_location='cpu',
        progress=True,
        check_hash=False,
    )
    cached_path = os.path.join(
        torch.hub.get_dir(), 'checkpoints',
        os.path.basename(SWIN_LARGE_22K_URL)
    )
    if not os.path.isfile(cached_path):
        raise RuntimeError(
            'Swin-Large checkpoint download completed without a cache file: '
            '{}'.format(cached_path)
        )
    return cached_path


def load_bts_checkpoint(path):
    load_kwargs = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        load_kwargs['weights_only'] = False
    return torch.load(path, **load_kwargs)


def load_swin_large_22k_weights(model, checkpoint_path=''):
    if checkpoint_path:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                'Swin-Large ImageNet-22K checkpoint not found: {}'.format(
                    checkpoint_path
                )
            )
        checkpoint = load_bts_checkpoint(checkpoint_path)
    else:
        checkpoint = torch.hub.load_state_dict_from_url(
            SWIN_LARGE_22K_URL,
            map_location='cpu',
            progress=True,
            check_hash=False,
        )

    state_dict = checkpoint
    for wrapper_key in ('model', 'state_dict'):
        if isinstance(state_dict, dict) and wrapper_key in state_dict:
            state_dict = state_dict[wrapper_key]
            break
    if not isinstance(state_dict, dict):
        raise TypeError('Swin-Large checkpoint must contain a state dictionary')

    try:
        from timm.models.swin_transformer import checkpoint_filter_fn
    except ImportError as error:
        raise ImportError(
            'The installed timm version does not expose Swin checkpoint conversion'
        ) from error
    unwrapped_state = {}
    for key, value in state_dict.items():
        normalized_key = key
        while normalized_key.startswith('module.'):
            normalized_key = normalized_key[len('module.'):]
        unwrapped_state[normalized_key] = value
    state_dict = checkpoint_filter_fn(unwrapped_state, model)

    model_state = model.state_dict()
    compatible_state = {}
    ignored_keys = []
    shape_mismatches = []
    for key, value in state_dict.items():
        normalized_key = key
        if normalized_key.startswith('head.'):
            ignored_keys.append(normalized_key)
            continue
        if normalized_key not in model_state:
            if ('relative_position_index' in normalized_key
                    or normalized_key.endswith('attn_mask')):
                ignored_keys.append(normalized_key)
                continue
            raise RuntimeError(
                'Unexpected Swin-Large checkpoint key: {}'.format(
                    normalized_key
                )
            )
        if model_state[normalized_key].shape != value.shape:
            shape_mismatches.append(
                '{}: checkpoint {}, model {}'.format(
                    normalized_key, tuple(value.shape),
                    tuple(model_state[normalized_key].shape)
                )
            )
            continue
        compatible_state[normalized_key] = value

    if shape_mismatches:
        raise RuntimeError(
            'Swin-Large checkpoint tensor shape mismatch: {}'.format(
                '; '.join(shape_mismatches[:10])
            )
        )

    incompatible = model.load_state_dict(compatible_state, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    allowed_missing = {'head.weight', 'head.bias'}
    unexpected_keys.extend(ignored_keys)
    unresolved_missing = [
        key for key in missing_keys if key not in allowed_missing
    ]
    unresolved_unexpected = [
        key for key in unexpected_keys
        if not key.startswith('head.')
        and 'relative_position_index' not in key
        and not key.endswith('attn_mask')
    ]
    print(
        'Loaded Swin-Large ImageNet-22K weights from {}: {} tensors; '
        'missing keys: {}; unexpected/ignored keys: {}'.format(
            checkpoint_path or SWIN_LARGE_22K_URL,
            len(compatible_state), missing_keys, unexpected_keys
        )
    )
    if unresolved_missing or unresolved_unexpected:
        raise RuntimeError(
            'Incomplete Swin-Large pretrained load; missing={}, unexpected={}'
            .format(unresolved_missing, unresolved_unexpected)
        )
    if not compatible_state:
        raise RuntimeError('No Swin-Large pretrained tensors were loaded')
    return {
        'loaded_tensors': len(compatible_state),
        'missing_keys': missing_keys,
        'unexpected_keys': unexpected_keys,
    }


class swin_large_encoder(nn.Module):
    def __init__(self, params):
        super(swin_large_encoder, self).__init__()
        try:
            import timm
        except ImportError as error:
            raise ImportError(
                'Swin-Large requires timm; install timm==1.0.15'
            ) from error

        self.base_model = timm.create_model(
            SWIN_LARGE_22K_MODEL,
            pretrained=False,
            num_classes=0,
            img_size=(416, 544),
            strict_img_size=False,
        )
        self.swin_pos_drop = getattr(
            self.base_model, 'pos_drop', nn.Identity()
        )
        self.pretrained_report = None
        if getattr(params, 'load_pretrained_swin', True):
            checkpoint_path = getattr(params, 'swin_large_checkpoint', '')
            self.pretrained_report = load_swin_large_22k_weights(
                self.base_model, checkpoint_path
            )
        self.swin_h2_adapter = nn.ConvTranspose2d(
            192, 48, kernel_size=2, stride=2
        )
        self.feat_out_channels = [48, 192, 384, 768, 1536]

    def forward(self, x):
        feature = self.base_model.patch_embed(x)
        feature = self.swin_pos_drop(feature)
        stages = []
        for index, layer in enumerate(self.base_model.layers):
            feature = layer(feature)
            if index == len(self.base_model.layers) - 1:
                feature = self.base_model.norm(feature)
            stage = feature.permute(0, 3, 1, 2).contiguous()
            stride = (4, 8, 16, 32)[index]
            expected_size = (x.shape[-2] // stride, x.shape[-1] // stride)
            if tuple(stage.shape[-2:]) != expected_size:
                raise RuntimeError(
                    'Swin-Large stride {} feature shape {}; expected {}'.format(
                        stride, tuple(stage.shape[-2:]), expected_size
                    )
                )
            stages.append(stage)
        return [self.swin_h2_adapter(stages[0])] + stages


class bts(nn.Module):
    def __init__(self, params, feat_out_channels, num_features=512):
        super(bts, self).__init__()
        self.params = params
        self.guidance_type = getattr(params, 'guidance_type', 'lpg')
        if self.guidance_type not in ('lpg', 'aspp'):
            raise ValueError('guidance_type must be lpg or aspp')

        self.upconv5    = upconv(feat_out_channels[4], num_features)
        self.bn5        = nn.BatchNorm2d(num_features, momentum=0.01, affine=True, eps=1.1e-5)
        
        self.conv5      = torch.nn.Sequential(nn.Conv2d(num_features + feat_out_channels[3], num_features, 3, 1, 1, bias=False),
                                              nn.ELU())
        self.upconv4    = upconv(num_features, num_features // 2)
        self.bn4        = nn.BatchNorm2d(num_features // 2, momentum=0.01, affine=True, eps=1.1e-5)
        self.conv4      = torch.nn.Sequential(nn.Conv2d(num_features // 2 + feat_out_channels[2], num_features // 2, 3, 1, 1, bias=False),
                                              nn.ELU())
        self.bn4_2      = nn.BatchNorm2d(num_features // 2, momentum=0.01, affine=True, eps=1.1e-5)
        
        self.daspp_3    = atrous_conv(num_features // 2, num_features // 4, 3, apply_bn_first=False)
        self.daspp_6    = atrous_conv(num_features // 2 + num_features // 4 + feat_out_channels[2], num_features // 4, 6)
        self.daspp_12   = atrous_conv(num_features + feat_out_channels[2], num_features // 4, 12)
        self.daspp_18   = atrous_conv(num_features + num_features // 4 + feat_out_channels[2], num_features // 4, 18)
        self.daspp_24   = atrous_conv(num_features + num_features // 2 + feat_out_channels[2], num_features // 4, 24)
        self.daspp_conv = torch.nn.Sequential(nn.Conv2d(num_features + num_features // 2 + num_features // 4, num_features // 4, 3, 1, 1, bias=False),
                                              nn.ELU())
        self.reduc8x8   = reduction_1x1(num_features // 4, num_features // 4, self.params.max_depth)
        if self.guidance_type == 'lpg':
            self.lpg8x8 = local_planar_guidance(8)
            self.lpg4x4 = local_planar_guidance(4)
            self.lpg2x2 = local_planar_guidance(2)
            self.aspp_guidance = None
        else:
            min_depth = 0.1 if params.dataset == 'nyu' else 1.0
            self.lpg8x8 = None
            self.lpg4x4 = None
            self.lpg2x2 = None
            self.aspp_guidance = nn.ModuleList([
                ASPPGuidance(4, params.max_depth, min_depth),
                ASPPGuidance(4, params.max_depth, min_depth),
                ASPPGuidance(4, params.max_depth, min_depth),
            ])
        
        self.upconv3    = upconv(num_features // 4, num_features // 4)
        self.bn3        = nn.BatchNorm2d(num_features // 4, momentum=0.01, affine=True, eps=1.1e-5)
        self.conv3      = torch.nn.Sequential(nn.Conv2d(num_features // 4 + feat_out_channels[1] + 1, num_features // 4, 3, 1, 1, bias=False),
                                              nn.ELU())
        self.reduc4x4   = reduction_1x1(num_features // 4, num_features // 8, self.params.max_depth)
        
        self.upconv2    = upconv(num_features // 4, num_features // 8)
        self.bn2        = nn.BatchNorm2d(num_features // 8, momentum=0.01, affine=True, eps=1.1e-5)
        self.conv2      = torch.nn.Sequential(nn.Conv2d(num_features // 8 + feat_out_channels[0] + 1, num_features // 8, 3, 1, 1, bias=False),
                                              nn.ELU())
        
        self.reduc2x2   = reduction_1x1(num_features // 8, num_features // 16, self.params.max_depth)
        
        self.upconv1    = upconv(num_features // 8, num_features // 16)
        self.reduc1x1   = reduction_1x1(num_features // 16, num_features // 32, self.params.max_depth, is_final=True)
        self.conv1      = torch.nn.Sequential(nn.Conv2d(num_features // 16 + 4, num_features // 16, 3, 1, 1, bias=False),
                                              nn.ELU())
        self.get_depth  = torch.nn.Sequential(nn.Conv2d(num_features // 16, 1, 3, 1, 1, bias=False),
                                              nn.Sigmoid())

    def forward(self, features, focal):
        skip0, skip1, skip2, skip3 = features[0], features[1], features[2], features[3]
        dense_features = torch.nn.ReLU()(features[4])
        upconv5 = self.upconv5(dense_features) # H/16
        upconv5 = self.bn5(upconv5)
        concat5 = torch.cat([upconv5, skip3], dim=1)
        iconv5 = self.conv5(concat5)
        
        upconv4 = self.upconv4(iconv5) # H/8
        upconv4 = self.bn4(upconv4)
        concat4 = torch.cat([upconv4, skip2], dim=1)
        iconv4 = self.conv4(concat4)
        iconv4 = self.bn4_2(iconv4)
        
        daspp_3 = self.daspp_3(iconv4)
        concat4_2 = torch.cat([concat4, daspp_3], dim=1)
        daspp_6 = self.daspp_6(concat4_2)
        concat4_3 = torch.cat([concat4_2, daspp_6], dim=1)
        daspp_12 = self.daspp_12(concat4_3)
        concat4_4 = torch.cat([concat4_3, daspp_12], dim=1)
        daspp_18 = self.daspp_18(concat4_4)
        concat4_5 = torch.cat([concat4_4, daspp_18], dim=1)
        daspp_24 = self.daspp_24(concat4_5)
        concat4_daspp = torch.cat([iconv4, daspp_3, daspp_6, daspp_12, daspp_18, daspp_24], dim=1)
        daspp_feat = self.daspp_conv(concat4_daspp)
        
        reduc8x8 = self.reduc8x8(daspp_feat)
        plane_eq_8x8 = reduc8x8
        plane_eq_8x8 = torch.cat([
            torch_nn_func.normalize(plane_eq_8x8[:, :3, :, :], 2, 1),
            plane_eq_8x8[:, 3:4, :, :],
        ], dim=1)
        if self.guidance_type == 'lpg':
            depth_8x8 = self.lpg8x8(plane_eq_8x8, focal)
            depth_8x8_scaled = depth_8x8.unsqueeze(1) / self.params.max_depth
        else:
            depth_8x8 = self.aspp_guidance[0](
                plane_eq_8x8, (features[0].shape[-2] * 2,
                               features[0].shape[-1] * 2)
            )
            depth_8x8_scaled = depth_8x8 / self.params.max_depth
        depth_8x8_scaled_ds = torch_nn_func.interpolate(depth_8x8_scaled, scale_factor=0.25, mode='nearest')
        
        upconv3 = self.upconv3(daspp_feat) # H/4
        upconv3 = self.bn3(upconv3)
        concat3 = torch.cat([upconv3, skip1, depth_8x8_scaled_ds], dim=1)
        iconv3 = self.conv3(concat3)
        
        reduc4x4 = self.reduc4x4(iconv3)
        plane_eq_4x4 = torch.cat([
            torch_nn_func.normalize(reduc4x4[:, :3, :, :], 2, 1),
            reduc4x4[:, 3:4, :, :],
        ], dim=1)
        if self.guidance_type == 'lpg':
            depth_4x4 = self.lpg4x4(plane_eq_4x4, focal)
            depth_4x4_scaled = depth_4x4.unsqueeze(1) / self.params.max_depth
        else:
            depth_4x4 = self.aspp_guidance[1](
                plane_eq_4x4, (features[0].shape[-2] * 2,
                               features[0].shape[-1] * 2)
            )
            depth_4x4_scaled = depth_4x4 / self.params.max_depth
        depth_4x4_scaled_ds = torch_nn_func.interpolate(depth_4x4_scaled, scale_factor=0.5, mode='nearest')
        
        upconv2 = self.upconv2(iconv3) # H/2
        upconv2 = self.bn2(upconv2)
        concat2 = torch.cat([upconv2, skip0, depth_4x4_scaled_ds], dim=1)
        iconv2 = self.conv2(concat2)
        
        reduc2x2 = self.reduc2x2(iconv2)
        plane_eq_2x2 = torch.cat([
            torch_nn_func.normalize(reduc2x2[:, :3, :, :], 2, 1),
            reduc2x2[:, 3:4, :, :],
        ], dim=1)
        if self.guidance_type == 'lpg':
            depth_2x2 = self.lpg2x2(plane_eq_2x2, focal)
            depth_2x2_scaled = depth_2x2.unsqueeze(1) / self.params.max_depth
        else:
            depth_2x2 = self.aspp_guidance[2](
                plane_eq_2x2, (features[0].shape[-2] * 2,
                               features[0].shape[-1] * 2)
            )
            depth_2x2_scaled = depth_2x2 / self.params.max_depth
        
        upconv1 = self.upconv1(iconv2)
        reduc1x1 = self.reduc1x1(upconv1)
        concat1 = torch.cat([upconv1, reduc1x1, depth_2x2_scaled, depth_4x4_scaled, depth_8x8_scaled], dim=1)
        iconv1 = self.conv1(concat1)
        final_depth = self.params.max_depth * self.get_depth(iconv1)
        if self.params.dataset == 'kitti':
            final_depth = final_depth * focal.view(-1, 1, 1, 1).float() / 715.0873
        
        return depth_8x8_scaled, depth_4x4_scaled, depth_2x2_scaled, reduc1x1, final_depth

class encoder(nn.Module):
    def __init__(self, params):
        super(encoder, self).__init__()
        self.params = params
        import torchvision.models as models
        if params.encoder == 'densenet121_bts':
            self.base_model = models.densenet121(pretrained=True).features
            self.feat_names = ['relu0', 'pool0', 'transition1', 'transition2', 'norm5']
            self.feat_out_channels = [64, 64, 128, 256, 1024]
        elif params.encoder == 'densenet161_bts':
            self.base_model = models.densenet161(pretrained=True).features
            self.feat_names = ['relu0', 'pool0', 'transition1', 'transition2', 'norm5']
            self.feat_out_channels = [96, 96, 192, 384, 2208]
        elif params.encoder == 'resnet50_bts':
            self.base_model = models.resnet50(pretrained=True)
            self.feat_names = ['relu', 'layer1', 'layer2', 'layer3', 'layer4']
            self.feat_out_channels = [64, 256, 512, 1024, 2048]
        elif params.encoder == 'resnet101_bts':
            self.base_model = models.resnet101(pretrained=True)
            self.feat_names = ['relu', 'layer1', 'layer2', 'layer3', 'layer4']
            self.feat_out_channels = [64, 256, 512, 1024, 2048]
        elif params.encoder == 'resnext50_bts':
            self.base_model = models.resnext50_32x4d(pretrained=True)
            self.feat_names = ['relu', 'layer1', 'layer2', 'layer3', 'layer4']
            self.feat_out_channels = [64, 256, 512, 1024, 2048]
        elif params.encoder == 'resnext101_bts':
            self.base_model = models.resnext101_32x8d(pretrained=True)
            self.feat_names = ['relu', 'layer1', 'layer2', 'layer3', 'layer4']
            self.feat_out_channels = [64, 256, 512, 1024, 2048]
        elif params.encoder == 'mobilenetv2_bts':
            self.base_model = models.mobilenet_v2(pretrained=True).features
            self.feat_inds = [2, 4, 7, 11, 19]
            self.feat_out_channels = [16, 24, 32, 64, 1280]
            self.feat_names = []
        elif params.encoder == 'swin_tiny_bts':
            self.base_model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
            self.swin_features = self.base_model.features
            self.swin_h2_adapter = nn.ConvTranspose2d(96, 48, kernel_size=2, stride=2)
            self.feat_out_channels = [48, 96, 192, 384, 768]
        elif params.encoder == 'swin_large_bts':
            self.swin_large = swin_large_encoder(params)
            self.feat_out_channels = self.swin_large.feat_out_channels
        else:
            raise ValueError('Not supported encoder: {}'.format(params.encoder))

    def _forward_swin(self, x):
        feature = self.swin_features[0](x)
        feature = self.swin_features[1](feature)
        stage4 = feature.permute(0, 3, 1, 2).contiguous()

        feature = self.swin_features[2](feature)
        feature = self.swin_features[3](feature)
        stage8 = feature.permute(0, 3, 1, 2).contiguous()

        feature = self.swin_features[4](feature)
        feature = self.swin_features[5](feature)
        stage16 = feature.permute(0, 3, 1, 2).contiguous()

        feature = self.swin_features[6](feature)
        feature = self.swin_features[7](feature)
        stage32 = feature.permute(0, 3, 1, 2).contiguous()

        stage2 = self.swin_h2_adapter(stage4)
        return [stage2, stage4, stage8, stage16, stage32]

    def forward(self, x):
        if self.params.encoder == 'swin_tiny_bts':
            return self._forward_swin(x)
        if self.params.encoder == 'swin_large_bts':
            return self.swin_large(x)
        feature = x
        skip_feat = []
        i = 1
        for k, v in self.base_model._modules.items():
            if 'fc' in k or 'avgpool' in k:
                continue
            feature = v(feature)
            if self.params.encoder == 'mobilenetv2_bts':
                if i == 2 or i == 4 or i == 7 or i == 11 or i == 19:
                    skip_feat.append(feature)
            else:
                if any(x in k for x in self.feat_names):
                    skip_feat.append(feature)
            i = i + 1
        return skip_feat
    

class geometry_consistency_fusion(nn.Module):
    """Fuse the four Swin stages and adapt them to the BTS skip interfaces."""

    def __init__(self, feature_channels, params):
        super(geometry_consistency_fusion, self).__init__()
        self.channels = int(params.gcg_channels)
        self.beta = float(params.gcg_beta)
        self.gate_type = params.gcg_gate_type
        self.ablation = params.gcg_ablation
        if self.channels < 1:
            raise ValueError('gcg_channels must be positive')
        if self.beta < 0:
            raise ValueError('gcg_beta must be non-negative')
        if self.gate_type not in ('spatial', 'global'):
            raise ValueError('gcg_gate_type must be spatial or global')
        if self.ablation not in ('projection', 'normal', 'geometry', 'consistency'):
            raise ValueError(
                'gcg_ablation must be projection, normal, geometry, or consistency'
            )

        self.min_depth = 0.1 if params.dataset == 'nyu' else 1.0
        self.max_depth = float(params.max_depth)
        if not 0 < self.min_depth < self.max_depth:
            raise ValueError('GCG depth limits must satisfy 0 < min_depth < max_depth')

        self.projections = nn.ModuleList([
            nn.Conv2d(channels, self.channels, kernel_size=1)
            for channels in feature_channels
        ])
        self.geometry_heads = nn.ModuleList()
        if self.ablation in ('geometry', 'consistency'):
            self.geometry_heads = nn.ModuleList([
                nn.Conv2d(self.channels, 1, kernel_size=1)
                for _ in feature_channels
            ])
        self.output_heads = nn.ModuleList([
            nn.Conv2d(self.channels, channels, kernel_size=1)
            for channels in feature_channels
        ])
        self.residual_scales = nn.Parameter(
            torch.full((len(feature_channels),), 1e-3)
        )

    @staticmethod
    def _resize(feature, size):
        if feature.shape[-2:] == size:
            return feature
        return torch_nn_func.interpolate(
            feature, size=size, mode='bilinear', align_corners=False
        )

    @staticmethod
    def _spatial_gradient(value):
        dx = value[..., 1:] - value[..., :-1]
        dy = value[..., 1:, :] - value[..., :-1, :]
        dx = torch_nn_func.pad(dx, (0, 1, 0, 0), mode='replicate')
        dy = torch_nn_func.pad(dy, (0, 0, 0, 1), mode='replicate')
        return dx, dy

    def _geometry_predictions(self, projected, size):
        depth_predictions = []
        normalized_inverse_depths = []
        for feature, head in zip(projected, self.geometry_heads):
            depth = self.min_depth + torch.sigmoid(head(feature)) * (
                self.max_depth - self.min_depth
            )
            inverse_depth = depth.reciprocal()
            inverse_depth = inverse_depth / inverse_depth.mean(
                dim=(-2, -1), keepdim=True
            ).clamp_min(torch.finfo(inverse_depth.dtype).eps)
            depth_predictions.append(depth)
            normalized_inverse_depths.append(self._resize(inverse_depth, size))
        return depth_predictions, normalized_inverse_depths

    def forward(self, features, return_diagnostics=False):
        if len(features) != 4:
            raise ValueError('GCG-Fusion expects the four Swin stage features')
        projected = [
            projection(feature)
            for projection, feature in zip(self.projections, features)
        ]
        common_size = projected[0].shape[-2:]

        if self.ablation == 'projection':
            fused_features = [
                self._resize(feature, common_size) for feature in projected
            ]
            geometry_depths = None
            gate_weights = None
        else:
            aligned = [self._resize(feature, common_size) for feature in projected]
            geometry_depths = None
            if self.geometry_heads:
                geometry_depths, normalized_geometry = self._geometry_predictions(
                    projected, common_size
                )
            else:
                normalized_geometry = None

            gate_weights = None
            if self.ablation == 'consistency':
                gradients = [
                    self._spatial_gradient(geometry)
                    for geometry in normalized_geometry
                ]
                geometry_descriptors = [
                    torch.cat((geometry, gradient[0], gradient[1]), dim=1)
                    for geometry, gradient in zip(normalized_geometry, gradients)
                ]
                consensus = torch.stack(geometry_descriptors, dim=0).mean(dim=0)
                error = torch.cat([
                    (geometry - consensus).abs().sum(dim=1, keepdim=True)
                    for geometry in geometry_descriptors
                ], dim=1)
                if self.gate_type == 'global':
                    logits = -self.beta * error.mean(dim=(-2, -1), keepdim=True)
                else:
                    logits = -self.beta * error
                gate_weights = torch.softmax(logits, dim=1)
                fused = sum(
                    gate_weights[:, index:index + 1] * aligned[index]
                    for index in range(len(aligned))
                )
            else:
                fused = torch.stack(aligned, dim=0).mean(dim=0)
            fused_features = [fused] * len(features)

        outputs = []
        for index, (feature, fused, head) in enumerate(
            zip(features, fused_features, self.output_heads)
        ):
            correction = head(self._resize(fused, feature.shape[-2:]))
            outputs.append(
                feature + self.residual_scales[index] * correction
            )
        return (
            outputs,
            geometry_depths,
            gate_weights if return_diagnostics else None,
        )


class BtsModel(nn.Module):
    def __init__(self, params):
        super(BtsModel, self).__init__()
        self.encoder = encoder(params)
        self.gcg_fusion = None
        if getattr(params, 'use_gcg_fusion', False):
            if params.encoder != 'swin_tiny_bts':
                raise ValueError('GCG-Fusion currently requires the Swin-Tiny encoder')
            self.gcg_fusion = geometry_consistency_fusion(
                self.encoder.feat_out_channels[1:], params
            )
        self.decoder = bts(params, self.encoder.feat_out_channels, params.bts_size)

    def forward(
        self, x, focal, return_geometry=False, return_diagnostics=False
    ):
        skip_feat = self.encoder(x)
        geometry_depths = None
        gate_weights = None
        if self.gcg_fusion is not None:
            fused_features, geometry_depths, gate_weights = self.gcg_fusion(
                skip_feat[1:], return_diagnostics=return_diagnostics
            )
            stage2 = self.encoder.swin_h2_adapter(fused_features[0])
            skip_feat = [stage2] + fused_features
        outputs = self.decoder(skip_feat, focal)
        if return_diagnostics:
            if self.gcg_fusion is None:
                raise ValueError('GCG diagnostics require GCG-Fusion')
            diagnostics = {
                'gate_weights': gate_weights,
                'geometry_depths': geometry_depths,
            }
        if return_geometry and return_diagnostics:
            if geometry_depths is None:
                raise ValueError(
                    'Geometry predictions are unavailable for this GCG ablation'
                )
            return outputs, geometry_depths, diagnostics
        if return_geometry:
            if geometry_depths is None:
                raise ValueError(
                    'Geometry predictions are unavailable for this GCG ablation'
                )
            return outputs, geometry_depths
        if return_diagnostics:
            return outputs, diagnostics
        return outputs
    