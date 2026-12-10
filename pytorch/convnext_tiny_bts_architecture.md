# BTS with ConvNeXt-Tiny

This experiment keeps the existing BTS decoder, Local Planar Guidance (LPG),
depth heads, NYU loss, data loader, and official train/test split. The encoder
is TorchVision ConvNeXt-Tiny initialized with
`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`.

## Feature interface

The BTS decoder consumes a five-element list in shallow-to-deep order:

| BTS feature | Source | Channels | Stride | Shape for 416 x 544 |
|---|---|---:|---:|---:|
| `features[0]` / `skip0` | Transposed-convolution adapter on stage 1 | 48 | 2 | `[N, 48, 208, 272]` |
| `features[1]` / `skip1` | ConvNeXt stage 1 | 96 | 4 | `[N, 96, 104, 136]` |
| `features[2]` / `skip2` | ConvNeXt stage 2 | 192 | 8 | `[N, 192, 52, 68]` |
| `features[3]` / `skip3` | ConvNeXt stage 3 | 384 | 16 | `[N, 384, 26, 34]` |
| `features[4]` / dense feature | ConvNeXt stage 4 | 768 | 32 | `[N, 768, 13, 17]` |

`skip0` is consumed by the decoder's stride-2 block; `skip1` by the stride-4
block; `skip2` by the stride-8 decoder/DASPP paths; `skip3` by the stride-16
block; and the stride-32 feature is projected into the decoder's initial
512-channel representation. The same channel and spatial interface is used by
the current Swin-Tiny adapter. ConvNeXt stages are discovered by their runtime
channel dimensions, then checked against the expected spatial strides.

Feature flow:

```text
Input -> ConvNeXt-Tiny -> stride-2 Feature Adapter -> BTS Decoder -> LPG -> Depth
```

The ConvNeXt implementation consists of its four pretrained stages and one
learned transposed-convolution adapter. No GCG modules, attention blocks,
feature-fusion paths, or auxiliary losses are enabled.

## Training

Run from `pytorch/` with the NYU files laid out at the paths in the argument
file:

```shell
python bts_main.py arguments_train_nyu_official_convnext_tiny.txt
```

This uses batch size 8, 416 x 544 inputs, 500 epochs, maximum depth 10 m,
Adam (`lr=1e-4`, `weight_decay=1e-2`, `eps=1e-3`), the existing BTS NYU
SILog loss and preprocessing, and the official NYU split. To use Kaggle's
mounted dataset, point the three dataset directory arguments in the config at
the mounted `official_splits/{train,test}` directories.

Evaluation uses the existing `bts_test.py` and its saved experiment module,
which is copied alongside the checkpoint by the training script:

```shell
python bts_test.py @arguments_test_nyu_convnext_tiny.txt \
  --checkpoint_path ./models/bts_nyu_v2_convnext_tiny/<checkpoint-file>
```

Replace `<checkpoint-file>` with a saved `model-*` file in that experiment
directory. To compute NYU metrics from its prediction PNGs:

```shell
python ../utils/eval_with_pngs.py \
  --pred_path result_bts_nyu_v2_convnext_tiny/raw/ \
  --gt_path ../dataset/nyu_depth_v2/official_splits/test/ \
  --dataset nyu --min_depth_eval 1e-3 --max_depth_eval 10 --eigen_crop
```
