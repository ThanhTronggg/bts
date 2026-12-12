# Swin-Large BTS NYU experiments

The two independent experiments share the official NYU split, BTS decoder,
training loop, preprocessing, and evaluation protocol:

- LPG baseline: Swin-Large ImageNet-22K → BTS decoder → original LPG.
- ASPP variant: the same Swin-Large → the same BTS decoder with three
  `ASPPGuidance` heads replacing the 8x8, 4x4, and 2x2 LPG calls.

The latter feeds each head the decoder's four-channel plane tensor at H/8,
H/4, or H/2. Four 3x3 convolution branches with dilation 1, 2, 4, and 8 are
concatenated and fused; the prediction head is upsampled to HxW and bounded
to [0.1 m, 10 m] with sigmoid. The original LPG class is unchanged and is not
instantiated or run by the ASPP decoder.

## Encoder feature interface

At 416x544, the Swin-Large stages are:

| BTS input | Channels | Resolution | Stride |
|---|---:|---:|---:|
| `skip0` (transposed-convolution adapter) | 48 | 208x272 | 2 |
| `skip1` (stage 1) | 192 | 104x136 | 4 |
| `skip2` (stage 2) | 384 | 52x68 | 8 |
| `skip3` (stage 3) | 768 | 26x34 | 16 |
| dense stage (stage 4) | 1536 | 13x17 | 32 |

The adapter expands stage 1 from 192 to 48 channels at stride 2. BTS receives
the same ordered five tensors as its existing encoders.

At each guidance point, BTS predicts a four-channel plane tensor at H/8, H/4,
or H/2. LPG expands its plane to a full-resolution depth map; the ASPP
alternative returns a full-resolution metric depth map in the same position.
Both are divided by `max_depth` for BTS skip concatenations. The original
final BTS sigmoid depth head remains unchanged.

## Training protocol and memory

Both configs specify `--batch_size 4`; the existing DDP worker divides this by
the two visible GPUs, so the per-GPU batch is 2 and the effective global batch
is 4. There is no gradient accumulation. Both enable CUDA AMP, use the same
AdamW setup as the existing Swin-Tiny NYU configuration (encoder weight decay
1e-2, decoder weight decay 0, epsilon 1e-3), 500 epochs, LR 1e-4, NYU SILog,
random rotation ±2.5 degrees, official test split, and Eigen crop.

Swin-Large has 195,032,388 encoder parameters (about 0.73 GiB of FP32 weights).
Model parameters, gradients, and two Adam moments require roughly 3 GiB before
activations; the BTS decoder and 416x544 activations add to that. AMP is enabled
to reduce activation memory. T4 peak usage was not measurable in this
environment; monitor the first Kaggle step. If batch 2 per GPU still OOMs,
stop and adjust both experiment configs consistently rather than silently
changing only one protocol.

## Legacy normalization freezing

The shared BTS `set_misc()` defaults to matching encoder parameter names
against `conv0` and the substring `norm`. For both Swin encoders, `conv0`
matches nothing, while `norm` freezes every LayerNorm weight and bias. This
is inherited from the existing Swin-Tiny/BTS behavior; the selector was
originally expressed for the legacy convolutional encoders, not as an
explicit Swin-specific freeze policy. The Swin-Large configs do not set either
`--fix_first_conv_block(s)` flag, so the default selector applies.

With timm 1.0.15, Swin-Large freezes 106 parameter tensors (86,400 scalars):
`patch_embed.norm.{weight,bias}`; every
`layers.{0..3}.blocks.<block>.norm{1,2}.{weight,bias}` (depths 2, 2, 18, 2);
`layers.{1..3}.downsample.norm.{weight,bias}`; and final
`norm.{weight,bias}`. The existing TorchVision Swin-Tiny freezes 56 tensors
(24,576 scalars): both norms in every block under `features.1`, `.3`, `.5`,
and `.7`; downsample norms at `features.2`, `.4`, `.6`; and final `norm`.
This review leaves the shared behavior unchanged to preserve Swin-Tiny
consistency and the established fine-tuning protocol. Other Swin attention,
MLP, patch embedding, adapter, and BTS decoder parameters remain trainable
unless separately selected by existing code.

## ImageNet-22K checkpoint

The required checkpoint is the official Microsoft
[`swin_large_patch4_window7_224_22k.pth`](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window7_224_22k.pth).
The implementation uses timm 1.0.15's Swin checkpoint filter to translate the
official stage/downsample keys, skips only the 21,841-class head and
non-persistent attention buffers, prints loaded/missing/unexpected keys, and
raises on any unrecognized key, shape mismatch, or missing backbone tensor.
There is no random-weight fallback.

The parent training process downloads/caches the checkpoint before spawning
DDP workers, avoiding concurrent downloads within one notebook. To avoid a
duplicate download across two independent Kaggle notebook runtimes, mount the
same Kaggle Dataset containing the checkpoint in each notebook and set:

```bash
export SWIN_LARGE_CHECKPOINT=/kaggle/input/<shared-weight-dataset>/swin_large_patch4_window7_224_22k.pth
```

Without that shared mounted file, each isolated notebook runtime maintains its
own Torch Hub cache and downloads its own copy.

## Kaggle setup

Run these commands in **each** notebook after the new branch has been pushed
or otherwise made available to Kaggle:

```bash
git clone --branch experiment/swin-large-bts-lpg-aspp \
  https://github.com/ThanhTronggg/bts.git
cd bts/pytorch
python -m pip install uv
uv venv --system-site-packages /kaggle/working/bts-swin-large-venv
source /kaggle/working/bts-swin-large-venv/bin/activate
uv pip install -r requirements_swin_large.txt

export NYU_ROOT=/kaggle/input/datasets/tronggg/nyu-depth-v2-official-splits/nyu-depth-v2-official-splits/nyu_depth_v2/official_splits
test -d "$NYU_ROOT/train" && test -d "$NYU_ROOT/test"
test -f ../train_test_inputs/nyudepthv2_official_train_files_with_gt.txt
test -f ../train_test_inputs/nyudepthv2_official_test_files_with_gt.txt
python - <<'PY'
import torch
assert torch.cuda.device_count() == 2, "Select a Kaggle 2xT4 GPU accelerator"
print(torch.cuda.get_device_name(0), torch.cuda.get_device_name(1))
PY
```

## Kaggle preflight (run separately in each notebook)

The preflight loads the official ImageNet-22K weights, initializes a two-rank
NCCL DDP process using the selected config's rendezvous URL, applies the
training initialization/freezing setup, then performs one synthetic
416x544/local-batch-2 AMP forward, SILog backward, and in-memory AdamW step.
It prints encoder/guidance/output shapes and peak allocated/reserved GPU
memory. It does not instantiate the dataset, start the training loop, or write
training checkpoints. If the checkpoint is not mounted, the standard Torch
Hub cache may download it.

```bash
python swin_large_preflight.py arguments_train_nyu_official_swin_large_lpg.txt
# In the separate ASPP notebook:
python swin_large_preflight.py arguments_train_nyu_official_swin_large_aspp.txt
```

For both commands, expect `Preflight passed`, loaded tensors with no missing
keys, five encoder feature shapes, three guidance plane/depth shapes, finite
AMP SILog, and memory measurements. A nonzero exit indicates the experiment
has not passed preflight; do not start its training run. The two configs use
different DDP ports (29571/29572), so they also remain isolated if both
preflights are run on the same host.

No dataset symlink is needed; both configs use the requested read-only Kaggle
mount directly. The training entry point creates model, checkpoint, and
TensorBoard directories before launch.

## Run LPG baseline notebook

```bash
cd bts/pytorch
python bts_main.py arguments_train_nyu_official_swin_large_lpg.txt
```

Resume from a numeric checkpoint:

```bash
python bts_main.py arguments_train_nyu_official_swin_large_lpg.txt \
  --checkpoint_path /kaggle/working/bts_swin_large_lpg/models/bts_nyu_v2_swin_large_lpg/model-<step>
```

## Run ASPP notebook

```bash
cd bts/pytorch
python bts_main.py arguments_train_nyu_official_swin_large_aspp.txt
```

Resume from a numeric checkpoint:

```bash
python bts_main.py arguments_train_nyu_official_swin_large_aspp.txt \
  --checkpoint_path /kaggle/working/bts_swin_large_aspp/models/bts_nyu_v2_swin_large_aspp/model-<step>
```

The argument-file parser supports additional command-line overrides after the
config path. The two experiments have distinct model, checkpoint, summary,
evaluation-output, and DDP rendezvous paths/ports.

## Evaluation

Replace `<step>` with the latest numeric checkpoint in the corresponding
directory:

```bash
python bts_test.py arguments_test_nyu_swin_large_lpg.txt \
  --checkpoint_path /kaggle/working/bts_swin_large_lpg/models/bts_nyu_v2_swin_large_lpg/model-<step>

python bts_test.py arguments_test_nyu_swin_large_aspp.txt \
  --checkpoint_path /kaggle/working/bts_swin_large_aspp/models/bts_nyu_v2_swin_large_aspp/model-<step>
```

Checkpoints are saved every 500 global optimizer steps under each model's
`models/<model_name>/` folder. Training and evaluation TensorBoard data go to
the matching `/kaggle/working/bts_swin_large_<variant>/` tree. Save a Kaggle
Notebook version with its output or export the output directory to durable
storage before the runtime is discarded.

## Verification note

CPU tests verify the timm model construction, Swin-Large feature shapes,
decoder/LPG and decoder/ASPP integration, gradients, and checkpoint behavior.
The loader's checkpoint-key conversion is tested with representative
synthetic official-style keys. The official 22K file is large and network
access is unavailable in the implementation environment, so actual pretrained
weight download/load, Kaggle CUDA AMP, T4 memory use, and real NYU training
data remain to be verified in Kaggle. A failed real checkpoint load raises
before training begins.
