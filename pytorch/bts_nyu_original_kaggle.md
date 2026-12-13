# BTS Original baseline — NYU Depth V2

This branch uses the repository's DenseNet-161 encoder, original BTS decoder,
and all three original LPG modules (8x8, 4x4, 2x2). It uses the official NYU
split, existing loader/preprocessing, and the original BTS SILog implementation
in `bts.py`. No Swin, ASPP, GCG, or BerHu component is used.

The official file lists in `train_test_inputs/` contain 795 training rows and
654 test rows. Each row has RGB-relative path, depth-relative path, and focal
length. The loader crops NYU borders, converts uint16 depth from millimeters to
meters, randomly crops to 416x544, and retains the existing rotate/flip/color
augmentation. Evaluation uses the official test list and Eigen crop.

## What this baseline inherits from the selected repository base

`origin/main` does not exist on this repository. By user confirmation, this
branch was based on `origin/master` at
`315eb722b885b1ae9a1f3de933b54c3814bb73b2`.

That base's latest development merge uses BerHu loss, although the original
`silog_loss` class remains in `bts.py`. This branch restores the training call
to that existing BTS SILog implementation:

`10 * sqrt(mean(d^2) - variance_focus * mean(d)^2)`,
where `d = log(predicted_depth) - log(target_depth)` over valid pixels.

The repository training setup is otherwise preserved: AdamW with encoder
weight decay 1e-2 and decoder weight decay 0, learning rate 1e-4, epsilon
1e-3, and the existing power-0.9 learning-rate decay to 10% of the initial
rate. The official NYU config uses 50 epochs, global batch size 8, and save /
online-evaluation intervals of 500 global steps. These are repository config
values and should not be read as a claim that every setting exactly matches
the BTS paper's original optimizer protocol.

TorchVision's existing `densenet161(pretrained=True)` initializes the
ImageNet-1K backbone. The Kaggle smoke test checks that the expected pretrained
weight file is present after model construction. It never writes a training
checkpoint.

## Kaggle setup

Select the Kaggle GPU accelerator and attach the NYU dataset. Then:

```bash
git clone --branch experiment/bts-original-nyu \
  https://github.com/ThanhTronggg/bts.git
cd bts/pytorch

python -m pip install uv
uv venv --system-site-packages /kaggle/working/bts-original-venv
source /kaggle/working/bts-original-venv/bin/activate
uv pip install tensorboardX matplotlib tqdm opencv-python

python - <<'PY'
import torch, torchvision
from pathlib import Path

root = Path(
    '/kaggle/input/datasets/tronggg/nyu-depth-v2-official-splits/'
    'nyu-depth-v2-official-splits/nyu_depth_v2/official_splits'
)
assert (root / 'train').is_dir()
assert (root / 'test').is_dir()
assert torch.cuda.is_available()
print('torch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('CUDA devices:', torch.cuda.device_count())
print('NYU train/test directories:', root / 'train', root / 'test')
PY

wc -l ../train_test_inputs/nyudepthv2_official_train_files_with_gt.txt
wc -l ../train_test_inputs/nyudepthv2_official_test_files_with_gt.txt
```

The training configuration uses the mounted dataset directly. The first model
construction downloads TorchVision's ImageNet-1K DenseNet-161 weights if they
are not already in the Kaggle Torch Hub cache.

## Real-data preflight (one train step, one eval sample)

```bash
python smoke_test_nyu_original.py arguments_train_nyu_original.txt
```

The smoke test loads one batch from the official training list, constructs the
pretrained DenseNet-161 BTS model, applies the same decoder initialization and
`set_misc()` setup as training, computes BTS SILog, backpropagates, checks an
optimizer update, and runs the existing official-split online evaluation on
one test sample. It uses one GPU and batch size 1 only for this brief
preflight. It does not create, replace, or delete checkpoints. Do not start
training unless this command exits successfully.

## Train from scratch

```bash
python bts_main.py arguments_train_nyu_original.txt
```

Checkpoints are saved every 500 steps in:

`/kaggle/working/bts_nyu_original/bts_nyu_original/`

TensorBoard training summaries are under that directory's `summaries/`
subdirectory. Online-evaluation summaries go to
`/kaggle/working/bts_nyu_original/eval/bts_nyu_original/`.

## Resume

The training parser accepts overrides after the config filename. Passing the
checkpoint directory resolves its latest numeric `model-<step>` file:

```bash
python bts_main.py arguments_train_nyu_original.txt \
  --checkpoint_path /kaggle/working/bts_nyu_original/bts_nyu_original
```

An invalid resume path fails instead of silently starting from scratch. Latest
checkpoints are atomically replaced; the previous numeric checkpoint is
removed only after the new save succeeds.

## Evaluate a checkpoint

Replace `<step>` with a saved numeric step:

```bash
python bts_test.py arguments_test_nyu_original.txt \
  --checkpoint_path /kaggle/working/bts_nyu_original/bts_nyu_original/model-<step>
```

Save a Kaggle Notebook version with output, or copy
`/kaggle/working/bts_nyu_original/` to durable storage before the session is
discarded.

## Local verification limits

The code tests verify DenseNet-161 construction requests ImageNet pretrained
weights, the encoder feature interface, original LPG behavior, the original
SILog formula, checkpoint loading/saving behavior, and a synthetic CPU
forward/backward pass through the complete BTS model. The real-data preflight
requires Kaggle CUDA, the NYU mount, and network access or a cached pretrained
weight file; it must be run in Kaggle before training.
