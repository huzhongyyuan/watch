# Installation

## Runtime

This release was verified with Python 3.10, PyTorch 2.4.1+cu118,
torchvision 0.19.1+cu118, PyTorch3D 0.7.9, and CUDA 11.8. Install matching
PyTorch and PyTorch3D builds before `pip install -r requirements.txt`.

The renderer requires `ffmpeg`. Building PyTorch3D and optional DPVO requires a
C/C++ compiler and a CUDA toolkit compatible with PyTorch.

## Required Assets

Register for SMPL and SMPL-X through their official sites and place the files as
shown in `docs/DATA.md`. Do not redistribute these files through this repository.
The support regressors listed in `docs/DATA.md` are also required before model
instantiation, evaluation, or rendering.

The demo also needs HMR2.0, ViTPose, and YOLO checkpoints. Their filenames are:

```text
inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt
inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth
inputs/checkpoints/yolo/yolov8x.pt
```

The WATCH checkpoint filename and digest are in `docs/MODEL.md`.

## Optional DPVO

Clone DPVO from its official repository into `third-party/DPVO`, follow its
CUDA build instructions, and place its checkpoint at
`inputs/checkpoints/dpvo/dpvo.pth`. DPVO is loaded only when `--use_dpvo` is
passed to the demo. SimpleVO remains the default camera front end.
