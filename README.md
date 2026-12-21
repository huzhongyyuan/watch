# WATCH

Official implementation of **WATCH: World-aware Allied Trajectory and pose
reConstruction for Camera and Human** (Pacific Graphics 2026).

[![arXiv](https://img.shields.io/badge/arXiv-2509.04600-b31b1b.svg)](https://arxiv.org/abs/2509.04600)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Non--Commercial%20Academic-blue.svg)](LICENSE)

**Zhongyuan Hu\***, **Qijun Ying\***, Jiazhi Shu, Ronghui Li, Yu Lu, Zijiao Zeng†, Xiu Li†

![Overview](./assets/head.png)

WATCH reconstructs world-frame human motion from a monocular video. It uses
camera angular motion and local camera-translation velocity as soft conditions,
predicts human and camera motion jointly, and recovers relative heading through
the factorized orientation formulation described in the paper.

## Installation

This release was verified with Python 3.10, PyTorch 2.4.1, CUDA 11.8, and
PyTorch3D 0.7.9. Install a PyTorch/PyTorch3D pair suitable for your local CUDA
toolchain, then install the remaining packages:

```bash
conda create -n watch python=3.10 -y
conda activate watch
# Install PyTorch, torchvision, and PyTorch3D for the local CUDA version first.
pip install -r requirements.txt
```

System dependencies include `ffmpeg` and a C/C++ build toolchain. DPVO is
optional; the default demo uses the included SimpleVO path. See
[docs/INSTALL.md](docs/INSTALL.md) for model assets and the optional DPVO setup.

## Checkpoint And Data

Download the released PG2026 model checkpoint (`watch_pg2026_e459.ckpt`, 158 MB)
from the [GitHub Release](https://github.com/huzhongyyuan/watch/releases/tag/v1.0.0)
and place it at `inputs/checkpoints/watch/watch_pg2026_e459.ckpt`:

```bash
mkdir -p inputs/checkpoints/watch
curl -L -o inputs/checkpoints/watch/watch_pg2026_e459.ckpt \
  https://github.com/huzhongyyuan/watch/releases/download/v1.0.0/watch_pg2026_e459.ckpt
```

The expected SHA-256 and checkpoint provenance are recorded in
[docs/MODEL.md](docs/MODEL.md). Dataset and body-model files are not distributed
in this repository; their expected layout is documented in
[docs/DATA.md](docs/DATA.md).

## Demo (Inference)

For a known static camera:

```bash
python scripts/demo/watch_demo.py \
  --video inputs/demo/example.mp4 \
  --ckpt_path inputs/checkpoints/watch/watch_pg2026_e459.ckpt \
  --static_cam
```

For a moving camera, omit `--static_cam`. Add `--use_dpvo` only after installing
DPVO and its checkpoint. The demo computes camera local-translation velocity
from the estimated camera trajectory and passes it to WATCH.

## Evaluation

Run the postprocessing-v1 and flip-test protocol on EMDB, RICH, and 3DPW with:

```bash
python scripts/eval_postproc.py \
  exp=watch/mixed/mixed_v3_1_b1b2_bidir_accelpilot_v2 \
  global/task=watch/test_3dpw_emdb_rich \
  ckpt_path=inputs/checkpoints/watch/watch_pg2026_e459.ckpt
```

Commands and metric definitions are in [docs/EVALUATION.md](docs/EVALUATION.md).
Note: the registered EMDB evaluation task currently uses the ground-truth camera
trajectory; for moving-camera inference with estimated trajectories, see the
Demo section above.

## Training

The exact e459 configuration is
`core/configs/exp/watch/mixed/mixed_v3_1_b1b2_bidir_accelpilot_v2.yaml`
(resolved snapshot in `configs/release/e459_resolved.yaml`).
After preparing all licensed datasets:

```bash
python scripts/main.py \
  exp=watch/mixed/mixed_v3_1_b1b2_bidir_accelpilot_v2
```

The released configuration uses 4 GPUs, batch size 64 per process, full
precision, seed 42, and up to 500 epochs. See [docs/TRAINING.md](docs/TRAINING.md)
and [docs/DATA.md](docs/DATA.md) for the objective and dataset layout.

## Smoke Test

```bash
python scripts/smoke_release.py \
  --checkpoint inputs/checkpoints/watch/watch_pg2026_e459.ckpt
```

This composes the release config, instantiates the network, requires zero
missing/unexpected checkpoint keys, and performs a synthetic inference pass.

## Citation

```bibtex
@inproceedings{hu2026watch,
  title={WATCH: World-aware Allied Trajectory and pose reConstruction for Camera and Human},
  author={Hu, Zhongyuan and Ying, Qijun and Shu, Jiazhi and Li, Ronghui and Lu, Yu and Zeng, Zijiao and Li, Xiu},
  booktitle={Pacific Graphics},
  year={2026}
}
```

## License And Acknowledgements

WATCH is built on [GVHMR](https://github.com/zju3dv/GVHMR) and includes
components derived from GVHMR, HMR2.0, ViTPose, and other research projects.
This repository is released for **educational, research, and non-profit purposes
only**, following the same non-commercial academic license terms as GVHMR.
Please review [LICENSE](LICENSE), [NOTICE](NOTICE), and `LICENSES/` before use
or redistribution.

Questions: Qijun Ying (`yqj@mail.ustc.edu.cn`) and Zhongyuan Hu
(`huzhongyyuan@gmail.com`).
