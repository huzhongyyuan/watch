# PG2026 Model

The camera-ready model is the e459 checkpoint trained with
`mixed_v3_1_b1b2_bidir_accelpilot_v2.yaml`.

```text
Release filename: watch_pg2026_e459.ckpt
Source filename:  e459-s266800.ckpt
Size:             165415311 bytes
SHA-256:          7a32d0c1fc7c4875e39976cfeef0356763706dbb26c9b3f79997500c0c518849
Checkpoint keys:  259 tensors
Download URL:     https://github.com/huzhongyyuan/watch/releases/download/v1.0.0/watch_pg2026_e459.ckpt
```

## Download & Verify

```bash
mkdir -p inputs/checkpoints/watch
curl -L -o inputs/checkpoints/watch/watch_pg2026_e459.ckpt \
  https://github.com/huzhongyyuan/watch/releases/download/v1.0.0/watch_pg2026_e459.ckpt
echo "7a32d0c1fc7c4875e39976cfeef0356763706dbb26c9b3f79997500c0c518849  inputs/checkpoints/watch/watch_pg2026_e459.ckpt" | sha256sum -c -
```

The checkpoint contains PyTorch Lightning metadata and `state_dict`; it
contains no dataset samples, optimizer state, or absolute paths. The released
code loads it with zero missing and zero unexpected keys.
