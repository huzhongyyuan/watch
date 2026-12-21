# Training

The authoritative PG2026 objective implemented by the release configuration is:

```text
L = L_simple + L_hmr + L_traj_h + L_traj_cam + L_static + 30 L_accel
```

`L_simple` is MSE on encoded HMR, human-motion, and camera-motion outputs. The
two teacher-forced trajectory losses are L1 with weights 1. `L_static` is BCE
with weight 1. `L_accel` is Huber with delta 0.02 on camera-coordinate,
root-relative joint acceleration. HMR weights are 500 for root-relative 3D
joints and vertices, 1000 for projected 2D joints and vertices, and 1 for the
weak-perspective camera parameter.

The exact config uses seed 42, AdamW at 2e-4, milestones 200/350 with gamma 0.5,
FP32, gradient clipping at 0.1, 4 GPUs, batch size 64 per process, and up to 500
epochs. The bidirectional endpoint-residual head has dimensions 512-256-3.

```bash
python scripts/main.py \
  exp=watch/mixed/mixed_v3_1_b1b2_bidir_accelpilot_v2
```

Training requires all support data in `docs/DATA.md`. The repository must not
claim raw-data-to-checkpoint reproducibility until every preprocessing step or
licensed preprocessed archive is available to an unauthenticated user.
