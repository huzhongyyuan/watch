# Evaluation

The paper protocol uses postprocessing version 1. EMDB and 3DPW configurations
enable flip testing; RICH uses its full test list. Run all reported datasets:

```bash
python scripts/eval_postproc.py \
  exp=watch/mixed/mixed_v3_1_b1b2_bidir_accelpilot_v2 \
  global/task=watch/test_3dpw_emdb_rich \
  ckpt_path=inputs/checkpoints/watch/watch_pg2026_e459.ckpt
```

Dataset-specific task names are `watch/test_emdb`, `watch/test_rich`, and
`watch/test_3dpw`.

The registered EMDB task currently conditions on the ground-truth camera
trajectory. The repository contains the expected DPVO trajectory filename, but
does not yet expose a release-validated camera-source switch. Add and verify a
separate DPVO task against the submitted estimated-camera numbers before
describing that row as reproducible from this release.

The EMDB/RICH callbacks report WA-MPJPE100, W-MPJPE100, RTE, Jitter, and
Foot-Sliding. Metric code is in `core/utils/eval/eval_utils.py`; aggregation is
implemented by the dataset callbacks under `core/model/watch/callbacks/`.

Evaluation requires the licensed dataset support files described in
`docs/DATA.md`. A fresh public-clone evaluation remains gated on publishing or
documenting how to produce those support files.
