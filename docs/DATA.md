# Data Layout

WATCH does not redistribute dataset images, labels, body models, or proprietary
preprocessed archives. Obtain each dataset from its owner and accept its terms.

```text
inputs/
  checkpoints/
    body_models/
      smpl/SMPL_{FEMALE,MALE,NEUTRAL}.pkl
      smplx/SMPLX_{FEMALE,MALE,NEUTRAL}.npz
    hmr2/epoch=10-step=25000.ckpt
    vitpose/vitpose-h-multi-coco.pth
    yolo/yolov8x.pt
    dpvo/dpvo.pth                         # optional
    watch/watch_pg2026_e459.ckpt
  AMASS/hmr4d_support/
  BEDLAM/hmr4d_support/
  BEDLAM2/hmr4d_support/
  H36M/hmr4d_support/
  3DPW/hmr4d_support/
  EMDB/hmr4d_support/
  RICH/hmr4d_support/
```

The current model and metric code also expects the following small support
matrices under `core/utils/body_model/`: `coco_aug_dict.pth`,
`smpl_3dpw14_J_regressor_sparse.pt`, `smpl_coco17_J_regressor.pt`,
`smpl_neutral_J_regressor.pt`, `smplx2smpl_sparse.pt`, and
`smplx_verts437.pt`. They are intentionally absent from this candidate until
their redistribution terms and a public source are confirmed.

The exact release configuration trains on AMASS, BEDLAM, BEDLAM2, H36M, and
3DPW. It evaluates on EMDB-1, EMDB-2, RICH, and 3DPW. The Python dataset classes
show the expected preprocessed filenames and tensor fields.

Publication of compatible preprocessing archives or complete scripts remains a
release gate: a fresh user cannot currently construct every training input from
raw licensed datasets using this candidate alone.
