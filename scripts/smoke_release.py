import argparse
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.configs import register_store_watch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    register_store_watch()
    with initialize_config_module(version_base="1.3", config_module="core.configs"):
        cfg = compose(
            config_name="train",
            overrides=[
                "exp=watch/mixed/mixed_v3_1_b1b2_bidir_accelpilot_v2"
            ],
        )

    model = instantiate(cfg.model, _recursive_=False).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    if missing or unexpected:
        raise RuntimeError(f"missing={missing}, unexpected={unexpected}")

    batch_size, length = 1, 8
    torch.manual_seed(20260808)
    obs = torch.randn(batch_size, length, 17, 3)
    obs[..., 2] = torch.sigmoid(obs[..., 2])
    bbx_xys = torch.tensor([640.0, 360.0, 600.0]).repeat(
        batch_size, length, 1
    )
    intrinsics = torch.tensor(
        [[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]
    ).repeat(batch_size, length, 1, 1)
    inputs = {
        "length": torch.tensor([length]),
        "obs": obs,
        "bbx_xys": bbx_xys,
        "K_fullimg": intrinsics,
        "cam_angvel": torch.randn(batch_size, length, 6) * 0.01,
        "cam_transl_local": torch.randn(batch_size, length, 3) * 0.01,
        "f_imgseq": torch.randn(batch_size, length, 1024),
    }
    with torch.no_grad():
        outputs = model.pipeline.forward(inputs, train=False, postproc=False)
        zero_camera_inputs = dict(inputs)
        zero_camera_inputs["cam_transl_local"] = torch.zeros_like(
            inputs["cam_transl_local"]
        )
        zero_camera_outputs = model.pipeline.forward(
            zero_camera_inputs, train=False, postproc=False
        )

    translation = outputs["pred_smpl_params_global"]["transl"]
    if translation.shape != (batch_size, length, 3) or not torch.isfinite(
        translation
    ).all():
        raise RuntimeError("Synthetic inference returned an invalid trajectory")
    if "bidir_endpoint_residual" not in outputs:
        raise RuntimeError("Bidirectional endpoint residual was not executed")
    zero_translation = zero_camera_outputs["pred_smpl_params_global"]["transl"]
    if torch.allclose(translation, zero_translation, atol=1e-8, rtol=1e-8):
        raise RuntimeError("Camera local-translation velocity did not affect inference")
    print("release smoke test passed")


if __name__ == "__main__":
    main()
