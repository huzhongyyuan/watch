"""Bidirectional trajectory rollout used by the released WATCH checkpoint."""

import torch
import torch.nn as nn


def _zero_module(module):
    for parameter in module.parameters():
        parameter.detach().zero_()
    return module


class EndpointHead(nn.Module):
    """Predict an endpoint residual from pooled per-frame features."""

    def __init__(self, in_dim=512, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            _zero_module(nn.Linear(hidden_dim, 3)),
        )

    def forward(self, pooled_feat):
        return self.net(pooled_feat)


def bidirectional_rollout_world(pos_fwd, vel_world, pos_T_pred):
    """Fuse forward and endpoint-anchored backward trajectory rollouts."""
    _, length, _ = pos_fwd.shape
    rev_cumsum = torch.flip(
        torch.cumsum(torch.flip(vel_world, dims=[1]), dim=1),
        dims=[1],
    )
    pos_bwd = pos_T_pred[:, None, :] - rev_cumsum + vel_world[:, -1:, :]

    if length > 1:
        alpha = torch.linspace(
            0.0, 1.0, length, device=pos_fwd.device, dtype=pos_fwd.dtype
        )
    else:
        alpha = torch.zeros(length, device=pos_fwd.device, dtype=pos_fwd.dtype)
    alpha = alpha[None, :, None]
    pos_final = (1.0 - alpha) * pos_fwd + alpha * pos_bwd
    return pos_final, pos_bwd
