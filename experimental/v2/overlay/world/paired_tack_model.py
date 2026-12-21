"""Shared heading-conditioned tactical head on a frozen SAIL-JEPA v2 context.

The two headings are independent queries. Only the loss compares branches.
Prediction uses true-north clockwise radians and north/east metres. The
training labels are displacements under a fixed heading-tracking policy.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HORIZONS = (90, 300, 600)
LATENT_DIM = 64
ARMS = ('features', 'supervised', 'jepa')
VERSION = 1
N_FEATURES = 24


def _frame(headings):
    """Orthonormal forward and starboard axes in the north/east plane."""
    c, s = headings.cos(), headings.sin()
    return torch.stack((c, s), -1), torch.stack((-s, c), -1)


def directional_features(headings, wind_from, wind_ne, current_ne, yaw):
    """Continuous relative-angle features avoid a discontinuity at north."""
    n = len(headings)
    if (headings.shape != (n, 2) or wind_from.shape != (n,) or wind_ne.shape != (n, 2)
            or current_ne.shape != (n, 2) or yaw.shape != (n,)):
        raise ValueError('Expected paired headings, scalar wind bearing/yaw and two NE vectors per row')
    forward, right = _frame(headings)
    wind = wind_ne[:, None]
    flow = current_ne[:, None]
    wind_speed = wind.norm(dim=-1).expand_as(headings)
    current_speed = flow.norm(dim=-1).expand_as(headings)
    wa = wind_from[:, None] - headings
    turn = yaw[:, None] - headings
    side, along = wa.sin(), wa.cos()
    st, ct = turn.sin(), turn.cos()
    ca = (forward * flow).sum(-1)
    cr = (right * flow).sum(-1)
    w = wind - flow
    wind_along = (forward * w).sum(-1)
    wind_right = (right * w).sum(-1)
    channels = (
        side, along, side.abs(), (2*wa).sin(), (2*wa).cos(), st, ct, st.abs(),
        torch.atan2(st, ct).abs() / math.pi, (2*turn).sin(), (2*turn).cos(),
        ca, cr, current_speed, wind_speed, wind_along, wind_right, wind_right.abs(),
        wind_speed * side.abs(), wind_speed * ct, wind_speed * st,
        side * st, along * ct, side * ct,
    )
    return torch.stack(channels, -1)


class PairedTackHead(nn.Module):
    """Return displacement [batch, branch, horizon, NE], with heading-shared weights."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unknown representation arm')
        self.arm = arm
        self.register_buffer('mean', torch.zeros(N_FEATURES + LATENT_DIM))
        self.register_buffer('scale', torch.ones(N_FEATURES + LATENT_DIM))
        self.register_buffer('fitted', torch.tensor(False))
        self.register_buffer('seconds', torch.tensor(HORIZONS, dtype=torch.float32))
        # Equal parameter initialization. The features arm receives a zero
        # context and cannot see the simulated history or the learned embedding.
        self.context = nn.Sequential(nn.Linear(LATENT_DIM, 12, bias=False), nn.Tanh())
        self.regression = nn.Sequential(nn.Linear(N_FEATURES + 12, 64), nn.SiLU(),
                                        nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 6))

    def inputs(self, z, headings, wind_from, wind_ne, current_ne, yaw):
        f = directional_features(headings, wind_from, wind_ne, current_ne, yaw)
        if self.arm == 'features':
            z = f.new_zeros(len(f), LATENT_DIM)
        if z is None or z.shape != (len(f), LATENT_DIM):
            raise ValueError('A single frozen 64-vector is required for each heading pair')
        inputs = torch.cat((f, z.detach()[:, None].expand(-1, 2, -1)), -1)
        if not bool(torch.isfinite(inputs).all()):
            raise ValueError('Nonfinite predictive input')
        return inputs

    @torch.no_grad()
    def fit_normalizers(self, *inputs, split):
        if split != 'train' or self.fitted.item() or not self.training:
            raise ValueError('Fit scales once on training contexts only')
        x = self.inputs(*inputs)
        if len(x) < 2:
            raise ValueError('Insufficient training contexts')
        self.mean.copy_(x.mean((0, 1)))
        self.scale.copy_(x.std((0, 1), correction=0).clamp_min(.01))
        self.fitted.fill_(True)

    def forward(self, z, headings, wind_from, wind_ne, current_ne, yaw):
        if not self.fitted.item():
            raise ValueError('Missing training scales')
        raw = self.inputs(z, headings, wind_from, wind_ne, current_ne, yaw)
        v = (raw - self.mean) / self.scale
        context = self.context(v[..., N_FEATURES:])
        features = torch.cat((v[..., :N_FEATURES], context), -1)
        # Regress mean velocity relative to the archived surface current.
        # Rotate back to NE and add advection once for each horizon.
        local = self.regression(features).reshape(len(v), 2, 3, 2)
        forward, right = _frame(headings)
        ground = (local[..., :1] * forward[:, :, None] + local[..., 1:] * right[:, :, None]
                  + current_ne[:, None, None])
        return ground * self.seconds[None, None, :, None]

    @torch.inference_mode()
    def predict(self, z, headings, wind_from, wind_ne, current_ne, yaw):
        """One CPU query in radians and m/s, returning [2,3,2] NE metres.

        Pass a 64-vector from the corresponding frozen encoder. The features
        control ignores z and accepts None. Heading index order is preserved.
        """
        def tensor(value):
            return torch.tensor(np.asarray(value), dtype=torch.float32).unsqueeze(0)
        values = tuple(tensor(a) for a in (headings, wind_from, wind_ne, current_ne, yaw))
        if self.arm != 'features' and z is None:
            raise ValueError('Missing frozen context')
        estimate = self(None if self.arm == 'features' else tensor(z), *values)
        if not bool(torch.isfinite(estimate).all()):
            raise ValueError('Nonfinite tactical prediction')
        return estimate[0].numpy().astype(float)


def progress_gap(displacement, direction):
    """Signed branch 0 minus branch 1 progress along the same waypoint bearing."""
    if displacement.shape != (len(direction), 2, 3, 2) or direction.shape != (len(direction), 2):
        raise ValueError('Displacements and waypoint directions must have matching rows')
    return ((displacement[:, 0] - displacement[:, 1]) * direction[:, None]).sum(-1)


def pair_loss(prediction, truth, direction):
    """Compare only matched branches and use mean velocity for horizon scaling."""
    dt = prediction.new_tensor(HORIZONS)
    if prediction.shape != truth.shape:
        raise ValueError('Unmatched branch labels')
    residual = (prediction - truth) / dt[None, None, :, None]
    absolute = residual.square().mean()
    differential = (residual[:, 0] - residual[:, 1]).square().mean()
    gap = progress_gap(truth, direction) / dt
    estimated = progress_gap(prediction, direction) / dt
    eligible = gap.abs() >= .04
    ordering = F.softplus(-estimated * gap.sign() / .10)
    ranking = ordering.masked_fill(~eligible, 0.).sum() / eligible.sum().clamp_min(1)
    return absolute + .5 * differential + .02 * ranking


def load_head(path):
    """Load a published CPU head. For integration verify the study seal separately."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload['version'] != VERSION or tuple(payload['horizons_s']) != HORIZONS:
        raise ValueError('Incompatible paired-tack checkpoint')
    head = PairedTackHead(payload['arm'])
    head.load_state_dict(payload['state'], strict=True)
    if not bool(head.fitted) or not torch.equal(head.seconds, torch.tensor(HORIZONS)):
        raise ValueError('Invalid checkpoint scales or horizons')
    if not all(bool(torch.isfinite(p).all()) for p in head.state_dict().values()) or not bool((head.scale > 0).all()):
        raise ValueError('Invalid checkpoint values')
    return head.eval().requires_grad_(False)

