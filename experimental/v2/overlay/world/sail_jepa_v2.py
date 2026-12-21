"""Experimental causal residual JEPA for four 5 s sailing stages.

The forecast consumes a sensor history, a trailing 10 Hz IMU window, the
available charts and a nominal physical rollout. Inputs to the rollout must
come from on-board measurements and issue-eligible fields. This network never
receives a plant ID, absolute simulator clock, wave phase or future analysis.

The training-only EMA targets encode the observed telemetry at +20 s and at
the tactical horizon with the *current* spatial maps. The high-rate IMU is
context only. The posterior is used solely in the latent loss. Scores retain
the physical objective in its original units. Feed only the correction into
the existing bounded, screened quadratic fit, never the total score.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields, replace
from math import log, radians
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .sail_jepa import (
    MultimodalEncoder, ObservationBatch, PHYSICS_DIM, ROUTE_FEATURES,
    TacticalPrediction, VariationalDynamics, _mlp, _regularization,
)

MAX_COMMAND = radians(15)
IMU_SHAPE = (150, 6)
STEPS = 4


@dataclass(frozen=True)
class V2Config:
    latent_dim: int = 64
    use_imu: bool = True
    use_jepa: bool = True
    use_ranking: bool = True
    use_film: bool = True
    use_residual: bool = True
    use_tactical: bool = True
    ema_decay: float = .99
    min_std: float = .08
    max_std: float = 2.
    low_steps: int = STEPS
    tactical_min_seconds: float = 300.
    tactical_max_seconds: float = 900.
    rank_temperature: float = .12

    def __post_init__(self):
        if (self.latent_dim < 8 or not 0 <= self.ema_decay < 1 or self.low_steps != STEPS
                or not 0 < self.min_std < self.max_std or not 0 < self.rank_temperature
                or not 300 <= self.tactical_min_seconds < self.tactical_max_seconds <= 900):
            raise ValueError("Invalid V2 latent, EMA, scale or horizon configuration")


def _map_obs(obs, fn):
    return ObservationBatch(**{
        key.name: fn(value) if (value := getattr(obs, key.name)) is not None else None
        for key in fields(obs)
    })


@dataclass(frozen=True)
class V2Batch:
    """A row is one decision context and every branch from that same state.

    Actions and previous controls are normalized by the 15 degree actuator
    limit. Physical labels follow v1 PHYSICS_FIELDS. Only loss() and the
    training scaler read labels. No time, route ID or group ID is a feature.
    """
    observation: ObservationBatch
    imu: Tensor
    actions: Tensor
    nominal: Tensor
    nominal_cost: Tensor
    route_context: Tensor
    direction: Tensor
    previous: Tensor
    cross0: Tensor
    target: Tensor
    cost: Tensor
    future_telemetry: Tensor
    tactical_subgoal: Tensor
    tactical_horizon_s: Tensor
    tactical_future_telemetry: Tensor
    tactical_valid: Tensor

    @classmethod
    def from_mapping(cls, data, device='cpu'):
        def get(name):
            return torch.as_tensor(data[name], dtype=torch.float32, device=device)

        telemetry, weather, bathy = get('telemetry'), get('weather'), get('bathymetry')
        n = len(telemetry)
        available = torch.ones(n, dtype=torch.bool, device=device)
        # No AIS contacts or AIS-derived labels in this data set.
        obs = ObservationBatch(telemetry, weather, bathy, telemetry.new_zeros(n, 1, 8),
                               (~available)[:, None], weather[:, 8].flatten(1).ne(0).any(1),
                               available, ~available)
        commands = get('commands') / MAX_COMMAND
        actions = commands[:, :, None].expand(-1, -1, STEPS, -1)
        return cls(obs, get('imu'), actions, get('nominal'), get('nominal_cost'),
                   get('route_context'), get('direction'), get('previous') / MAX_COMMAND,
                   get('cross0').reshape(n) if 'cross0' in data else telemetry.new_zeros(n),
                   get('target'), get('cost'), get('future_telemetry'), get('tactical_subgoal'),
                   get('tactical_horizon_s').reshape(n), get('tactical_future_telemetry'),
                   get('tactical_valid').bool().reshape(n))

    def _map(self, fn):
        return V2Batch(**{
            key.name: _map_obs(self.observation, fn) if key.name == 'observation'
            else fn(getattr(self, key.name)) for key in fields(self)
        })

    def to(self, device):
        return self._map(lambda x: x.to(device))

    def index(self, indices):
        return self._map(lambda x: x[indices])

    def __len__(self):
        return len(self.imu)


class V2Prediction(NamedTuple):
    mean: Tensor         # [B, A, 4, 13], physical forecast
    std: Tensor          # [B, A, 4, 13], learned marginal standard deviation
    scores: Tensor       # [B, A], physical + correction, smaller is preferred
    correction: Tensor   # [B, A], raw unprojected learned correction
    latent: Tensor       # [B, latent_dim], pre-action context
    subgoal: Tensor      # [B, 5], default 300 s


class IMUEncoder(nn.Module):
    """Causal stacks at 10 Hz. Preserve recent phase as well as a wider summary."""

    def __init__(self, width=24):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(6 if i == 0 else width, width, 5, dilation=dilation)
            for i, dilation in enumerate((1, 3, 9, 24))
        )
        self.proj = _mlp(2 * width, 32, 48)

    def sequence(self, imu):
        h = imu.transpose(1, 2)
        for i, layer in enumerate(self.layers):
            # Kernel size 5 and dilations 1, 3, 9, 24 yield a 149-sample field.
            y = F.gelu(layer(F.pad(h, (4 * layer.dilation[0], 0))))
            h = h + y if i else y
        return h.transpose(1, 2)

    def forward(self, imu):
        h = self.sequence(imu)
        return self.proj(torch.cat((h[:, -1], h.mean(1)), dim=-1))


class FiLMDynamics(VariationalDynamics):
    """The action rescales and shifts hidden channels at every prediction stage."""

    def __init__(self, config):
        super().__init__(config)
        self.film = _mlp(2, 2 * config.latent_dim, 48)

    def _parameters_for_actions(self, latent, actions):
        h, _ = self.recurrent(self.action(actions), self.initial(latent).tanh()[None])
        if self.config.use_film:
            gain, shift = self.film(actions).chunk(2, -1)
            h = h * (1. + gain.tanh()) + shift
        prior = self._gaussian(self.prior(h))
        base, gain, noise = self.likelihood(h).chunk(3, -1)
        return h, prior, latent[:, None] + base, gain.tanh(), self._scale(noise)


def physical_motion_cost(physical, direction, cross0=None):
    """State-dependent part of the four-stage NMPC cost, with no control effort.

    position is stored in units of 32 m. Heading channels are [sin, cos].
    Effort and slew cancel exactly between the two predictions of ONE command.
    """
    if physical.ndim != 4 or physical.shape[2:] != (STEPS, PHYSICS_DIM):
        raise ValueError('Expected physical states [contexts, branches, 4, 13]')
    dn, de = direction[:, None, None].unbind(-1)
    north, east = (32. * physical[..., :2]).unbind(-1)
    cross = dn * east - de * north
    if cross0 is not None:
        cross = cross + cross0.reshape(-1, 1, 1)
    wrong = 1. - dn * physical[..., 6] - de * physical[..., 5]
    excess = F.relu(physical[..., 3].abs() / radians(10.) - 1.)
    progress = (dn * north + de * east)[..., -1]
    return ((cross / 20.).square() + 2. * wrong + 2. * excess.square()).sum(-1) - .5 * progress


def action_pair_loss(scores, cost, temperature=.12):
    """Bradley–Terry loss over within-context pairs, excluding true ties."""
    if scores.ndim != 2 or scores.shape != cost.shape or temperature <= 0:
        raise ValueError('Expected equally shaped [contexts, branches] scores and costs')
    i, j = torch.triu_indices(scores.shape[1], scores.shape[1], 1, device=scores.device)
    gap = cost[:, i] - cost[:, j]
    picked = gap.abs() > 1e-6
    signed = (scores[:, i] - scores[:, j]) * gap.sign()
    return F.softplus(-signed / temperature).masked_fill(~picked, 0).sum() / picked.sum().clamp_min(1)


class SailJEPAV2(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or V2Config()
        d = cfg.latent_dim
        self.encoder = MultimodalEncoder(d)
        self.upper_encoder = _mlp(d, d, d)
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False).eval()
        self.target_upper_encoder = deepcopy(self.upper_encoder).requires_grad_(False).eval()
        self.imu_encoder = IMUEncoder()
        self.fuse = _mlp(d + 32, d, d)
        self.low_predictor = FiLMDynamics(cfg)
        # Baseline and controls are candidate-specific. Do not mix branches at inference.
        self.probe = _mlp(d + PHYSICS_DIM + 2, PHYSICS_DIM, 80)
        self.log_scale = _mlp(2 * d + PHYSICS_DIM, PHYSICS_DIM, 64)
        self.critic = _mlp(d + 2 + 2 + 2 + PHYSICS_DIM, 1, 48)
        self.tactical_predictor = _mlp(d + ROUTE_FEATURES + 1, d, 96)
        self.subgoal_decoder = _mlp(d, 5, 64)
        # Start from the nominal forecast rather than a random command penalty.
        for module in (self.probe, self.critic):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)
        self.register_buffer('imu_mean', torch.zeros(6))
        self.register_buffer('imu_scale', torch.ones(6))
        self.register_buffer('physics_scale', torch.ones(STEPS, PHYSICS_DIM))
        self.register_buffer('tactical_scale', torch.tensor([.1, .1, 1., 1., .5]))
        self.register_buffer('normalizers_fitted', torch.tensor(False))
        if not cfg.use_imu:
            self.imu_encoder.requires_grad_(False)
            self.fuse.requires_grad_(False)
        if not cfg.use_film:
            self.low_predictor.film.requires_grad_(False)
        if not cfg.use_jepa:
            self.low_predictor.posterior.requires_grad_(False)
        if not cfg.use_ranking:
            self.critic.requires_grad_(False)
        if not cfg.use_tactical:
            self.tactical_predictor.requires_grad_(False)
            self.subgoal_decoder.requires_grad_(False)
            self.upper_encoder.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        self.target_upper_encoder.eval()
        return self

    @torch.no_grad()
    def fit_normalizers(self, batch, *, split):
        """One fit per checkpoint. Never adapt feature scales on validation or at sea."""
        if split != 'train' or self.normalizers_fitted.item() or not self.training:
            raise ValueError("Normalizers must be fitted once on training groups only")
        imu = batch.imu.reshape(-1, 6)
        y = batch.target - batch.nominal if self.config.use_residual else batch.target
        observed = batch.tactical_subgoal[batch.tactical_valid]
        if len(imu) == 0 or not all(torch.isfinite(x).all() for x in (imu, y, observed)):
            raise ValueError("Invalid or empty training observations")
        self.imu_mean.copy_(imu.mean(0))
        self.imu_scale.copy_(imu.std(0, unbiased=False).clamp_min(1e-5))
        floor = y.new_tensor([.003, .003, .003, .003, .001, .01, .01, .01, .01, .005, .005, .002, .002])
        self.physics_scale.copy_(y.square().mean((0, 1)).sqrt().maximum(floor))
        if len(observed):
            self.tactical_scale.copy_(observed.square().mean(0).sqrt().maximum(self.tactical_scale))
        self.normalizers_fitted.fill_(True)

    def encode(self, observation, imu):
        z = self.encoder(observation)
        if not self.config.use_imu:
            return z
        if imu.shape != (len(z), *IMU_SHAPE):
            raise ValueError("Expected 15 trailing seconds at 10 Hz: [B,150,6]")
        high = self.imu_encoder((imu - self.imu_mean) / self.imu_scale)
        return z + self.fuse(torch.cat((z, high), -1))

    @torch.no_grad()
    def update_target_encoder(self):
        if not self.config.use_jepa:
            return
        for online, target in ((self.encoder, self.target_encoder),
                               (self.upper_encoder, self.target_upper_encoder)):
            for source, dest in zip(online.parameters(), target.parameters(), strict=True):
                dest.lerp_(source, 1. - self.config.ema_decay)

    def tactical(self, latent, route_context, horizon_seconds):
        """Input range is 300 to 900 s. Only deploy horizons validated by the data."""
        lo, hi = self.config.tactical_min_seconds, self.config.tactical_max_seconds
        horizon = torch.as_tensor(horizon_seconds, device=latent.device, dtype=latent.dtype)
        if horizon.ndim == 0:
            horizon = horizon.expand(len(latent))
        if (route_context.shape != (len(latent), ROUTE_FEATURES) or horizon.shape != (len(latent),)
                or not bool(((horizon >= lo) & (horizon <= hi)).all())):
            raise ValueError('Invalid route context or tactical horizon')
        if not self.config.use_tactical:
            raise ValueError('Tactical predictor disabled')
        abstract = self.upper_encoder(latent)
        h = (2 * (horizon.log() - log(lo)) / log(hi / lo) - 1).unsqueeze(-1)
        # Limit the influence of a distant waypoint on the tactical representation.
        route = torch.asinh(route_context)
        z = abstract + self.tactical_predictor(torch.cat((abstract, route, h), -1))
        return TacticalPrediction(z, self.tactical_scale * self.subgoal_decoder(z))

    def _forecast(self, observation, imu, actions, nominal, nominal_cost, route_context,
                  direction, previous, cross0, target_latent=None):
        z = self.encode(observation, imu)
        b, d = z.shape
        a = actions.size(1)
        if (actions.shape != (b, a, STEPS, 2) or a < 1 or nominal.shape != (b, a, STEPS, PHYSICS_DIM)
                or nominal_cost.shape != (b, a) or direction.shape != (b, 2) or previous.shape != (b, 2)):
            raise ValueError('Expected normalized actions [B,A,4,2] and matched Fossen rollouts')
        ctx = z[:, None].expand(-1, a, -1).reshape(-1, d)
        sequence = actions.reshape(-1, STEPS, 2)
        variational = z.new_zeros(())
        if target_latent is None:
            future = self.low_predictor(ctx, sequence)
        else:
            # There is only one future embedding label per branch (+20 s).
            # Only the last posterior contributes. No terminal target supervises
            # any earlier latent or enters a physical forecast.
            terminal = target_latent.reshape(-1, 1, d).expand(-1, STEPS, -1)
            future, rec, kl, predictive = self.low_predictor.training_terms(ctx, sequence, terminal)
            variational = (rec[:, -1] + .1 * kl[:, -1] + .25 * predictive[:, -1]).mean()
        h = future.mean.reshape(b, a, STEPS, d)
        sigma = future.std.reshape_as(h)
        physical = nominal if self.config.use_residual else torch.zeros_like(nominal)
        delta = self.probe(torch.cat((h, physical, actions), -1)) * self.physics_scale
        mean = physical + delta
        noise = self.log_scale(torch.cat((h, sigma, physical), -1))
        std = (.03 + F.softplus(noise)) * self.physics_scale
        correction = physical_motion_cost(mean, direction, cross0) - physical_motion_cost(nominal, direction, cross0)
        if self.config.use_ranking:
            inputs = torch.cat((h[:, :, -1], actions[:, :, -1], previous[:, None].expand(-1, a, -1),
                                direction[:, None].expand(-1, a, -1), physical[:, :, -1]), -1)
            correction = correction + self.critic(inputs).squeeze(-1)
        subgoal = (self.tactical(z, route_context, self.config.tactical_min_seconds).subgoal
                   if self.config.use_tactical else z.new_zeros(b, 5))
        return V2Prediction(mean, std, nominal_cost + correction, correction, z, subgoal), variational

    def predict(self, observation, imu, actions, nominal, nominal_cost, route_context,
                direction, previous, cross0=None):
        """Prior-only inference. Actions and previous control are normalized."""
        return self._forecast(observation, imu, actions, nominal, nominal_cost,
                              route_context, direction, previous, cross0)[0]

    def forward(self, batch):
        return self.predict(batch.observation, batch.imu, batch.actions, batch.nominal, batch.nominal_cost,
                            batch.route_context, batch.direction, batch.previous, batch.cross0)

    @torch.no_grad()
    def _future(self, batch):
        # Repeat context maps without querying a future field or predicting AIS.
        count = batch.actions.size(1)
        obs = _map_obs(batch.observation, lambda x: x[:, None].expand(-1, count, *x.shape[1:]))
        return self.target_encoder(replace(obs, telemetry=batch.future_telemetry))

    def loss(self, batch):
        """Every comparison is between actions from the same observation."""
        cfg = self.config
        target_z = self._future(batch) if cfg.use_jepa else None
        pred, variation = self._forecast(batch.observation, batch.imu, batch.actions, batch.nominal,
                                         batch.nominal_cost, batch.route_context, batch.direction,
                                         batch.previous, batch.cross0, target_z)
        error = (pred.mean - batch.target) / self.physics_scale
        std = pred.std / self.physics_scale
        residual = F.smooth_l1_loss(error, torch.zeros_like(error))
        nll = (std.log() + .5 * (error / std).square()).mean()
        zero = residual.new_zeros(())
        contrast = ranking = tactic = regularization = zero
        if cfg.use_ranking and pred.scores.size(1) > 1:
            i, j = torch.triu_indices(pred.scores.size(1), pred.scores.size(1), 1, device=error.device)
            differential = error[:, i] - error[:, j]
            contrast = F.smooth_l1_loss(differential, torch.zeros_like(differential))
            ranking = action_pair_loss(pred.scores, batch.cost, cfg.rank_temperature)
        if cfg.use_jepa:
            var, cov = _regularization(pred.latent)
            regularization = var + .04 * cov
        if cfg.use_tactical and bool(batch.tactical_valid.any()):
            mask = batch.tactical_valid
            # Select before computing the loss. Invalid tactical labels can be NaN.
            t = self.tactical(pred.latent[mask], batch.route_context[mask], batch.tactical_horizon_s[mask])
            tactic = F.smooth_l1_loss(t.subgoal / self.tactical_scale, batch.tactical_subgoal[mask] / self.tactical_scale)
            if cfg.use_jepa:
                with torch.no_grad():
                    obs = _map_obs(batch.observation, lambda x: x[mask])
                    future = replace(obs, telemetry=batch.tactical_future_telemetry[mask])
                    high_target = self.target_upper_encoder(self.target_encoder(future))
                tactic = tactic + F.mse_loss(t.latent, high_target)
                var, cov = _regularization(self.upper_encoder(pred.latent))
                regularization = .5 * (regularization + var + .04 * cov)
        metrics = dict(residual=residual, nll=nll, ranking=ranking, contrast=contrast,
                       variational=variation, tactical=tactic, regularization=regularization)
        total = (residual + .2 * nll + .25 * ranking + .5 * contrast + .05 * variation
                 + .2 * tactic + .1 * regularization)
        return total, metrics
