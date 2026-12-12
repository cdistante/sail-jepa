"""Hierarchical, variational JEPA for Fossen 6-DOF sailing observations.

This maritime objective combines future embedding prediction, a conditional
variational bottleneck and physical supervision. At inference the low-level
predictor marginalizes its context/action prior analytically; the network never
requires a future observation or samples a latent for a control candidate.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
from math import floor, isfinite, log
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


TELEMETRY_DIM = 24
WEATHER_CHANNELS = 9
BATHYMETRY_CHANNELS = 3
AIS_FEATURES = 8
ROUTE_FEATURES = 6
PHYSICS_FIELDS = (
    'delta_north_m_over_32', 'delta_east_m_over_32', 'heave_m', 'roll_rad',
    'pitch_rad', 'sin_heading', 'cos_heading', 'surge_mps', 'sway_mps',
    'heave_mps', 'roll_rate_radps', 'pitch_rate_radps', 'yaw_rate_radps',
)
SUBGOAL_FIELDS = (
    'delta_north_m_over_1000', 'delta_east_m_over_1000', 'sin_heading',
    'cos_heading', 'speed_mps',
)
PHYSICS_DIM = len(PHYSICS_FIELDS)
SUBGOAL_DIM = len(SUBGOAL_FIELDS)


@dataclass(frozen=True)
class SailJEPAConfig:
    control_dt_seconds: float = 5.0
    low_horizon_seconds: float = 30.0
    tactical_min_seconds: float = 600.0
    tactical_max_seconds: float = 21_600.0
    latent_dim: int = 128
    ema_decay: float = 0.99
    min_std: float = 0.03
    max_std: float = 2.0
    kl_weight: float = 0.1
    prior_nll_weight: float = 0.25
    physics_weight: float = 3.0
    tactical_weight: float = 1.0
    subgoal_weight: float = 3.0
    variance_weight: float = 1.0
    covariance_weight: float = 0.04

    def __post_init__(self):
        if not (1 <= self.control_dt_seconds <= self.low_horizon_seconds <= 30):
            raise ValueError('Expected a 1–30 second low-level horizon and positive supported control cadence')
        if not (600 <= self.tactical_min_seconds < self.tactical_max_seconds <= 21_600):
            raise ValueError('Tactical duration must span a nonempty interval within 10 minutes to 6 hours')
        if self.latent_dim < 1 or not 0 <= self.ema_decay < 1:
            raise ValueError('Expected a positive latent dimension and EMA decay in [0, 1)')
        if not 0 < self.min_std < self.max_std or not isfinite(self.max_std):
            raise ValueError('Invalid likelihood scale bounds')
        weights = (self.kl_weight, self.prior_nll_weight, self.physics_weight,
                   self.tactical_weight, self.subgoal_weight, self.variance_weight,
                   self.covariance_weight)
        if any(not isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError('Loss weights must be finite and nonnegative')

    @property
    def low_steps(self):
        return floor(self.low_horizon_seconds / self.control_dt_seconds + 1e-12)


@dataclass(frozen=True)
class ObservationBatch:
    """Normalized inputs with shared batch prefix, including optional target axes.

    Telemetry has shape ``[..., T, 24]`` and ends at the observation timestamp.
    Weather and bathymetry use ``[..., C, rows, cols]``. AIS uses ``[..., A, 8]``
    with a boolean validity mask of shape ``[..., A]``. Availability flags have
    the batch prefix shape. An available AIS feed may have no contacts.
    """

    telemetry: Tensor
    weather: Tensor
    bathymetry: Tensor
    ais: Tensor
    ais_mask: Tensor
    weather_available: Tensor | None = None
    bathymetry_available: Tensor | None = None
    ais_available: Tensor | None = None

    def to(self, device):
        return ObservationBatch(**{
            field.name: value.to(device) if (value := getattr(self, field.name)) is not None else None
            for field in fields(self)
        })


@dataclass(frozen=True)
class SailJEPABatch:
    context: ObservationBatch
    actions: Tensor
    low_target: ObservationBatch
    physics_current: Tensor
    physics_future: Tensor
    route_context: Tensor
    tactical_horizon_seconds: Tensor
    tactical_target: ObservationBatch
    tactical_subgoal: Tensor
    low_valid: Tensor | None = None
    tactical_valid: Tensor | None = None

    def to(self, device):
        return SailJEPABatch(**{
            field.name: value.to(device) if (value := getattr(self, field.name)) is not None else None
            for field in fields(self)
        })


class GaussianPrediction(NamedTuple):
    mean: Tensor
    std: Tensor


class TacticalPrediction(NamedTuple):
    latent: Tensor
    subgoal: Tensor


def _mlp(inputs, outputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class TelemetryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(TELEMETRY_DIM, 48, kernel_size=3)
        self.gru = nn.GRU(48, 48, batch_first=True)

    def forward(self, telemetry):
        # Left padding makes each convolution output depend only on its prefix.
        filtered = F.gelu(self.conv(F.pad(telemetry.transpose(1, 2), (2, 0))))
        _, hidden = self.gru(filtered.transpose(1, 2).contiguous())
        return hidden[-1]


class MapEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(96, 32),
        )
        self.missing = nn.Parameter(torch.zeros(32))

    def forward(self, values, available):
        values = torch.where(available[:, None, None, None], values, 0.)
        return torch.where(available[:, None], self.encoder(values), self.missing)


class AISSetEncoder(nn.Module):
    """Set attention with a pooling token, including empty and missing feeds."""

    def __init__(self):
        super().__init__()
        self.features = nn.Linear(AIS_FEATURES, 32)
        self.pool = nn.Parameter(torch.zeros(1, 1, 32))
        self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm = nn.LayerNorm(32)
        self.readout = _mlp(32, 24, 32)
        self.missing = nn.Parameter(torch.zeros(24))

    def forward(self, contacts, valid, available):
        valid = valid & available[:, None]
        clean_contacts = torch.where(valid[:, :, None], contacts, 0.)
        pool = self.pool.expand(len(contacts), -1, -1)
        tokens = torch.cat((pool, self.features(clean_contacts)), dim=1)
        # The pooling token is always valid, even with no observed contacts.
        padding = F.pad(~valid, (1, 0), value=False)
        pooled, _ = self.attention(pool, tokens, tokens, key_padding_mask=padding, need_weights=False)
        encoded = self.readout(self.norm((pool + pooled)[:, 0]))
        return torch.where(available[:, None], encoded, self.missing)


class MultimodalEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.telemetry = TelemetryEncoder()
        self.weather = MapEncoder(WEATHER_CHANNELS)
        self.bathymetry = MapEncoder(BATHYMETRY_CHANNELS)
        self.ais = AISSetEncoder()
        self.fusion = _mlp(48 + 32 + 32 + 24 + 3, latent_dim, 160)

    def forward(self, obs):
        shape = obs.telemetry.shape[:-2]
        telemetry = obs.telemetry.reshape(-1, *obs.telemetry.shape[-2:])
        count = len(telemetry)

        def availability(flag):
            if flag is None:
                return torch.ones(count, dtype=torch.bool, device=telemetry.device)
            return flag.reshape(count).bool()

        weather_available = availability(obs.weather_available)
        depth_available = availability(obs.bathymetry_available)
        ais_available = availability(obs.ais_available)
        available = torch.stack((weather_available, depth_available, ais_available), dim=-1)
        features = torch.cat((
            self.telemetry(telemetry),
            self.weather(obs.weather.reshape(count, *obs.weather.shape[-3:]), weather_available),
            self.bathymetry(obs.bathymetry.reshape(count, *obs.bathymetry.shape[-3:]), depth_available),
            self.ais(obs.ais.reshape(count, *obs.ais.shape[-2:]),
                     obs.ais_mask.reshape(count, obs.ais.shape[-2]).bool(), ais_available),
            available.to(dtype=telemetry.dtype),
        ), dim=-1)
        return self.fusion(features).reshape(*shape, -1)


class PhysicsProbe(nn.Module):
    """Decode the physical state and approximate marginal uncertainty by a Jacobian."""

    def __init__(self, latent_dim):
        super().__init__()
        self.hidden = nn.Linear(latent_dim, 96)
        self.output = nn.Linear(96, PHYSICS_DIM)

    def forward(self, latent):
        return self.output(self.hidden(latent).tanh())

    def distribution(self, distribution):
        hidden = self.hidden(distribution.mean).tanh()
        derivative = 1 - hidden.square()
        jacobian = (self.output.weight * derivative.unsqueeze(-2)) @ self.hidden.weight
        variance = (jacobian * distribution.std.unsqueeze(-2)).square().sum(dim=-1)
        return GaussianPrediction(self.output(hidden), (variance + 1e-10).sqrt())


class VariationalDynamics(nn.Module):
    """Diagonal latent-variable model with exact conditional Gaussian marginal.

    For each horizon step, let h be a learned variation vector. The likelihood
    is ``N(base + gain * h, diag(noise**2))``. The prior consumes only causal
    context and the candidate action prefix. The training posterior additionally
    conditions on the EMA target embedding for that step.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        latent = config.latent_dim
        self.initial = nn.Linear(latent, latent)
        self.action = _mlp(2, 32, 48)
        self.recurrent = nn.GRU(32, latent, batch_first=True)
        self.prior = _mlp(latent, 2 * latent, latent)
        self.posterior = _mlp(2 * latent, 2 * latent, latent)
        self.likelihood = _mlp(latent, 3 * latent, latent)

    def _scale(self, raw):
        lo, hi = self.config.min_std, self.config.max_std
        return lo + (hi - lo) * torch.sigmoid(raw - 2.)

    def _gaussian(self, raw):
        mean, scale = raw.chunk(2, dim=-1)
        return GaussianPrediction(mean, self._scale(scale))

    def _parameters_for_actions(self, latent, actions):
        if (latent.ndim != 2 or latent.shape[-1] != self.config.latent_dim
                or actions.ndim != 3 or actions.shape[0] != len(latent) or actions.shape[-1] != 2
                or not 1 <= actions.shape[1] <= self.config.low_steps):
            raise ValueError('Expected [B, latent_dim] context and [B, 1..low_steps, 2] normalized actions')
        hidden, _ = self.recurrent(self.action(actions), self.initial(latent).tanh()[None])
        prior = self._gaussian(self.prior(hidden))
        base, gain, noise = self.likelihood(hidden).chunk(3, dim=-1)
        return hidden, prior, latent[:, None] + base, gain.tanh(), self._scale(noise)

    @staticmethod
    def _marginal(prior, base, gain, noise):
        return GaussianPrediction(base + gain * prior.mean, (noise.square() + (gain * prior.std).square()).sqrt())

    def forward(self, latent, actions):
        _, prior, base, gain, noise = self._parameters_for_actions(latent, actions)
        return self._marginal(prior, base, gain, noise)

    def training_terms(self, latent, actions, target):
        hidden, prior, base, gain, noise = self._parameters_for_actions(latent, actions)
        if target.shape != base.shape:
            raise ValueError('Low-level EMA targets must match the predicted embedding sequence')
        posterior = self._gaussian(self.posterior(torch.cat((hidden, target.detach()), dim=-1)))
        mean = base + gain * posterior.mean
        # Analytic expectation over q(h): the squared residual adds gain² Var_q(h).
        reconstruction = noise.log() + .5 * (((target - mean).square() + (gain * posterior.std).square()) / noise.square())
        kl = prior.std.log() - posterior.std.log() + .5 * (
            ((posterior.mean - prior.mean).square() + posterior.std.square()) / prior.std.square() - 1
        )
        predictive = self._marginal(prior, base, gain, noise)
        prior_nll = predictive.std.log() + .5 * ((target - predictive.mean) / predictive.std).square()
        return predictive, reconstruction.mean(dim=-1), kl.mean(dim=-1), prior_nll.mean(dim=-1)


def _regularization(latent):
    if len(latent) < 2:
        zero = latent.sum() * 0.
        return zero, zero
    centered = latent - latent.mean(dim=0)
    covariance = centered.T @ centered / (len(latent) - 1)
    diagonal = covariance.diagonal()
    variance_loss = F.relu(1. - (diagonal + 1e-4).sqrt()).mean()
    off_diagonal = covariance - torch.diag_embed(diagonal)
    return variance_loss, off_diagonal.square().sum() / latent.shape[-1]


def _masked_mean(values, valid):
    if valid is None:
        return values.mean()
    valid = valid.bool()
    if valid.shape != values.shape:
        raise ValueError('Training mask shape must match the loss batch axes')
    return values.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


class SailJEPA(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or SailJEPAConfig()
        latent = self.config.latent_dim
        self.encoder = MultimodalEncoder(latent)
        self.upper_encoder = _mlp(latent, latent, latent)
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False)
        self.target_upper_encoder = deepcopy(self.upper_encoder).requires_grad_(False)
        self.target_encoder.eval()
        self.target_upper_encoder.eval()
        self.low_predictor = VariationalDynamics(self.config)
        self.tactical_predictor = _mlp(latent + ROUTE_FEATURES + 1, latent, 160)
        self.subgoal_decoder = _mlp(latent, SUBGOAL_DIM, 96)
        self.physics_probe = PhysicsProbe(latent)

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        self.target_upper_encoder.eval()
        return self

    def encode(self, observation, *, target=False):
        if target:
            with torch.no_grad():
                return self.target_encoder(observation)
        return self.encoder(observation)

    def abstract(self, latent):
        return self.upper_encoder(latent)

    def dynamics(self, latent, actions):
        """Predict a sequence from normalized rudder/flap actions using the prior."""
        return self.low_predictor(latent, actions)

    def physics(self, latent):
        return self.physics_probe(latent)

    def physics_distribution(self, prediction):
        """First-order marginal uncertainty in the same units as PHYSICS_FIELDS."""
        return self.physics_probe.distribution(prediction)

    def tactical(self, latent, route_context, horizon_seconds):
        lo, hi = self.config.tactical_min_seconds, self.config.tactical_max_seconds
        horizon = torch.as_tensor(horizon_seconds, device=latent.device, dtype=latent.dtype)
        if horizon.ndim == 0:
            horizon = horizon.expand(len(latent))
        if (latent.ndim != 2 or latent.shape[1] != self.config.latent_dim
                or route_context.shape != (len(latent), ROUTE_FEATURES) or horizon.shape != (len(latent),)):
            raise ValueError('Expected [B, latent_dim] context, [B, 6] route features and a scalar or [B] horizon')
        if bool((~torch.isfinite(horizon) | (horizon < lo) | (horizon > hi)).any()):
            raise ValueError(f'Tactical horizon must be within [{lo}, {hi}] seconds')
        scaled = (2 * (horizon.log() - log(lo)) / log(hi / lo) - 1).unsqueeze(-1)
        abstract = self.abstract(latent)
        predicted = abstract + self.tactical_predictor(torch.cat((abstract, route_context, scaled), dim=-1))
        return TacticalPrediction(predicted, self.subgoal_decoder(predicted))

    @torch.no_grad()
    def update_target_encoder(self):
        """Update both target encoders after each online optimizer step."""
        decay = self.config.ema_decay
        for online, target in ((self.encoder, self.target_encoder),
                               (self.upper_encoder, self.target_upper_encoder)):
            for source, destination in zip(online.parameters(), target.parameters(), strict=True):
                destination.lerp_(source, 1. - decay)

    def loss(self, batch):
        config = self.config
        latent = self.encode(batch.context)
        with torch.no_grad():
            target = self.encode(batch.low_target, target=True)
            tactical_target = self.target_upper_encoder(self.encode(batch.tactical_target, target=True))

        prediction, reconstruction, kl, prior_nll = self.low_predictor.training_terms(latent, batch.actions, target)
        tactic = self.tactical(latent, batch.route_context, batch.tactical_horizon_seconds)
        physical_now = F.smooth_l1_loss(self.physics(latent), batch.physics_current)
        physical_future = F.smooth_l1_loss(self.physics(prediction.mean), batch.physics_future, reduction='none')
        subgoal = F.smooth_l1_loss(tactic.subgoal, batch.tactical_subgoal, reduction='none')
        low_variance, low_covariance = _regularization(latent)
        high_variance, high_covariance = _regularization(self.abstract(latent))
        metrics = {
            'variational_reconstruction': _masked_mean(reconstruction, batch.low_valid),
            'variational_kl': _masked_mean(kl, batch.low_valid),
            'prior_nll': _masked_mean(prior_nll, batch.low_valid),
            'physics_current': physical_now,
            'physics_future': _masked_mean(physical_future.mean(dim=-1), batch.low_valid),
            'tactical_embedding': _masked_mean((tactic.latent - tactical_target).square().mean(dim=-1), batch.tactical_valid),
            'tactical_subgoal': _masked_mean(subgoal.mean(dim=-1), batch.tactical_valid),
            'variance': .5 * (low_variance + high_variance),
            'covariance': .5 * (low_covariance + high_covariance),
        }
        total = (
            metrics['variational_reconstruction'] + config.kl_weight * metrics['variational_kl']
            + config.prior_nll_weight * metrics['prior_nll']
            + config.physics_weight * (metrics['physics_current'] + metrics['physics_future'])
            + config.tactical_weight * metrics['tactical_embedding']
            + config.subgoal_weight * metrics['tactical_subgoal']
            + config.variance_weight * metrics['variance']
            + config.covariance_weight * metrics['covariance']
        )
        return total, metrics
