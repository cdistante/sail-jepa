"""State- and action-conditioned quadratic distances for the maritime JEPA."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class JannelliQuasiSymmetrizer(nn.Module):
    """Learn the factors of Q(z, a) = L Lᵀ + ε I.

    The positive floor guarantees positive definiteness. The degree to which
    this metric symmetrizes a learned predictor is an empirical quantity.
    """

    def __init__(self, latent_dim: int, action_dim: int, eps_min: float = 0.01, rank: int = 8):
        super().__init__()
        if min(latent_dim, action_dim, rank) < 1:
            raise ValueError("Latent, action and factor dimensions must be positive.")
        if not math.isfinite(eps_min) or eps_min <= 0:
            raise ValueError("eps_min must be finite and positive.")
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.rank = rank
        self.eps_min = float(eps_min)
        hidden = max(64, latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.l_head = nn.Linear(hidden, latent_dim * rank)
        self.eps_head = nn.Linear(hidden, 1)

    def forward(self, z, a, eps_floor=None):
        """Return factors [batch, latent, rank] and damping [batch, 1].

        An optional scalar or per-example floor can raise the minimum damping.
        """
        if z.ndim != 2 or z.shape[1] != self.latent_dim or a.shape != (len(z), self.action_dim):
            raise ValueError("Expected a batch of latent states and corresponding actions.")
        h = self.net(torch.cat((z, a), dim=-1))
        factors = self.l_head(h).reshape(len(z), self.latent_dim, self.rank) / math.sqrt(self.latent_dim)
        damping = F.softplus(self.eps_head(h))
        floor = self.eps_min
        if eps_floor is not None:
            floor = torch.as_tensor(eps_floor, device=damping.device, dtype=damping.dtype)
            if floor.ndim == 1:
                floor = floor[:, None]
            if floor.ndim and floor.shape != damping.shape:
                raise ValueError("eps_floor must be a scalar or have one value per state.")
            if not torch.isfinite(floor).all():
                raise ValueError("eps_floor must be finite.")
            floor = floor.clamp_min(self.eps_min)
        return factors, damping + floor

    def squared_distance(self, pred, target, z, a, eps_floor=None):
        """Compute eᵀ Q(z,a) e per example, summing across latent dimensions."""
        if pred.shape != z.shape or target.shape != z.shape:
            raise ValueError("Predictions, targets and latent states must have matching shapes.")
        factors, damping = self(z, a, eps_floor)
        return self.quadratic(pred - target, factors, damping)

    @staticmethod
    def quadratic(delta, factors, epsilon):
        """Compute the per-example energy from previously evaluated factors."""
        with torch.autocast(device_type=delta.device.type, enabled=False):
            dtype = torch.promote_types(torch.promote_types(delta.dtype, factors.dtype), torch.float32)
            delta = delta.to(dtype)
            projected = (factors.to(dtype).transpose(1, 2) @ delta.unsqueeze(-1)).squeeze(-1)
            return projected.square().sum(-1) + epsilon.to(dtype).squeeze(-1) * delta.square().sum(-1)

    def quasi_symmetrization_reg(self, predictor_fn, z, a, probe=None, eps_floor=None):
        """Estimate ||QJ − JᵀQ||²_F by one Hutchinson probe per sample.

        J differentiates only the predictor's state argument, at fixed action.
        The batch is assumed to consist of independent examples. A supplied
        probe permits reproducible evaluation or exact checks on a basis.
        """
        training_graph = torch.is_grad_enabled()
        # Fused attention kernels can lack forward- or higher-order derivatives.
        with (torch.inference_mode(False), torch.enable_grad(),
              torch.autocast(device_type=z.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH)):
            state = z.detach().to(self.l_head.weight.dtype)
            if state.is_inference():
                state = state.clone()
            state.requires_grad_()
            a = a.to(state.dtype)
            if a.is_inference():
                a = a.clone()
            if probe is None:
                probe = torch.empty_like(state).bernoulli_(0.5).mul_(2).sub_(1)
            if probe.shape != state.shape:
                raise ValueError("The commutator probe must match the latent state shape.")
            probe = probe.to(state)
            if probe.is_inference():
                probe = probe.clone()
            predicted, jv = torch.func.jvp(lambda s: predictor_fn(s, a), (state,), (probe,))
            if predicted.shape != state.shape:
                raise ValueError("The predictor must map each state to the same latent space.")
            factors, damping = self(state, a, eps_floor)

            def apply_metric(vector):
                v = vector.unsqueeze(-1)
                return (factors @ (factors.transpose(1, 2) @ v)).squeeze(-1) + damping * vector

            # A state-independent predictor has a well-defined zero Jacobian.
            jt_qv, = torch.autograd.grad(predicted + state * 0, state, grad_outputs=apply_metric(probe),
                                         create_graph=training_graph)
            loss = (apply_metric(jv) - jt_qv).square().sum(-1).mean()
        return loss if training_graph else loss.detach()
