"""AdaJEPA-style latent world model for environmental saildrone rollouts.

This module adapts the *plan - act - adapt - replan* procedure of AdaJEPA to
the Maritime World observation contract.  An observation is the ten-channel
boat-centred occupancy grid plus the existing global vessel/environment
vector; an action is the commanded ``[rudder, flap]`` pair in degrees.

It deliberately does not reuse the upstream MuJoCo/DINO implementation in
``adajepa-main``.  That code expects RGB robot images and external robotics
environments, whereas this implementation preserves the project's forecast,
AIS, Fossen and occupancy-grid conventions.  The adaptation mechanism follows
the paper: predict a next latent state, execute one real/simulated transition,
add it to a short replay buffer, take a small self-supervised update, and
replan.  It is simulation research code, never a direct real-vessel actuator
interface.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable

import numpy as np

try:  # Keep the environmental simulator importable without a ML runtime.
    import torch
    from torch import nn
    from torch.nn import functional as F

    from .adajepa_metric import JannelliQuasiSymmetrizer
    from .adajepa_spectral import CJSSpectralFilter2D
    from .occupancy import OccupancyGrid
    from .vit_policy import VisionTransformerBlock
except ImportError:  # pragma: no cover - exercised on simulator-only installs.
    torch = None
    nn = None
    F = None
    VisionTransformerBlock = None


@dataclass(frozen=True)
class AdaJEPAAdaptationConfig:
    """Bounded test-time adaptation settings.

    The conservative defaults mirror the paper's efficient protocol: one
    gradient update each time an action is executed and a short ``recent-5``
    transition buffer.  Updating only the predictor is the default; adapting
    the encoder projection is an ablation, not a deployment default.

    Positive ``gain_probes`` enables Euclidean finite differences on the
    latest executed source and action, using fixed seeded unit directions.
    Probe length is ``gain_relative_radius * max(1, ||source||_2)``.
    """

    predictor_learning_rate: float = 5.0e-4
    encoder_learning_rate: float = 1.0e-5
    steps: int = 1
    replay_buffer_size: int = 5
    adapt_encoder: bool = False
    maximum_gradient_norm: float = 1.0
    gain_probes: int = 0
    gain_relative_radius: float = 0.01
    gain_seed: int = 0

    def __post_init__(self) -> None:
        if self.predictor_learning_rate <= 0.0 or self.encoder_learning_rate <= 0.0:
            raise ValueError("AdaJEPA learning rates must be positive.")
        if self.steps < 1 or self.replay_buffer_size < 1:
            raise ValueError("AdaJEPA steps and replay_buffer_size must be positive.")
        if self.maximum_gradient_norm <= 0.0:
            raise ValueError("AdaJEPA maximum_gradient_norm must be positive.")
        if self.gain_probes < 0:
            raise ValueError("gain_probes must be non-negative.")
        if not np.isfinite(self.gain_relative_radius) or self.gain_relative_radius <= 0.0:
            raise ValueError("gain_relative_radius must be finite and positive.")
        if self.gain_probes and self.adapt_encoder:
            raise ValueError("Local gain measurements require a fixed encoder.")


@dataclass(frozen=True)
class AdaJEPAGain:
    """Empirical Euclidean amplification over sampled latent directions."""

    mean: float
    maximum: float


@dataclass(frozen=True)
class AdaJEPAAdaptationResult:
    """Diagnostics from one closed-loop self-supervised update."""

    transitions: int
    loss_before: float | None
    loss_after: float | None
    steps_completed: int
    accepted: bool
    gain_before: AdaJEPAGain | None = None
    gain_after: AdaJEPAGain | None = None


@dataclass(frozen=True)
class AdaJEPANormalisation:
    """Training-partition normalisation for grids, features and actions."""

    grid_mean: np.ndarray
    grid_std: np.ndarray
    global_mean: np.ndarray
    global_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    @classmethod
    def fit(
        cls,
        grids: np.ndarray,
        global_features: np.ndarray,
        actions: np.ndarray,
        train_indices: np.ndarray,
    ) -> "AdaJEPANormalisation":
        if len(train_indices) < 1:
            raise ValueError("AdaJEPA normalisation requires at least one training sample.")
        subset_grids = np.asarray(grids[train_indices], dtype=np.float32)
        subset_features = np.asarray(global_features[train_indices], dtype=np.float32)
        subset_actions = np.asarray(actions[train_indices], dtype=np.float32)
        return cls(
            grid_mean=subset_grids.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32),
            grid_std=np.maximum(
                subset_grids.std(axis=(0, 2, 3), dtype=np.float64), 1.0e-6
            ).astype(np.float32),
            global_mean=subset_features.mean(axis=0, dtype=np.float64).astype(np.float32),
            global_std=np.maximum(
                subset_features.std(axis=0, dtype=np.float64), 1.0e-6
            ).astype(np.float32),
            action_mean=subset_actions.mean(axis=0, dtype=np.float64).astype(np.float32),
            action_std=np.maximum(
                subset_actions.std(axis=0, dtype=np.float64), 1.0e-6
            ).astype(np.float32),
        )

    def normalise_grid(self, grid: np.ndarray) -> np.ndarray:
        return (np.asarray(grid, dtype=np.float32) - self.grid_mean[..., None, None]) / self.grid_std[
            ..., None, None
        ]

    def normalise_features(self, features: np.ndarray) -> np.ndarray:
        return (np.asarray(features, dtype=np.float32) - self.global_mean) / self.global_std

    def normalise_action(self, action: np.ndarray) -> np.ndarray:
        return (np.asarray(action, dtype=np.float32) - self.action_mean) / self.action_std

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "grid_mean": self.grid_mean.tolist(),
            "grid_std": self.grid_std.tolist(),
            "global_mean": self.global_mean.tolist(),
            "global_std": self.global_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "AdaJEPANormalisation":
        return cls(
            **{name: np.asarray(value[name], dtype=np.float32) for name in cls.__dataclass_fields__}
        )


if torch is not None:

    class EnvironmentalAdaJEPA(nn.Module):
        """Action-conditioned JEPA world model for occupancy-grid transitions.

        The encoder is a compact occupancy-grid ViT fused with the existing
        global environmental vector.  The predictor receives a state token and
        an action token and returns the next state latent.  Targets are
        stop-gradient encoded next observations, so no pixel/grid reconstruction
        objective is required.
        """

        def __init__(
            self,
            input_channels: int,
            grid_size: int,
            patch_size: int,
            global_feature_count: int,
            action_count: int = 2,
            embed_dim: int = 128,
            latent_dim: int = 128,
            num_heads: int = 8,
            encoder_layers: int = 4,
            predictor_layers: int = 2,
            mlp_ratio: float = 2.0,
            layer_norm_epsilon: float = 1.0e-5,
            variance_regularisation: float = 0.01,
            use_cjs_filter: bool = False,
            use_jannelli_metric: bool = False,
            metric_rank: int = 8,
            metric_eps_min: float = 1.0e-2,
            symmetry_weight: float = 0.05,
        ) -> None:
            super().__init__()
            if grid_size % patch_size != 0:
                raise ValueError("grid_size must be divisible by patch_size.")
            if input_channels < 1 or global_feature_count < 1 or action_count < 1:
                raise ValueError("AdaJEPA input dimensions must be positive.")
            if embed_dim % num_heads != 0:
                raise ValueError("embed_dim must be divisible by num_heads.")
            if encoder_layers < 1 or predictor_layers < 1:
                raise ValueError("AdaJEPA needs at least one encoder and predictor layer.")
            if latent_dim < 2 or variance_regularisation < 0.0:
                raise ValueError("latent_dim and variance_regularisation are invalid.")
            if not np.isfinite(symmetry_weight) or symmetry_weight < 0.0:
                raise ValueError("symmetry_weight must be finite and nonnegative.")
            if use_cjs_filter and input_channels not in (4, len(OccupancyGrid.CHANNELS)):
                raise ValueError("CJS input must use the four-map layout or the native occupancy layout.")

            self.input_channels = int(input_channels)
            self.grid_size = int(grid_size)
            self.patch_size = int(patch_size)
            self.global_feature_count = int(global_feature_count)
            self.action_count = int(action_count)
            self.embed_dim = int(embed_dim)
            self.latent_dim = int(latent_dim)
            self.num_heads = int(num_heads)
            self.encoder_layers_count = int(encoder_layers)
            self.predictor_layers_count = int(predictor_layers)
            self.mlp_ratio = float(mlp_ratio)
            self.layer_norm_epsilon = float(layer_norm_epsilon)
            self.variance_regularisation = float(variance_regularisation)
            self.use_cjs_filter = bool(use_cjs_filter)
            self.use_jannelli_metric = bool(use_jannelli_metric)
            self.metric_rank = int(metric_rank)
            self.metric_eps_min = float(metric_eps_min)
            self.symmetry_weight = float(symmetry_weight)

            self.patches_per_side = self.grid_size // self.patch_size
            self.token_count = self.patches_per_side**2
            patch_features = self.input_channels * self.patch_size**2
            self.patch_embedding = nn.Linear(patch_features, self.embed_dim)
            self.class_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            self.position_embedding = nn.Parameter(
                torch.zeros(1, self.token_count + 1, self.embed_dim)
            )
            self.encoder_blocks = nn.ModuleList(
                [
                    VisionTransformerBlock(
                        self.embed_dim,
                        self.num_heads,
                        self.mlp_ratio,
                        self.layer_norm_epsilon,
                    )
                    for _ in range(self.encoder_layers_count)
                ]
            )
            self.encoder_norm = nn.LayerNorm(self.embed_dim, eps=self.layer_norm_epsilon)
            self.environment_encoder = nn.Sequential(
                nn.Linear(self.global_feature_count, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
            )
            self.latent_projection = nn.Sequential(
                nn.Linear(2 * self.embed_dim, self.latent_dim),
                nn.LayerNorm(self.latent_dim, eps=self.layer_norm_epsilon),
            )

            self.action_encoder = nn.Sequential(
                nn.Linear(self.action_count, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
            )
            self.predictor_blocks = nn.ModuleList(
                [
                    VisionTransformerBlock(
                        self.embed_dim,
                        self.num_heads,
                        self.mlp_ratio,
                        self.layer_norm_epsilon,
                    )
                    for _ in range(self.predictor_layers_count)
                ]
            )
            self.predictor_norm = nn.LayerNorm(self.embed_dim, eps=self.layer_norm_epsilon)
            self.predictor_head = nn.Linear(self.embed_dim, self.latent_dim)
            self.state_to_predictor = nn.Linear(self.latent_dim, self.embed_dim)
            self._initialise_weights()
            # Equal seeds give paired baseline and guided runs identical backbone weights.
            self.spectral_filter = None
            if self.use_cjs_filter:
                names = OccupancyGrid.CHANNELS if input_channels == len(OccupancyGrid.CHANNELS) else None
                self.spectral_filter = CJSSpectralFilter2D(grid_size, grid_size, channel_names=names)
            self.metric_head = (
                JannelliQuasiSymmetrizer(latent_dim, action_count, eps_min=metric_eps_min, rank=metric_rank)
                if self.use_jannelli_metric else None
            )

        def _initialise_weights(self) -> None:
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
            nn.init.normal_(self.class_token, mean=0.0, std=0.02)
            nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        def config(self) -> dict[str, object]:
            """Return architecture metadata required to reload a checkpoint."""

            return {
                "input_channels": self.input_channels,
                "grid_size": self.grid_size,
                "patch_size": self.patch_size,
                "global_feature_count": self.global_feature_count,
                "action_count": self.action_count,
                "embed_dim": self.embed_dim,
                "latent_dim": self.latent_dim,
                "num_heads": self.num_heads,
                "encoder_layers": self.encoder_layers_count,
                "predictor_layers": self.predictor_layers_count,
                "mlp_ratio": self.mlp_ratio,
                "layer_norm_epsilon": self.layer_norm_epsilon,
                "variance_regularisation": self.variance_regularisation,
                "use_cjs_filter": self.use_cjs_filter,
                "use_jannelli_metric": self.use_jannelli_metric,
                "metric_rank": self.metric_rank,
                "metric_eps_min": self.metric_eps_min,
                "symmetry_weight": self.symmetry_weight,
            }

        def _validate_observation(self, grids: torch.Tensor, features: torch.Tensor) -> None:
            if grids.ndim != 4:
                raise ValueError("AdaJEPA grids must have shape [batch, channels, height, width].")
            batch, channels, height, width = grids.shape
            if (channels, height, width) != (
                self.input_channels,
                self.grid_size,
                self.grid_size,
            ):
                raise ValueError("Grid dimensions do not match the AdaJEPA configuration.")
            if features.shape != (batch, self.global_feature_count):
                raise ValueError("Global feature dimensions do not match the AdaJEPA configuration.")

        def encode(self, grids: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
            """Encode one batch of normalised environmental observations."""

            self._validate_observation(grids, features)
            if self.spectral_filter is not None:
                grids = self.spectral_filter(grids)
            batch = grids.shape[0]
            patches = grids.reshape(
                batch,
                self.input_channels,
                self.patches_per_side,
                self.patch_size,
                self.patches_per_side,
                self.patch_size,
            )
            patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(batch, self.token_count, -1)
            tokens = self.patch_embedding(patches)
            tokens = torch.cat((self.class_token.expand(batch, -1, -1), tokens), dim=1)
            tokens = tokens + self.position_embedding
            for block in self.encoder_blocks:
                tokens = block(tokens)
            grid_latent = self.encoder_norm(tokens)[:, 0]
            environment_latent = self.environment_encoder(features)
            return self.latent_projection(torch.cat((grid_latent, environment_latent), dim=1))

        def predict(self, latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
            """Predict the next latent from a source latent and normalised action."""

            if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
                raise ValueError("AdaJEPA latent shape does not match the configuration.")
            if actions.shape != (latent.shape[0], self.action_count):
                raise ValueError("Action shape does not match the AdaJEPA configuration.")
            state_token = self.state_to_predictor(latent).unsqueeze(1)
            action_token = self.action_encoder(actions).unsqueeze(1)
            tokens = torch.cat((state_token, action_token), dim=1)
            for block in self.predictor_blocks:
                tokens = block(tokens)
            return latent + self.predictor_head(self.predictor_norm(tokens)[:, 0])

        def forward(
            self,
            grids: torch.Tensor,
            features: torch.Tensor,
            actions: torch.Tensor,
        ) -> torch.Tensor:
            return self.predict(self.encode(grids, features), actions)

        def loss(
            self,
            grids: torch.Tensor,
            features: torch.Tensor,
            actions: torch.Tensor,
            next_grids: torch.Tensor,
            next_features: torch.Tensor,
            *,
            online: bool = False,
            probe: torch.Tensor | None = None,
            eps_floor: torch.Tensor | float | None = None,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            """Fit the predictor to detached targets. Only offline training differentiates the Jacobian."""

            source = self.encode(grids, features)
            prediction = self.predict(source, actions)
            with torch.no_grad():
                target = self.encode(next_grids, next_features)
            latent_mse = F.mse_loss(prediction, target)
            prediction_loss = latent_mse
            diagnostics = {"latent_mse": latent_mse.detach()}
            if self.metric_head is not None:
                factors, epsilon = self.metric_head(source, actions, eps_floor=eps_floor)
                prediction_loss = self.metric_head.quadratic(prediction - target, factors, epsilon).mean()
                with torch.no_grad():
                    trace = factors.square().sum(dim=(1, 2)) / self.latent_dim + epsilon.squeeze(-1)
                    diagnostics["metric_trace_per_dim"] = trace.mean()
                    diagnostics["metric_epsilon"] = epsilon.mean()
            if source.shape[0] > 1:
                standard_deviation = torch.sqrt(source.var(dim=0, unbiased=False) + 1.0e-4)
                variance_loss = torch.relu(1.0 - standard_deviation).mean()
            else:
                variance_loss = torch.zeros((), device=source.device)
            total = prediction_loss
            if not online or self.metric_head is None:
                total = total + self.variance_regularisation * variance_loss
            symmetry_loss = source.new_zeros(())
            if self.metric_head is not None and self.symmetry_weight and not online and torch.is_grad_enabled():
                symmetry_loss = self.metric_head.quasi_symmetrization_reg(
                    self.predict, source, actions, probe=probe, eps_floor=eps_floor
                )
                total = total + self.symmetry_weight * symmetry_loss
            diagnostics.update(prediction_loss=prediction_loss.detach(), variance_loss=variance_loss.detach(),
                               symmetry_loss=symmetry_loss.detach())
            return total, diagnostics

        def latent_distance(self, prediction, target, source, actions, eps_floor=None):
            """Per-candidate cost, conditioned on the state and command producing the prediction."""
            if self.metric_head is None:
                return (prediction - target).square().mean(dim=-1)
            return self.metric_head.squared_distance(prediction, target, source, actions, eps_floor=eps_floor)

        @torch.no_grad()
        def latent_goal_cost(
            self,
            grids: torch.Tensor,
            features: torch.Tensor,
            actions: torch.Tensor,
            goal_grids: torch.Tensor,
            goal_features: torch.Tensor,
            *,
            eps_floor: torch.Tensor | float | None = None,
        ) -> torch.Tensor:
            """Return a one-step latent distance to a supplied goal observation."""

            source = self.encode(grids, features)
            prediction = self.predict(source, actions)
            goal = self.encode(goal_grids, goal_features)
            return self.latent_distance(prediction, goal, source, actions, eps_floor=eps_floor)

        def predictor_parameters(self) -> list[nn.Parameter]:
            """Select the compact final predictor subset used for online adaptation."""

            parameters = list(self.predictor_blocks[-1].parameters())
            parameters += list(self.predictor_norm.parameters())
            parameters += list(self.predictor_head.parameters())
            parameters += list(self.state_to_predictor.parameters())
            parameters += list(self.action_encoder.parameters())
            return parameters

        def encoder_adaptation_parameters(self) -> list[nn.Parameter]:
            """Restrict optional encoder adaptation to the final projection head."""

            return list(self.latent_projection.parameters())


    class AdaJEPAAdapter:
        """Episode-local, guarded AdaJEPA replay-buffer adaptation.

        ``reset`` restores the pretrained checkpoint before every rollout.  It
        intentionally never writes an adapted state back to the checkpoint,
        which prevents one weather/AIS encounter contaminating the next one.
        """

        def __init__(
            self,
            model: EnvironmentalAdaJEPA,
            configuration: AdaJEPAAdaptationConfig | None = None,
            *,
            device: torch.device | str | None = None,
        ) -> None:
            self.model = model
            self.configuration = configuration or AdaJEPAAdaptationConfig()
            self.device = torch.device(device or next(model.parameters()).device)
            self._pretrained_state = deepcopy(model.state_dict())
            self._buffer: deque[tuple[torch.Tensor, ...]] = deque(
                maxlen=self.configuration.replay_buffer_size
            )
            self._probe_directions = None
            if self.configuration.gain_probes:
                generator = torch.Generator(device="cpu").manual_seed(self.configuration.gain_seed)
                directions = torch.randn(
                    self.configuration.gain_probes, model.latent_dim,
                    generator=generator, device="cpu", dtype=torch.float32,
                )
                self._probe_directions = F.normalize(directions, dim=1).to(self.device)

        @property
        def transitions(self) -> int:
            return len(self._buffer)

        def reset(self) -> None:
            """Restore pretrained parameters and clear episode-local experience."""

            self.model.load_state_dict(self._pretrained_state)
            self.model.eval()
            self._buffer.clear()

        def append(
            self,
            grid: np.ndarray | torch.Tensor,
            features: np.ndarray | torch.Tensor,
            action: np.ndarray | torch.Tensor,
            next_grid: np.ndarray | torch.Tensor,
            next_features: np.ndarray | torch.Tensor,
            *,
            eps_floor: float | None = None,
        ) -> None:
            """Store one already-normalised executed transition on CPU memory."""

            tensors = tuple(
                torch.as_tensor(value, dtype=torch.float32).detach().cpu()
                for value in (grid, features, action, next_grid, next_features)
            )
            expected = (
                (self.model.input_channels, self.model.grid_size, self.model.grid_size),
                (self.model.global_feature_count,),
                (self.model.action_count,),
                (self.model.input_channels, self.model.grid_size, self.model.grid_size),
                (self.model.global_feature_count,),
            )
            if any(value.shape != shape for value, shape in zip(tensors, expected)):
                raise ValueError("AdaJEPA replay transition has a shape incompatible with the checkpoint.")
            if self.model.use_jannelli_metric:
                floor = self.model.metric_eps_min if eps_floor is None else float(eps_floor)
                if not np.isfinite(floor) or floor <= 0.0:
                    raise ValueError("Replay damping floor must be finite and positive.")
                floor = max(self.model.metric_eps_min, floor)
                tensors += (torch.tensor(floor, dtype=torch.float32),)
            elif eps_floor is not None:
                raise ValueError("A damping floor requires a learned metric.")
            self._buffer.append(tensors)

        @torch.no_grad()
        def _measure_gain(self, probe_latents: torch.Tensor, action: torch.Tensor) -> AdaJEPAGain | None:
            """Compare a fixed action at the unperturbed latent and at its probes."""

            predictions = self.model.predict(probe_latents, action.expand(len(probe_latents), -1))
            output_norms = torch.linalg.vector_norm(predictions[1:] - predictions[:1], dim=1)
            input_norms = torch.linalg.vector_norm(probe_latents[1:] - probe_latents[:1], dim=1)
            gains = output_norms / input_norms
            mean, maximum = torch.stack((gains.mean(), gains.max())).cpu().tolist()
            if not (np.isfinite(mean) and np.isfinite(maximum)):
                return None
            return AdaJEPAGain(mean=mean, maximum=maximum)

        def adapt(self) -> AdaJEPAAdaptationResult:
            """Take the configured self-supervised updates using the recent buffer."""

            if not self._buffer:
                return AdaJEPAAdaptationResult(0, None, None, 0, False)
            batch = [
                torch.stack([transition[index] for transition in self._buffer]).to(self.device)
                for index in range(5)
            ]
            eps_floor = None
            if self.model.use_jannelli_metric:
                eps_floor = torch.stack([transition[5] for transition in self._buffer]).to(self.device)
            probe_latents = None
            gain_before = None
            if self._probe_directions is not None:
                self.model.eval()
                with torch.no_grad():
                    source = self.model.encode(batch[0][-1:], batch[1][-1:])
                    radius = self.configuration.gain_relative_radius * source.norm().clamp_min(1.0)
                    probe_latents = torch.cat((source, source + radius * self._probe_directions))
                    gain_before = self._measure_gain(probe_latents, batch[2][-1:])
            predictor_parameters = self.model.predictor_parameters()
            parameter_groups: list[dict[str, object]] = [
                {"params": predictor_parameters, "lr": self.configuration.predictor_learning_rate}
            ]
            parameters = list(predictor_parameters)
            if self.configuration.adapt_encoder:
                encoder_parameters = self.model.encoder_adaptation_parameters()
                parameter_groups.append(
                    {
                        "params": encoder_parameters,
                        "lr": self.configuration.encoder_learning_rate,
                    }
                )
                parameters.extend(encoder_parameters)

            original_requires_grad = {
                parameter: parameter.requires_grad for parameter in self.model.parameters()
            }
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
            for parameter in parameters:
                parameter.requires_grad_(True)
            pre_update_parameters = {
                parameter: parameter.detach().clone() for parameter in parameters
            }
            optimizer = torch.optim.Adam(parameter_groups)
            before = None
            accepted = True
            completed = 0
            self.model.train()
            try:
                with torch.no_grad():
                    before = float(self.model.loss(*batch, online=True, eps_floor=eps_floor)[0].cpu().item())
                for _ in range(self.configuration.steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss, _ = self.model.loss(*batch, online=True, eps_floor=eps_floor)
                    if not torch.isfinite(loss):
                        accepted = False
                        break
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        parameters, self.configuration.maximum_gradient_norm
                    )
                    if not torch.isfinite(gradient_norm):
                        accepted = False
                        break
                    optimizer.step()
                    completed += 1
                with torch.no_grad():
                    after = float(self.model.loss(*batch, online=True, eps_floor=eps_floor)[0].cpu().item())
                if not np.isfinite(after):
                    accepted = False
                    after = None
                if not accepted:
                    # Never let a non-finite online update contaminate later
                    # replans in this episode.  The transition stays in the
                    # buffer, so a later stable update can still use it.
                    with torch.no_grad():
                        for parameter, value in pre_update_parameters.items():
                            parameter.copy_(value)
            finally:
                for parameter, value in original_requires_grad.items():
                    parameter.requires_grad_(value)
                self.model.eval()
            return AdaJEPAAdaptationResult(
                transitions=len(self._buffer),
                loss_before=before,
                loss_after=after,
                steps_completed=completed,
                accepted=accepted and completed > 0,
                gain_before=gain_before,
                gain_after=(
                    self._measure_gain(probe_latents, batch[2][-1:]) if probe_latents is not None else None
                ),
            )


    def save_adajepa_checkpoint(
        path: str,
        model: EnvironmentalAdaJEPA,
        normalisation: AdaJEPANormalisation,
        metadata: dict[str, object],
        metrics: dict[str, object],
    ) -> str:
        """Save a Torch checkpoint with all runtime-normalisation metadata."""

        payload = {
            "schema_version": 1,
            "model_config": model.config(),
            "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "normalisation": normalisation.to_dict(),
            "metadata": metadata,
            "metrics": metrics,
        }
        torch.save(payload, path)
        return path


    def load_adajepa_checkpoint(
        path: str,
        *,
        device: torch.device | str = "cpu",
    ) -> tuple[EnvironmentalAdaJEPA, AdaJEPANormalisation, dict[str, object], dict[str, object]]:
        """Load a self-contained AdaJEPA checkpoint in evaluation mode."""

        try:
            payload = torch.load(path, map_location=device, weights_only=False)
        except TypeError:  # PyTorch versions before the ``weights_only`` keyword.
            payload = torch.load(path, map_location=device)
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("Unsupported AdaJEPA checkpoint schema.")
        model = EnvironmentalAdaJEPA(**payload["model_config"]).to(device)
        model.load_state_dict(payload["model_state"])
        model.eval()
        return (
            model,
            AdaJEPANormalisation.from_dict(payload["normalisation"]),
            dict(payload.get("metadata", {})),
            dict(payload.get("metrics", {})),
        )


else:

    class EnvironmentalAdaJEPA(object):
        """Import-safe placeholder for environments without PyTorch."""

        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError(
                "EnvironmentalAdaJEPA requires PyTorch. Use the Linux GPU environment "
                "from environment-linux-gpu.yml or install requirements-vit.txt."
            )


    class AdaJEPAAdapter(object):
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("AdaJEPA adaptation requires PyTorch.")


    def save_adajepa_checkpoint(*args, **kwargs):
        raise RuntimeError("Saving an AdaJEPA checkpoint requires PyTorch.")


    def load_adajepa_checkpoint(*args, **kwargs):
        raise RuntimeError("Loading an AdaJEPA checkpoint requires PyTorch.")
