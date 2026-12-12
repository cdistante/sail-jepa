"""AdaJEPA candidate ranking and causal adaptation around the fixed NMPC.

The Fossen predictor and engineered tacking guidance are unchanged. JEPA
ranks the NMPC solution plus the original nine grid candidates, admitting only
feasible candidates within two physical-cost units of the NMPC solution.
"""
from dataclasses import asdict
import hashlib
from itertools import product
from time import perf_counter

import numpy as np
import torch

from .adajepa import AdaJEPAAdapter, AdaJEPAAdaptationConfig, load_adajepa_checkpoint
from .adajepa_mpc import virtual_goal_observation
from .exact_shooting import ExactShootingNMPC
from .occupancy import OccupancyGrid
from .vit_dataset import global_environment_features


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class AdaJEPAShootingNMPC(ExactShootingNMPC):
    def __init__(self, directory, checkpoint, *, adaptive=False, weight=1., slack=2., horizon=3):
        super().__init__(directory)
        if not np.isfinite(weight) or weight < 0 or not np.isfinite(slack) or slack < 0 or horizon < 1:
            raise ValueError('Invalid JEPA ranking configuration')
        torch.set_num_threads(1)
        torch.manual_seed(20260814)
        self.model, self.norm, self.metadata, _ = load_adajepa_checkpoint(checkpoint, device='cpu')
        self.model.eval()
        self.initial_hash = parameter_hash(self.model)
        self.grid = OccupancyGrid(span=self.metadata['grid_span_metres'], resolution=self.metadata['grid_resolution_metres'])
        if self.metadata['dt_seconds'] != 5.:
            raise ValueError('Checkpoint transition time must match control interval')
        self.weight, self.slack, self.horizon = weight, slack, horizon
        self.adapter = AdaJEPAAdapter(self.model, AdaJEPAAdaptationConfig(), device='cpu') if adaptive else None
        self.context = None

    def inputs(self, state, observation, goal):
        grid = self.grid.build(state, observation, goal=goal)
        features = global_environment_features(state, observation, goal)
        return grid, features

    def normalise_grid(self, data, observation):
        value = self.norm.normalise_grid(data)
        # Unobserved channels in pretraining must not acquire 10^6 values.
        value[self.norm.grid_std <= 1.01e-6] = 0.
        # Missing maps are represented by their training mean (normalised zero).
        for name, unavailable in [('depth', observation.seabed is None), ('coast_distance', observation.coast is None)]:
            if unavailable:
                value[self.grid.CHANNELS.index(name)] = 0.
        return value

    def observe(self, state, observation, goal):
        self.context = (state, observation, goal)

    def choose(self, state, forcing, anchor, direction, previous, *, mode='nmpc'):
        began = perf_counter()
        physical, predicted = super().choose(state, forcing, anchor, direction, previous, mode=mode)
        diag = dict(self.last_diagnostics)
        best_cost = diag['cost']
        diag.update(physical_command_deg=np.degrees(physical).tolist(), physical_best_cost=best_cost,
                    jepa_active=self.weight > 0, jepa_override=False, candidates_admitted=1,
                    latent_cost=0., latent_cost_spread=0., selected_physical_cost=best_cost)
        if self.weight == 0:
            self.last_diagnostics = diag
            return physical, predicted
        if self.context is None:
            raise RuntimeError('Observe the current boat before JEPA selection')
        boat, observation, goal = self.context
        grid, features = self.inputs(boat, observation, goal)
        ng = self.normalise_grid(grid.data, observation)
        nf = self.norm.normalise_features(features)
        self.pending = (ng, nf, goal)
        lo, hi = np.maximum(self.lower, previous-self.slew), np.minimum(self.upper, previous+self.slew)
        mid = np.clip(previous, lo, hi)
        commands = np.array(list(product((lo[0], mid[0], hi[0]), (lo[1], mid[1], hi[1])))).T
        parameters = np.r_[state, forcing, anchor, np.asarray(direction)/np.linalg.norm(direction), previous]
        pp, cc = self.grid_rollout(commands, np.repeat(parameters[:, None], 9, axis=1))
        paths, costs = np.asarray(pp), np.asarray(cc).ravel()
        admitted = [(physical, predicted, best_cost)]
        for j in range(9):
            path, cost = paths[:, 5*j:5*j+5], float(costs[j])
            if (np.isfinite(cost) and cost <= best_cost+self.slack and np.isfinite(path).all()
                    and np.max(np.abs(path[3:5])) <= np.pi/3
                    and not any(np.allclose(commands[:, j], old[0], rtol=0, atol=1e-10) for old in admitted)):
                admitted.append((commands[:, j], path.copy(), cost))
        goal_grid, goal_features = virtual_goal_observation(grid, features)
        with torch.no_grad():
            z = self.model.encode(torch.from_numpy(ng[None]), torch.from_numpy(nf[None]))
            target = self.model.encode(torch.from_numpy(self.normalise_grid(goal_grid, observation)[None]),
                                       torch.from_numpy(self.norm.normalise_features(goal_features)[None]))
            actions = torch.from_numpy(self.norm.normalise_action(np.degrees(np.array([x[0] for x in admitted])).astype(np.float32)))
            simulated = z.expand(len(admitted), -1)
            for _ in range(self.horizon):
                source = simulated
                simulated = self.model.predict(source, actions)
            latent = self.model.latent_distance(simulated, target.expand_as(simulated), source, actions).numpy()
        if not np.isfinite(latent).all():
            raise ValueError('Non-finite latent candidate score')
        index = int(np.argmin(np.array([x[2] for x in admitted])+self.weight*latent))
        command, predicted, cost = admitted[index]
        diag.update(jepa_override=index != 0, candidates_admitted=len(admitted), latent_cost=float(latent[index]),
                    latent_cost_spread=float(np.ptp(latent)), selected_physical_cost=float(cost),
                    combined_cost=float(cost+self.weight*latent[index]), physical_seconds=diag['seconds'],
                    seconds=perf_counter()-began)
        self.last_diagnostics = diag
        return command.copy(), predicted

    def learn(self, next_state, next_observation, command):
        """Score the executed transition before any update; retain its original goal."""
        began = perf_counter()
        ng, nf, goal = self.pending
        grid, features = self.inputs(next_state, next_observation, goal)
        next_grid = self.normalise_grid(grid.data, next_observation)
        next_features = self.norm.normalise_features(features)
        action = self.norm.normalise_action(np.degrees(command).astype(np.float32))
        with torch.no_grad():
            z = self.model.encode(torch.from_numpy(ng[None]), torch.from_numpy(nf[None]))
            target = self.model.encode(torch.from_numpy(next_grid[None]), torch.from_numpy(next_features[None]))
            prediction = self.model.predict(z, torch.from_numpy(action[None]))
            error = float((prediction-target).square().mean())
        result = dict(prequential_latent_mse=error, adaptation=None)
        if self.adapter is not None:
            self.adapter.append(ng, nf, action, next_grid, next_features)
            result['adaptation'] = asdict(self.adapter.adapt())
        result['learning_seconds'] = perf_counter()-began
        return result
