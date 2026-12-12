"""Frozen learned proposals admitted by the unchanged physical NMPC guard."""
from collections import deque
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import torch
from world.exact_shooting import ExactShootingNMPC
from world.adajepa_shooting import parameter_hash
from world.casadi_6dof import state_vector
from world.jepa_methods import MODELS, raster, project_actions

ROOT = Path('runs/jepa-methods-20261207')


def environment_vector(env):
    return np.array([env.wind.u/10, env.wind.v/10, env.current.u, env.current.v,
                     env.wave.height/2, env.wave.peak_period/10,
                     np.sin(np.radians(env.wave.direction)), np.cos(np.radians(env.wave.direction))], dtype=np.float32)


class MethodController(ExactShootingNMPC):
    def __init__(self, directory, arm):
        super().__init__(directory)
        torch.set_num_threads(1)
        torch.manual_seed(42)
        saved = torch.load(ROOT/'models'/arm/'model.pt', map_location='cpu', weights_only=False)
        self.arm = arm
        self.model = MODELS[arm]()
        self.model.load_state_dict(saved['model'])
        self.model.eval().requires_grad_(False)
        self.initial_hash = parameter_hash(self.model)
        self.history = deque(maxlen=16)
        self.context = None
        self.pending = None
        if arm == 'h_jepa':
            data = np.load(ROOT/'data/train_nmpc_nominal.npz')['actions'][-8000:].reshape(-1, 4)
            with torch.no_grad():
                macro = self.model.action_encoder(torch.from_numpy(data))
            self.macro_lo, self.macro_hi = torch.quantile(macro, .02, dim=0), torch.quantile(macro, .98, dim=0)
            self.macro_mean, self.macro_std = macro.mean(0), macro.std(0).clamp_min(.01)

    def observe(self, state, observation, goal):
        self.context = state, observation, goal

    def images(self, state):
        states, envs = zip(*self.history)
        while len(states) < 16:
            states = (states[0],)+states
            envs = (envs[0],)+envs
        s = torch.tensor(np.array(states)[None], dtype=torch.float32)
        e = torch.tensor(np.array(envs)[None], dtype=torch.float32)
        return raster(s, e, torch.tensor(state[:2][None], dtype=torch.float32))

    def optimize(self, initial, score, projection, steps, proximity=0.):
        actions = initial.clone().requires_grad_()
        opt = torch.optim.Adam([actions], lr=.08)
        best, best_score = None, float('inf')
        for step in range(steps+1):
            projected = projection(actions)
            costs = score(projected)
            if not torch.isfinite(costs).all():
                raise ValueError('Non-finite learned planner cost')
            index = int(costs.argmin())
            if float(costs[index].detach()) < best_score:
                best, best_score = projected[index:index+1].detach().clone(), float(costs[index].detach())
            if step == steps:
                break
            objective = costs.mean()+proximity*(projected-initial).square().mean()
            opt.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_([actions], 10.)
            opt.step()
        return best, best_score

    def propose(self, images, goal_images, previous, physical):
        model = self.model
        prev = torch.tensor(previous/np.radians(15), dtype=torch.float32)
        base = torch.tensor(physical/np.radians(15), dtype=torch.float32)
        initial = base.expand(4, 8, 2).clone()+torch.randn(4, 8, 2)*.3
        initial[0] = base
        projection = lambda a: project_actions(a, prev.expand(len(a), -1))
        with torch.no_grad():
            z, goal = model.encode(images), model.encode(goal_images)
        if self.arm == 'h_jepa':
            upper, target = model.upper_encoder(z), model.upper_encoder(goal)
            macro = self.macro_mean.expand(4, 4, 4).clone()+torch.randn(4, 4, 4)*self.macro_std
            macro[0] = self.macro_mean
            def top_score(actions):
                p = upper.expand(len(actions), -1)
                for a in actions.unbind(1):
                    p = model.upper_predictor(p, a)
                return (p-target).square().mean(-1)
            macros, _ = self.optimize(macro, top_score, lambda a:a.clamp(self.macro_lo, self.macro_hi), 8)
            subgoal = model.upper_predictor(upper, macros[:, 0]).detach()
            def low_score(actions):
                p, costs = z.expand(len(actions), -1), []
                for a in actions.unbind(1):
                    p = model.predict(p, a)
                    costs.append((model.upper_encoder(p)-subgoal).square().mean(-1))
                return torch.stack(costs).mean(0)
            actions, cost = self.optimize(initial[:, :2], low_score, projection, 8)
        elif self.arm == 'lewam':
            target, history = goal[:, -1], z.expand(4, -1, -1)
            plans = []
            with torch.no_grad():
                for chunk in range(2):
                    noisy = torch.randn(4, 4, 2)
                    for j in range(8):
                        _, velocity = model(history, noisy[:, :2]*0, noisy, target.expand(4, -1),
                                            noisy.new_full((4,), j/8), noisy.new_full((4,), 1-chunk*.5))
                        noisy = noisy+velocity/8
                    noisy = project_actions(noisy, prev.expand(4, -1) if not plans else plans[-1][:, -1])
                    plans.append(noisy)
                    for j in (0, 2):
                        predicted = model.transition(history, noisy[:, j:j+2])
                        history = torch.stack((history[:, -1], predicted), 1)
            sampled = torch.cat(plans, 1)
            def score(actions):
                history = z.expand(len(actions), -1, -1)
                for j in range(0, 8, 2):
                    p = model.transition(history, actions[:, j:j+2])
                    history = torch.stack((history[:, -1], p), 1)
                return (p-target).square().mean(-1)
            actions, cost = self.optimize(sampled, score, projection, 2, proximity=.01)
        else:
            def score(actions):
                p, costs = z.expand(len(actions), -1), []
                for a in actions.unbind(1):
                    p = model.predict(p, a)
                    costs.append((p-goal).square().mean(-1))
                return torch.stack(costs[-2:]).mean(0)
            actions, cost = self.optimize(initial, score, projection, 8)
        return actions[0, 0].numpy()*np.radians(15), cost

    def choose(self, state, forcing, anchor, direction, previous, *, mode='nmpc'):
        began = perf_counter()
        physical, predicted = super().choose(state, forcing, anchor, direction, previous, mode=mode)
        diag = dict(self.last_diagnostics)
        boat, env, _ = self.context
        self.history.append((np.array(state, dtype=np.float32), environment_vector(env)))
        images = self.images(state)
        # A causal local target on the common guide's selected sailing heading.
        goal = np.array(state, dtype=np.float32)
        direction = np.array(direction)/np.linalg.norm(direction)
        goal[:2] += direction*max(8., min(80., np.linalg.norm(state[6:8])*40))
        goal[5] = np.arctan2(direction[1], direction[0])
        goal[11] = 0.
        gs = torch.tensor(np.repeat(goal[None, None], 16, axis=1))
        ge = torch.tensor(np.repeat(environment_vector(env)[None, None], 16, axis=1))
        goal_images = raster(gs, ge, torch.tensor(state[:2][None], dtype=torch.float32))
        command, latent_cost = self.propose(images, goal_images, previous, physical)
        proposed = command.copy()
        parameters = np.r_[state, forcing, anchor, direction, previous]
        trial_path, trial_cost = self.rollout(command, parameters)
        trial_path, trial_cost = np.asarray(trial_path), float(trial_cost)
        finite = np.isfinite(trial_path).all() and np.isfinite(trial_cost)
        accepted = bool(finite and np.max(np.abs(trial_path[3:5])) <= np.pi/3
                        and trial_cost <= diag['cost']+2.)
        override = accepted and not np.allclose(command, physical, rtol=0, atol=1e-8)
        if not accepted:
            command = physical
        else:
            predicted = trial_path
        diag.update(physical_command_deg=np.degrees(physical).tolist(), learned_command_deg=np.degrees(proposed).tolist(),
                    learned_proposal_accepted=accepted, learned_proposal_cost=trial_cost if np.isfinite(trial_cost) else None,
                    physical_best_cost=diag['cost'], selected_physical_cost=trial_cost if accepted else diag['cost'],
                    jepa_active=True, jepa_override=override, latent_cost=latent_cost,
                    physical_seconds=diag['seconds'], seconds=perf_counter()-began,
                    rejection_reason=None if accepted else ('nonfinite_prediction' if not finite else 'physical_cost_or_attitude'),
                    learned_method=self.arm)
        self.pending = (images, state.copy(), boat, command.copy())
        self.last_diagnostics = diag
        return command, predicted

    def learn(self, next_state, next_observation, command):
        # Frozen benchmark: no route-specific online fitting or hidden updates.
        return dict(learning_seconds=0., adaptation=None)


def learning_state(controller):
    return dict(initial_hash=controller.initial_hash, history=list(controller.history))


def restore_learning_state(controller, saved):
    if saved is None or saved['initial_hash'] != controller.initial_hash:
        raise ValueError('Missing or changed learned checkpoint')
    controller.history.clear()
    controller.history.extend(saved['history'])
