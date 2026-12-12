"""Multi-route models with feasible goal clips and a conservative NMPC guard."""
from collections import deque
from time import perf_counter
import numpy as np
import torch
from world.exact_shooting import ExactShootingNMPC
from world.adajepa_shooting import parameter_hash
from world.jepa_method_control import MethodController, environment_vector
from world.jepa_methods import raster, MODELS
from world.jepa_route_methods import build_model
from scripts.prepare_jepa_route_data import ROOT


def command_guard(physical_cost, trial_cost, trial, baseline, direction, clearance):
    """Accept only genuine physical improvement with no loss of forward progress."""
    if not np.isfinite(trial).all() or not np.isfinite(trial_cost):
        return False, 'nonfinite_prediction'
    if np.max(np.abs(trial[3:5])) > np.pi/3:
        return False, 'attitude'
    if trial_cost > physical_cost-1e-4:
        return False, 'no_physical_improvement'
    if float((trial[:2, -1]-baseline[:2, -1]) @ direction) < -1e-6:
        return False, 'reduced_predicted_progress'
    if clearance is not None:
        tc = clearance(trial[:2].T); bc = clearance(baseline[:2].T)
        if tc.min() < 200. or tc.min() < bc.min()-1e-6:
            return False, 'chart_clearance'
    return True, None


class RouteMethodController(MethodController):
    def __init__(self, directory, arm):
        ExactShootingNMPC.__init__(self, directory)
        torch.set_num_threads(1); torch.manual_seed(42)
        # Preserve the old architecture's planner RNG start. Attaching the new
        # training-only readout must not silently shift the stochastic planner.
        with torch.random.fork_rng(devices=[]):
            MODELS[arm]()
            planner_rng = torch.get_rng_state()
        saved = torch.load(ROOT/'models'/arm/'model.pt', map_location='cpu', weights_only=False)
        self.arm = arm; self.model = build_model(arm)
        self.model.load_state_dict(saved['model']); self.model.eval().requires_grad_(False)
        self.initial_hash = parameter_hash(self.model)
        self.history = deque(maxlen=16); self.context = None; self.pending = None
        self.navigation = {}
        if arm == 'h_jepa':
            macro = torch.load(ROOT/'models'/arm/'macro_prior.pt', weights_only=False)
            self.macro_lo, self.macro_hi = macro['lo'], macro['hi']
            self.macro_mean, self.macro_std = macro['mean'], macro['std']
        torch.set_rng_state(planner_rng)

    def choose(self, state, forcing, anchor, direction, previous, *, mode='nmpc'):
        began = perf_counter()
        physical, predicted = ExactShootingNMPC.choose(self, state, forcing, anchor, direction, previous, mode=mode)
        diag = dict(self.last_diagnostics)
        boat, env, _ = self.context
        self.history.append((np.array(state, dtype=np.float32), environment_vector(env)))
        direction = np.array(direction)/np.linalg.norm(direction)
        guidance = self.navigation.get('guidance', {})
        clearance = self.navigation.get('clearance')
        distance = float(clearance(state[:2])[0]) if clearance is not None else float('inf')
        error = abs(np.arctan2(np.sin(state[5]-np.arctan2(direction[1], direction[0])),
                              np.cos(state[5]-np.arctan2(direction[1], direction[0]))))
        reasons = []
        if distance < 1000.: reasons.append('coastal_margin')
        if guidance.get('coastal_recovery') or guidance.get('coverage_recovery') or guidance.get('coverage_model_recovery'):
            reasons.append('guidance_recovery')
        if state[6] < .15: reasons.append('low_or_reverse_surge')
        if error > np.radians(20): reasons.append('heading_recovery')
        if env.wind.speed < 3.: reasons.append('weak_wind')
        if env.wave.height > 1.2: reasons.append('rough_sea')
        command, accepted, latent, trial_cost, proposal = physical, False, None, None, None
        progress_gain, trial_clearance, base_clearance = None, None, None
        rejection = ','.join(reasons) if reasons else None
        if not reasons:
            images = self.images(state)
            # Use two nominal 20 s rollouts, including speed and leeway, instead
            # of inventing a translated stationary/reversing goal image.
            second, _ = self.rollout(physical, np.r_[predicted[:, -1], forcing, anchor, direction, physical])
            future = np.concatenate((predicted[:, 1:].T, np.asarray(second)[:, 1:].T)).astype(np.float32)
            history = np.array([s for s, _ in self.history], dtype=np.float32)
            while len(history) < 8: history = np.concatenate((history[:1], history))
            goal_states = np.concatenate((history[-8:], future))[None]
            goal_env = np.repeat(environment_vector(env)[None, None], 16, axis=1)
            goal_images = raster(torch.from_numpy(goal_states), torch.from_numpy(goal_env),
                                 torch.tensor(state[:2][None], dtype=torch.float32))
            proposal, latent = self.propose(images, goal_images, previous, physical)
            # Local trust region limits how far a latent proposal can displace
            # the already feasible NMPC solution. Log the actual tested command.
            proposal = np.clip(proposal, physical-np.radians(2.), physical+np.radians(2.))
            proposal = np.clip(proposal, np.maximum(self.lower, previous-self.slew), np.minimum(self.upper, previous+self.slew))
            trial, trial_cost = self.rollout(proposal, np.r_[state, forcing, anchor, direction, previous])
            trial, trial_cost = np.asarray(trial), float(trial_cost)
            if np.isfinite(trial).all():
                progress_gain = float((trial[:2, -1]-predicted[:2, -1]) @ direction)
                trial_clearance = float(clearance(trial[:2].T).min()) if clearance is not None else None
                base_clearance = float(clearance(predicted[:2].T).min()) if clearance is not None else None
            accepted, rejection = command_guard(diag['cost'], trial_cost, trial, predicted, direction, clearance)
            if accepted: command, predicted = proposal, trial
        override = accepted and not np.allclose(command, physical, rtol=0, atol=1e-8)
        diag.update(physical_command_deg=np.degrees(physical).tolist(),
                    learned_command_deg=np.degrees(proposal).tolist() if proposal is not None else None,
                    learned_proposal_accepted=accepted, learned_proposal_evaluated=not bool(reasons),
                    learned_proposal_cost=trial_cost if trial_cost is not None and np.isfinite(trial_cost) else None,
                    physical_best_cost=diag['cost'], selected_physical_cost=trial_cost if accepted else diag['cost'],
                    jepa_active=not bool(reasons), jepa_override=override, latent_cost=latent,
                    physical_seconds=diag['seconds'], seconds=perf_counter()-began,
                    rejection_reason=rejection, learned_method=self.arm,
                    trial_progress_gain_m=progress_gain, trial_min_clearance_m=trial_clearance,
                    baseline_min_clearance_m=base_clearance,
                    current_chart_clearance_m=distance, goal_policy='40s nominal Fossen trajectory with causal history')
        self.last_diagnostics = diag
        return command, predicted


class RetrainedLegacyController(RouteMethodController):
    """Ablation: new trained weights with the exact previous goal and +2 gate."""
    choose = MethodController.choose
