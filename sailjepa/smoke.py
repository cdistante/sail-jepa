"""A deterministic local Fossen step and a SAIL-JEPA forward check."""


def run():
    import numpy as np
    import torch

    from world.boat import BoatAction, BoatState
    from world.casadi_6dof import state_vector
    from world.fossen_6dof import Fossen6DOFSaildroneDynamics
    from world.sail_jepa import (
        AIS_FEATURES, BATHYMETRY_CHANNELS, PHYSICS_FIELDS, ROUTE_FEATURES, TELEMETRY_DIM,
        WEATHER_CHANNELS, ObservationBatch, SailJEPA,
    )
    from world.waves import Wave
    from world.weather import Wind
    from world.world import WorldObservation

    torch.manual_seed(42)
    torch.set_num_threads(1)
    boat = BoatState(40.0, 19.0, 30.0, 0.4)
    environment = WorldObservation(np.datetime64('2026-11-19'), boat, Wind(3., -4., 5., 323.13),
                                   Wave(1.0, 75.0, 6.0), None, None, None, None, ())
    plant = Fossen6DOFSaildroneDynamics()
    trace = plant.step_trace(boat, BoatAction(3., -5.), environment, 5.)
    state = state_vector(trace[-1], (boat.latitude, boat.longitude))
    if len(trace) != 100 or not np.isfinite(state).all():
        raise RuntimeError('The Fossen 6-DOF smoke step returned invalid states')

    packet = ObservationBatch(
        telemetry=torch.randn(1, 16, TELEMETRY_DIM),
        weather=torch.randn(1, WEATHER_CHANNELS, 9, 9),
        bathymetry=torch.randn(1, BATHYMETRY_CHANNELS, 9, 9),
        ais=torch.zeros(1, 0, AIS_FEATURES),
        ais_mask=torch.zeros(1, 0, dtype=torch.bool),
    )
    model = SailJEPA().eval()
    with torch.inference_mode():
        latent = model.encode(packet)
        forecast = model.physics_distribution(model.dynamics(latent, torch.zeros(1, 4, 2)))
        tactic = model.tactical(latent, torch.zeros(1, ROUTE_FEATURES), 600.)
    if (forecast.mean.shape != (1, 4, len(PHYSICS_FIELDS)) or not torch.isfinite(forecast.mean).all()
            or not torch.isfinite(forecast.std).all() or not (forecast.std > 0).all()
            or not torch.isfinite(tactic.subgoal).all()):
        raise RuntimeError('The SAIL-JEPA smoke forecast returned invalid values')
    return dict(ok=True, fixture='synthetic, randomly initialized model', fossen_substeps=len(trace),
                latent_shape=list(latent.shape), physics_shape=list(forecast.mean.shape),
                tactical_subgoal_shape=list(tactic.subgoal.shape))
