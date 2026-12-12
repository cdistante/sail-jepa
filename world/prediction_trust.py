"""Logged nominal-model recovery for an unvalidated weak-wind coastal regime.

The frozen KAN was trained with ambient wind speeds in [3,12] m/s. Its
prediction graph is retained outside coastal recovery. This context changes
prediction only; the optimizer, actuator constraints, plant and learner remain.
"""
from contextlib import contextmanager


def nominal_coastal_recovery(hybrid, coastal_active, wind_speed):
    return bool(hybrid and coastal_active and wind_speed < 3.)


@contextmanager
def prediction_model(controller, nominal, *, use_nominal):
    names=('solver','rollout','grid_rollout')
    original=tuple(getattr(controller,name) for name in names)
    if use_nominal:
        for name in names:setattr(controller,name,getattr(nominal,name))
    try:
        yield
    finally:
        for name,value in zip(names,original):setattr(controller,name,value)
