"""Retry a failed learned physical prediction with the nominal model.

Only the existing empty feasible-grid exception triggers this recovery.
Successful calls retain exactly their command, rollout and learner state.
"""
from time import perf_counter
from .prediction_trust import prediction_model


def choose_with_recovery(controller, nominal, *args, hybrid=False, **kwargs):
    began=perf_counter()
    try:
        result=controller.choose(*args,**kwargs)
    except RuntimeError as error:
        if not hybrid or str(error)!='No finite feasible grid command':
            raise
        failed_seconds=perf_counter()-began
        with prediction_model(controller,nominal,use_nominal=True):
            result=controller.choose(*args,**kwargs)
        controller.last_diagnostics.update(
            nominal_feasibility_recovery=True,
            failed_prediction_seconds=failed_seconds,
            prediction_failure=str(error),
            seconds=controller.last_diagnostics['seconds']+failed_seconds)
    return result
