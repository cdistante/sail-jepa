"""Frozen grey-box KAN prediction with the existing JEPA command ranker.

The original AdaJEPA implementation remains unchanged for reproducibility of
the previous experiment. Only its physical solver and rollout are replaced;
the learned residual is consequently present in both NMPC and grid candidates.
"""
from .adajepa_shooting import AdaJEPAShootingNMPC
from .exact_shooting import ExactShootingNMPC


class KANAdaJEPAShootingNMPC(AdaJEPAShootingNMPC):
    def __init__(self, directory, checkpoint, **kwargs):
        super().__init__(directory, checkpoint, **kwargs)
        # This constructor initializes physical fields only. Loading twice is
        # confined to startup and preserves the frozen ranker without copying it.
        ExactShootingNMPC.__init__(self, directory, hybrid=True)


def learning_state(controller):
    """State at a completed transition; the next choose() replaces its context."""
    if not isinstance(controller, AdaJEPAShootingNMPC):
        return None
    return dict(model=controller.model.state_dict(), initial_hash=controller.initial_hash,
                buffer=list(controller.adapter._buffer) if controller.adapter else None)


def restore_learning_state(controller, saved):
    if saved is None:
        if isinstance(controller, AdaJEPAShootingNMPC):
            raise ValueError('Missing JEPA state in an episode checkpoint')
        return
    if saved['initial_hash'] != controller.initial_hash:
        raise ValueError('The pretrained JEPA checkpoint changed')
    controller.model.load_state_dict(saved['model'])
    controller.model.eval()
    if controller.adapter:
        if saved['buffer'] is None:
            raise ValueError('Missing online replay buffer')
        controller.adapter._buffer.clear()
        controller.adapter._buffer.extend(saved['buffer'])
    elif saved['buffer'] is not None:
        raise ValueError('An adaptive checkpoint cannot resume a frozen controller')
    # AdaJEPAAdapter constructs a fresh Adam optimizer inside each adapt().
    # There is no cross-transition optimizer state to restore in this version.
