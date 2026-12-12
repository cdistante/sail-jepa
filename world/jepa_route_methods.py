"""Task-anchored compact maritime adaptations; original architectures retained.

The supervised physical readout and multistep training are disclosed maritime
extensions, not claims about the original papers' training recipes.
"""
import math
import torch
from world.jepa_methods import MODELS, mlp


def build_model(arm):
    model = MODELS[arm]()
    model.physical_readout = mlp(24, 8)
    return model


def physical_targets(states):
    return torch.cat((states[..., :2]/32., states[..., 5:6].sin(),
                      states[..., 5:6].cos(), states[..., 6:8],
                      states[..., 11:12]*10., states[..., 13:14]/math.radians(15)), -1)
