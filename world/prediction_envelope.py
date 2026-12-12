"""Conservative sea-state envelope for the frozen synthetic KAN residual.

The seven-degree distillation extrapolates wave-height edges outside training.
Keep actual wave forcing unchanged and select nominal prediction above the
declared 1.2 m training limit. This does not certify other extrapolations.
"""
TRAINING_MAX_WAVE_HEIGHT_M=1.2


def nominal_sea_state_recovery(hybrid, wave_height):
    return bool(hybrid and wave_height>TRAINING_MAX_WAVE_HEIGHT_M)
