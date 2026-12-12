"""One-layer edge-spline KAN for Fossen body-force and moment residuals."""

from __future__ import annotations

from math import cos, radians, sin
from pathlib import Path
from typing import Sequence, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .waves import Wave

FEATURE_NAMES = (
    'surge_mps', 'sway_mps', 'heave_speed_mps',
    'roll_rate_radps', 'pitch_rate_radps', 'yaw_rate_radps',
    'heave_down_m', 'roll_rad', 'pitch_rad', 'rudder_rad', 'flap_rad',
    'apparent_wind_x_mps', 'apparent_wind_y_mps', 'apparent_wind_z_mps',
    'wave_height_m', 'wave_period_s', 'wave_from_relative_sin', 'wave_from_relative_cos',
)
LOAD_NAMES = ('residual_fx_n', 'residual_fy_n', 'residual_fz_n',
              'residual_mx_nm', 'residual_my_nm', 'residual_mz_nm')
CHECKPOINT_FORMAT = 'maritime_world.fossen.additive_cubic_kan.v1'


def residual_features(velocity: Sequence[float], angular: Sequence[float], heave: float,
                      roll: float, pitch: float, yaw: float, rudder: float, flap: float,
                      wind_in_body: Sequence[float], wave: Wave | None) -> tuple[float, ...]:
    """Use body-forward/starboard/down axes at the CG. All angles are radians.

    Velocity is water relative. The wind vector passed by the plant is wind
    minus current rotated to body axes, before subtracting vessel velocity.
    Wave.from is clockwise from geographic north and measured in degrees.
    """
    apparent = tuple(w - v for w, v in zip(wind_in_body, velocity, strict=True))
    if wave is None or wave.height <= 0.0:
        sea = (0.0, 0.0, 0.0, 0.0)
    else:
        relative = radians(wave.direction) - yaw
        sea = (wave.height, wave.peak_period, sin(relative), cos(relative))
    return (*velocity, *angular, heave, roll, pitch, rudder, flap, *apparent, *sea)


def _basis(features: np.ndarray, lower: np.ndarray, upper: np.ndarray, intervals: int):
    span = upper - lower
    # Features constant throughout training have a fixed value at deployment.
    scaled = np.divide(np.clip(features, lower, upper) - lower, span,
                       out=np.zeros_like(features), where=span != 0) * intervals
    index = np.minimum(scaled.astype(np.intp), intervals - 1)
    f = scaled - index
    f2, f3 = f * f, f * f * f
    weights = np.stack(((1 - f) ** 3, 4 - 6 * f2 + 3 * f3,
                        1 + 3 * f + 3 * f2 - 3 * f3, f3), axis=-1) / 6
    return index[..., None] + np.arange(4), weights


def training_design(features: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                    intervals: int) -> np.ndarray:
    """Dense training matrix for a batch. Column zero is the output bias."""
    indices, weights = _basis(features, lower, upper, intervals)
    edges = len(FEATURE_NAMES)
    design = np.zeros((len(features), 1 + edges * (intervals + 3)))
    design[:, 0] = 1.0
    columns = 1 + indices + np.arange(edges)[None, :, None] * (intervals + 3)
    design[np.arange(len(features))[:, None, None], columns] = weights
    return design


class SplineKANResidual:
    """Six independently bounded outputs with a cubic spline on each input-output edge."""

    def __init__(self, lower, upper, limits, coefficients, bias):
        arrays = [np.array(x, dtype=np.float64, copy=True)
                  for x in (lower, upper, limits, coefficients, bias)]
        self.lower, self.upper, self.limits, self.coefficients, self.bias = arrays
        edges, outputs = len(FEATURE_NAMES), len(LOAD_NAMES)
        if self.lower.shape != (edges,) or self.upper.shape != (edges,):
            raise ValueError('Expected one training-range pair per KAN feature')
        if self.bias.shape != (outputs,) or self.limits.shape != (outputs,):
            raise ValueError('Expected one bias and positive load limit per KAN output')
        if (self.coefficients.ndim != 3 or self.coefficients.shape[0] != edges
                or self.coefficients.shape[2] != outputs or self.coefficients.shape[1] < 4):
            raise ValueError('Expected cubic spline coefficients [features, intervals + 3, loads]')
        if not all(np.isfinite(array).all() for array in arrays):
            raise ValueError('KAN checkpoint contains nonfinite values')
        if np.any(self.upper < self.lower) or np.any(self.limits <= 0):
            raise ValueError('Invalid feature range or load limit in KAN checkpoint')
        self.intervals = self.coefficients.shape[1] - 3
        self._edge_ids = np.arange(edges)[:, None]
        for array in arrays:
            array.setflags(write=False)

    def predict(self, features) -> np.ndarray:
        """Evaluate one [18] vector or a [batch, 18] array using CPU NumPy."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim not in {1, 2} or x.shape[-1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
            raise ValueError('Expected finite KAN feature vectors in FEATURE_NAMES order')
        indices, weights = _basis(x, self.lower, self.upper, self.intervals)
        values = self.coefficients[self._edge_ids, indices]
        raw = self.bias + (values * weights[..., None]).sum(axis=(-3, -2))
        return self.limits * np.tanh(raw)

    def save(self, path: str | Path) -> None:
        with Path(path).open('wb') as stream:
            np.savez_compressed(stream, format=CHECKPOINT_FORMAT, features=FEATURE_NAMES,
                                loads=LOAD_NAMES, lower=self.lower, upper=self.upper,
                                limits=self.limits, coefficients=self.coefficients, bias=self.bias)

    @classmethod
    def load(cls, path: str | Path) -> SplineKANResidual:
        """Load a portable array-only checkpoint. Pickled objects are disabled."""
        with np.load(path, allow_pickle=False) as data:
            if (not {'format', 'features', 'loads', 'lower', 'upper', 'limits', 'coefficients', 'bias'}
                    <= set(data.files)):
                raise ValueError('Incomplete six-DOF KAN checkpoint')
            if (data['format'].tolist() != CHECKPOINT_FORMAT or data['features'].tolist() != list(FEATURE_NAMES)
                    or data['loads'].tolist() != list(LOAD_NAMES)):
                raise ValueError('Incompatible KAN checkpoint format, feature order, or load order')
            return cls(*(data[name] for name in ('lower', 'upper', 'limits', 'coefficients', 'bias')))
