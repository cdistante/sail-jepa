"""Causal constant-velocity AIS predictions with explicit report-age envelopes.

Only received targets are accepted. Offline encounter truth is not used here.
The uncertainty growth is an experimental bound, not a calibrated probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin

from ._geo import local_east_north_metres


class NoSafeAISAction(RuntimeError):
    """No evaluated command cleared the predicted AIS envelopes."""


@dataclass(frozen=True)
class TimedAISTrack:
    east: float
    north: float
    east_rate: float
    north_rate: float
    radius: float
    uncertainty_rate: float

    @classmethod
    def from_report(cls, target, grid, safety_radius=25., uncertainty_rate=.2):
        age = float(getattr(target, 'report_age_seconds', 0.))
        speed = 0. if target.speed is None else float(target.speed)
        course = 0. if target.course is None else float(target.course)
        length, beam = float(target.length_metres or 0.), float(target.beam_metres or 0.)
        if (not all(isfinite(x) for x in (age, speed, course, length, beam, safety_radius, uncertainty_rate))
                or min(age, speed, length, beam, uncertainty_rate) < 0 or safety_radius <= 0):
            raise ValueError('AIS prediction needs finite nonnegative ages, speeds, sizes and uncertainty.')
        # A speed without a course cannot define a velocity. Expand the
        # envelope by that possible speed instead of inventing a northbound ship.
        unknown_rate = speed if target.course is None else 0.
        velocity = 0. if target.course is None else speed
        ve, vn = velocity*sin(radians(course)), velocity*cos(radians(course))
        east, north = local_east_north_metres(target.latitude, target.longitude,
                                             grid.origin_latitude, grid.origin_longitude)
        if not isfinite(east) or not isfinite(north):
            raise ValueError('AIS coordinates must be finite.')
        growth = uncertainty_rate + unknown_rate
        return cls(float(east)+age*ve, float(north)+age*vn, ve, vn,
                   safety_radius+.5*hypot(length, beam)+growth*age, growth)

    def clearance(self, start, end, start_s, end_s):
        """Closest approach along two simultaneous linear segments.

        The radius at the interval end bounds the growing envelope throughout
        the interval. This also catches crossings between saved endpoints.
        """
        if end_s < start_s or start_s < 0:
            raise ValueError('Prediction times must be ordered and nonnegative.')
        dt = end_s-start_s
        x = self.east+self.east_rate*start_s-start[0]
        y = self.north+self.north_rate*start_s-start[1]
        dx = self.east_rate*dt-(end[0]-start[0])
        dy = self.north_rate*dt-(end[1]-start[1])
        square = dx*dx+dy*dy
        fraction = min(1., max(0., -(x*dx+y*dy)/square)) if square else 0.
        return hypot(x+fraction*dx, y+fraction*dy)-self.radius-self.uncertainty_rate*end_s


def trajectory_clearance(grid, tracks, initial, predicted, dt):
    """Minimum received-AIS margin for a timestamped own-vessel rollout."""
    if not tracks:
        return float('inf')
    previous = tuple(float(v) for v in local_east_north_metres(initial.latitude, initial.longitude,
                       grid.origin_latitude, grid.origin_longitude))
    margin = min(t.clearance(previous, previous, 0., 0.) for t in tracks)
    for i, state in enumerate(predicted):
        point = tuple(float(v) for v in local_east_north_metres(state.latitude, state.longitude,
                      grid.origin_latitude, grid.origin_longitude))
        margin = min(margin, *(t.clearance(previous, point, i*dt, (i+1)*dt) for t in tracks))
        previous = point
    return margin
