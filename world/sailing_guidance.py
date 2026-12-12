"""Stateful open-water waypoint guidance shared by all predictive controllers.

This is an engineered navigation policy, not a learned KAN control policy.
It supplies feasible sailing references; the predictive controller retains
authority over rudder and flap. Bearings use North-East coordinates/radians.
"""
from dataclasses import dataclass
import math
import numpy as np


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class SailingGuidance:
    close_hauled_deg: float = 75.
    tack_heading_deg: float = 50.
    minimum_heading_angle_deg: float = 45.
    corridor_m: float = 250.
    minimum_tack_seconds: float = 90.
    tack: int = 0
    last_switch: float = -1.e9
    leg: int = -1
    leeway: float = 0.
    previous_position: list | None = None
    previous_time: float | None = None
    switches: int = 0

    def __post_init__(self):
        angles = (self.close_hauled_deg, self.tack_heading_deg, self.minimum_heading_angle_deg)
        if not all(math.isfinite(a) and 0 < a < 90 for a in angles):
            raise ValueError('Sailing angles must be finite and between 0 and 90 degrees')
        if self.minimum_heading_angle_deg > self.tack_heading_deg:
            raise ValueError('The tack heading must be outside the heading no-go cone')
        if not all(math.isfinite(a) and a > 0 for a in (self.corridor_m, self.minimum_tack_seconds)):
            raise ValueError('The corridor and tack dwell must be finite and positive')

    def reference(self, state, start, target, wind_from, elapsed, leg):
        state, start, target = map(np.asarray, (state, start, target))
        if (state.shape != (14,) or start.shape != (2,) or target.shape != (2,)
                or not np.isfinite(np.r_[state, start, target, wind_from, elapsed]).all()):
            raise ValueError('Invalid sailing guidance state, waypoint, wind or time')
        position, yaw = state[:2], float(state[5])
        delta = target-position
        distance = float(np.linalg.norm(delta))
        bearing = math.atan2(delta[1], delta[0])
        if self.previous_position is not None and elapsed > self.previous_time:
            velocity = (position-np.array(self.previous_position))/(elapsed-self.previous_time)
            if np.linalg.norm(velocity) > .15:
                drift = np.clip(wrap(math.atan2(velocity[1], velocity[0])-yaw),
                                -math.radians(30), math.radians(30))
                self.leeway += .15 * wrap(drift-self.leeway)
        self.previous_position, self.previous_time = position.tolist(), elapsed
        direction = target-start
        direction = direction/max(float(np.linalg.norm(direction)), 1.e-9)
        cross = float(direction[0]*(position[1]-start[1])-direction[1]*(position[0]-start[0]))
        angle = math.radians(self.close_hauled_deg)
        beta = wrap(bearing-wind_from)
        if self.leg != leg:
            self.leg = leg
            initial_side = beta if abs(beta) > math.radians(10) else wrap(yaw-wind_from)
            self.tack = 1 if initial_side >= 0 else -1
            self.last_switch = elapsed
        mode = 'direct'
        course = bearing
        if abs(beta) < angle:
            mode = 'tacking'
            candidate = wind_from+self.tack*angle
            outward = direction[0]*math.sin(candidate)-direction[1]*math.cos(candidate)
            width = min(self.corridor_m, max(50., distance*.4))
            corridor_switch = abs(cross) > width and cross*outward > 0
            layline_switch = self.tack*beta < -(angle-math.radians(8))
            if elapsed-self.last_switch >= self.minimum_tack_seconds and (corridor_switch or layline_switch):
                self.tack *= -1
                self.last_switch = elapsed
                self.switches += 1
            course = wind_from+self.tack*angle
        heading = (wind_from+self.tack*math.radians(self.tack_heading_deg)
                   if mode == 'tacking' else course-self.leeway)
        minimum = math.radians(self.minimum_heading_angle_deg)
        if abs(wrap(heading-wind_from)) < minimum:
            sign = 1 if wrap(course-wind_from) >= 0 else -1
            heading = wind_from+sign*minimum
        reference = np.array([math.cos(heading), math.sin(heading)])
        diagnostic = dict(mode=mode, desired_heading_deg=math.degrees(heading)%360,
                          desired_course_deg=math.degrees(course)%360,
                          wind_from_deg=math.degrees(wind_from)%360,
                          target_wind_angle_deg=math.degrees(beta), tack=self.tack,
                          tack_switches=self.switches, leeway_deg=math.degrees(self.leeway),
                          signed_cross_track_m=cross)
        return position.copy(), reference, diagnostic


def sailing_distance(position, target, wind_from, layline_deg=75.):
    """Length of a direct leg or two ideal layline legs, in metres.

    Freeze wind_from at leg activation when using this as a progress watchdog:
    weather oscillation must not be mistaken for vessel progress. This allows
    a productive upwind tack to temporarily increase Euclidean goal distance.
    """
    delta = np.asarray(target)-np.asarray(position)
    windward = delta @ np.array([math.cos(wind_from), math.sin(wind_from)])
    return max(float(np.linalg.norm(delta)), float(windward/math.cos(math.radians(layline_deg))))
