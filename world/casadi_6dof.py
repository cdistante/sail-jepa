"""CasADi transcription of the Fossen six-DOF predictor and residual loads.

State: local north/east metres, heave, roll/pitch/yaw rad, u/v/w, p/q/r,
wave phase rad, applied flap rad. Commands: rudder/flap rad.
The original Python plant remains an independent numerical implementation.
"""
from __future__ import annotations

from math import ceil, cos, radians

import numpy as np

from ._geo import METRES_PER_DEGREE_LATITUDE as M_PER_DEG
from .fossen_6dof import Fossen6DOFSaildroneDynamics, _AiryWave


def rotation(roll, pitch, yaw):
    import casadi as ca
    sr, cr, sp, cp, sy, cy = ca.sin(roll), ca.cos(roll), ca.sin(pitch), ca.cos(pitch), ca.sin(yaw), ca.cos(yaw)
    return ca.vertcat(ca.horzcat(cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
                      ca.horzcat(sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
                      ca.horzcat(-sp, cp*sr, cp*cr))


def state_vector(state, origin):
    return np.array([(state.latitude-origin[0])*M_PER_DEG,
                     (state.longitude-origin[1])*M_PER_DEG*cos(radians(origin[0])),
                     state.heave_m, radians(state.heel), radians(state.pitch), radians(state.heading),
                     state.speed if state.surge_speed is None else state.surge_speed,
                     state.sway_speed, state.heave_speed, state.roll_rate, state.pitch_rate,
                     state.yaw_rate, state.wave_phase_rad, radians(state.flap)])


def forcing_vector(observation, parameters, origin_latitude):
    if observation.wind is None:
        raise ValueError('Wind observation is required')
    cn, ce = (observation.current.v, observation.current.u) if observation.current else (0., 0.)
    w = _AiryWave.from_observation(observation, parameters)
    sea = observation.wave
    return np.array([observation.wind.v-cn, observation.wind.u-ce, cn, ce,
                     w.amplitude, w.omega, w.wavenumber, w.north, w.east, w.pressure_at_cb,
                     sea.height if sea else 0., sea.peak_period if sea else 0.,
                     radians(sea.direction) if sea else 0., radians(origin_latitude)])


def substep_function(parameters=None, residual=None, dt=0.05):
    """Semi-implicit transition, including KAN load BEFORE inverse inertia.

    `residual` is an analytic CasADi Function, with 18 inputs and 6 loads. There
    are no Python/torch callbacks in the resulting optimization graph.
    """
    import casadi as ca
    model = Fossen6DOFSaildroneDynamics(parameters)
    p = model.parameters
    if not np.isfinite(dt) or dt <= 0 or dt > p.max_integration_step*(1+1e-12):
        raise ValueError('Use a positive substep no larger than the plant integration step')
    x, u, e = ca.SX.sym('state', 14), ca.SX.sym('command', 2), ca.SX.sym('forcing', 14)
    bound = lambda value, lo, hi: ca.fmin(ca.fmax(value, lo), hi)
    phi, theta, psi, vel, omega = x[3], x[4], x[5], x[6:9], x[9:12]
    R = rotation(phi, theta, psi)
    wb = R.T @ ca.vertcat(e[0], e[1], 0)
    air = wb-vel-ca.cross(omega, ca.DM(model._wing_arm))
    # Epsilon avoids undefined AD of sqrt at exactly zero apparent wind.
    airspeed = ca.sqrt(air[0]**2+air[1]**2+1e-16)
    lift = bound(p.lift_slope_per_radian*p.flap_effectiveness*x[13], -p.max_lift_coefficient, p.max_lift_coefficient)
    drag = p.profile_drag_coefficient+p.induced_drag_factor*lift**2
    scale = .5*p.air_density*p.wing_sail_area*airspeed
    wing = scale*ca.vertcat(drag*air[0]+lift*air[1], drag*air[1]-lift*air[0], 0)
    rudder = bound(u[0], radians(p.rudder_min), radians(p.rudder_max))
    target_flap = bound(u[1], radians(p.flap_min), radians(p.flap_max))
    local = vel+ca.cross(omega, ca.DM(model._rudder_arm))
    speed2 = local[0]**2+local[1]**2
    flow_sign = ca.if_else(local[0] >= 0, 1., -1.)
    inflow = ca.atan2(flow_sign*local[1], ca.fmax(ca.fabs(local[0]), .05))
    lift_r = bound(p.rudder_lift_slope*(rudder-inflow), -p.rudder_max_lift_coefficient, p.rudder_max_lift_coefficient)
    drag_r = p.rudder_profile_drag_coefficient+p.rudder_induced_drag_factor*lift_r**2
    speed_r = ca.sqrt(ca.fmax(speed2, .05**2))
    c_r, s_r = local[0]/speed_r, local[1]/speed_r
    steering = ca.if_else(speed2 < .05**2, ca.DM.zeros(3),
                          .5*p.water_density*p.rudder_area*speed2*
                          ca.vertcat(-drag_r*c_r-lift_r*s_r, -drag_r*s_r+lift_r*c_r, 0))
    surface = -e[4]*ca.cos(x[12])
    slope = e[4]*e[6]*ca.sin(x[12])
    ns, es = e[7]*slope, e[8]*slope
    body_slope = R.T @ ca.vertcat(ns, es, 0)
    restoring = R.T @ ca.vertcat(model._wave_pressure*e[9]*ns, model._wave_pressure*e[9]*es,
                                 -p.heave_stiffness*(x[2]-surface))
    sr, cr, sp, cp = ca.sin(phi), ca.cos(phi), ca.sin(theta), ca.cos(theta)
    roll_load = -p.roll_stiffness*sr+model._wave_moment_roll*ca.atan(body_slope[1])
    pitch_load = -p.pitch_stiffness*sp-model._wave_moment_pitch*ca.atan(body_slope[0])
    restoring_m = ca.vertcat(roll_load, sr*sp/cp*roll_load+cr*pitch_load, cr*sp/cp*roll_load-sr*pitch_load)
    speed = ca.fabs(vel[0])
    table = p.surge_resistance_table
    if table:
        resistance = table[-1][1]*(speed/table[-1][0])**2
        for (lo, rlo), (hi, rhi) in reversed(list(zip(table[:-1], table[1:]))):
            resistance = ca.if_else(speed <= hi, rlo+(speed-lo)*(rhi-rlo)/(hi-lo), resistance)
        resistance = ca.if_else(speed <= table[0][0], table[0][1]*vel[0]/table[0][0],
                                ca.sign(vel[0])*resistance)
    else:
        resistance = (p.linear_surge_damping+p.quadratic_surge_damping*speed)*vel[0]
    wave_drag = 1+p.wave_damping_per_metre*e[10]
    damping = ca.vertcat(wave_drag*resistance,
                         wave_drag*(p.linear_sway_damping+p.quadratic_sway_damping*ca.fabs(vel[1]))*vel[1],
                         model._heave_damping*vel[2])
    damping_m = ca.vertcat(model._roll_damping*omega[0], model._pitch_damping*omega[1],
                           wave_drag*(p.linear_yaw_damping+p.quadratic_yaw_damping*ca.fabs(omega[2]))*omega[2])
    mass = ca.DM(p.effective_inertia)
    momentum = mass[:3]*vel
    force = wing+steering+restoring-ca.cross(omega, momentum)-damping
    moment = (ca.cross(ca.DM(model._wing_arm), wing)+ca.cross(ca.DM(model._rudder_arm), steering)+restoring_m
              -ca.cross(omega, mass[3:]*omega)-ca.cross(vel, momentum)-damping_m)
    relative = e[12]-psi
    sea = ca.if_else(e[10] > 0, ca.vertcat(e[10], e[11], ca.sin(relative), ca.cos(relative)), ca.DM.zeros(4))
    features = ca.vertcat(vel, omega, x[2], phi, theta, rudder, x[13], wb-vel, sea)
    loads = ca.vertcat(force, moment)
    if residual is not None:
        loads += residual(features)
    nu_next = ca.vertcat(vel, omega)+dt*loads/mass
    vn, wn = nu_next[:3], nu_next[3:]
    yaw_speed = (sr*wn[1]+cr*wn[2])/cp
    angles = ca.vertcat(phi, theta, psi)+dt*ca.vertcat(wn[0]+sp*yaw_speed, cr*wn[1]-sr*wn[2], yaw_speed)
    ned = rotation(*[angles[i] for i in range(3)]) @ vn
    # Same latitude-dependent longitude update as the Python plant, in a
    # local chart. Angle/phase unwrapping preserves smooth predictions.
    lat = e[13]+x[0]/M_PER_DEG*np.pi/180
    north = x[0]+dt*(ned[0]+e[2])
    east = x[1]+dt*(ned[1]+e[3])*ca.cos(e[13])/ca.cos(lat)
    phase = x[12]+dt*(e[6]*(ned[0]*e[7]+ned[1]*e[8])-e[5])
    flap = x[13]+bound(target_flap-x[13], -radians(p.flap_rate)*dt, radians(p.flap_rate)*dt)
    xn = ca.vertcat(north, east, x[2]+dt*ned[2], angles, nu_next, phase, flap)
    return ca.Function('fossen_substep', [x, u, e], [xn]), ca.Function('residual_features', [x, u, e], [features])


def transition_function(parameters=None, residual=None, duration=5.):
    import casadi as ca
    from .fossen_6dof import Fossen6DOFParameters
    p = parameters or Fossen6DOFParameters()
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('Duration must be finite and positive')
    n = max(1, ceil(duration/p.max_integration_step-1e-12))
    step, _ = substep_function(p, residual, duration/n)
    x, u, e = ca.MX.sym('state', 14), ca.MX.sym('command', 2), ca.MX.sym('forcing', 14)
    series = step.mapaccum(n)(x, ca.repmat(u, 1, n), ca.repmat(e, 1, n))
    return ca.Function('fossen_transition', [x, u, e], [series[:, -1]])
