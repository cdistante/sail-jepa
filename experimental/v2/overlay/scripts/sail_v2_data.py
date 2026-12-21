"""Public observation and phase-blind prediction boundary for SAIL-JEPA v2."""
from dataclasses import replace
from functools import lru_cache
import numpy as np
from scripts.collect_sail_ranking import eq3
from world._geo import normalise_time
from world.casadi_6dof import state_vector, forcing_vector
from world.sail_jepa_nmpc_final import make_final_kernel
from world.sail_jepa_data import _sensor_rows, _center_history, physics_features
from world.world import WorldObservation


def latest_epoch(field, when):
    when=normalise_time(when)
    seconds=float((when-field.epoch)/np.timedelta64(1,'s'))
    t=field.interpolator.grid[0]
    idx=int(np.searchsorted(t,seconds,side='right'))-1
    if idx<0 or seconds>t[-1]:
        raise ValueError('Observation time outside archive')
    selected=field.epoch+np.timedelta64(int(t[idx]),'s')
    if selected>when: raise ValueError('Future field')
    return selected


def latest_valid_observation(world,boat,when):
    """Zero-order hold each product at its own latest known *valid* time.

    No assumption is made that historical fields were issued in time. Native
    marine products lack the issue dates needed to test that stronger condition.
    """
    when=normalise_time(when)
    loc=boat.latitude,boat.longitude
    public=replace(boat,wave_phase_rad=0.,heave_m=0.,heave_speed=0.)
    return WorldObservation(when,public,
        world.weather.sample(*loc,latest_epoch(world.weather.field,when)),
        world.waves.sample(*loc,latest_epoch(world.waves._field,when)),
        world.currents.sample(*loc,latest_epoch(world.currents._field,when)),
        world.bathymetry.sample(*loc),None,None,())


def measured_vector(boat,origin):
    """Idealized GNSS, AHRS, rate and velocity proxies; no phase or vertical state."""
    x=state_vector(boat,origin)
    x[[2,8,12]]=0.
    return x


def telemetry_history(boats,measurements,origin,anchor=None):
    """Low-rate 75 s input. Wind enters only through apparent speed and angle.

    This simulator proxy assumes ideal STW and GPS/heading/gyro channels at
    5 s cadence. The separate 10 Hz IMU includes a delay and sensor noise.
    """
    if len(boats)!=16 or len(measurements)!=16: raise ValueError('Expected 16 observations')
    x=np.array([measured_vector(b,origin) for b in boats])
    rows,_=_sensor_rows(x,np.array([[o.wind.v,o.wind.u] for o in measurements]),
        np.array([[o.current.v,o.current.u] for o in measurements]),
        np.array([o.seabed.depth for o in measurements]),np.arange(16)*5.,
        np.array([b.rudder for b in boats]))
    return _center_history(rows,x[-1,:2] if anchor is None else anchor,16)


def causal_packet(builder,boats,measurements,origin,when):
    """Same inputs in the pilot and a runtime loop, without a future GRIB lookup."""
    when=normalise_time(when)
    times=np.array([normalise_time(m.time) for m in measurements])
    if len(times)!=16 or times[-1]>when or not np.all(np.diff(times)==np.timedelta64(5,'s')):
        raise ValueError('History must be a complete causal 75 s window')
    last=boats[-1]
    # The v1 context samples each 2-D field at its last native epoch <= t.
    maps=builder.context(last.latitude,last.longitude,when,np.zeros(2))
    return dict(telemetry=telemetry_history(boats,measurements,origin),
                weather=maps['weather'],bathymetry=maps['bathymetry'])


@lru_cache(maxsize=1)
def _reference():
    return make_final_kernel()


def phase_blind_nominal(measured,origin,forecast,commands,previous,direction,anchor=None):
    """Use the calibrated, compiled NMPC screening model. No truth-plant parameters.

    A held command [A,2] uses exactly the NMPC graph. A realized, nonconstant
    command sequence [A,4,2] is propagated one stage at a time for delayed
    adaptation. Its diagnostic score uses the same Eq. 3 on the realized path
    and the first control penalty, not for online candidate selection.
    Input actions and measured angles are in radians. Outputs are physics_features
    [A,4,13] and scores [A]. The forecast must be the public latest_valid_observation.
    """
    x=np.asarray(measured,dtype=float).copy()
    if x.shape!=(14,): raise ValueError('Expected 14-state measurement vector')
    x[[2,8,12]]=0.
    u=np.asarray(commands,dtype=float)
    if u.ndim not in (2,3) or u.shape[1:] not in ((2,),(4,2)) or not len(u) or not np.isfinite(u).all():
        raise ValueError('Expected [A,2] or [A,4,2] candidates')
    anchor=x[:2] if anchor is None else np.asarray(anchor,dtype=float)
    direction=np.asarray(direction,dtype=float)
    if not np.isclose(np.linalg.norm(direction),1.,atol=1.e-6):raise ValueError('Unit NE direction required')
    model=_reference()
    forcing=forcing_vector(forecast,model.parameters,origin[0])
    forcing[4:10]=0. # No oscillatory components. Retain the measured bulk-wave drag.
    previous=np.asarray(previous,dtype=float)
    params,_,_=model.pack_parameters(x,forcing,anchor,direction,previous)
    if u.ndim==2:
        paths,costs,valid,_=model.screen_commands(u,params,path_safe=None)
        if not valid.all():raise ValueError('Rejected nominal candidate')
        stages=paths[:,:,1:].transpose(0,2,1)
    else:
        all_paths=[];all_costs=[]
        for seq in u:
            trail=[x]
            for k,cmd in enumerate(seq):
                pars,_,_=model.pack_parameters(trail[-1],forcing,anchor,direction,previous if not k else seq[k-1])
                predicted,_=model.rollout(cmd,pars)
                trail.append(np.asarray(predicted)[:,1].copy())
            all_paths.append(np.array(trail[1:]))
            all_costs.append(eq3(np.array(trail),seq[0],previous,anchor,direction))
        stages=np.stack(all_paths);costs=np.array(all_costs)
    return physics_features(stages,x[:2]),costs.astype(np.float32)
