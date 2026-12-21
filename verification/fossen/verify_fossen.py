"""Numerical checks of the nominal six-DOF model used in the sailing benchmark.

Run from the root of the SAIL-JEPA paper release. See the accompanying notes.
"""
from pathlib import Path
import sys
import argparse
import json
from dataclasses import asdict, replace
from math import cos, radians, log, pi, sqrt
import numpy as np
from scipy.optimize import least_squares

if (Path.cwd() / 'world' / 'fossen_6dof.py').is_file():
    sys.path.insert(0, str(Path.cwd()))
from scripts.train_greybox_demo import demo_plant_parameters
from world import BoatAction, Wind, Wave, Current, WorldObservation, Seabed
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world._geo import METRES_PER_DEGREE_LATITUDE
from config import SAILDRONE_GEOMETRY_AND_HYDROSTATICS as HULL

PARAMS = demo_plant_parameters()
DT = PARAMS.max_integration_step
assert DT == 0.05
STEPS = [DT / 2**k for k in range(5)]


def initial(heading=0., speed=0., **kw):
    return BoatState6DOF(40., 18., heading % 360, speed, surge_speed=speed, **kw)


def environment(state, speed, *, waves=False):
    return WorldObservation(np.datetime64('2026-01-01'), state, Wind(0., -speed, speed, 0.),
                            Wave(1., 55., 6.) if waves else None,
                            Current(.12, 0., .12, 90., 0.) if waves else None,
                            Seabed(-40., 40., False), None, None, ())


def model(step):
    return Fossen6DOFSaildroneDynamics(replace(PARAMS, max_integration_step=step))


def steady(wind, angle):
    """Solve the unrestricted six-axis balance at a fixed heading and flap setting."""
    f = model(DT)
    sign = np.sign(angle)
    flap = float(sign * 15)
    obs = environment(initial(angle), wind)

    def inputs(x):
        u, v, w, phi, theta, z, delta = x
        return (BoatState6DOF(40., 18., angle % 360, sqrt(u*u+v*v+w*w), surge_speed=u,
                              sway_speed=v, heave_speed=w, heel=phi, pitch=theta,
                              heave_m=z, flap=flap, rudder=delta), BoatAction(delta,flap))

    def residual(x):
        now, action = inputs(x)
        after = f.step(now, action, obs, DT)
        return np.array([after.surge_speed-now.surge_speed, after.sway_speed-now.sway_speed,
                         after.heave_speed-now.heave_speed, after.roll_rate,
                         after.pitch_rate, after.yaw_rate, after.heave_m-now.heave_m]) / DT

    limits = np.array([3., 1., 1., 30., 20., .2, 15.])
    lower = -limits
    lower[0] = .05
    x0 = [.10*wind, 0., 0., 0., 0., 0., 0.]
    sol = least_squares(residual, x0, bounds=(lower,limits), x_scale='jac',
                        gtol=1e-13, xtol=1e-13, ftol=1e-13, max_nfev=300)
    err = np.abs(sol.fun).max()
    state, action = inputs(sol.x)
    result = dict(wind_mps=wind, signed_heading_deg=angle, flap_deg=flap, rudder_deg=action.rudder,
                  max_abs_residual=float(err), valid=bool(sol.success and err<1e-8))
    if result['valid']:
        end = f.step(state,action,obs,180.)
        result.update(speed_mps=float(end.speed), heel_deg=float(state.heel),
                      pitch_deg=float(state.pitch), heave_m=float(state.heave_m),
                      u_mps=float(state.surge_speed), v_mps=float(state.sway_speed),
                      w_mps=float(state.heave_speed),
                      final_heading_drift_deg=abs((end.heading-angle+180)%360-180),
                      speed_change_mps=float(abs(end.speed-state.speed)))
    return result


def decay(step):
    f = model(step)
    x = initial(heel=2.)
    obs = environment(x,0.)
    states = (x,)+f.step_trace(x,BoatAction(0.,0.),obs,10.)
    t = np.arange(len(states))*step
    roll = np.array([s.heel for s in states])
    crossings = np.flatnonzero((roll[:-1]>0)&(roll[1:]<=0))
    times = t[crossings] + step*roll[crossings]/(roll[crossings]-roll[crossings+1])
    period = float(np.diff(times).mean())
    # Log decrement from successive absolute roll rates at descending zero crossings.
    rates = np.abs(np.interp(times,t,[s.roll_rate for s in states]))
    decrement = np.log(rates[:-1]/rates[1:]).mean()
    zeta = float(decrement/np.sqrt((2*pi)**2+decrement**2))
    skip = round(DT/step)
    return dict(step_s=step, period_s=period, estimated_damping_ratio=zeta,
                downcrossings_s=list(times), roll_deg_every_50ms=roll[::skip].tolist())


COMMANDS = [(0.,10.),(4.,15.),(-2.,10.),(-5.,5.)]


def forced(step,phase):
    f = model(step)
    x = replace(initial(90.,.8,flap=10.,wave_phase_rad=phase),speed=.92)
    obs = environment(x,7.,waves=True)
    data = []
    for command in COMMANDS:
        segment = f.step_trace(x,BoatAction(*command),obs,5.)
        skip = round(DT/step)
        for s in segment[skip-1::skip]:
            data.append([(s.latitude-40.)*METRES_PER_DEGREE_LATITUDE,
                         (s.longitude-18.)*METRES_PER_DEGREE_LATITUDE*cos(radians(40.)),
                         s.heave_m,s.heel,s.pitch,s.heading])
        x = segment[-1]
    result = np.asarray(data)
    assert result.shape==(400,6) and np.isfinite(result).all()
    return result


def error(x,ref):
    diff = x-ref
    diff[:,:,5]=(diff[:,:,5]+180.)%360.-180.
    labels=['horizontal_m','heave_m','roll_deg','pitch_deg','yaw_deg']
    errors = [np.linalg.norm(diff[:,:,:2],axis=2)] + [np.abs(diff[:,:,k]) for k in range(2,6)]
    return dict(rms={k:float(np.sqrt(np.mean(e**2))) for k,e in zip(labels,errors)},
                maximum={k:float(np.max(e)) for k,e in zip(labels,errors)})


def verify():
    P = PARAMS
    I = P.effective_inertia[3]
    K = P.roll_stiffness
    z = P.roll_damping_ratio
    T0 = 2*pi*sqrt(I/K)
    Td = T0/sqrt(1-z*z)
    geom = {k:float(v) for k,v in HULL.items()
            if k in ['draft_total_m','length_waterline_m','hull_length_overall_m','GM_nominal_m']}
    print('Evaluating exact forces and moments for 66 stationary sailing trials',flush=True)
    polar = [steady(w,angle) for w in (4,7,10)
             for a in range(50,151,10) for angle in (a,-a)]
    assert len(polar)==66 and all(v['valid'] for v in polar)
    symmetry = max(abs(a['speed_mps']-b['speed_mps']) for a,b in zip(polar[::2],polar[1::2]))
    drift = max(v['final_heading_drift_deg'] for v in polar)
    speed_change = max(v['speed_change_mps'] for v in polar)
    assert symmetry<1e-6 and drift<1e-5 and speed_change<1e-6
    roll = [decay(step) for step in STEPS]
    assert all(len(v['downcrossings_s'])==4 for v in roll)
    f = [np.stack([forced(step,i*pi/2) for i in range(4)]) for step in STEPS]
    errors = [dict(step_s=step,**error(x,f[-1])) for step,x in zip(STEPS[:-1],f[:-1])]
    successive = [error(x,y)['rms'] for x,y in zip(f,f[1:])]
    order = [{k:log(a[k]/b[k],2) for k in a} for a,b in zip(successive,successive[1:])]
    assert all(a['rms'][k]>b['rms'][k] for a,b in zip(errors,errors[1:]) for k in a['rms'])
    assert all(abs(a['period_s']-Td)>abs(b['period_s']-Td) for a,b in zip(roll,roll[1:]))
    return dict(scope='Nominal executed Fossen plant. Internal checks only. All forcing is synthetic.',
        parameters=dict(mass_kg=P.mass,wing_area_m2=P.wing_sail_area,geometry=geom,
                        nominal_parameters=asdict(P),
                        effective_roll_inertia_kg_m2=I,roll_stiffness_Nm_per_rad=K,
                        roll_damping_Nm_s_per_rad=2*z*sqrt(I*K),roll_damping_ratio=z),
        polar=dict(wind_from_deg=0,flap_abs_deg=15,heading_grid_abs_deg=list(range(50,151,10)),duration_s=180,
                   max_mirror_speed_error_mps=symmetry,max_final_heading_drift_deg=drift,
                   max_speed_change_mps=speed_change,rows=polar),
        roll_decay=dict(initial_heel_deg=2.,duration_s=10.,undamped_period_s=T0,linear_damped_period_s=Td,rows=roll),
        refinement=dict(wind_from_deg=0,wind_mps=7.,depth_m=40.,current_east_mps=.12,
                        significant_wave_height_m=1.,wave_from_deg=55.,peak_period_s=6.,
                        initial_heading_deg=90.,initial_surge_mps=.8,command_duration_s=5.,
                        commands_rudder_flap_deg=COMMANDS,initial_phase_rad=[i*pi/2 for i in range(4)],
                        reference_step_s=STEPS[-1],time_grid_s=DT,samples_per_phase=400,
                        errors_against_reference=errors,successive_rms=successive,
                        observed_orders=order,
                        reference_terminal_N_E_z_roll_pitch_yaw=f[-1][:,-1,:].tolist()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='Destination JSON file')
    opts=parser.parse_args()
    checks=verify()
    opts.output.write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Numerical checks passed. Results saved to',opts.output)
