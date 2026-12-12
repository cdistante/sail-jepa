"""Current- and wave-aware waypoint guidance using a nominal six-DOF polar.

Virtual heading trials are planning computations only. The executed craft is
never reset. All controller arms share this nominal guidance model; KAN/JEPA
remain in their respective downstream command optimizers.
"""
from dataclasses import dataclass, field
import math
import numpy as np
from .sailing_guidance import wrap


@dataclass
class PolarGuidance:
    corridor_m: float = 250.
    minimum_tack_seconds: float = 90.
    refresh_seconds: float = 300.
    last_refresh: float = -1.e9
    last_switch: float = -1.e9
    switches: int = 0
    leg: int = -1
    selected: float | None = None
    headings: list = field(default_factory=list)
    velocities: list = field(default_factory=list)
    wind_at_refresh: float = 0.
    previous_position: list | None = None
    previous_time: float | None = None
    filtered_velocity: list | None = None
    velocity_bias: list = field(default_factory=lambda: [0.,0.])

    def refresh(self, controller, state, forcing, wind_from, elapsed):
        """Settle 22 heading trials for 180 s; average the final 90 s.

        Use the unchanged nominal compiled rollout and bounded 3x3 MPC at
        every 5 s trial interval. Includes waves, current, all six DOFs and
        actuator slew. No learned residual or future weather is accessed.
        """
        angles = np.r_[np.arange(-150., -49., 10.), np.arange(50., 151., 10.)]
        headings = wind_from+np.radians(angles)
        n = len(headings)
        xs = np.tile(state[:, None], (1, n))
        xs[:2] = 0.
        xs[2:5] = 0.
        xs[5] = headings
        xs[6:12] = 0.
        xs[6] = .4
        xs[13] = 0.
        previous = np.zeros((2, n))
        dirs = np.array([np.cos(headings), np.sin(headings)])
        rollout = controller.rollout.map(9*n)
        begin = None
        choices = np.array([(a,b) for a in range(3) for b in range(3)])
        for step in range(36):
            previous[1] = xs[13]
            lo = np.maximum(controller.lower[:,None], previous-controller.slew[:,None])
            hi = np.minimum(controller.upper[:,None], previous+controller.slew[:,None])
            values = np.stack([lo, previous, hi], axis=0)
            commands = np.stack([values[choices[:,0],0,:].T,values[choices[:,1],1,:].T],axis=0).reshape(2,-1)
            pars = np.vstack([xs, np.tile(forcing[:,None],(1,n)), xs[:2], dirs, previous])
            paths, costs = rollout(commands, np.repeat(pars,9,axis=1))
            paths = np.asarray(paths).reshape(14,n,9,5)
            costs = np.asarray(costs).reshape(n,9)
            valid = np.isfinite(paths).all(axis=(0,3)) & np.isfinite(costs)
            valid &= (np.max(np.abs(paths[3:5]),axis=(0,3)) <= np.pi/3)
            indices = np.argmin(np.where(valid,costs,np.inf),axis=1)
            xs = paths[:,np.arange(n),indices,1].copy()
            previous = commands.reshape(2,n,9)[:,np.arange(n),indices].copy()
            if step == 17:
                begin = xs[:2].copy()
        velocities = ((xs[:2]-begin)/90.).T
        if not np.isfinite(velocities).all():
            raise ValueError('Non-finite guidance polar')
        self.headings = headings.tolist()
        self.velocities = velocities.tolist()
        self.last_refresh, self.wind_at_refresh = elapsed, wind_from

    @staticmethod
    def sailing_pair(delta, velocities):
        """Minimum-time convex velocity combination; no negative leg times."""
        best, pair, times = float('inf'), None, None
        for i in range(len(velocities)):
            for j in range(i+1,len(velocities)):
                matrix = np.array([velocities[i], velocities[j]]).T
                if abs(np.linalg.det(matrix)) < 1.e-7:
                    continue
                t = np.linalg.solve(matrix,delta)
                if min(t) >= -1.e-8 and sum(t) < best:
                    best,pair,times = float(sum(t)),(i,j),np.maximum(t,0.)
        return pair,times,best

    def reference(self, state, start, target, wind_from, elapsed, leg,
                  *, controller, forcing, safe_course=None):
        position = state[:2]
        delta = np.asarray(target)-position
        distance = float(np.linalg.norm(delta))
        if (not self.headings or elapsed-self.last_refresh >= self.refresh_seconds
                or abs(wrap(wind_from-self.wind_at_refresh)) > math.radians(8)):
            self.refresh(controller,state,forcing,wind_from,elapsed)
        headings = np.array(self.headings)
        velocities = np.array(self.velocities)
        # A low-bandwidth disturbance observer corrects nominal speed error;
        # unlike the old leeway angle it remains defined at zero/reverse speed.
        if self.previous_position is not None and elapsed > self.previous_time:
            dt = elapsed-self.previous_time
            measured = (position-np.array(self.previous_position))/dt
            filtered = measured if self.filtered_velocity is None else np.array(self.filtered_velocity)
            filtered += (1-math.exp(-dt/60.))*(measured-filtered)
            self.filtered_velocity = filtered.tolist()
            if self.selected is not None and elapsed-self.last_switch > 120 and abs(wrap(state[5]-self.selected)) < math.radians(20):
                k = int(np.argmin([abs(wrap(h-self.selected)) for h in headings]))
                bias = np.array(self.velocity_bias)
                bias += (1-math.exp(-dt/180.))*(filtered-velocities[k]-bias)
                self.velocity_bias = np.clip(bias,-.5,.5).tolist()
        self.previous_position,self.previous_time = position.tolist(),elapsed
        velocities += np.array(self.velocity_bias)
        unit = delta/max(distance,1.e-9)
        direction = np.asarray(target)-np.asarray(start)
        direction = direction/max(np.linalg.norm(direction),1.e-9)
        offset = position-start
        cross = float(direction[0]*offset[1]-direction[1]*offset[0])
        safe = np.ones(len(headings),dtype=bool)
        if safe_course is not None:
            safe = np.array([safe_course(position,v) for v in velocities])
        eligible = np.flatnonzero(safe)
        if not len(eligible):
            raise ValueError('No chart-safe sailing heading in guidance polar')
        pair,times,eta = self.sailing_pair(delta,velocities[eligible])
        mode = 'direct'
        if pair is None:
            # Unfavourable forcing is reported, not counted as arrival or a
            # reason to freeze/teleport the craft. Choose maximum attainable VMG.
            candidates = eligible
            scores = velocities[candidates]@unit
            competitive = candidates[scores >= scores.max()-.025]
            reference = state[5] if self.selected is None else self.selected
            index = int(min(competitive,key=lambda k:abs(wrap(headings[k]-reference))))
            heading = headings[index]
            mode = 'recovery'
        else:
            pair = eligible[list(pair)]
            separation = abs(wrap(headings[pair[1]]-headings[pair[0]]))
            if separation <= math.radians(25):
                fraction = float(times[1]/max(sum(times),1.e-9))
                heading = headings[pair[0]]+fraction*wrap(headings[pair[1]]-headings[pair[0]])
                index = int(pair[int(fraction > .5)])
            else:
                mode = 'tacking' if math.cos(wrap(math.atan2(delta[1],delta[0])-wind_from)) > 0 else 'gybing'
                reference = state[5] if self.selected is None or self.leg != leg else self.selected
                close = int(np.argmin([abs(wrap(headings[k]-reference)) for k in pair]))
                index = int(pair[close])
                width = min(self.corridor_m,max(45.,distance*.3))
                outward = float(direction[0]*velocities[index,1]-direction[1]*velocities[index,0])
                should_switch = (abs(cross)>width and cross*outward>0) or times[close]<30.
                if should_switch and elapsed-self.last_switch >= self.minimum_tack_seconds:
                    index = int(pair[1-close])
                heading = headings[index]
        # Avoid chasing a moving bearing through a no-go sector. Changes in
        # tack are explicit and use the same dwell for every controller arm.
        if self.selected is not None and abs(wrap(heading-self.selected)) > math.radians(45):
            previous_index = int(np.argmin([abs(wrap(h-self.selected)) for h in headings]))
            if elapsed-self.last_switch < self.minimum_tack_seconds and safe[previous_index]:
                heading,index = self.selected,previous_index
            else:
                self.switches += 1
                self.last_switch = elapsed
        self.selected, self.leg = float(heading),leg
        v = velocities[index]
        diagnostic = dict(mode=mode,desired_heading_deg=math.degrees(heading)%360,
            desired_course_deg=math.degrees(math.atan2(v[1],v[0]))%360,
            wind_from_deg=math.degrees(wind_from)%360,
            target_wind_angle_deg=math.degrees(wrap(math.atan2(delta[1],delta[0])-wind_from)),
            tack=1 if wrap(heading-wind_from)>0 else -1,tack_switches=self.switches,
            leeway_deg=math.degrees(wrap(math.atan2(v[1],v[0])-heading)),
            signed_cross_track_m=cross, predicted_ground_velocity=v.tolist(),
            maximum_vmg_mps=float(np.max(velocities[eligible]@unit)),
            planned_eta_s=eta if np.isfinite(eta) else None,
            polar_age_s=elapsed-self.last_refresh,chart_safe_headings=int(safe.sum()))
        diagnostic['velocity_bias_mps'] = self.velocity_bias.copy()
        return position.copy(),np.array([math.cos(heading),math.sin(heading)]),diagnostic
