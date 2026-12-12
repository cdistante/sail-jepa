"""Preserve sea room before a weak-wind drift makes local recovery impossible.

Normal reference decisions are delegated unchanged. Only the chart-clearance
activation guard enables a temporary outward reference; original mission
waypoints and arrival tests remain in the runner.
"""
from dataclasses import dataclass
import numpy as np
from .polar_guidance_recovery import RecoveringPolarGuidance


@dataclass
class CoastalSailingGuidance(RecoveringPolarGuidance):
    coastal_active: bool = False

    def reference(self,state,start,target,wind_from,elapsed,leg,*,controller,forcing,
                  safe_course=None,recovery_course=None,coast=None):
        if coast is None:
            return super().reference(state,start,target,wind_from,elapsed,leg,controller=controller,
                                     forcing=forcing,safe_course=safe_course,recovery_course=recovery_course)
        clearance,normal = coast(state[:2])
        target_clearance,_ = coast(target)
        threshold = max(25.,min(500.,target_clearance-80.))
        exit_clearance = min(threshold+200.,target_clearance+100.)
        if clearance < threshold:
            self.coastal_active = True
        elif clearance > exit_clearance:
            self.coastal_active = False
        if not self.coastal_active:
            return super().reference(state,start,target,wind_from,elapsed,leg,controller=controller,
                                     forcing=forcing,safe_course=safe_course,recovery_course=recovery_course)
        temporary = np.asarray(state[:2])+1000.*np.asarray(normal)
        anchor,direction,info = super().reference(state,np.asarray(state[:2]),temporary,wind_from,elapsed,leg,
            controller=controller,forcing=forcing,safe_course=safe_course,recovery_course=recovery_course)
        info.update(coastal_recovery=True,coastal_clearance_m=float(clearance),coastal_activation_m=threshold,
                    coastal_exit_m=exit_clearance,temporary_target_ne_m=temporary.tolist())
        return anchor,direction,info
