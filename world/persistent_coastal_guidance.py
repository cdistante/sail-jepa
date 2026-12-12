"""Keep the coastal recovery corridor fixed long enough to schedule both tacks.

Coverage-only guidance, mission tracking and all prediction guards are retained.
Only a coastal recovery reference receives a persistent anchor and target.
"""
from dataclasses import dataclass
import numpy as np
from .polar_guidance_recovery import RecoveringPolarGuidance
from .coverage_prediction_recovery import PredictionProtectedCoverageGuidance


@dataclass
class _PersistentCoastalPolar(RecoveringPolarGuidance):
    coastal_reference_anchor: list | None=None
    coastal_reference_target: list | None=None
    coastal_reference_leg: int=-1

    def reference(self,state,start,target,wind_from,elapsed,leg,**kwargs):
        reason=None
        if self.coastal_active:
            if self.coastal_reference_anchor is None:
                reason='coastal_recovery_entered'
            elif self.coastal_reference_leg!=leg:
                reason='mission_waypoint_advanced'
            elif np.linalg.norm(np.asarray(self.coastal_reference_target)-state[:2])<100.:
                reason='temporary_goal_reached'
            if reason:
                self.coastal_reference_anchor=np.asarray(start).tolist()
                self.coastal_reference_target=np.asarray(target).tolist()
                self.coastal_reference_leg=leg
            start=np.array(self.coastal_reference_anchor)
            target=np.array(self.coastal_reference_target)
        else:
            self.coastal_reference_anchor=None
            self.coastal_reference_target=None
            self.coastal_reference_leg=-1
        anchor,direction,info=super().reference(state,start,target,wind_from,elapsed,leg,**kwargs)
        if self.coastal_active:
            info.update(persistent_coastal_reference=True,
                        coastal_reference_anchor_ne_m=self.coastal_reference_anchor.copy(),
                        coastal_reference_target_ne_m=self.coastal_reference_target.copy())
            if reason:info['coastal_reference_refresh']=reason
        return anchor,direction,info


@dataclass
class PersistentCoastalGuidance(PredictionProtectedCoverageGuidance,_PersistentCoastalPolar):
    def reference(self,state,*args,**kwargs):
        anchor,direction,info=super().reference(state,*args,**kwargs)
        if info.get('persistent_coastal_reference'):
            # The outer legacy guards label their moving target after the
            # polar call. Expose the target actually used, including to JEPA.
            info['temporary_target_ne_m']=self.coastal_reference_target.copy()
        return anchor,direction,info
