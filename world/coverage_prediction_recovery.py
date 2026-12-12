"""Keep the physical predictor during a leg near a marine-data boundary.

Model recovery starts 500 m before data loss, independently of the smaller
target-adjusted geometric margin. It remains enabled until the actual waypoint
is reached, preventing model switching from undoing an escape manoeuvre.
"""
from dataclasses import dataclass
from .coverage_guidance import CoverageSailingGuidance


@dataclass
class PredictionProtectedCoverageGuidance(CoverageSailingGuidance):
    nominal_coverage_leg: int=-1

    def reference(self,state,start,target,wind_from,elapsed,leg,*,coverage=None,**kwargs):
        margin=None
        if coverage is not None:
            margin,_=coverage.coast(state[:2])
            if margin<500.:self.nominal_coverage_leg=leg
            elif self.nominal_coverage_leg!=leg:self.nominal_coverage_leg=-1
        anchor,direction,info=super().reference(state,start,target,wind_from,elapsed,leg,coverage=coverage,**kwargs)
        if self.nominal_coverage_leg==leg:
            info.update(coverage_model_recovery=True,coverage_model_recovery_leg=leg,
                        coverage_model_margin_m=margin,coverage_model_activation_m=500.)
        return anchor,direction,info
