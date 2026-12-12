"""Extend the polar guide when its preferred clearance buffer is infeasible.

The original guide is called unchanged. Only its explicit empty-safe-set
exception enters this branch. Normal decisions, state updates and diagnostics
are byte-for-byte unchanged. The vessel and hard depth stop are unchanged.
"""
from .polar_guidance import PolarGuidance


class RecoveringPolarGuidance(PolarGuidance):
    def reference(self, state, start, target, wind_from, elapsed, leg, *,
                  controller, forcing, safe_course=None, recovery_course=None):
        arguments = (state,start,target,wind_from,elapsed,leg)
        try:
            return super().reference(*arguments,controller=controller,forcing=forcing,safe_course=safe_course)
        except ValueError as error:
            if str(error) != 'No chart-safe sailing heading in guidance polar' or recovery_course is None:
                raise
            # The first call updated the observer once, then stopped before
            # choosing a heading. Repeating at the identical timestamp does
            # not update the observer or advance the executed boat again.
            anchor,direction,info = super().reference(*arguments,controller=controller,forcing=forcing,safe_course=recovery_course)
            info['clearance_recovery'] = True
            info['clearance_recovery_policy'] = '600 s native-water lookahead and 75 m preferred buffer; hard 2 m depth unchanged'
            return anchor,direction,info
