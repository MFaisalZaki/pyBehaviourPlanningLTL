"""The paper's diversity indicators over this package's plans, by reusing Behaviour Spaces.

`behaviour_spaces.BehaviourSpace` computes B-Coverage, B-MaxSum, B-MaxMin, B-Novelty and the
pool selection `extract` from three things: each plan's behaviour, each plan's cost and
psi_M between two behaviours. Only those are tied to Unified Planning there, so only those
are replaced here; the indicators themselves are inherited unchanged.
"""
from behaviour_spaces import BehaviourSpace as _UPBehaviourSpace


class Indicators(_UPBehaviourSpace):
    """`Indicators(space).b_maxsum(plans)` and so on, for plans returned by a planner over
    `space`, whose features supply the dissimilarity."""

    def __init__(self, space):
        self.space = space
        self.dimensions = {f.key: f for f in space.features}

    def _plan_behaviours(self, plans):
        return [p.behaviour for p in plans]

    def _costs_of(self, plans):
        return [p.cost for p in plans]

    def _dissimilarity(self, b1, b2):
        return self.space.psi(b1, b2)
