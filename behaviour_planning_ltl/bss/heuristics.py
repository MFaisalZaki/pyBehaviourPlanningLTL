"""The forbidden-behaviour heuristic h_B, in both variants.

The hard prune asks a Boolean question — is every reachable behaviour value already
forbidden (R(n) subset of F)? — and h_B asks the same question quantitatively over the
same machinery, so there is one construction with a threshold rather than two mechanisms.
Both variants return 0.0 for the best nodes and grow worse; the BFWS heap sorts ascending.

OverlapHeuristic (repulsion):   h_B(n) = mu(R(n) ∩ F) / mu(R(n))
    The fraction of the reachable behaviour set already forbidden. This finally gives the
    cost dimension a usable signal from the root — the forbidden share of
    [cost(n), c_max] — but repulsion pushes search into ANY unexplored region, including
    regions containing no plans.

AttractHeuristic (preferred):   h_B(n) = min over unfilled cells c of d(R(n), c)
    Distance to the nearest behaviour cell not yet forbidden, where distance is the extra
    work any completion needs (cost steps still to take, resources still to touch, goals
    still to witness). Attraction names a target instead of repelling from filled cells —
    the reason the negative result for encoding plans in heuristics does not transfer:
    plan space is unenumerable so distance-to-found-plans is flat almost everywhere,
    while behaviour space is enumerable and can be targeted. An infinite value means no
    unfilled cell is reachable at all, which is exactly the hard prune's condition.

Neither variant prunes anything by itself: the hard prune underneath is what makes
"search returned empty" a proof that no new behaviour is reachable, and what terminates
the outer loop. A heuristic only reorders the frontier.
"""

import math
from itertools import islice


def make_heuristic(name, dimensions, forbidden_values, horizon):
    if name == "none" or not dimensions:
        return None
    if name == "hb-overlap":
        return OverlapHeuristic(dimensions, forbidden_values, horizon)
    if name == "hb-attract":
        return AttractHeuristic(dimensions, forbidden_values, horizon)
    raise ValueError(f"unknown heuristic {name!r}")


class OverlapHeuristic:
    def __init__(self, dimensions, forbidden_values, horizon):
        self.dimensions = dimensions
        self.forbidden = [tuple(v) for v in forbidden_values]
        self.horizon = horizon

    def value(self, dimension_states):
        if not self.forbidden or dimension_states is None:
            return 0.0
        reachable = [
            d.reachable_values(state, horizon=self.horizon)
            for d, state in zip(self.dimensions, dimension_states)
        ]
        measure = 1.0
        for values in reachable:
            size = values.size()
            if size is None:
                # An unknown-measure dimension (custom, TOP) makes the fraction
                # meaningless; report an uninformed 0 rather than a fabricated number.
                return 0.0
            if size == 0:
                return 1.0
            measure *= float(size)
        still_reachable = sum(
            1
            for cell in self.forbidden
            if len(cell) == len(reachable)
            and all(values.contains(v) for values, v in zip(reachable, cell))
        )
        return min(1.0, still_reachable / measure)


class AttractHeuristic:
    """Enumerates joint cells outward by total distance until one escapes F.

    Each dimension exposes values_at_extra(e): its values at distance min+e, in a
    deterministic order. Cells are products of per-dimension picks, so cells from
    different picks are distinct; after |F|+1 distinct cells one must be unfilled, which
    bounds the whole enumeration by the (small) size of the forbidden set.
    """

    def __init__(self, dimensions, forbidden_values, horizon, max_extra=64):
        self.dimensions = dimensions
        self.forbidden = {tuple(v) for v in forbidden_values}
        self.horizon = horizon
        self.max_extra = max_extra

    def value(self, dimension_states):
        if dimension_states is None:
            return 0.0
        reachable = [
            d.reachable_values(state, horizon=self.horizon)
            for d, state in zip(self.dimensions, dimension_states)
        ]
        if any(not hasattr(values, "values_at_extra") for values in reachable):
            # A dimension without the enumeration hook (custom, TOP) always has an
            # unfilled cell within reach as far as we can tell.
            return self._base_distance(reachable)
        budget = len(self.forbidden) + 1
        seen = 0
        for extra in range(self.max_extra + 1):
            for cell in self._cells_at(reachable, extra, budget):
                if cell not in self.forbidden:
                    return self._base_distance(reachable) + float(extra)
                seen += 1
                if seen >= budget:
                    # Every enumerated cell was forbidden and we have exhausted more
                    # distinct cells than F holds: the space this prefix can reach is
                    # fully forbidden.
                    return math.inf
        return math.inf

    def _base_distance(self, reachable):
        base = 0.0
        for values in reachable:
            candidates = getattr(values, "values_at_extra", None)
            if candidates is None:
                continue
            nearest = next(iter(candidates(0)), None)
            if nearest is None:
                return math.inf
            base += values.distance(nearest)
        return base

    def _cells_at(self, reachable, extra, budget):
        """Joint cells whose total extra distance is exactly `extra`, capped."""
        def rec(index, remaining):
            if index == len(reachable):
                if remaining == 0:
                    yield ()
                return
            for spend in range(remaining + 1):
                options = reachable[index].values_at_extra(spend)
                for value in islice(options, budget):
                    for rest in rec(index + 1, remaining - spend):
                        yield (value,) + rest

        return islice(rec(0, extra), budget)
