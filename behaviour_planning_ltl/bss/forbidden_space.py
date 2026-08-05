"""The forbidden set F as joint behaviour values, with the R(n) ⊆ F prune
and the forbidden-behaviour heuristic h_B built on the same machinery.

F is stored as tuples of per-dimension values (one coordinate per dimension,
in dimension order), recorded when each behaviour is extracted from a found
plan. The hard prune asks the Boolean question — is every completion's
behaviour already forbidden? — and the heuristic asks the same question
quantitatively, so h_B = 1 recovers the prune exactly: one construction with
a threshold, not two mechanisms.

Soundness rests on two facts. First, R(n) ⊆ F needs |R(n)| ≤ |F|, and |F| is
the number of behaviours found so far — small — so each dimension only ever
has to enumerate its reachable values up to that budget; a dimension that
cannot (TOP) makes the check answer False, never wrongly True. Second, F here
may under-represent the true forbidden set (behaviours whose value tuple was
never recorded are left out), and pruning against a subset of the forbidden
set is still sound — it just fires less often.
"""

import math
from itertools import islice, product


class ForbiddenBehaviourIndex:
    def __init__(self, dimensions, forbidden_tuples, cell_budget=2048, coverage_budget=256):
        self.dimensions = list(dimensions)
        self.forbidden = set(forbidden_tuples)
        self.cell_budget = cell_budget
        self.coverage_budget = coverage_budget
        # The discovered behaviour-value domain per dimension. Their product
        # is the known cell universe; cells in it but not in F are the
        # unfilled cells the attraction heuristic steers towards.
        self.domains = [
            sorted({t[i] for t in self.forbidden}, key=repr)
            for i in range(len(self.dimensions))
        ]

    # --- the hard prune ---------------------------------------------------

    def should_prune(self, prefix):
        """True iff R(n) ⊆ F holds provably: every completion of `prefix`
        lands on an already-forbidden behaviour. Exact whenever the product
        of the dimensions' reachable values fits within |F|; conservative
        (False) otherwise."""
        budget = len(self.forbidden)
        if budget == 0 or not self.dimensions:
            return False
        per_dimension = []
        size = 1
        for dimension in self.dimensions:
            values = dimension.reachable_values(prefix, budget)
            if values is None:
                return False
            values = list(dict.fromkeys(values))
            if not values:
                # An empty reachable set would make the inclusion vacuous;
                # treat it as "no information" rather than trusting a
                # dimension to mean "no completion produces a value".
                return False
            size *= len(values)
            if size > budget:
                return False
            per_dimension.append(values)
        return all(cell in self.forbidden for cell in product(*per_dimension))

    # --- the heuristic ----------------------------------------------------

    def unfilled_cells(self):
        """Known cells not yet forbidden: the product of the discovered
        per-dimension domains minus F. Empty at k=1 (the one known cell is
        the one just forbidden) and again once the universe saturates —
        h_B is informative in the mid-range."""
        if not self.dimensions or any(not domain for domain in self.domains):
            return []
        cells = islice(product(*self.domains), self.cell_budget + 1)
        cells = list(cells)
        if len(cells) > self.cell_budget:
            return []  # too many to enumerate; stay flat rather than partial
        return [cell for cell in cells if cell not in self.forbidden]

    def h_attract(self, prefix):
        """Distance to the nearest unfilled cell. Attraction names a target;
        repulsion from filled cells would push the search into unexplored
        regions containing no plans at all."""
        best = None
        for cell in self.unfilled_cells():
            total = 0
            for dimension, value in zip(self.dimensions, cell):
                distance = dimension.distance_to_value(prefix, value)
                if distance is None:
                    continue  # dimension cannot tell; contribute nothing
                if distance is math.inf:
                    total = None  # cell unreachable from this prefix
                    break
                total += distance
            if total is None:
                continue
            if best is None or total < best:
                best = total
                if best == 0:
                    break
        return 0 if best is None else best

    def h_coverage(self, prefix):
        """h_B(n) = |R(n) ∩ F| / |R(n)|: the forbidden fraction of the
        reachable behaviour values. 1.0 is exactly the hard prune. Exact when
        R(n) is enumerable within the budget; falls back to the worst
        per-dimension projected coverage otherwise; 0 when nothing is
        known."""
        if not self.forbidden or not self.dimensions:
            return 0.0
        per_dimension = []
        size = 1
        for dimension in self.dimensions:
            values = dimension.reachable_values(prefix, self.coverage_budget)
            values = list(dict.fromkeys(values)) if values is not None else None
            if values is not None and values:
                size *= len(values)
            per_dimension.append(values)
        if all(values is not None and values for values in per_dimension) and size <= self.coverage_budget:
            reachable = list(product(*per_dimension))
            forbidden = sum(1 for cell in reachable if cell in self.forbidden)
            return forbidden / len(reachable)
        # Projected fallback: the fraction of this dimension's reachable
        # values that appear anywhere in F, for the dimensions that can
        # enumerate. An approximation — projections lose the joint structure.
        best = 0.0
        for i, values in enumerate(per_dimension):
            if values is None or not values:
                continue
            projection = {t[i] for t in self.forbidden}
            best = max(best, sum(1 for v in values if v in projection) / len(values))
        return best
