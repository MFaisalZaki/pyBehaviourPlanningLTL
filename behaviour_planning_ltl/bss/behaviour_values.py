"""Behaviour value space: reachable-value over-approximations, the R(n) subseteq F prune,
and the forbidden-behaviour heuristic h_B.

A dimension's *value* is what its behaviour formula pins about a completed plan — the
final cost, the exact used-resource set, the goal-predicate first-seen order. The
forbidden set F is the set of value tuples of the plans found so far. For a search node
n, ``reachable_values()`` over-approximates R(n): the values reachable by any completion
of n's prefix. Everything here derives from those two objects:

- hard prune (LTL3 bad-prefix condition): R(n) subseteq F — every completion is a
  duplicate. Checked at the *tuple* level: a per-dimension marginal being saturated is
  not sufficient when several dimensions are active, so the check enumerates the product
  R_1 x ... x R_d when it is small and never fires otherwise (sound: not firing is
  always safe).
- ``h_B`` coverage variant: mu(R(n) cap F) / mu(R(n)) — the same question asked
  quantitatively; h_B = 1 recovers the hard prune exactly in the enumerable regime.
- ``h_B`` attract variant: steps to the nearest completion whose value tuple is new.
  Attraction names a target; repulsion from filled cells pushes search into regions
  containing no plans. A new value in any single dimension already makes the tuple new,
  so the minimum over per-dimension distances is the bound used.

Dimensions without a value model contribute TOP (all values reachable): sound, never
prunes, contributes nothing to h_B — existing custom dimensions keep working unchanged.

The monotonicity facts the DFA monitor lacks live here: the automaton's alphabet is
free (it does not know cost cannot decrease or that used-resource atoms are never
retracted), so FG-shaped behaviours can never be trap-pruned automaton-side; the
interval and up-set models below encode exactly those facts.
"""

from itertools import combinations, permutations, product
from math import factorial, inf


class TopValues:
    """The whole value space: nothing known, nothing prunable. Default for dimensions
    without a value model — any over-approximation is sound, this is the loosest one."""

    def all_forbidden(self):
        return False

    def coverage(self):
        return 0.0

    def distance_to_new(self):
        return 0

    def enumerate(self):
        return None

    def __repr__(self):
        return "TOP"


TOP = TopValues()


class IntervalValues:
    """Cost: any completion of a depth-d prefix ends at some cost in [d, horizon].

    Without a horizon the interval is unbounded, so saturation can never be concluded
    and enumeration is refused — cost prunes late by its nature; the graded signals
    (coverage against max(F)+1, distance to the first unforbidden cost) still work.
    """

    _ENUM_LIMIT = 512

    def __init__(self, lo, horizon, forbidden):
        self.lo = lo
        self.horizon = horizon
        self.forbidden = forbidden

    def all_forbidden(self):
        if self.horizon is None:
            return False
        if self.lo > self.horizon:
            return True  # no completion fits under the horizon at all
        return all(c in self.forbidden for c in range(self.lo, self.horizon + 1))

    def coverage(self):
        cmax = self.horizon
        if cmax is None:
            cmax = max(self.forbidden, default=self.lo) + 1
        if self.lo > cmax:
            return 1.0
        span = range(self.lo, cmax + 1)
        return sum(1 for c in span if c in self.forbidden) / len(span)

    def distance_to_new(self):
        c = self.lo
        while c in self.forbidden:
            c += 1
        if self.horizon is not None and c > self.horizon:
            return inf
        return c - self.lo

    def enumerate(self):
        if self.horizon is None or self.lo > self.horizon:
            return None
        if self.horizon - self.lo + 1 > self._ENUM_LIMIT:
            return None
        return list(range(self.lo, self.horizon + 1))


class UpsetValues:
    """Resources: the used-set is inflationary, so reachable values are its supersets
    within the resource universe. F holds exact used-sets (each found behaviour pins the
    full assignment, negated atoms included), so the saturation test asks whether every
    superset is present."""

    _ENUM_LIMIT = 512
    _DISTANCE_CAP = 16

    def __init__(self, used, universe, forbidden):
        self.used = used
        self.remaining = tuple(sorted(universe - used))
        self.forbidden = forbidden

    def _superset_count_in_forbidden(self):
        return sum(1 for s in self.forbidden if s >= self.used)

    def all_forbidden(self):
        total = 2 ** len(self.remaining)
        if total > len(self.forbidden):
            return False
        return self._superset_count_in_forbidden() == total

    def coverage(self):
        return self._superset_count_in_forbidden() / (2 ** len(self.remaining))

    def distance_to_new(self):
        if len(self.remaining) > self._DISTANCE_CAP:
            return 0  # space too large to be saturated anywhere nearby
        for extra in range(len(self.remaining) + 1):
            for combo in combinations(self.remaining, extra):
                if self.used | frozenset(combo) not in self.forbidden:
                    return extra
        return inf

    def enumerate(self):
        if 2 ** len(self.remaining) > self._ENUM_LIMIT:
            return None
        out = []
        for extra in range(len(self.remaining) + 1):
            for combo in combinations(self.remaining, extra):
                out.append(self.used | frozenset(combo))
        return out


class OrderingValues:
    """Goal-predicate orderings: a prefix commits the first-seen order of the predicates
    seen so far; completions extend it with any order of the rest (an over-approximation
    — deterministic tie-breaking makes some extensions unrealisable, and looser is
    sound). Forbidden orders live in a trie keyed by that committed prefix, so the
    saturation test — the entire subtree present — can fire well before the goal."""

    _ENUM_LIMIT = 512

    def __init__(self, seen, remaining, forbidden_below):
        self.seen = seen
        self.remaining = tuple(remaining)
        self.forbidden_below = forbidden_below

    def _total(self):
        return factorial(len(self.remaining))

    def all_forbidden(self):
        return self.forbidden_below == self._total()

    def coverage(self):
        return self.forbidden_below / self._total()

    def distance_to_new(self):
        # Either some completion order is new (reachable without extra detours: 0) or
        # the whole subtree is forbidden (the hard prune: inf). Coverage is the graded
        # signal for this dimension.
        return inf if self.all_forbidden() else 0

    def enumerate(self):
        if self._total() > self._ENUM_LIMIT:
            return None
        return [self.seen + perm for perm in permutations(self.remaining)]


class OrderTrie:
    """Forbidden order tuples with per-node counts of complete sequences below."""

    def __init__(self):
        self.members = set()
        self.root = {"count": 0, "children": {}}

    def add(self, order):
        if order in self.members:
            return
        self.members.add(order)
        node = self.root
        node["count"] += 1
        for name in order:
            node = node["children"].setdefault(name, {"count": 0, "children": {}})
            node["count"] += 1

    def count_below(self, prefix):
        """Number of forbidden complete orders extending `prefix` (0 off-trie)."""
        node = self.root
        for name in prefix:
            node = node["children"].get(name)
            if node is None:
                return 0
        return node["count"]


class BehaviourCellArchive:
    """The value-level view of the forbidden set, shared by pruning, h_B, and the BFWS
    partition. One instance lives on the behaviour space and accumulates every found
    plan's value tuple across the outer loop's iterations."""

    _PRODUCT_LIMIT = 256

    def __init__(self, dims):
        self.dims = list(dims)
        self.forbidden_tuples = set()

    # -- forbidden-set maintenance ------------------------------------------------
    def forbid(self, values):
        if values in self.forbidden_tuples:
            return
        self.forbidden_tuples.add(values)
        for dim, value in zip(self.dims, values):
            if value is not None:
                dim.forbid_value(value)

    # -- per-node summaries -------------------------------------------------------
    def initial_summaries(self):
        return tuple(dim.init_summary() for dim in self.dims)

    def step_summaries(self, summaries, t, action_trace, state):
        return tuple(
            dim.update_summary(summary, t, action_trace, state)
            for dim, summary in zip(self.dims, summaries)
        )

    def reachable(self, summaries):
        return [dim.reachable_values(summary) for dim, summary in zip(self.dims, summaries)]

    # -- pruning and heuristics ---------------------------------------------------
    def _enumerated_product(self, reachable_sets):
        enums = []
        size = 1
        for rs in reachable_sets:
            values = rs.enumerate()
            if values is None:
                return None
            size *= max(len(values), 1)
            if size > self._PRODUCT_LIMIT:
                return None
            enums.append(values)
        return enums

    def all_forbidden(self, summaries):
        """R(n) subseteq F at the tuple level. Only fires when the product is small
        enough to enumerate — never firing is sound, wrongly firing is not."""
        if not self.dims or not self.forbidden_tuples:
            return False
        reachable_sets = self.reachable(summaries)
        enums = self._enumerated_product(reachable_sets)
        if enums is None:
            return False
        return all(cell in self.forbidden_tuples for cell in product(*enums))

    def coverage(self, summaries):
        """mu(R cap F) / mu(R): exact over the enumerated product, mean of per-dimension
        marginal coverages otherwise (an ordering signal, not a prune)."""
        if not self.dims:
            return 0.0
        reachable_sets = self.reachable(summaries)
        enums = self._enumerated_product(reachable_sets)
        if enums is not None:
            cells = [cell for cell in product(*enums)]
            forbidden = sum(1 for cell in cells if cell in self.forbidden_tuples)
            return forbidden / len(cells) if cells else 1.0
        coverages = [rs.coverage() for rs in reachable_sets]
        return sum(coverages) / len(coverages)

    def attract_distance(self, summaries):
        """Steps to the nearest completion whose value tuple is unfilled. A new marginal
        value in any dimension makes the whole tuple new, so the per-dimension minimum
        is the operative bound; the enumerated product refines distance 0 exactly."""
        if not self.dims:
            return 0
        reachable_sets = self.reachable(summaries)
        enums = self._enumerated_product(reachable_sets)
        if enums is not None:
            if any(cell not in self.forbidden_tuples for cell in product(*enums)):
                return 0
            return inf
        distances = [rs.distance_to_new() for rs in reachable_sets if rs is not TOP]
        return min(distances, default=0)

    def heuristic(self, name, summaries):
        if name == "coverage":
            return self.coverage(summaries)
        if name == "attract":
            return self.attract_distance(summaries)
        return 0

    # -- BFWS partition -----------------------------------------------------------
    def partition_cell(self, summaries):
        """Coarse behaviour cell for partitioned novelty. Deliberately coarse: fine
        cells give nearly every node its own novelty budget and w stops discriminating
        (refine only if search collapses onto one behaviour)."""
        return tuple(dim.partition_key(summary) for dim, summary in zip(self.dims, summaries))

    def value_tuple(self, plans_dims_values):
        return tuple(plans_dims_values)
