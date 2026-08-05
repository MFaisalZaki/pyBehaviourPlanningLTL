"""Over-approximations of the behaviour values a prefix can still reach.

A dimension that knows its own structure can say which of its values remain reachable by
ANY completion of the current prefix — the monotonicity facts the DFA alphabet cannot
carry (cost never decreases, used-sets only grow, a witnessed goal order never unhappens).
Any over-approximation is sound; tighter ones prune earlier and sharpen h_B. The default
is TOP: everything reachable, which contributes nothing and changes nothing.

Values here are the exact strings the dimension's extract_behaviour_ltl() emits, so the
joint reachable set can be compared directly against the forbidden behaviour tuples the
planner records.
"""

import math


class ReachableValues:
    """One dimension's reachable-value set. All queries must stay sound."""

    def contains(self, value):
        """May this dimension still produce `value` on some completion?"""
        raise NotImplementedError

    def size(self):
        """Exact number of reachable values, or None when unbounded/unknown.
        Only finite (and tiny) sets can ever certify the hard prune R(n) ⊆ F."""
        return None

    def iter_values(self):
        """Enumerate the values; only called when size() is small."""
        raise NotImplementedError

    def distance(self, value):
        """Steps of extra work any completion needs to realise `value`;
        0 when it is free, math.inf when unreachable."""
        return 0.0 if self.contains(value) else math.inf


class TopValues(ReachableValues):
    """Every value reachable, nothing known — the sound default."""

    def contains(self, value):
        return True

    def size(self):
        return None

    def distance(self, value):
        return 0.0


TOP = TopValues()


class FiniteValues(ReachableValues):
    """A finite value set with optional per-value distances."""

    def __init__(self, values, distances=None):
        self._values = list(values)
        self._members = set(self._values)
        self._distances = distances or {}

    def contains(self, value):
        return value in self._members

    def size(self):
        return len(self._members)

    def iter_values(self):
        return iter(self._values)

    def distance(self, value):
        if value not in self._members:
            return math.inf
        return float(self._distances.get(value, 0.0))
