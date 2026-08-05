
import math
import re

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.reachable import ReachableValues


class CostValues(ReachableValues):
    """Every plan length still reachable from a prefix of cost `lo`: the interval
    [lo, horizon]. Cost never decreases — the monotonicity fact the DFA alphabet lacks.

    Cost prunes late by its nature: the interval only empties when the whole tail of the
    range is already forbidden, and BFS discovers behaviours in increasing cost order, so
    the forbidden set is typically a prefix of the range and the tail never saturates.
    That is documented behaviour, not a defect to engineer around; the value of this
    class is the h_B signal (how much of [cost(n), c_max] is already used up)."""

    def __init__(self, dimension, lo, horizon):
        self.dimension = dimension
        self.lo = lo
        self.horizon = horizon

    def _cost_of(self, value):
        return self.dimension.value_cost(value)

    def contains(self, value):
        cost = self._cost_of(value)
        if cost is None:
            return False
        return self.lo <= cost and (self.horizon is None or cost <= self.horizon)

    def size(self):
        if self.horizon is None:
            return None
        return max(0, self.horizon - self.lo + 1)

    def iter_values(self):
        stop = (self.horizon if self.horizon is not None else self.lo) + 1
        return (self.dimension.value_string(cost) for cost in range(self.lo, stop))

    def distance(self, value):
        return (self._cost_of(value) - self.lo) if self.contains(value) else math.inf

    def values_at_extra(self, extra):
        cost = self.lo + extra
        if self.horizon is not None and cost > self.horizon:
            return []
        return [self.dimension.value_string(cost)]


class CostBoundTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("CostDimensionTreeSearch", additional_infomation)
        self.cost_is_str_prefix = 'cost_is'
        self.__value_re__ = re.compile(rf"{self.cost_is_str_prefix}_(\d+)")

    def extract_ltl(self, t, action_trace, states_trace):
        cost_state_ltl = {}
        cost_state_ltl[f"{self.cost_is_str_prefix}_{len(action_trace)}"]     = True #len(action_trace) != 0
        cost_state_ltl[f"{self.plan_found_str}"]                             = self.env.is_goal(states_trace)
        cost_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        return cost_state_ltl

    def value_string(self, cost):
        """The exact formula extract_behaviour_ltl emits for a plan of this length —
        one format, owned here, shared by extraction and reachable_values()."""
        return f"FG({self.cost_is_str_prefix}_{cost} & {self.plan_found_str})"

    def value_cost(self, value):
        """Inverse of value_string; None when the string is not this dimension's."""
        match = self.__value_re__.search(value)
        return int(match.group(1)) if match else None

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        key = list(filter(lambda k: self.cost_is_str_prefix in k, ltl_trace[-1].keys())).pop()
        # We need to make sure that the planner does not exceed the upper cost bound.
        ret_behaviour_ltl = self.value_string(int(key.removeprefix(f"{self.cost_is_str_prefix}_")))
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

    # --- prefix tracking ---------------------------------------------------------------

    def prefix_state_initial(self):
        return 0

    def prefix_state_advance(self, prefix_state, obs):
        return prefix_state + 1

    def cell_of(self, prefix_state):
        # Deliberately no cell: cost changes every step, so partitioning novelty on it
        # would give each depth its own budget and novelty would stop discriminating.
        return None

    def reachable_values(self, prefix_state, horizon=None):
        return CostValues(self, prefix_state, horizon)
