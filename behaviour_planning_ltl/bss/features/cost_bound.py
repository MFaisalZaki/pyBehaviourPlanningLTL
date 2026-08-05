
import re

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch, ValueSet


class CostInterval(ValueSet):
    """[lo, hi] (hi None = no horizon): the costs a completion can still end at."""

    def __init__(self, lo, hi=None):
        self.lo = lo
        self.hi = hi

    def contains(self, value):
        return isinstance(value, int) and value >= self.lo and (self.hi is None or value <= self.hi)

    def size(self):
        return None if self.hi is None else max(0, self.hi - self.lo + 1)


class CostBoundTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("CostDimensionTreeSearch", additional_infomation)
        self.cost_is_str_prefix = 'cost_is'
        # Optional horizon: without one the reachable interval is [cost(n), ∞),
        # the subset prune can never fire and coverage stays 0 — cost prunes late
        # by its nature (see docs/06-search-configuration.md). The attraction
        # heuristic works either way.
        self.horizon = self.additional_information.get('horizon') \
            if isinstance(self.additional_information, dict) else None

    def extract_ltl(self, t, action_trace, states_trace):
        cost_state_ltl = {}
        cost_state_ltl[f"{self.cost_is_str_prefix}_{len(action_trace)}"]     = True #len(action_trace) != 0
        cost_state_ltl[f"{self.plan_found_str}"]                             = self.env.is_goal(states_trace)
        cost_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        return cost_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        key = list(filter(lambda k: self.cost_is_str_prefix in k, ltl_trace[-1].keys())).pop()
        # We need to make sure that the planner does not exceed the upper cost bound.
        ret_behaviour_ltl  = []
        # ret_behaviour_ltl += [f"G(!{self.cost_is_str_prefix}_{self.upper_cost_bound})"] # Make sure that the bound is not exceeded.
        # ret_behaviour_ltl += [f"FG(!{self.cost_is_str_prefix}_{self.upper_cost_bound} & {self.cost_is_str_prefix}_{len(action_trace)} & {self.plan_found_str})"]
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        # ret_behaviour_ltl += [f'(F({key} | cost_greater_than_zero) -> G({key}))']
        # ret_behaviour_ltl += [f"FG(!{self.cost_is_str_prefix}_{self.upper_cost_bound} & {self.cost_is_str_prefix}_{len(action_trace)} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

    # -- value hooks --------------------------------------------------------
    # The behaviour value is the plan cost (its length): monotone along a
    # prefix, so the reachable set is the interval [cost(n), horizon].

    def supports_values(self):
        return True

    def initial_value_state(self):
        return 0

    def advance_value_state(self, value_state, timestep, action, ltl_entry):
        return value_state + 1

    def reachable_values(self, value_state):
        return CostInterval(value_state, self.horizon)

    def forbidden_value_from_behaviour(self, behaviour):
        match = re.search(rf"{self.cost_is_str_prefix}_(\d+)\b", behaviour)
        return int(match.group(1)) if match else None

    def exact_value(self, value_state):
        return value_state

    def candidate_targets(self, value_state, limit):
        # Costs below the current one are gone; each further step adds one.
        targets = []
        cost = value_state
        while len(targets) < limit and (self.horizon is None or cost <= self.horizon):
            targets.append((cost - value_state, cost))
            cost += 1
        return targets

    def partition_component(self, value_state, target_value):
        # Deliberately out of the partition: cost tracks depth, and one novelty
        # budget per depth would make nearly every node look novel.
        return None
