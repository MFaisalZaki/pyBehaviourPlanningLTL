
import math

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch

class CostBoundTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("CostDimensionTreeSearch", additional_infomation)
        self.cost_is_str_prefix = 'cost_is'
        # Optional horizon: with it, reachable_values can bound the cost
        # interval [cost(n), max_cost]. Without it the interval is unbounded
        # above and the dimension reports TOP. Either way cost prunes late by
        # its nature — the whole tail interval must be forbidden before the
        # prune can fire, and BFS discovers behaviours in increasing cost
        # order, so the tail rarely saturates.
        self.max_cost = self.additional_information.get('max_cost', None)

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

    # --- behaviour-value protocol ---

    def extract_behaviour_value(self, action_trace, ltl_trace):
        return len(action_trace)

    def reachable_values(self, prefix, limit):
        # A completion can only get longer, so the reachable costs are the
        # interval [cost(n), max_cost]. Unbounded above without a horizon.
        if self.max_cost is None:
            return None
        cost = len(prefix['action_trace'])
        if cost > self.max_cost or self.max_cost - cost + 1 > limit:
            return None
        return range(cost, self.max_cost + 1)

    def distance_to_value(self, prefix, value):
        cost = len(prefix['action_trace'])
        if not isinstance(value, int) or value < cost:
            return math.inf
        return value - cost
