
from behaviour_planning_ltl.bss.behaviour_values import IntervalValues
from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch

class CostBoundTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("CostDimensionTreeSearch", additional_infomation)
        self.cost_is_str_prefix = 'cost_is'
        self.forbidden_costs = set()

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

    # ------------------------------------------------------------------ value space --
    # Value = final plan length. Cost only grows along a prefix, so any completion of a
    # depth-d node ends in [d, horizon]. Without a horizon the tail never saturates and
    # the hard prune cannot fire — cost prunes late by its nature.

    def init_summary(self):
        return 0

    def update_summary(self, summary, t, action_trace, state):
        return len(action_trace)

    def plan_value(self, action_trace, ltl_trace):
        return len(action_trace)

    def forbid_value(self, value):
        self.forbidden_costs.add(value)

    def reachable_values(self, prefix):
        return IntervalValues(prefix, self.horizon, self.forbidden_costs)

    def partition_key(self, summary):
        # Depth as a partition key would make every node novel; cost contributes no
        # partition refinement.
        return None
