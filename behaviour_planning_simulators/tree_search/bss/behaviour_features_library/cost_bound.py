
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class CostBoundTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, upper_cost_bound:int):
        super().__init__("CostDimensionTreeSearch", {'upper_cost_bound': upper_cost_bound})
        self.upper_cost_bound = upper_cost_bound
        self.cost_is_str = 'cost_is_more_than'
    
    def extract_ltl(self, t, action_trace, states_trace):
        cost_state_ltl = {}
        for i in range(self.upper_cost_bound+1):
            cost_state_ltl[f"{self.cost_is_str}_{i}"] = False
        for i in range(len(action_trace)+1):
            cost_state_ltl[f"{self.cost_is_str}_{i}"] = True
        # there is a problem here, the cost_is_more_than_0 should be true when there is an action otherwise false
        # I cannot think of a better way to do this, so I will just add a check here.
        if len(action_trace) == 0: cost_state_ltl[f"{self.cost_is_str}_{0}"] = False
        return cost_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # We need to make sure that the planner does not exceed the upper cost bound.
        ret_behaviour_ltl = f"(!{self.cost_is_str}_{len(action_trace)+1} & G(!{self.cost_is_str}_{self.upper_cost_bound}))"
        self.var_domain_values.add(ret_behaviour_ltl)
        return ret_behaviour_ltl