
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class CostBoundTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, upper_cost_bound:int):
        super().__init__("CostDimensionTreeSearch", {'upper_cost_bound': upper_cost_bound})
        self.upper_cost_bound = upper_cost_bound
        self._cost_more_than_str = 'cost_more_than'
        # self.name = "CostDimensionTreeSearch"
    
    def extract_ltl(self, t, action_trace, states_trace):
        cost_state_ltl = {}
        for i in range(self.upper_cost_bound):
            cost_state_ltl[f"{self._cost_more_than_str}_{i}"] = False
        for i in range(self.upper_cost_bound, t+1):
            cost_state_ltl[f"{self._cost_more_than_str}_{i}"] = False
        for i in range(t+1):
            cost_state_ltl[f"{self._cost_more_than_str}_{i}"] = True
        return cost_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # We need to make sure that the planner does not exceed the upper cost bound.
        ret_behaviour_ltl = f"G(!{self._cost_more_than_str}_{len(ltl_trace)} & !{self._cost_more_than_str}_{self.upper_cost_bound})"
        self.var_domain_values.add(ret_behaviour_ltl)
        return ret_behaviour_ltl