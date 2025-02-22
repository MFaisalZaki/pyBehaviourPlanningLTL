
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class CostBoundTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, upper_cost_bound:int):
        self.upper_cost_bound = upper_cost_bound
        self._cost_more_than_str = 'cost_more_than'
        self.name = "CostDimensionTreeSearch"
    
    def get_domain(self):
        return [i for i in range(self.upper_cost_bound)]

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
        return f"G(!{self._cost_more_than_str}_{len(ltl_trace)} & !{self._cost_more_than_str}_{self.upper_cost_bound})"

    # def init_value(self):
    #     return f"G(!{self._cost_more_than_str}_{self.upper_cost_bound})"
