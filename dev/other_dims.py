
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class ScoreTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("ScoreTreeSearch", additional_infomation)
        self.score_is = 'score_is'
    
    def extract_ltl(self, t, action_trace, states_trace):
        score_state_ltl = {}
        # cost_state_ltl[f"{self.cost_is_str_prefix}_{self.upper_cost_bound}"] = len(action_trace) >= self.upper_cost_bound
        # cost_state_ltl[f"{self.cost_is_str_prefix}_{len(action_trace)}"]     = True #len(action_trace) != 0
        score_state_ltl[f"{self.plan_found_str}"]                             = self.env.is_goal(states_trace)
        score_state_ltl[f"{self.score_is}_{str(sum(states_trace.score)).replace('.','_')}"]               = True
        return score_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # We need to make sure that the planner does not exceed the upper cost bound.
        key = list(filter(lambda k: self.score_is in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        # ret_behaviour_ltl += [f"G(!{self.cost_is_str_prefix}_{self.upper_cost_bound})"] # Make sure that the bound is not exceeded.
        # ret_behaviour_ltl += [f"FG(!{self.cost_is_str_prefix}_{self.upper_cost_bound} & {self.cost_is_str_prefix}_{len(action_trace)} & {self.plan_found_str})"]
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl


    
class MatchedBoxesTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("MatchedBoxesTreeSearch", additional_infomation)
        from planiverse.problems.retro_games.puzznic import Box
        self.all_boxes = list(filter(lambda o: isinstance(o, Box), [item for sublist in self.init_state.grid for item in sublist]))
        pass
    
    def extract_ltl(self, t, action_trace, states_trace):
        if len(list(filter(lambda o: 'cleared(box-' in o, states_trace.literals))) > 0:
            pass
        return {}

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        pass