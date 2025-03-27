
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
    
    def extract_ltl(self, t, action_trace, states_trace):
        return {p:True for p in map(lambda k: k.replace('-','_').replace('(','').replace(')',''), filter(lambda p:'all-boxes-matched' in p, states_trace.literals))}

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # get the first time that the boxes are matched.
        matched_keys_t = []
        for key in filter(lambda k: 'all_boxes_matched' in k, ltl_trace[-1].keys()):
            for t, trace in enumerate(ltl_trace):
                if not key in trace: continue
                if not trace[key]: continue
                matched_keys_t.append((key, t))
                break

        matched_keys_t = sorted(matched_keys_t, key=lambda x: x[1])
        ret_behaviour_ltl = []
        for t, key in enumerate(matched_keys_t):
            if t+1 >= len(matched_keys_t): break
            a = key[0].lower().replace('-','_').replace('(',"_").replace(')',"")
            b = matched_keys_t[t+1][0].lower().replace('-','_').replace('(',"_").replace(')',"")
            ret_behaviour_ltl.append(f"(!{b} U {a})")
        
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl) if len(ret_behaviour_ltl) > 0 else "true"
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

class CompromisedHostsTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("CompromisedHostsTreeSearch", additional_infomation)
    
    def extract_ltl(self, t, action_trace, states_trace):
        if len({p:True for p in filter(lambda p:'compromised' in p, states_trace.literals)}) > 0: 
            pass
        return {p:True for p in filter(lambda p:'compromised' in p, states_trace.literals)}
        
    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        matched_keys_t = []
        for key in filter(lambda k: 'compromised' in k, ltl_trace[-1].keys()):
            for t, trace in enumerate(ltl_trace):
                if not key in trace: continue
                if not trace[key]: continue
                matched_keys_t.append((key, t))
                break
        
        matched_keys_t = sorted(matched_keys_t, key=lambda x: x[1])
        ret_behaviour_ltl = []
        for t, key in enumerate(matched_keys_t):
            if t+1 >= len(matched_keys_t): break
            a = key[0]
            b = matched_keys_t[t+1][0]
            ret_behaviour_ltl.append(f"(!{b} U {a})")

        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl) if len(ret_behaviour_ltl) > 0 else "true"
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl