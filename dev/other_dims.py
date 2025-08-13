import numpy as np

from itertools import chain
from collections import defaultdict

from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch


# patch the Impiles class since it has a bug.
from flloat.ltlf import LTLfImplies
from flloat.base import FiniteTrace

def truth_fix(self, i: FiniteTrace, pos: int = 0):
    nnf = self.to_nnf()
    return any([nnf.truth(i, pos) for pos in range(len(i))])

setattr(LTLfImplies, 'truth', truth_fix)

class ScoreTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("ScoreTreeSearch", additional_infomation)
        self.score_is = 'score_is'
    
    def extract_ltl(self, t, action_trace, states_trace):
        score_state_ltl = {}
        # cost_state_ltl[f"{self.cost_is_str_prefix}_{self.upper_cost_bound}"] = len(action_trace) >= self.upper_cost_bound
        # cost_state_ltl[f"{self.cost_is_str_prefix}_{len(action_trace)}"]     = True #len(action_trace) != 0
        score_state_ltl[f"{self.plan_found_str}"]                             = self.env.is_goal(states_trace)
        score_state_ltl[f"{self.score_is}_{str(sum(states_trace.score)).replace('.','_')}"] = True
        score_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        return score_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # We need to make sure that the planner does not exceed the upper cost bound.
        key = list(filter(lambda k: self.score_is in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        # ret_behaviour_ltl += [f"G(!{self.cost_is_str_prefix}_{self.upper_cost_bound})"] # Make sure that the bound is not exceeded.
        # ret_behaviour_ltl += [f"FG(!{self.cost_is_str_prefix}_{self.upper_cost_bound} & {self.cost_is_str_prefix}_{len(action_trace)} & {self.plan_found_str})"]
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        # ret_behaviour_ltl += [f'(({key} | cost_greater_than_zero) -> G({key}))']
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
        return {p:True for p in filter(lambda p:'compromised_host_' in p, states_trace.literals)}
        
    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        matched_keys_t = []
        for key in filter(lambda k: 'compromised_host_' in k, ltl_trace[-1].keys()):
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


class ManufacturingCostTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("ManufacturingCostTreeSearch", additional_infomation)
        self.manufacturing_cost_str = 'manufacturing_cost'
    
    def extract_ltl(self, t, action_trace, states_trace):
        score_state_ltl = {}
        score_state_ltl[f"{self.manufacturing_cost_str}_{str(sum(map(lambda v: v['incurred_costs'], states_trace._state['configuration_costs'].values())))}".replace('.','')] = True
        score_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        score_state_ltl[f'{self.plan_found_str}'] = self.env.is_goal(states_trace)
        return score_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # We need to make sure that the planner does not exceed the upper cost bound.
        key = list(filter(lambda k: self.manufacturing_cost_str in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

class ManufacturingUtilityTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("ManufacturingUtilityTreeSearch", additional_infomation)
        self.manufacturing_str = 'produced_counts'
    
    def extract_ltl(self, t, action_trace, states_trace):
        score_state_ltl = {}
        score_state_ltl[f"{self.manufacturing_str}_{str(sum(map(lambda v: v['produced_counts'], states_trace._state['configuration_costs'].values())))}".replace('.','')] = True
        score_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        score_state_ltl[f'{self.plan_found_str}'] = self.env.is_goal(states_trace)
        return score_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        key = list(filter(lambda k: self.manufacturing_str in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl
        

class ManufacturingResourcesTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("ManufacturingResourcesTreeSearch", additional_infomation)
        self.manufacturing_str = 'bought_configurations'
    
    def extract_ltl(self, t, action_trace, states_trace):
        score_state_ltl = {}
        score_state_ltl[f"{self.manufacturing_str}_{str(list(map(lambda v: v['bought'], states_trace._state['configuration_costs'].values())).count(True))}"] = True
        score_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        score_state_ltl[f'{self.plan_found_str}'] = self.env.is_goal(states_trace)
        return score_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        key = list(filter(lambda k: self.manufacturing_str in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl
        




class InterventionsDeployedTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("InterventionsDeployedTreeSearch", additional_infomation)
    
    def extract_ltl(self, t, action_trace, states_trace):
        # return {i:True for i in map(lambda itv: f'{itv.name}', filter(lambda a: a.cpv_list[0] > 0, action_trace[t-1].itvs))}
        return {i:True for i in map(lambda itv: f'{itv.name} = {itv.cpv_list[0]}', action_trace[t-1].itvs)}
    
    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        itvs_rngs = defaultdict(list)
        # for itv in filter(lambda a: a.cpv_list[0] > 0, chain.from_iterable([a.itvs for a in action_trace])):
        for itv in filter(lambda a: a.cpv_list[0] >= 0, chain.from_iterable([a.itvs for a in action_trace])):
            itvs_rngs[itv.name].append(itv.cpv_list[0])
        
        for k, v in itvs_rngs.items():
            itvs_rngs[k] = [min(v), max(v)]

        key = ' & '.join(map(lambda itv: f'{itv}_min_{itvs_rngs[itv][0]}_max_{itvs_rngs[itv][1]}'.lower().replace('.','_').replace(' ', '_'), itvs_rngs.keys()))
        ret_behaviour_ltl  = []
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl
        
class InfectionUtilityTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("InfectionUtilityTreeSearch", additional_infomation)
    
    def extract_ltl(self, t, action_trace, states_trace):
        _static = self.env.simulator.epi.static
        initial_infection = list(filter(lambda o: o[0] == 'I', [(_static.get_property_name('compartment', i), int(np.sum(self.init_state.state.obs.current_comp[i]))) for i in range(_static.compartment_count)])).pop()
        current_infection = list(filter(lambda o: o[0] == 'I', [(_static.get_property_name('compartment', i), int(np.sum(states_trace.state.obs.current_comp[i]))) for i in range(_static.compartment_count)])).pop()
        return {f'infection_factor_{current_infection[1]/initial_infection[1]}'.replace(".","_"):True}
        
    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        key = list(filter(lambda k: 'infection_factor' in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

class SustainabilityTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("SustainabilityTreeSearch", additional_infomation)
        self.score_is = 'sustainability_is'
    
    def extract_ltl(self, t, action_trace, states_trace):
        sustainability_score_category = ''
        if states_trace.sustainability_score < 0.25 : sustainability_score_category = 'very_low'
        elif states_trace.sustainability_score < 0.5 : sustainability_score_category = 'average'
        elif states_trace.sustainability_score < 0.75 : sustainability_score_category = 'high'
        elif states_trace.sustainability_score < 1.0 : sustainability_score_category = 'very_high'
        else: sustainability_score_category = 'ideal'
        # if states_trace.sustainability_score < 0.2: sustainability_score_category = 'very_low'
        # elif states_trace.sustainability_score < 0.3: sustainability_score_category = 'low'
        # elif states_trace.sustainability_score < 0.4: sustainability_score_category = 'moderately_low'
        # elif states_trace.sustainability_score < 0.5: sustainability_score_category = 'below_average'
        # elif states_trace.sustainability_score < 0.6: sustainability_score_category = 'average'
        # elif states_trace.sustainability_score < 0.7: sustainability_score_category = 'moderately_high'
        # elif states_trace.sustainability_score < 0.8: sustainability_score_category = 'high'
        # elif states_trace.sustainability_score < 0.9: sustainability_score_category = 'very_high'
        # else: sustainability_score_category = 'ideal'

        score_state_ltl = {}
        score_state_ltl[f"{self.plan_found_str}"] = self.env.is_goal(states_trace)
        score_state_ltl[f"{self.score_is}_{sustainability_score_category}"] = True
        score_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        return score_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # We need to make sure that the planner does not exceed the upper cost bound.
        key = list(filter(lambda k: self.score_is in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl
        
class DiversityTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_infomation:int):
        super().__init__("DiversityTreeSearch", additional_infomation)
        self.score_is = 'diversity_is'
    
    def extract_ltl(self, t, action_trace, states_trace):

        diversity_score_category = ''
        # if states_trace.diversity_score < 0.2: diversity_score_category = 'very_low'
        # elif states_trace.diversity_score < 0.3: diversity_score_category = 'low'
        # elif states_trace.diversity_score < 0.4: diversity_score_category = 'moderately_low'
        # elif states_trace.diversity_score < 0.5: diversity_score_category = 'below_average'
        # elif states_trace.diversity_score < 0.6: diversity_score_category = 'average'
        # elif states_trace.diversity_score < 0.7: diversity_score_category = 'moderately_high'
        # elif states_trace.diversity_score < 0.8: diversity_score_category = 'high'
        # elif states_trace.diversity_score < 0.9: diversity_score_category = 'very_high'
        # else: diversity_score_category = 'ideal'

        if states_trace.diversity_score < 0.25 : diversity_score_category = 'very_low'
        elif states_trace.diversity_score < 0.35 : diversity_score_category = 'low'
        elif states_trace.diversity_score < 0.5 : diversity_score_category = 'average'
        elif states_trace.diversity_score < 0.75 : diversity_score_category = 'high'
        elif states_trace.diversity_score < 1.0 : diversity_score_category = 'very_high'
        else: diversity_score_category = 'ideal'

        score_state_ltl = {}
        score_state_ltl[f"{self.plan_found_str}"] = self.env.is_goal(states_trace)
        score_state_ltl[f"{self.score_is}_{diversity_score_category}"] = True
        score_state_ltl['cost_greater_than_zero'] = len(action_trace) > 0
        return score_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # We need to make sure that the planner does not exceed the upper cost bound.
        key = list(filter(lambda k: self.score_is in k, ltl_trace[-1].keys())).pop()
        ret_behaviour_ltl  = []
        ret_behaviour_ltl += [f"FG({key} & {self.plan_found_str})"]
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl)
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl