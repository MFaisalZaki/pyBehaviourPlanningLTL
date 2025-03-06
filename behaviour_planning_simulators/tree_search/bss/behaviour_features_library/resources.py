import re
from collections import defaultdict
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch


class ResourcesTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additionalinfo):
        super().__init__("ResourcesTreeSearch", additionalinfo)
        self.resourceslist = set(self.additional_information['resourceslist'])
        self.resourcesliststr = set(map(self.__rename_object__, self.resourceslist))
        self.init_state, info = self.additional_information['env'].reset()
        self.initial_values = self.extract_ltl(None, [], self.init_state)

    def __rename_object__(self, object):
        sanitized_object = re.sub(r'\W+', '_', str(object))
        return f"used_{sanitized_object}"

    def extract_ltl(self, t, action_trace, states_trace):
        default_ltl = {**{object:False for object in self.resourcesliststr}, **{self.plan_found_str:False}}
        for object in set.union(set(), *list(map(lambda action: set.intersection(set(action.variables), self.resourceslist), action_trace))):
            default_ltl[self.__rename_object__(object)] = True
        default_ltl[self.plan_found_str] = self.env.is_goal(states_trace)
        return default_ltl
        
    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        ret_behaviour_init_ltl = ' & '.join([f"{predicate}" if initvalue else f"!{predicate}" for predicate, initvalue in self.initial_values.items()])
        last_state = self.env.simulate(action_trace)[-1]
        ltl_trace  = self.extract_ltl(None, action_trace, last_state)
        ret_behaviour_ltl  = [f'{resourceobj}' if ltl_trace[resourceobj] else f'!{resourceobj}' for resourceobj in self.resourcesliststr]
        ret_behaviour_ltl += [f'{self.plan_found_str}' if ltl_trace[self.plan_found_str] else f'!{self.plan_found_str}']
        ret_behaviour_ltl = f"FG({' & '.join(ret_behaviour_ltl)})"
        # ret_behaviour_ltl = f"({' & '.join(ret_behaviour_ltl)})"
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl