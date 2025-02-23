import re
from collections import defaultdict
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class ResourcesTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, resourceslist):
        super().__init__("ResourcesTreeSearch", {'resourceslist': resourceslist})
        self.resourceslist = set(resourceslist)
        self.resourcesliststr = set(map(self.__rename_object__, resourceslist))
        
    def __rename_object__(self, object):
        sanitized_object = re.sub(r'\W+', '_', str(object))
        return f"used_{sanitized_object}"

    def extract_ltl(self, t, action_trace, states_trace):
        if len(action_trace) == 0: return {object:False for object in self.resourcesliststr}
        resourcesliststr_history = {object:[] for object in self.resourcesliststr}
        for common_set in map(lambda action: set.intersection(set(action.variables), self.resourceslist), action_trace):
            for used_object in common_set:
                resourcesliststr_history[self.__rename_object__(used_object)].append(True)
        return {object:any(resourcesliststr_history[object]) for object in self.resourcesliststr}
        
    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        ret_behaviour_ltl = f"F(G({' & '.join([f'{object}' if value else f'!{object}' for object, value in self.extract_ltl(None, action_trace, None).items()])}))"
        self.var_domain_values.add(ret_behaviour_ltl)
        return ret_behaviour_ltl