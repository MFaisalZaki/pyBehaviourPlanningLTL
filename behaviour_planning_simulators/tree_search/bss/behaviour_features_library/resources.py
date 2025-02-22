import re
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
        if len(action_trace) == 0: return {self.__rename_object__(object):False for object in self.resourcesliststr}
        used_objects = set.intersection(set(action_trace[-1].variables), self.resourceslist)
        if len(used_objects) == 0: return {self.__rename_object__(object):False for object in self.resourcesliststr}
        return {self.__rename_object__(object):True for object in used_objects}
        
    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        resource_trace = [self.extract_ltl(t, [a], []) for t, a in enumerate(action_trace)]
        #resource_trace = list(filter(lambda x: len(x) > 0, resource_trace))
        behaviour_ltl = ' & '.join([object if any(trace.get(object, False) for trace in resource_trace) else f'!{object}' for object in self.resourcesliststr])
        ret_behaviour_ltl = f"F({behaviour_ltl})" if len(behaviour_ltl) > 0 else "true"
        self.var_domain_values.add(ret_behaviour_ltl)
        return ret_behaviour_ltl