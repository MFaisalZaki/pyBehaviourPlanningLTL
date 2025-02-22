import re
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class ResourcesTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, resourceslist):
        self.name = "ResourcesTreeSearch"
        self.resourceslist = set(resourceslist)
        self.resourcesliststr = set(map(self.__rename_object__, resourceslist))

    def __rename_object__(self, object):
        sanitized_object = re.sub(r'\W+', '_', str(object))
        return f"used_{sanitized_object}"

    def get_domain(self):
        pass

    def extract_ltl(self, t, action_trace, states_trace):
        if len(action_trace) == 0: return {}
        if len(set.intersection(set(action_trace[-1].variables), self.resourceslist)) >0:
            pass
        return {self.__rename_object__(object):True for object in set.intersection(set(action_trace[-1].variables), self.resourceslist)}
        return {} if len(action_trace) == 0 else {self.__rename_object__(str(object)):True for object in set.intersection(set(action_trace[-1].variables), self.resourceslist)}

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        resource_trace = [self.extract_ltl(t, [a], []) for t, a in enumerate(action_trace)]
        # remove empty traces
        resource_trace = list(filter(lambda x: len(x) > 0, resource_trace))
        behaviour_ltl = ' & '.join([object if any(trace.get(object, False) for trace in resource_trace) else f'!{object}' for object in self.resourcesliststr])
        return f"G({behaviour_ltl})" if len(behaviour_ltl) > 0 else "true"
    
    
