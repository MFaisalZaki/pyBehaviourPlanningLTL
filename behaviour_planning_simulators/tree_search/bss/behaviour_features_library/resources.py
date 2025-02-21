import re
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class ResourcesTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, resourceslist):
        self.name = "ResourcesTreeSearch"
        self.resourceslist = set(resourceslist)
        self.objects_history = {f'{self.__rename_object__(str(o))}':False for o in resourceslist}
        pass

    def __rename_object__(self, object):
        sanitized_object = re.sub(r'\W+', '_', str(object))
        return f"used_{sanitized_object}"

    def get_domain(self):
        pass

    def extract_ltl(self, t, action_trace, states_trace):
        if len(action_trace) == 0: return {f'{self.__rename_object__(str(o))}':self.objects_history[self.__rename_object__(str(o))] for o in self.resourceslist}
        action = action_trace[-1]
        for object in set.intersection(set(action.variables), self.resourceslist):
            self.objects_history[self.__rename_object__(str(object))] = True
        return {f'{self.__rename_object__(str(o))}':self.objects_history[self.__rename_object__(str(o))] for o in self.resourceslist}

    def extract_behaviour_ltl(self, ltl_trace):

        for object, value in self.objects_history.items():
            pass
        assert False, "Not implemented yet"

    
    
