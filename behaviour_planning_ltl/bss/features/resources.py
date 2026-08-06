import re
from behaviour_planning_ltl.bss.behaviour_values import UpsetValues
from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch

class ResourcesTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additionalinfo):
        super().__init__("ResourcesTreeSearch", additionalinfo)
        self.resourceslist = set(self.additional_information['resourceslist'])
        # Sorted, not a set: the atom order ends up in the emitted LTLf string, and set
        # order varies with the per-process hash seed, which made behaviours irreproducible.
        self.resourcesliststr = sorted(map(self.__rename_object__, self.resourceslist))
        self.init_state, info = self.additional_information['env'].reset()
        self.initial_values = self.extract_ltl(None, [], self.init_state)
        self.forbidden_used = set()
        self.__universe__ = frozenset(self.resourcesliststr)

    def __rename_object__(self, object):
        sanitized_object = re.sub(r'\W+', '_', str(object))
        return f"used_{sanitized_object}"

    def __used_in_action__(self, action):
        return frozenset(map(self.__rename_object__, set.intersection(set(action.variables), self.resourceslist)))

    def extract_ltl(self, t, action_trace, states_trace):
        default_ltl = {**{object:False for object in self.resourcesliststr}, **{self.plan_found_str:False}}
        for object in set.union(set(), *list(map(lambda action: set.intersection(set(action.variables), self.resourceslist), action_trace))):
            default_ltl[self.__rename_object__(object)] = True
        default_ltl[self.plan_found_str] = self.env.is_goal(states_trace)
        return default_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        last_state = self.env.simulate(action_trace)[-1]
        ltl_trace  = self.extract_ltl(None, action_trace, last_state)
        ret_behaviour_ltl  = [f'{resourceobj}' if ltl_trace[resourceobj] else f'!{resourceobj}' for resourceobj in self.resourcesliststr]
        ret_behaviour_ltl += [f'{self.plan_found_str}' if ltl_trace[self.plan_found_str] else f'!{self.plan_found_str}']
        ret_behaviour_ltl = f"FG({' & '.join(ret_behaviour_ltl)})"
        # ret_behaviour_ltl = f"({' & '.join(ret_behaviour_ltl)})"
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

    # ------------------------------------------------------------------ value space --
    # Value = the exact used-resource set of the completed plan. The used-set is
    # inflationary along a prefix, so reachable values are its supersets.

    def init_summary(self):
        return frozenset()

    def update_summary(self, summary, t, action_trace, state):
        if not action_trace:
            return summary
        return summary | self.__used_in_action__(action_trace[-1])

    def plan_value(self, action_trace, ltl_trace):
        used = frozenset()
        for action in action_trace:
            used |= self.__used_in_action__(action)
        return used

    def forbid_value(self, value):
        self.forbidden_used.add(value)

    def reachable_values(self, prefix):
        return UpsetValues(prefix, self.__universe__, self.forbidden_used)

    def partition_key(self, summary):
        return len(summary)
