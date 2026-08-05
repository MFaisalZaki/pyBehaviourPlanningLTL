import math
import re
from itertools import combinations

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
        last_state = self.env.simulate(action_trace)[-1]
        ltl_trace  = self.extract_ltl(None, action_trace, last_state)
        ret_behaviour_ltl  = [f'{resourceobj}' if ltl_trace[resourceobj] else f'!{resourceobj}' for resourceobj in self.resourcesliststr]
        ret_behaviour_ltl += [f'{self.plan_found_str}' if ltl_trace[self.plan_found_str] else f'!{self.plan_found_str}']
        ret_behaviour_ltl = f"FG({' & '.join(ret_behaviour_ltl)})"
        # ret_behaviour_ltl = f"({' & '.join(ret_behaviour_ltl)})"
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

    # --- behaviour-value protocol ---

    def __used__(self, action_trace):
        """The used-set depends on the actions alone, so no simulation is
        needed to read it off a prefix."""
        touched = set.union(set(), *[set(action.variables) & self.resourceslist for action in action_trace]) if action_trace else set()
        return frozenset(map(self.__rename_object__, touched))

    def extract_behaviour_value(self, action_trace, ltl_trace):
        return self.__used__(action_trace)

    def reachable_values(self, prefix, limit):
        # The used-set is inflationary — actions only ever add to it — so the
        # values reachable from a prefix are exactly the supersets of the
        # current used-set within the tracked universe.
        used = self.__used__(prefix['action_trace'])
        free = sorted(set(self.resourcesliststr) - used)
        if 2 ** len(free) > limit:
            return None
        return [used | frozenset(extra) for size in range(len(free) + 1) for extra in combinations(free, size)]

    def distance_to_value(self, prefix, value):
        used = self.__used__(prefix['action_trace'])
        if not isinstance(value, frozenset) or not used <= value:
            return math.inf
        return len(value - used)

    def cell_of(self, prefix):
        return self.__used__(prefix['action_trace'])
