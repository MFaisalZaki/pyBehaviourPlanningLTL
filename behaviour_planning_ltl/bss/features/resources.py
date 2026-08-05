import math
import re
from itertools import combinations

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.reachable import ReachableValues


class ResourceValues(ReachableValues):
    """The used-set is inflationary — an action can only add to it — so the values a
    prefix can still produce are exactly the supersets of what it has already used."""

    def __init__(self, dimension, used):
        self.dimension = dimension
        self.used = frozenset(used)
        self.universe = tuple(dimension.resourcesliststr)

    def _used_of(self, value):
        return self.dimension.value_used_set(value)

    def contains(self, value):
        used = self._used_of(value)
        return used is not None and self.used <= used

    def size(self):
        return 2 ** (len(self.universe) - len(self.used))

    def iter_values(self):
        free = sorted(set(self.universe) - self.used)
        for extra_size in range(len(free) + 1):
            for extra in combinations(free, extra_size):
                yield self.dimension.value_string(self.used | set(extra))

    def distance(self, value):
        used = self._used_of(value)
        if used is None or not self.used <= used:
            return math.inf
        # Each additional resource needs at least one action that touches it.
        return float(len(used - self.used))

    def values_at_extra(self, extra):
        # Lazy: C(free, extra) can be large and callers cap consumption.
        free = sorted(set(self.universe) - self.used)
        if extra > len(free):
            return iter(())
        return (
            self.dimension.value_string(self.used | set(combo))
            for combo in combinations(free, extra)
        )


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

    def value_string(self, used, plan_found=True):
        """The exact formula extract_behaviour_ltl emits for a plan using exactly
        `used` (a set of renamed used_* atoms) — extraction and reachable_values()
        share this one format."""
        parts  = [obj if obj in used else f'!{obj}' for obj in self.resourcesliststr]
        parts += [self.plan_found_str if plan_found else f'!{self.plan_found_str}']
        return f"FG({' & '.join(parts)})"

    def value_used_set(self, value):
        """Inverse of value_string; None when the string is not this dimension's."""
        match = re.fullmatch(r"FG\((.*)\)", value)
        if match is None:
            return None
        used = set()
        for atom in match.group(1).split(' & '):
            atom = atom.strip()
            positive = not atom.startswith('!')
            name = atom.lstrip('!')
            if name == self.plan_found_str:
                continue
            if name not in self.resourcesliststr:
                return None
            if positive:
                used.add(name)
        return frozenset(used)

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        last_state = self.env.simulate(action_trace)[-1]
        ltl_trace  = self.extract_ltl(None, action_trace, last_state)
        used = {obj for obj in self.resourcesliststr if ltl_trace[obj]}
        ret_behaviour_ltl = self.value_string(used, plan_found=ltl_trace[self.plan_found_str])
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

    # --- prefix tracking ---------------------------------------------------------------

    def prefix_state_initial(self):
        return frozenset()

    def prefix_state_advance(self, prefix_state, obs):
        used = {obj for obj in self.resourcesliststr if obs.get(obj, False)}
        return prefix_state | used if not used <= prefix_state else prefix_state

    def cell_of(self, prefix_state):
        return prefix_state

    def reachable_values(self, prefix_state, horizon=None):
        return ResourceValues(self, prefix_state)
