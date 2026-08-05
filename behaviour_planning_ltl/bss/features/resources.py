import re
from itertools import combinations, islice

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch, ValueSet


class UsedSupersets(ValueSet):
    """Supersets of the used-so-far set within the resource universe: the used-set
    is inflationary, so these are the values any completion can still record."""

    def __init__(self, used, universe):
        self.used = used
        self.universe = universe

    def contains(self, value):
        return (
            isinstance(value, frozenset)
            and self.used <= value
            and value <= self.universe
        )

    def size(self):
        return 2 ** len(self.universe - self.used)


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

    # -- value hooks --------------------------------------------------------
    # The behaviour value is the exact set of resources the plan used. Using a
    # resource is never retracted, so a prefix's reachable values are the
    # supersets of what it has already used.

    def supports_values(self):
        return True

    def initial_value_state(self):
        return frozenset()

    def advance_value_state(self, value_state, timestep, action, ltl_entry):
        used_now = frozenset(
            name for name in self.resourcesliststr if ltl_entry.get(name, False)
        )
        return value_state if used_now <= value_state else value_state | used_now

    def reachable_values(self, value_state):
        return UsedSupersets(value_state, frozenset(self.resourcesliststr))

    def forbidden_value_from_behaviour(self, behaviour):
        mentioned = False
        used = set()
        for name in self.resourcesliststr:
            if re.search(rf"(?<!!)\b{name}\b", behaviour):
                used.add(name)
                mentioned = True
            elif re.search(rf"!{name}\b", behaviour):
                mentioned = True
        return frozenset(used) if mentioned or not self.resourcesliststr else None

    def exact_value(self, value_state):
        return value_state

    def candidate_targets(self, value_state, limit):
        remaining = sorted(frozenset(self.resourcesliststr) - value_state)
        targets = []
        for extra in range(len(remaining) + 1):
            for combo in combinations(remaining, extra):
                targets.append((extra, value_state | frozenset(combo)))
                if len(targets) >= limit:
                    return targets
        return targets

    def partition_component(self, value_state, target_value):
        if target_value is not None:
            return target_value
        return value_state
