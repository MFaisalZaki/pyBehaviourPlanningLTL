
import math
import re
from itertools import islice, permutations

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch, ValueSet


class OrderingSuffixes(ValueSet):
    """All first-seen orderings that start with the committed prefix and continue
    with the remaining predicates in any order: |remaining|! values."""

    def __init__(self, committed, remaining):
        self.committed = committed
        self.remaining = remaining

    def contains(self, value):
        return (
            isinstance(value, tuple)
            and len(value) == len(self.committed) + len(self.remaining)
            and value[: len(self.committed)] == self.committed
            and set(value[len(self.committed):]) == self.remaining
        )

    def size(self):
        return math.factorial(len(self.remaining))


class GoalPredicatesOrderingTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_information):
        # assert False, "This needs refactoring"
        super().__init__("GoalOrderingPredicatesDimensionTreeSearch", additional_information)
        # self.goal_predicates = list(map(lambda g:(g, self.__rename__(g._str)), self.env.goal().literals))
        self.goal_predicates = list(map(lambda g:(g, self.__rename__(g._str)), self.__get_goal_predicates__()))
        self.initial_values = self.extract_ltl(None, [], self.init_state)

    def __get_goal_predicates__(self):
        problems = self.env.envobj.env.problems
        problem_idx = self.env.envobj.env._problem_idx
        problem = problems[problem_idx]
        return problem.goal.literals

    def __rename__(self, predicate):
        return f"seen_{predicate.replace('(','_').replace(')','').replace(':','_').replace(',','_').replace('-','_').replace(':','_')}"

    def extract_ltl(self, t, action_trace, state):
        # Extract the literals from state[0] only.
        gp_state_ltl = {}
        for g, gname in self.goal_predicates:
            if g.is_negative and g.positive in state.literals:
                gp_state_ltl[gname] = False
            elif not g.is_negative and g not in state.literals:
                gp_state_ltl[gname] = False
            else:
                gp_state_ltl[gname] = True
        return gp_state_ltl

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        g_traces = []
        for g, gname in self.goal_predicates:
            g_values_trace = list(map(lambda gt: gt[gname], ltl_trace))
            first_seen_index = g_values_trace.index(True)
            if len(g_values_trace) > 0: g_traces.append((gname, first_seen_index))

        g_traces = sorted(g_traces, key=lambda x: x[1])

        ret_behaviour_ltl = []
        for i in range(len(g_traces)-1):
            a = g_traces[i][0].lower()
            b = g_traces[i+1][0].lower()
            ret_behaviour_ltl.append(f"(!{b} U {a})")
        ret_behaviour_ltl = ' & '.join(ret_behaviour_ltl) if len(ret_behaviour_ltl) > 0 else "true"
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

    def extract_initial_ltl(self):
        return f"({' & '.join([f'{predicate}' if value else f'!{predicate}' for predicate, value in self.extract_ltl(0, [], self.init_state).items()])})"

    # -- value hooks --------------------------------------------------------
    # The behaviour value is the goal predicates in first-seen order. A prefix
    # commits a prefix of that permutation and can never retract it, so the
    # reachable set is "committed + any order of the rest".
    #
    # Ties (two predicates first seen at the same step) are broken by the
    # goal_predicates list order, exactly like the stable sort in
    # extract_behaviour_ltl, so the value determines the emitted string.

    def supports_values(self):
        return True

    def _names(self):
        return [gname for _, gname in self.goal_predicates]

    def initial_value_state(self):
        return ((), frozenset(self._names()))

    def advance_value_state(self, value_state, timestep, action, ltl_entry):
        committed, remaining = value_state
        newly_seen = tuple(
            gname for gname in self._names()
            if gname in remaining and ltl_entry.get(gname, False)
        )
        if not newly_seen:
            return value_state
        return (committed + newly_seen, remaining.difference(newly_seen))

    def reachable_values(self, value_state):
        committed, remaining = value_state
        return OrderingSuffixes(committed, remaining)

    def forbidden_value_from_behaviour(self, behaviour):
        names = set(self._names())
        if len(names) <= 1:
            # extract_behaviour_ltl emits "true" here: one canonical value.
            return tuple(self._names())
        # (!b U a) means a is first seen no later than b; the emitted conjuncts
        # chain consecutive predicates, so rebuild the total order from pairs.
        follows = {}
        seen_pairs = 0
        for b, a in re.findall(r"\(!(\w+) U (\w+)\)", behaviour):
            if a in names and b in names:
                follows[a] = b
                seen_pairs += 1
        if seen_pairs != len(names) - 1:
            return None
        start = names.difference(follows.values())
        if len(start) != 1:
            return None
        order = [start.pop()]
        while order[-1] in follows:
            order.append(follows[order[-1]])
        return tuple(order) if len(order) == len(names) else None

    def exact_value(self, value_state):
        committed, remaining = value_state
        return committed if not remaining else None

    def candidate_targets(self, value_state, limit):
        committed, remaining = value_state
        if not remaining:
            return [(0, committed)]
        # Every completion still needs each remaining predicate to appear:
        # the distance to any consistent target is |remaining|.
        distance = len(remaining)
        return [
            (distance, committed + suffix)
            for suffix in islice(permutations(sorted(remaining)), limit)
        ]

    def partition_component(self, value_state, target_value):
        if target_value is not None:
            return target_value
        committed, _ = value_state
        return committed
