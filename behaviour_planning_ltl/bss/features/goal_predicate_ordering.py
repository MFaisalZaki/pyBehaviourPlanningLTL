import math
import re
from itertools import permutations

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.reachable import ReachableValues


class OrderingValues(ReachableValues):
    """A prefix commits a prefix of the permutation: the goals it has already witnessed,
    in first-seen order, can never be re-ordered by any completion. Reachable values are
    exactly the orderings that extend the committed prefix with the unseen goals."""

    def __init__(self, dimension, committed):
        self.dimension = dimension
        # The emitted formulas lowercase atom names, so compare in lowercase throughout.
        self.committed = tuple(g.lower() for g in committed)
        self.all_goals = tuple(name.lower() for _, name in dimension.goal_predicates)
        self.unseen = tuple(g for g in self.all_goals if g not in self.committed)

    def _order_of(self, value):
        return self.dimension.value_ordering(value)

    def contains(self, value):
        order = self._order_of(value)
        if order is None:
            return False
        if len(self.all_goals) < 2:
            # A single goal (or none) admits only the constraint-free value "true".
            return order == ()
        return order[: len(self.committed)] == self.committed

    def size(self):
        return math.factorial(len(self.unseen))

    def iter_values(self):
        for tail in permutations(self.unseen):
            yield self.dimension.value_string(self.committed + tail)

    def distance(self, value):
        # Every completion still has to witness each unseen goal at least once.
        return float(len(self.unseen)) if self.contains(value) else math.inf

    def values_at_extra(self, extra):
        # Lazy: there are factorially many orderings and callers cap consumption.
        if extra > 0:
            return iter(())
        return (
            self.dimension.value_string(self.committed + tail)
            for tail in permutations(self.unseen)
        )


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

    def value_string(self, ordering):
        """The exact formula extract_behaviour_ltl emits for goals first achieved in
        `ordering` — one format, shared by extraction and reachable_values()."""
        parts = [
            f"(!{later.lower()} U {earlier.lower()})"
            for earlier, later in zip(ordering, ordering[1:])
        ]
        return ' & '.join(parts) if parts else "true"

    def value_ordering(self, value):
        """Inverse of value_string; None when the string is not this dimension's.
        "true" (nothing to order) maps to the empty ordering."""
        if value == "true":
            return ()
        pairs = re.findall(r"\(!(\w+) U (\w+)\)", value)
        if not pairs or len(pairs) != value.count(' U '):
            return None
        order = [pairs[0][1]]
        for later, earlier in pairs:
            if earlier != order[-1]:
                return None
            order.append(later)
        return tuple(order)

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        g_traces = []
        for g, gname in self.goal_predicates:
            g_values_trace = list(map(lambda gt: gt[gname], ltl_trace))
            first_seen_index = g_values_trace.index(True)
            if len(g_values_trace) > 0: g_traces.append((gname, first_seen_index))

        g_traces = sorted(g_traces, key=lambda x: x[1])

        ret_behaviour_ltl = self.value_string([gname for gname, _ in g_traces])
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl

    def extract_initial_ltl(self):
        return f"({' & '.join([f'{predicate}' if value else f'!{predicate}' for predicate, value in self.extract_ltl(0, [], self.init_state).items()])})"

    # --- prefix tracking ---------------------------------------------------------------

    def prefix_state_initial(self):
        return ()

    def prefix_state_advance(self, prefix_state, obs):
        # Newly-true goals append in goal_predicates order — the same tie-break
        # extract_behaviour_ltl's stable sort applies to equal first-seen indices.
        fresh = tuple(
            gname
            for _, gname in self.goal_predicates
            if gname not in prefix_state and obs.get(gname, False)
        )
        return prefix_state + fresh if fresh else prefix_state

    def cell_of(self, prefix_state):
        return prefix_state

    def reachable_values(self, prefix_state, horizon=None):
        return OrderingValues(self, prefix_state)
