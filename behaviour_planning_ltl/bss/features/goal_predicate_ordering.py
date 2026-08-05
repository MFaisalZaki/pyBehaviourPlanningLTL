
import math
from itertools import islice, permutations

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch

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

    # --- behaviour-value protocol ---

    def __committed_order__(self, ltl_trace):
        """First-seen order over the goal predicates observed so far, and the
        names not yet seen. Uses the same stable index sort as
        extract_behaviour_ltl, so ties resolve identically."""
        seen, unseen = [], []
        for _, gname in self.goal_predicates:
            index = next((t for t, entry in enumerate(ltl_trace) if entry.get(gname, False)), None)
            if index is None:
                unseen.append(gname)
            else:
                seen.append((gname, index))
        return tuple(gname for gname, _ in sorted(seen, key=lambda x: x[1])), unseen

    def extract_behaviour_value(self, action_trace, ltl_trace):
        committed, unseen = self.__committed_order__(ltl_trace)
        if unseen:  # complete plans see every goal predicate at the goal
            raise ValueError(f"goal predicates never seen in trace: {unseen}")
        return committed

    def reachable_values(self, prefix, limit):
        # A prefix commits a prefix of the permutation: first-seen positions
        # never move, and predicates still unseen must come later. The
        # reachable orderings are the committed prefix followed by any
        # permutation of the unseen rest.
        committed, unseen = self.__committed_order__(prefix['ltl_trace'])
        count = math.factorial(len(unseen))
        if count > limit:
            return None
        return [committed + rest for rest in islice(permutations(unseen), limit)]

    def distance_to_value(self, prefix, value):
        committed, unseen = self.__committed_order__(prefix['ltl_trace'])
        if not isinstance(value, tuple) or value[:len(committed)] != committed:
            return math.inf
        if set(value[len(committed):]) != set(unseen):
            return math.inf
        # One step can first-reveal several predicates, so this is an
        # estimate rather than a strict step bound.
        return len(unseen)

    def cell_of(self, prefix):
        committed, _ = self.__committed_order__(prefix['ltl_trace'])
        return committed

    def unachieved_goal_count(self, state):
        return sum(1 for holds in self.extract_ltl(None, [], state).values() if not holds)
