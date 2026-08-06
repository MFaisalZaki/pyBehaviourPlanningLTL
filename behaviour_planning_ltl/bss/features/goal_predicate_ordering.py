
from behaviour_planning_ltl.bss.behaviour_values import OrderingValues, OrderTrie
from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch

class GoalPredicatesOrderingTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_information):
        # assert False, "This needs refactoring"
        super().__init__("GoalOrderingPredicatesDimensionTreeSearch", additional_information)
        # self.goal_predicates = list(map(lambda g:(g, self.__rename__(g._str)), self.env.goal().literals))
        self.goal_predicates = list(map(lambda g:(g, self.__rename__(g._str)), self.__get_goal_predicates__()))
        self.initial_values = self.extract_ltl(None, [], self.init_state)
        self.forbidden_orders = OrderTrie()

    def __get_goal_predicates__(self):
        problems = self.env.envobj.env.problems
        problem_idx = self.env.envobj.env._problem_idx
        problem = problems[problem_idx]
        return problem.goal.literals

    def __rename__(self, predicate):
        return f"seen_{predicate.replace('(','_').replace(')','').replace(':','_').replace(',','_').replace('-','_').replace(':','_')}"

    def __predicate_holds__(self, g, state):
        if g.is_negative and g.positive in state.literals:
            return False
        if not g.is_negative and g not in state.literals:
            return False
        return True

    def extract_ltl(self, t, action_trace, state):
        # Extract the literals from state[0] only.
        gp_state_ltl = {}
        for g, gname in self.goal_predicates:
            gp_state_ltl[gname] = self.__predicate_holds__(g, state)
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

    # ------------------------------------------------------------------ value space --
    # Value = the first-seen order of the goal predicates (the behaviour formula's
    # U-chain, as a tuple). A prefix commits the order of the predicates seen so far;
    # completions extend it with the rest in any order — an over-approximation, since
    # same-step ties are broken by goal-predicate list order, and looser is sound.

    def init_summary(self):
        return ()

    def update_summary(self, summary, t, action_trace, state):
        seen = set(summary)
        for g, gname in self.goal_predicates:
            if gname not in seen and self.__predicate_holds__(g, state):
                summary = summary + (gname,)
                seen.add(gname)
        return summary

    def plan_value(self, action_trace, ltl_trace):
        # Mirrors extract_behaviour_ltl's ordering exactly: first index where each
        # predicate holds, stable-sorted, so ties keep goal-predicate list order.
        g_traces = []
        for g, gname in self.goal_predicates:
            g_values_trace = [gt[gname] for gt in ltl_trace]
            g_traces.append((gname, g_values_trace.index(True)))
        return tuple(gname for gname, _ in sorted(g_traces, key=lambda x: x[1]))

    def forbid_value(self, value):
        self.forbidden_orders.add(value)

    def reachable_values(self, prefix):
        remaining = [gname for _, gname in self.goal_predicates if gname not in prefix]
        return OrderingValues(prefix, remaining, self.forbidden_orders.count_below(prefix))

    def partition_key(self, summary):
        return len(summary)

    def unachieved_goal_count(self, state):
        """#g for the BFWS open list: goal predicates not holding in `state`."""
        return sum(1 for g, _ in self.goal_predicates if not self.__predicate_holds__(g, state))
