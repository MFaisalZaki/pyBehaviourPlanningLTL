
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class GoalPredicateOrderingTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, additional_information):
        # assert False, "This needs refactoring"
        super().__init__("GoalOrderingPredicatesDimensionTreeSearch", additional_information)
        # self.goal_predicates = list(map(lambda g:(g, self.__rename__(g._str)), self.env.goal().literals))
        self.goal_predicates = list(map(lambda g:(g, self.__rename__(g._str)), self.__get_goal_predicates__()))
        self.initial_values = self.extract_ltl(None, [], self.init_state)

    def __get_goal_predicates__(self):
        problems = self.env.simulator.envobj.env.problems
        problem_idx = self.env.simulator.envobj.env._problem_idx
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
        # ret_behaviour_ltl = f"FG({ret_behaviour_ltl})"
        # compute initial values.
        # ret_behaviour_init_ltl = ' & '.join([f"{predicate}" if initvalue else f"!{predicate}" for predicate, initvalue in self.initial_values.items()])
        # ret_behaviour_ltl = f"({ret_behaviour_ltl} | G({ret_behaviour_init_ltl}))"
        self.var_domain_values.add(ret_behaviour_ltl)
        self.logs.append([f'behaviour #{len(self.logs)}: {ret_behaviour_ltl}'])
        return ret_behaviour_ltl
    
    def extract_initial_ltl(self):
        return f"({' & '.join([f'{predicate}' if value else f'!{predicate}' for predicate, value in self.extract_ltl(0, [], self.init_state).items()])})"
        