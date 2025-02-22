
from behaviour_planning_simulators.tree_search.bss.behaviour_features_library.base import DimensionConstructorTreeSearch

class GoalPredicateOrderingTreeSearch(DimensionConstructorTreeSearch):
    def __init__(self, env):
        self.init_state, info = env.reset()
        self.goal_predicates = list(map(lambda g:(g, self.__rename__(g._str)), self.init_state.goal.literals))
        self.name = "GoalOrderingPredicatesDimensionTreeSearch"

    def __rename__(self, predicate):
        return f"seen_{predicate.replace('(','_').replace(')','').replace(':','_').replace(',','_').replace('-','_').replace(':','_')}"

    def get_domain(self):
        assert False, "This is not implemented yet."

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
            # assert len(g_values_trace) > 0, f"Predicate {gname} is not seen in the trace."
            if len(g_values_trace) > 0: g_traces.append((gname, first_seen_index))
        
        g_traces = sorted(g_traces, key=lambda x: x[1])

        ret_behaviour_ltl = []
        for i in range(len(g_traces)-1):
            a = g_traces[i][0].lower()
            b = g_traces[i+1][0].lower()
            ret_behaviour_ltl.append(f"(!{b} U {a})")
        return ' & '.join(ret_behaviour_ltl) if len(ret_behaviour_ltl) > 0 else "true"
    
    # def init_value(self):
    #     gp_state_ltl = {}
    #     for g, gname in self.goal_predicates:
    #         if g.is_negative and g.positive in self.init_state.literals:
    #             gp_state_ltl[gname] = False 
    #         elif not g.is_negative and g not in self.init_state.literals:
    #             gp_state_ltl[gname] = False
    #         else:
    #             gp_state_ltl[gname] = True
    #     return f'({" & ".join([gname if gvalue else f"!{gname.lower()}" for gname, gvalue in gp_state_ltl.items()])})'
