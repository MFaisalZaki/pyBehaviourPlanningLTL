import re
from pddlgym.core import get_successor_states

class BehaviourSpaceTreeSearch:
    def __init__(self, env, dims:list):
        self.dims = dims
        self.env  = env
    
    def rename_action(self, action, t):
        sanitized_action = re.sub(r'\W+', '_', str(action))
        return f"{sanitized_action}{str(t)}"
    
    def __apply_action__(self, state, action):
        next_state = get_successor_states(state, action, self.env.env.domain)
        if isinstance(next_state, list): return next_state.pop()
        elif isinstance(next_state, frozenset): return list(next_state).pop()
        else: return next_state

    def extract_trace(self, t, action_trace, state_trace):
        # Now for evey dimension we need to generate its equivalent ltl propositions.
        # if len(self.dims) == 0 and len(action_trace) == 0: return {} #{"true": True}
        # if len(self.dims) == 0 and len(action_trace) >  0: return {self.rename_action(a, t): True for a in action_trace}
        return {**{k: v for d in [d.extract_ltl(t, state_trace) for d in self.dims] for k, v in d.items()}, **{self.rename_action(a, i): True for i, a in enumerate(action_trace)}}
    
    def extract_behaviour(self, action_trace, ltl_trace):
        # actions_ltl_vars = [self.rename_action(a, t+1) for t, a in enumerate(action_trace)]
        # ret_ltl += [f"F({' & '.join([f'({actions_ltl_vars[i]} U {actions_ltl_vars[i+1]})' for i in range(0, len(actions_ltl_vars)-1)])})"]
        ltl_trace = list(filter(lambda l: l != 'true', ltl_trace))
        ret_ltl   = []
        ret_ltl  += [d.extract_behaviour_ltl(ltl_trace) for d in self.dims]
        return ' & '.join(ret_ltl)
    
    def extract_plan(self, plan):
        actions_ltl_vars = [self.rename_action(a, t+1) for t, a in enumerate(plan)]
        # return f"G({' & '.join([f'({actions_ltl_vars[i+1]} R {actions_ltl_vars[i]})' for i in range(0, len(actions_ltl_vars)-1)])})"
        return f"G({' & '.join([f'({actions_ltl_vars[i]} U {actions_ltl_vars[i+1]})' for i in range(0, len(actions_ltl_vars)-1)])})"

    def infer_behaviour(self, plan):
        s, _ = self.env.reset()
        ltl_trace = [self.extract_trace(0, s)]
        for t, action in enumerate(plan):
            s = self.__apply_action__(s, action)
            ltl_trace.append(self.extract_trace(t, s))
        return self.extract_behaviour(ltl_trace)