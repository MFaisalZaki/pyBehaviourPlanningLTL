from pddlgym.core import get_successor_states

class BehaviourSpace:
    def __init__(self, env, dims:list):
        self.dims = dims
        self.env  = env
    
    def __apply_action__(self, state, action):
        next_state = get_successor_states(state, action, self.env.env.domain)
        if isinstance(next_state, list): return next_state.pop()
        elif isinstance(next_state, frozenset): return list(next_state).pop()
        else: return next_state

    def extract_trace(self, t, state_trace):
        # Now for evey dimension we need to generate its equivalent ltl propositions.
        return {k: v for d in [d.extract_ltl(t, state_trace) for d in self.dims] for k, v in d.items()}
    
    def extract_behaviour(self, ltl_trace):
        return ' & '.join([d.extract_behaviour_ltl(ltl_trace) for d in self.dims])
    
    def infer_behaviour(self, plan):
        s, _ = self.env.reset()
        ltl_trace = [self.extract_trace(0, s)]
        for t, action in enumerate(plan):
            s = self.__apply_action__(s, action)
            ltl_trace.append(self.extract_trace(t, s))
        return self.extract_behaviour(ltl_trace)