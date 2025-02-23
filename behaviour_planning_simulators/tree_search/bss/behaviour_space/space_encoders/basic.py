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
        return {**{k: v for d in [d.extract_ltl(t, action_trace, state_trace) for d in self.dims] for k, v in d.items()}, 
                **{self.rename_action(a, i): True for i, a in enumerate(action_trace)}}

    def extract_plan_trace(self, plan):
        return {self.rename_action(a, i): True for i, a in enumerate(plan)}

    def extract_behaviour(self, action_trace, ltl_trace):
        return ' & '.join([d.extract_behaviour_ltl(action_trace, ltl_trace) for d in self.dims])
    
    def extract_plan(self, plan):
        return f"({' & '.join([self.rename_action(a, t) for t, a in enumerate(plan)])})"
        
    def infer_behaviour(self, plan):
        s, _ = self.env.reset()
        ltl_trace = [self.extract_trace(0, [], s)]
        for t, action in enumerate(plan):
            s = self.__apply_action__(s, action)
            ltl_trace.append(self.extract_trace(t, [], s))
        return self.extract_behaviour(plan, ltl_trace)
    
    def get_dimensions_domains(self):
        return {d.name: list(d.get_domain()) for d in self.dims}
    
    def extract_initial_ltl(self):
        return ' & '.join([d.extract_initial_ltl() for d in self.dims])