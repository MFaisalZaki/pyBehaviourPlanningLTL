
import re
from collections import defaultdict
from itertools import chain
from flloat.parser.ltlf import LTLfParser
from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import IWPlanner


class BehaviorSpaceLTL:
    def __init__(self, env, f, upperbound=1000):
        
        # lambdas:
        self.rename_action = lambda t, action: f"action_{re.sub(r'\W+', '_', str(action))}{str(t)}".lower()
        
        self.env         = env
        self.features    = f
        
        self.solver      = IWPlanner(env, upperbound, self.__abstract_state_sequence_to_ltl__)
        self.assumptions = defaultdict(list)
        self.ltl_parser  = LTLfParser()


    def __abstract_state_sequence_to_ltl__(self, state_info):
        merged  = dict(chain.from_iterable(d.items() for d in [d.extract_ltl(state_info['timestep'], state_info['action_trace'], state_info['state_trace']) for d in self.features]))
        merged |= {self.rename_action(i, a): True for i, a in enumerate(state_info['action_trace'])}
        return merged
    
    def __extract_behaviour_ltl__(self, plan, ltl_trace):
        return ' & '.join([d.extract_behaviour_ltl(plan.actions, ltl_trace) for d in self.features])

    def __check_assumptions__(self, trace):
        # This function should be simple, return True if we want to prune this trace, and to keep we
        # should return False.
        if len(self.assumptions.get('behaviours', [])) == 0: return False
        
        _generated_plans = f"{' | '.join(self.assumptions.get('plans', []))}"
        _generated_plans = f'({_generated_plans})' if len(self.assumptions.get('plans', [])) > 1 else _generated_plans
        _generated_plans_ltl = self.ltl_parser(_generated_plans)
        _already_generated_plan = _generated_plans_ltl.truth([trace[-1]])
        if _already_generated_plan: 
            return True
        
        for behaviour in map(self.ltl_parser, self.assumptions.get('behaviours', [])):
            if behaviour.truth(trace): 
                return True

        return False

    def plan_behaviour(self, plan):
        if len(plan.state_trace) == 0: plan.state_trace = self.env.simulate(plan.actions)
        ltl_trace = []
        for t, state in list(enumerate(plan.state_trace))[1:]:
            state_info = {
                'timestep': t,
                'action_trace': plan.actions[:t],
                'state_trace': state
            }
            ltl_trace.append(self.__abstract_state_sequence_to_ltl__(state_info))
        return self.__extract_behaviour_ltl__(plan, ltl_trace)

        pass

    def check(self, assumptions, num_behaviours, timeout, memorylimit):        
        self.assumptions = assumptions.copy()
        plans = self.solver.search(self.__check_assumptions__, num_behaviours)        
        for idx, plan in enumerate(plans):
            setattr(plans[idx], 'behaviour', self.plan_behaviour(plan))
            setattr(plans[idx], 'actions_sequence_ltl', [self.rename_action(i,a) for i,a in enumerate(plan.actions)])
            pass
        return plans