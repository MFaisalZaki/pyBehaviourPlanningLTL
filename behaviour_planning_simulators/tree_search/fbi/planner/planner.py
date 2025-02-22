import sys
from enum import Enum

from flloat.parser.ltlf import LTLfParser

from .utilities import AStarPlanner, GreedyPlanner, IWKPlanner


class ForbidMode(Enum):
    BEHAVIOUR = 1
    PLAN      = 2

class ForbidBehaviourIterativeTreeSearch:
    def __init__(self, env, planner, bspace):

        plannermap = {
            "astar": AStarPlanner,
            "greedy": GreedyPlanner,
            "iwk": IWKPlanner
        }
        
        self.env = env
        self.bspace = bspace
        self.planner = plannermap[planner](env, self.bspace)

        self.diverse_plans = [] # A List to store the generated plans.
        self.log_msg       = [] # A List to store the log messages.
        self.diverse_plans_actions_sequence = set() # A Set to store the actions sequence of the generated plans.
        
    def plan(self, required_plancount = sys.maxsize, qbound = 1.0):
        # try to solve the problem.
        # plan = self.planner.search(None, None)
        plan = self.planner.search(lambda ltl: False, lambda ltl: False)
        if len(plan) == 0: return []
        self.diverse_plans.append((plan[0], self.bspace.infer_behaviour(plan[0])))

        # self.core(ForbidMode.BEHAVIOUR, required_plancount, qbound) # for debug
        if len(self.bspace.dims) > 0: self.core(ForbidMode.BEHAVIOUR, required_plancount, qbound)
        if len(self.diverse_plans) < required_plancount: self.core(ForbidMode.PLAN, required_plancount, qbound)
        return self.diverse_plans

    def core(self, mode, required_plancount, qbound):
        behaviours = list(map(lambda p: p[1], filter(lambda b: b[1] != '', self.diverse_plans))) #list(map(lambda p: p[1], self.diverse_plans))
        plans_formula = list(map(lambda p: self.bspace.extract_plan(p[0]), self.diverse_plans))
        forbid_plans = LTLfParser()(f'!({" | ".join(plans_formula)})')
        while len(self.diverse_plans) < required_plancount:
            match mode:
                case ForbidMode.BEHAVIOUR:
                    forbidden_behaviours = LTLfParser()(f'!({" | ".join(behaviours)})') if len(behaviours) > 0 else None
                    # forbid_plans = LTLfParser()(f'!({" | ".join(map(lambda p: self.bspace.extract_plan(p[0]), self.diverse_plans))})')
                    forbid_plans = LTLfParser()(f'!({" | ".join(plans_formula)})')
                    # plan = self.planner.search(forbidden_behaviours, forbid_plans)
                    # Note that those function should return False in order to represent that the formula is not violated
                    forbid_behavioursfn = lambda ltl_trace: not forbidden_behaviours.truth(ltl_trace) if len(behaviours) > 0 else False
                    forbid_plansfn = lambda ltl_trace: not forbid_plans.truth(ltl_trace)
                    plan = self.planner.search(forbid_behavioursfn, forbid_plansfn)
                    if len(plan) == 0: break
                    plan           = plan.pop()
                    behaviour      = self.bspace.infer_behaviour(plan)
                    # forbid_plans   = LTLfParser()(f'!({" | ".join(plans_formula)})')
                    # if len(self.diverse_plans) + 1 == 8:
                    #     pass
                    if f'({behaviour})' in set(behaviours): break
                    behaviours    += [f'({behaviour})']
                    plans_formula += [self.bspace.extract_plan(plan)]
                    self.diverse_plans.append((plan, behaviour))
                    print(f'Found {len(self.diverse_plans)} behaviours.')
                    # for development only:
                    # if len(self.diverse_plans) > 3: break
                case ForbidMode.PLAN:
                    print(f'Generating the remaining plans: {required_plancount - len(self.diverse_plans)}')
                    forbid_plans     = LTLfParser()(f'!({" | ".join(plans_formula)})')
                    allow_behaviours = LTLfParser()(' | '.join([f'G({b})' for b in behaviours])) if len(behaviours) > 0 else None
                    allow_behavioursfn = lambda ltl_trace: allow_behaviours.truth(ltl_trace) if len(behaviours) > 0 else False
                    forbid_plansfn = lambda ltl_trace: not forbid_plans.truth(ltl_trace)
                    # TODO: We need to think how to force a set of behaviours to be generated.
                    plans = self.planner.search(allow_behavioursfn, forbid_plansfn, required_plancount - len(self.diverse_plans))
                    # plans = self.planner.search(None, forbid_plans, required_plancount - len(self.diverse_plans))
                    self.diverse_plans.extend([(p, self.bspace.infer_behaviour(p)) for p in plans if p[0] not in map(lambda p: p[0], self.diverse_plans)])
                    break
        pass
            
            
    
    def update(self, plans):
        # Make sure that we did not get a repeated plan.
        for plan, behaviour in plans:
            planstr = '->'.join(map(str,plan))
            if planstr in self.diverse_plans_actions_sequence:
                self.log_msg.append('Repeated plan generated.')
                return
            self.diverse_plans_actions_sequence.add(planstr)
            self.diverse_plans.append((plan, str(behaviour)))
    
    def logs(self):
        ret_logs = {}
        ret_logs['fbi-logs']     = self.log_msg
        ret_logs['bspace-logs']  = self.bspace.logs() if self.bspace is not None else 'bspace is None.'
        # ret_logs['bspace-stats'] = compute_behaviour_space_statistics(self.diverse_plans, self.bspace) if self.bspace is not None else 'bspace is None.'
        return ret_logs