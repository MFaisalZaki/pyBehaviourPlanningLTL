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
        plan, behaviour = self.planner.search(None, None)
        if len(plan) == 0: return []
        self.diverse_plans.append((plan, behaviour))

        # self.core(ForbidMode.BEHAVIOUR, required_plancount, qbound) # for debug
        if len(self.bspace.dims) > 0: self.core(ForbidMode.BEHAVIOUR, required_plancount, qbound)
        if len(self.diverse_plans) < required_plancount: self.core(ForbidMode.PLAN, required_plancount, qbound)
        return self.diverse_plans

    def core(self, mode, required_plancount, qbound):
        behaviours = list(map(lambda p: p[1], self.diverse_plans))
        plans_formula = list(map(lambda p: self.bspace.extract_plan(p[0]), self.diverse_plans))
        while len(self.diverse_plans) < required_plancount:
            match mode:
                case ForbidMode.BEHAVIOUR:
                    forbidden_behaviours = LTLfParser()(f'!({" | ".join(behaviours)})') if len(behaviours) > 0 else None
                case ForbidMode.PLAN:
                    forbidden_behaviours = None #LTLfParser()(f'({" | ".join(behaviours)})') if len(behaviours) > 0 else None
            forbid_plans    = LTLfParser()(f'!({" | ".join(plans_formula)})') if len(plans_formula) > 0 else None
            plan, behaviour = self.planner.search(forbidden_behaviours, forbid_plans)
            if len(plan) == 0 or (plan, behaviour) in self.diverse_plans: break
            behaviours    += [f'({behaviour})']
            plans_formula += [self.bspace.extract_plan(plan)]
            # remove duplicates.
            behaviours     = list(set(behaviours))
            plans_formula  = list(set(plans_formula))
            self.diverse_plans.append((plan, behaviour))
    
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