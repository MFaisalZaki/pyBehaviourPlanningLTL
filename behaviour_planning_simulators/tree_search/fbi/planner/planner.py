import sys
from enum import Enum

from flloat.parser.ltlf import LTLfParser

from .utilities import AStarPlanner, GreedyPlanner, IWKPlanner


class ForbidMode(Enum):
    BEHAVIOUR = 1
    PLAN      = 2

class ForbidBehaviourIterativeOverSimulator:
    def __init__(self, env, planner, bspace_cfg):
        
        self.env = env
        self.bspace = None
        self.planner = self.__init__planner__(planner, self.env, self.bspace)

        self.diverse_plans = [] # A List to store the generated plans.
        self.log_msg       = [] # A List to store the log messages.
        self.diverse_plans_actions_sequence = set() # A Set to store the actions sequence of the generated plans.
    
    def __init__planner__(self, planner, env, bspace):
        match planner:
            case "astar":
                return AStarPlanner(env, bspace)
            case "greedy":
                return GreedyPlanner(env, bspace)
            case "iwk":
                return IWKPlanner(env, bspace)
            case _:
                raise ValueError(f"Unknown planner: {planner}")
        
    def plan(self, required_plancount = sys.maxsize, qbound = 1.0):
        self.core(ForbidMode.BEHAVIOUR, required_plancount, qbound)
        return self.diverse_plans
        pass

    def core(self, mode, required_plancount, qbound):
        plan, behaviour = self.planner.search(None)
        if plan is None: return
        behaviours = [f'({behaviour})']
        generated_plans = [(plan, behaviour)]
        while len(behaviours) > 0 and len(generated_plans) < required_plancount:
            forbidden_behaviours = f'!({" | ".join(behaviours)})'
            plan, behaviour = self.planner.search(LTLfParser()(forbidden_behaviours))
            if plan is None: break
            behaviours += [f'({behaviour})']
            generated_plans.append((plan, behaviour))
        return generated_plans
    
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