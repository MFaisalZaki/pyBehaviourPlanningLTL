import sys
from enum import Enum
from itertools import chain

from flloat.parser.ltlf import LTLfParser

from .utilities import AStarPlanner, GreedyPlanner, IWKPlanner, simulate_plan, check_goal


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

        self.plans_ltl_formula = None
        self.behaviours_ltl_formula = None
        self.generated_behaviours = 0

        self.ltl_parser = LTLfParser()
        
    def plan(self, required_plancount = sys.maxsize, qbound = 1.0):
        # try to solve the problem.
        # plan = self.planner.search(None, None)
        plan = self.planner.search()
        if len(plan) == 0: return []
        self.diverse_plans.append((plan[0], self.bspace.infer_behaviour(plan[0])))
        if len(self.bspace.dims) > 0: self.core(ForbidMode.BEHAVIOUR, required_plancount, qbound)
        if len(self.diverse_plans) < required_plancount: self.core(ForbidMode.PLAN, required_plancount, qbound)
        return self.diverse_plans

    def core(self, mode, required_plancount, qbound):
        while len(self.diverse_plans) < required_plancount:
            # behaviours_formulas     = sorted(map(lambda p: p[1], self.diverse_plans))
            # self.behaviours_formulas    = sorted(map(lambda p: f'F({p[1]})', self.diverse_plans))
            self.plans_ltl_formula      = self.ltl_parser(f'({" | ".join(map(lambda p: self.bspace.extract_plan(p[0]), self.diverse_plans))})')
            # self.behaviours_ltl_formula = self.ltl_parser(f'({" | ".join(sorted(map(lambda p: f"({p[1]})", self.diverse_plans)))})' if len(self.bspace.dims) > 0 else 'true') 
            self.behaviours_ltl_formula = [self.ltl_parser(b) for b in sorted(map(lambda p: f"({p[1]})", self.diverse_plans))] if len(self.bspace.dims) > 0 else []
            match mode:
                case ForbidMode.BEHAVIOUR:
                    plan = self.planner.search(self.__prune_node_with_known_behaviour__)
                    if len(plan) == 0: break
                    plan  = plan.pop()
                    self.diverse_plans.append((plan, self.bspace.infer_behaviour(plan)))
                    assert not len(set(map(lambda p: p[1], self.diverse_plans))) < len(self.diverse_plans), 'Repeated behaviour generated.'
                    print(f'Found {len(self.diverse_plans)} behaviours.')
                case ForbidMode.PLAN:
                    self.generated_behaviours = set(filter(lambda b: b != '', map(lambda p: p[1], self.diverse_plans)))
                    print(f'Generating the remaining plans: {required_plancount - len(self.diverse_plans)}')
                    plans = self.planner.search(self.__prune_node_with_unkown_behaviour__, required_plancount - len(self.diverse_plans))
                    if len(plans) == 0: break
                    self.diverse_plans.extend([(p, self.bspace.infer_behaviour(p)) for p in plans])
                    # Now remove the plans with unknown behaviours.
                    # There is an issue with the cost dimension that triggers this bug.
                    self.diverse_plans = list(filter(lambda b: (b[-1] == '') or (b[-1] in self.generated_behaviours), self.diverse_plans))
                    assert not len(set(filter(lambda b: b != '', map(lambda p: p[1], self.diverse_plans)))) > len(self.generated_behaviours), 'Found more than the original behaviour generated.'
                    print(f'Found more {len(plans)} plans.')
                    break
        assert not len(set(map(lambda p: str(p[0]), self.diverse_plans))) < len(self.diverse_plans), 'Repeated plan generated.'
    
    def __prune_node_with_known_behaviour__(self, ltl_trace):
        # To prune a node, it should meet one of the following conditions:
        # 1. The behaviour is repeated.
        # 2. The plan is repeated.
        # Check if the plan is repeated.
        # We need the full actions to check if the plan is repeated. That is why we are passing the 
        # last trace only.
        return any([any([b.truth(ltl_trace) for b in self.behaviours_ltl_formula]), self.plans_ltl_formula.truth([ltl_trace[-1]])])
        # return any([self.behaviours_ltl_formula.truth(ltl_trace), self.plans_ltl_formula.truth([ltl_trace[-1]])])
    
    def __prune_node_with_unkown_behaviour__(self, ltl_trace):
        # This function makes sure that the planner won't generate a repeated plan or unknown behaviour.
        # TODO: I need to debug the behaviour formula.
        # return self.plans_ltl_formula.truth([ltl_trace[-1]])
        # if any([not b.truth([ltl_trace[-1]]) for b in self.behaviours_ltl_formula]):
        #     pass

        return self.plans_ltl_formula.truth([ltl_trace[-1]])
        # if : return True
        # return False
        # if self.behaviours_ltl_formula.truth(ltl_trace):
        #     pass
        # return all([self.behaviours_ltl_formula.truth(ltl_trace), self.plans_ltl_formula.truth([ltl_trace[-1]])])
    
    def validate(self, plan):
        init_state, _ = self.env.reset()
        states = simulate_plan(self.env, plan)
        return check_goal(states[-1], init_state.goal)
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