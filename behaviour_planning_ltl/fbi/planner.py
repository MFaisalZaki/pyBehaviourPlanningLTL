from collections import defaultdict
from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL

class ForbiddenBehaviorLTLPlanner:
    def __init__(self, env, f):
        self.solver_timeout     = 1800  # seconds
        self.solver_memorylimit = 16  # GB
        self.plan_set = set()
        self.behaviour_space = BehaviorSpaceLTL(env, f)
    
    def __behaviour_generator__(self, planset):
        # note that the assumption for this planner is reversed, so if we want to forbid behaviours,
        # then the trace should be sat, thus do not negate the formulae.
        assumptions = defaultdict(list)
        for plan in planset:
            assumptions['behaviours'].append(f"({plan.behaviour})")
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")
        
        return next(iter(self.behaviour_space.check(assumptions, 1, self.solver_timeout, self.solver_memorylimit)), None)

    def __plan_generator__(self, planset, k):
        if len(planset) >= k: return set()
        assumptions = defaultdict(list)
        for plan in planset:
            # assumptions['behaviours'].append(f"!({plan.behaviour})")
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")
        _generated_plans = self.behaviour_space.check(assumptions, k, self.solver_timeout, self.solver_memorylimit)
        assert len(planset) >= len(set(p.behaviour for p in _generated_plans)), 'Generated plans contain new behaviours.'
        return set(_generated_plans)

    def plan(self, k):
        self.behaviour_count = 0
        while len(self.plan_set) < k :
            plan = self.__behaviour_generator__(self.plan_set)
            if plan is None: break
            self.plan_set.add(plan)
            self.behaviour_count += 1

        # leverage the top-k to generate the remaining plans all at once.
        self.plan_set.update(self.__plan_generator__(self.plan_set, abs(k - len(self.plan_set))))
        return self.plan_set