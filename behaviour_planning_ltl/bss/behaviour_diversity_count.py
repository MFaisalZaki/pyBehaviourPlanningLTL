
from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL

class BehaviourDiversityCount:
    def __init__(self, env, planlist, f):
        self.env       = env
        self.planslist = list(planlist)
        self.features  = f
        self.colleted_behaviours = set()
        self.behaviour_space = BehaviorSpaceLTL(env, f)
    
    def count(self):
        for idx, plan in enumerate(self.planslist):
            behaviour = self.behaviour_space.plan_behaviour(plan)
            setattr(self.planslist[idx], 'behaviour', behaviour)
            self.colleted_behaviours.add(behaviour)
        return len(self.colleted_behaviours)
