from behaviour_planning_simulators.tree_search.bss.behaviour_space.space_encoders.basic import BehaviourSpaceTreeSearch


class BehaviourCountTreeSearch:
    def __init__(self, env, dims, planlist):
        self.bspace = BehaviourSpaceTreeSearch(env, dims)
        self.planbehaviourmap = list(map(lambda p: (p, self.bspace.infer_behaviour(p)), planlist))
        self.colleted_behaviours = set(map(lambda plan: plan[-1], self.planbehaviourmap))

    def count(self):
        return len(self.colleted_behaviours)
    
    def logs(self):
        return ['There is no logging for bspace']
    
    def get_dimensions_domains(self):
        return self.bspace.get_dimensions_domains()
