import time
from collections import defaultdict
from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL

class ForbiddenBehaviorLTLPlanner:
    def __init__(self, env, f, config=None):
        # Total wall-clock budget for one plan() call, in seconds. Set to None to disable.
        # Memory is not bounded in-process: cap it with SLURM/ulimit around the run.
        self.solver_timeout = 1800
        self.plan_set = set()
        # config is a bss.search_configuration.SearchConfiguration; None keeps the
        # published planner exactly (trace-mode pruning, literals closed list, IW).
        self.behaviour_space = BehaviorSpaceLTL(env, f, config=config)

    def __behaviour_generator__(self, planset, deadline=None):
        # note that the assumption for this planner is reversed, so if we want to forbid behaviours,
        # then the trace should be sat, thus do not negate the formulae.
        assumptions = defaultdict(list)
        for plan in planset:
            assumptions['behaviours'].append(f"({plan.behaviour})")
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")
            # The same behaviour, split per dimension: what reachable_values() and the
            # h_B heuristic consume. Absent on plans built by hand; that only costs the
            # early prune its structured view, never soundness.
            if getattr(plan, 'behaviour_values', None):
                assumptions['behaviour_values'].append(plan.behaviour_values)

        return next(iter(self.behaviour_space.check(assumptions, 1, deadline)), None)

    def __plan_generator__(self, planset, k, deadline=None):
        if k == 0: return set()
        assumptions = defaultdict(list)
        assumptions['behaviours'].append("(false)")
        for plan in planset:
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")
        _generated_plans = self.behaviour_space.check(assumptions, k, deadline)
        assert len(planset) >= len(set(p.behaviour for p in _generated_plans)), 'Generated plans contain new behaviours.'
        return set(_generated_plans)

    def plan(self, k):
        """Returns at most k behaviourally diverse plans.

        Raises TimeoutError if solver_timeout is exceeded; plans found so far are still
        available on self.plan_set.
        """
        deadline = None if self.solver_timeout is None else time.monotonic() + self.solver_timeout
        self.behaviour_count = 0
        while len(self.plan_set) < k :
            plan = self.__behaviour_generator__(self.plan_set, deadline)
            if plan is None: break
            self.plan_set.add(plan)
            self.behaviour_count += 1
            self.behaviour_space.statistics.record_discovery('behaviour')

        # leverage the top-k to generate the remaining plans all at once.
        self.plan_set.update(self.__plan_generator__(self.plan_set, abs(k - len(self.plan_set)), deadline))
        return self.plan_set

    def statistics(self):
        """Simulator-call accounting for the plan() call(s) so far: calls per behaviour
        found and the discovery log behind plans-per-budget, alongside whatever
        BehaviourDiversityCount reports about the returned plans."""
        return self.behaviour_space.statistics.as_dict()
