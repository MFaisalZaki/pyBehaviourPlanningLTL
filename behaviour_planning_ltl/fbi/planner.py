import time
from collections import defaultdict
from behaviour_planning_ltl.bss.behaviour_space import BehaviorSpaceLTL
from behaviour_planning_ltl.bss.search_config import SearchConfig

class ForbiddenBehaviorLTLPlanner:
    def __init__(self, env, f, config=None):
        # Total wall-clock budget for one plan() call, in seconds. Set to None to disable.
        # Memory is not bounded in-process: cap it with SLURM/ulimit around the run.
        self.solver_timeout = 1800
        self.plan_set = set()
        self.config = config or SearchConfig()
        self.behaviour_space = BehaviorSpaceLTL(env, f, config=self.config)

    def __behaviour_generator__(self, planset, deadline=None, want=1):
        # note that the assumption for this planner is reversed, so if we want to forbid behaviours,
        # then the trace should be sat, thus do not negate the formulae.
        assumptions = defaultdict(list)
        for plan in planset:
            assumptions['behaviours'].append(f"({plan.behaviour})")
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")

        return self.behaviour_space.check(assumptions, want, deadline)

    def __plan_generator__(self, planset, k, deadline=None):
        if k == 0: return set()
        assumptions = defaultdict(list)
        assumptions['behaviours'].append("(false)")
        for plan in planset:
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")
        _generated_plans = self.behaviour_space.check(assumptions, k, deadline, mode="fill")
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
            # In archive mode one search fills many behaviour cells, so ask for the whole
            # remainder at once; the loop still mops up if it comes back short.
            want = (k - len(self.plan_set)) if self.config.collect == "archive" else 1
            plans = self.__behaviour_generator__(self.plan_set, deadline, want)
            if not plans: break
            self.plan_set.update(plans)
            self.behaviour_count += len(plans)

        # leverage the top-k to generate the remaining plans all at once.
        self.plan_set.update(self.__plan_generator__(self.plan_set, abs(k - len(self.plan_set)), deadline))
        return self.plan_set

    def metrics_report(self):
        """Search-effort report alongside BehaviourDiversityCount: how much simulator
        the diversity cost. Simulator calls per behaviour found and plans found per call
        budget are the headline rates."""
        metrics = self.behaviour_space.metrics
        behaviours = len(set(getattr(p, 'behaviour', None) for p in self.plan_set) - {None})
        calls = metrics.simulator_calls
        report = metrics.as_dict()
        report.update({
            "behaviours_found": behaviours,
            "plans_found": len(self.plan_set),
            "simulator_calls_per_behaviour": calls / behaviours if behaviours else None,
            "plans_per_1k_simulator_calls": 1000.0 * len(self.plan_set) / calls if calls else None,
        })
        return report
