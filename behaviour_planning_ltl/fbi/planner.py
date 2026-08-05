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
        self.config = config if config is not None else SearchConfig()
        self.behaviour_space = BehaviorSpaceLTL(env, f, config=self.config)
        self.wall_time_seconds = None

    def __behaviour_generator__(self, planset, deadline=None, batch=1, rejected=()):
        # note that the assumption for this planner is reversed, so if we want to forbid behaviours,
        # then the trace should be sat, thus do not negate the formulae.
        assumptions = defaultdict(list)
        for plan in planset:
            assumptions['behaviours'].append(f"({plan.behaviour})")
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")
        # Plans returned with an already-recorded behaviour (possible under
        # trap_pruning, where satisfying prefixes are no longer cut) are forbidden
        # as plans so the search moves past them, but contribute no behaviour.
        for plan in rejected:
            assumptions['plans'].append(f"({' & '.join(plan.actions_sequence_ltl)})")

        return self.behaviour_space.check(assumptions, batch, deadline)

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
        started = time.monotonic()
        self.behaviour_count = 0
        rejected = []
        try:
            # Only the trap cut and the cell heuristics can resurface a plan whose
            # behaviour is already recorded; there the recorded behaviour string is
            # the arbiter of distinctness. The default modes cannot (and the naive
            # baseline deliberately collects duplicate-'false' plans), so they keep
            # the published add-everything loop.
            dedupe = self.config.trap_pruning or self.config.fill_cells_per_search
            while len(self.plan_set) < k :
                batch = k - len(self.plan_set) if self.config.fill_cells_per_search else 1
                plans = self.__behaviour_generator__(self.plan_set, deadline, batch, rejected)
                if not plans: break
                known = {p.behaviour for p in self.plan_set}
                added = False
                newly_rejected = 0
                for plan in plans:
                    if dedupe and plan.behaviour in known:
                        rejected.append(plan)
                        newly_rejected += 1
                        continue
                    known.add(plan.behaviour)
                    self.plan_set.add(plan)
                    self.behaviour_count += 1
                    added = True
                    if len(self.plan_set) >= k: break
                if not added and newly_rejected == 0: break

            # leverage the top-k to generate the remaining plans all at once.
            self.plan_set.update(self.__plan_generator__(self.plan_set, abs(k - len(self.plan_set)), deadline))
        finally:
            self.wall_time_seconds = time.monotonic() - started
        return self.plan_set

    def metrics(self):
        """Search-effort counters for the last plan() call: how much simulator work
        each behaviour cost, and how many plans a call budget bought."""
        counters = dict(self.behaviour_space.metrics)
        behaviours = len(set(p.behaviour for p in self.plan_set))
        plans = len(self.plan_set)
        calls = counters.get('simulator_calls', 0)
        counters.update({
            'plans_found': plans,
            'behaviours_found': behaviours,
            'wall_time_seconds': self.wall_time_seconds,
            'simulator_calls_per_behaviour': (calls / behaviours) if behaviours else None,
            'plans_per_1k_simulator_calls': (1000.0 * plans / calls) if calls else None,
        })
        return counters
