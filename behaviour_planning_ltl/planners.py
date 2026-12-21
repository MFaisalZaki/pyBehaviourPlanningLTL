"""The behaviour planners: B-Coverage and greedy B-MaxSum, both searching the behaviour space
directly, plus the round-robin fill they share when the bound admits fewer than k behaviours."""
from dataclasses import dataclass, field
from itertools import islice

from more_itertools import roundrobin
from planiverse.planners.width.result import Budget

COMPLETE = 'complete'        # k plans returned
EXHAUSTED = 'exhausted'      # fewer than k plans exist within the cost bound
UNSOLVABLE = 'unsolvable'    # the reference planner found no plan
TIMED_OUT = 'timeout'        # the deadline passed; the plans found so far are returned


@dataclass
class DiversePlanningResult:
    indicator: str
    plans: list
    status: str
    optimal_length: int = None      # the reference (by default the shortest) plan length
    horizon: int = None             # the cost bound
    expansions: int = 0             # search nodes expanded by this call
    simulator_expansions: int = 0   # states the simulator expanded for it (cached across calls)
    logs: list = field(default_factory=list)

    def __len__(self):
        return len(self.plans)

    def __iter__(self):
        return iter(self.plans)


class DiversePlanner:
    """`plan(k)` returns up to `k` plans within the space's cost bound, chosen by the
    subclass's indicator. `on_plan` is called with every plan as soon as it is taken, so a
    caller stopped before `plan` returns still has them."""

    indicator = ''

    def __init__(self, space):
        self.space = space
        self.logs = []

    def plan(self, k, timeout=None, on_plan=None):
        if k < 1:
            raise ValueError(f"The number of plans must be positive, got {k}")
        space, plans, self.logs = self.space, [], []
        nodes, states = space.expanded, space.cache.statistics.expansions
        budget = Budget(max_seconds=timeout).start()

        def take(plan):
            plans.append(plan)
            if on_plan is not None:
                on_plan(plan)

        status = space.prepare(budget)
        if status is None:
            self.logs.append(f'Shortest plan has {space.shortest} actions; cost bound {space.cost_bound}.')
            try:
                self._select(k, take, budget)
                if len(plans) < k:
                    self.logs.append(f'{len(plans)} distinct behaviours within the cost bound.')
                    self._fill(k, plans, take, budget)
                status = COMPLETE if len(plans) >= k else EXHAUSTED
            except TimeoutError:
                status = TIMED_OUT
                self.logs.append(f'Timed out with {len(plans)} plans.')
        else:
            self.logs.append('Timed out looking for the shortest plan.' if status == TIMED_OUT
                             else 'The reference planner found no plan.')
        self.logs.append(f'{space.expanded - nodes} search nodes expanded.')
        return DiversePlanningResult(self.indicator, plans, status, space.shortest, space.cost_bound,
                                     space.expanded - nodes, space.cache.statistics.expansions - states,
                                     self.logs)

    def _select(self, k, take, budget):
        """Take up to `k` plans of distinct behaviours; raise TimeoutError when out of time."""
        raise NotImplementedError

    def _doomed(self, node, held):
        return any(self.space.upper(node, h) == 0 for h in held)

    def _fill(self, k, plans, take, budget):
        """Further plans of the held behaviours, one per behaviour per round."""
        self.space.complete(budget)
        taken = {tuple(p.actions) for p in plans}
        rounds = roundrobin(*(self.space.plans_of(p.behaviour) for p in list(plans)))
        for plan in islice((p for p in rounds if tuple(p.actions) not in taken), k - len(plans)):
            take(plan)
        if len(plans) < k:
            self.logs.append(f'Only {len(plans)} plans exist within the cost bound.')


class BCoveragePlanner(DiversePlanner):
    """One plan per distinct behaviour, as many as `k`, in a single breadth-first pass.

    A goal whose behaviour is new is taken, and being met first it is a cheapest plan of
    that behaviour, as extract_B-Coverage asks. A node doomed to a held behaviour is pruned
    the moment it is generated: none of its completions could add a behaviour.
    """

    indicator = 'B-Coverage'

    def _select(self, k, take, budget):
        space, held = self.space, []
        for goal in space.search(lambda node: 0, lambda node: self._doomed(node, held), budget):
            take(space.shortest_plan(goal))
            held.append(space.behaviour(goal))
            if len(held) == k:
                return


class BMaxSumPlanner(DiversePlanner):
    """Greedy extract_B-MaxSum by branch and bound. The first plan is a shortest one; each
    next one has a new behaviour maximising the marginal gain, the sum of psi_M to the held
    behaviours, and is shortest among equals. A node's priority is the sum of its upper
    bounds to the held behaviours (exact at a goal), so the first goal popped is optimal."""

    indicator = 'B-MaxSum'

    def _select(self, k, take, budget):
        space, held = self.space, []
        while len(held) < k:
            incumbent = []

            def gain(node):
                # Rounded so that sums of the same dissimilarities taken in another order tie.
                return round(sum((space.upper(node, h) for h in held), 0.0), 9)

            def prune(node):
                if self._doomed(node, held):
                    return True
                if incumbent and gain(node) < gain(incumbent[0]):
                    return True
                if node.goal and (not incumbent or gain(node) > gain(incumbent[0])):
                    incumbent[:] = [node]
                return False

            try:
                goal = next(space.search(gain, prune, budget), None)
            except TimeoutError:
                if incumbent:
                    self._take(incumbent[0], gain, held, take, ' (may not be the best gain)')
                raise
            if goal is None:
                return
            self._take(goal, gain, held, take)

    def _take(self, goal, gain, held, take, note=''):
        take(self.space.shortest_plan(goal))
        self.logs.append(f'Plan {len(held) + 1}: marginal B-MaxSum gain {gain(goal)}{note}.')
        held.append(self.space.behaviour(goal))
