"""B-Coverage and greedy B-MaxSum, searching the behaviour space directly, and the round-robin
fill they share when the bound admits fewer than k behaviours."""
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
    simulator_expansions: int = 0   # states the simulator expanded for it
    logs: list = field(default_factory=list)

    def __len__(self):
        return len(self.plans)

    def __iter__(self):
        return iter(self.plans)


class DiversePlanner:
    """`plan(k)` returns up to `k` plans within the cost bound, chosen for the subclass's
    indicator; `on_plan` sees each plan as it is taken."""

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
        if space.width and status in (EXHAUSTED, UNSOLVABLE):
            self.logs.append(f'Novelty pruning (width {space.width}) makes the search incomplete: '
                             'more plans may exist.')
        self.logs.append(f'{space.expanded - nodes} search nodes expanded.')
        return DiversePlanningResult(self.indicator, plans, status, space.shortest, space.cost_bound,
                                     space.expanded - nodes, space.cache.statistics.expansions - states,
                                     self.logs)

    def _fill(self, k, plans, take, budget):
        self.space.complete(budget)
        taken = {tuple(p.actions) for p in plans}
        rounds = roundrobin(*(self.space.plans_of(p.behaviour) for p in list(plans)))
        for plan in islice((p for p in rounds if tuple(p.actions) not in taken), k - len(plans)):
            take(plan)
        if len(plans) < k:
            self.logs.append(f'Only {len(plans)} plans exist within the cost bound.')


class BCoveragePlanner(DiversePlanner):
    """One breadth-first pass: each goal with a new behaviour is taken, a cheapest plan of it
    since it is met first. A node all of whose possible behaviours are held is pruned."""

    indicator = 'B-Coverage'

    def _select(self, k, take, budget):
        space, held = self.space, set()
        for goal in space.search(lambda node: 0, lambda node: space.covered(node, held), budget):
            take(space.shortest_plan(goal))
            held.add(space.behaviour(goal))
            if len(held) == k:
                return


class BMaxSumPlanner(DiversePlanner):
    """Greedy extract_B-MaxSum by branch and bound. The first plan is a shortest one; each next
    has a new behaviour maximising the sum of psi_M to the held ones, shortest among equals.
    Priorities are upper bounds on that gain (exact at a goal), so the first goal popped is best."""

    indicator = 'B-MaxSum'

    def _select(self, k, take, budget):
        space, held = self.space, []
        while len(held) < k:
            incumbent = []

            def gain(node):
                # Rounded so that sums of the same dissimilarities in another order tie.
                return round(sum((space.upper(node, h) for h in held), 0.0), 9)

            def prune(node):
                if space.covered(node, held) or (incumbent and gain(node) < gain(incumbent[0])):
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
