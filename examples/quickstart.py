"""Behaviourally diverse plans for a Planiverse game.

Puzznic level 1: slide blocks until every pair of the same colour has been cleared. The
behaviour of a plan is an LTLf formula: whether and in which order the two colours are
cleared, which of the four directions the cursor moves in, and how long the plan is.

Run with:
    python examples/quickstart.py
"""
from planiverse.environments import make

from behaviour_planning_ltl import BehaviourSpace, BMaxSumPlanner, BCoveragePlanner, Indicators

FEATURES = [
    ('go', {'events': ['cleared(box-1', 'cleared(box-2']}),
    ('ru', {'pattern': r'^[a-z]+', 'resources': ['left', 'right', 'up', 'down']}),
    'cost',
]


def main():
    space = BehaviourSpace(make('puzznic', index=0), FEATURES, quality_bound=1.2)
    indicators = Indicators(space)
    for planner in (BCoveragePlanner(space), BMaxSumPlanner(space)):
        result = planner.plan(5, timeout=60)
        print(f'{result.indicator}: {result.status}, {len(result)} plans, shortest '
              f'{result.optimal_length}, cost bound {result.horizon}, '
              f'B-Coverage {indicators.b_coverage(result.plans)}, '
              f'B-MaxSum {indicators.b_maxsum(result.plans):.3f}')
        for plan in result:
            print(f'  {plan.behaviour_str}\n      {" ".join(plan.actions)}')


if __name__ == '__main__':
    main()
