"""Diverse plans over a hand-written simulator.

A courier starts at the hub, must collect parcels pA and pB and bring them to the depot.
Each road can be driven by truck or by bike (the drone flies only some of them), an
optional parcel pC waits at C, and the river is a dead end.

        A ─────── depot
      / | \\        |
  hub   |  river   |
      \\ |          |
        B ─── C ───┘

The environment implements the five methods the planner uses: reset, successors, is_goal,
is_terminal and simulate. States need hashable `literals`, and actions must be hashable.

Run with:
    python examples/custom_simulator.py
"""
from behaviour_planning_ltl import BehaviourSpace, BMaxSumPlanner, BCoveragePlanner, Indicators, LTLDimension

ROADS = {('hub', 'A'), ('hub', 'B'), ('A', 'B'), ('A', 'depot'), ('B', 'C'), ('C', 'depot'),
         ('A', 'river')}
DRONE = {('A', 'depot'), ('B', 'C')}
PARCELS = {'A': 'pA', 'B': 'pB', 'C': 'pC'}


class State:
    def __init__(self, at, parcels):
        self.at, self.parcels = at, frozenset(parcels)
        self.literals = frozenset({f'at({at})'} | {f'has({p})' for p in self.parcels})

    def __repr__(self):
        return f'State({self.at}, {sorted(self.parcels)})'


class DeliveryEnv:
    def __init__(self, goal_parcels=('pA', 'pB')):
        self.goal_parcels = set(goal_parcels)

    def reset(self):
        return State('hub', ()), {}

    def successors(self, state):
        children = []
        for a, b in sorted(ROADS):
            for src, dst in ((a, b), (b, a)):
                if src == state.at:
                    vehicles = ('bike', 'truck') + (('drone',) if (a, b) in DRONE else ())
                    child = State(dst, state.parcels | ({PARCELS[dst]} if dst in PARCELS else set()))
                    children += [(f'move({v}, {src}, {dst})', child) for v in vehicles]
        return children

    def is_goal(self, state):
        return state.at == 'depot' and self.goal_parcels <= state.parcels

    def is_terminal(self, state):
        return state.at == 'river'

    def simulate(self, actions):
        trace = [self.reset()[0]]
        for action in actions:
            trace.append(dict(self.successors(trace[-1]))[action])
        return trace


FEATURES = [
    ('go', {'events': ['has(pA)', 'has(pB)', 'has(pC)']}),
    ('ru', {'pattern': r'move\((\w+)', 'resources': ['bike', 'truck', 'drone']}),
]

# A dimension of your own needs no subclass: named LTLf properties and the atoms true at a step.
ROUTE = LTLDimension('route', {'via_c': 'F(at_c)', 'back_at_hub': 'X(F(at_hub))'},
                     lambda action, state: {f'at_{state.at.lower()}'})


def main():
    space = BehaviourSpace(DeliveryEnv(), FEATURES + [ROUTE], quality_bound=1.5)
    for planner in (BCoveragePlanner(space), BMaxSumPlanner(space)):
        result = planner.plan(5)
        print(f'{result.indicator}: {result.status}, {len(result)} plans, '
              f'B-MaxSum {Indicators(space).b_maxsum(result.plans):.3f}')
        for plan in result:
            print(f'  {plan.behaviour}  {" ; ".join(plan.actions)}')
            print(f'      {plan.behaviour_str}')


if __name__ == '__main__':
    main()
