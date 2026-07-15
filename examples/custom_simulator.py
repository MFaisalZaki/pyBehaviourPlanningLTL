"""Plan diversely over a hand-written simulator with a custom behaviour dimension.

A delivery robot must reach the depot. Two routes exist; each is a distinct
behaviour under the RouteTreeSearch dimension defined below.

    start ──> a1 ──> a2 ──┐
      │                   ├──> depot
      └────> b1 ──────────┘

Run with:
    python examples/custom_simulator.py
"""

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner


class Move:
    """Actions are hashed into the search tree, so they need __eq__ and __hash__."""

    def __init__(self, destination):
        self.destination = destination

    def __str__(self):
        return f"move({self.destination})"

    __repr__ = __str__

    def __eq__(self, other):
        return isinstance(other, Move) and other.destination == self.destination

    def __hash__(self):
        return hash(("move", self.destination))


class State:
    """`literals` must be hashable: the search uses it for the visited set and for
    novelty pruning. Keeping `visited_*` atoms makes each step add a new literal."""

    def __init__(self, at, visited):
        self.at = at
        self.visited = frozenset(visited)
        self.literals = frozenset({f"at_{at}"} | {f"visited_{v}" for v in visited})

    def __repr__(self):
        return f"State(at={self.at})"


class DeliveryEnv:
    """The five methods below are the whole simulator interface the planner uses."""

    EDGES = {"start": ["a1", "b1"], "a1": ["a2"], "a2": ["depot"], "b1": ["depot"], "depot": []}
    WAYPOINTS = ["a1", "a2", "b1"]

    def reset(self):
        return State("start", {"start"}), {}

    def successors(self, state):
        return [(Move(d), State(d, state.visited | {d})) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at == "depot"

    def is_terminal(self, state):
        # Terminal states are never expanded, so a goal state must not be terminal
        # or the search will discard the plan before it is recognised.
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = State(action.destination, state.visited | {action.destination})
            trace.append(state)
        return trace


class RouteTreeSearch(DimensionConstructorTreeSearch):
    """Behaviour = the set of waypoints the route passes through."""

    def __init__(self, additional_information):
        super().__init__("RouteTreeSearch", additional_information)

    def extract_ltl(self, t, action_trace, states_trace):
        atoms = {
            f"visited_{w}": (f"visited_{w}" in states_trace.literals)
            for w in DeliveryEnv.WAYPOINTS
        }
        atoms[self.plan_found_str] = self.env.is_goal(states_trace)
        return atoms

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        # Each ltl_trace entry is merged across every dimension and also carries
        # auto-generated action_* atoms, so select only the atoms this dimension owns.
        last = ltl_trace[-1]
        mine = [f"visited_{w}" for w in DeliveryEnv.WAYPOINTS] + [self.plan_found_str]
        formula = f"FG({' & '.join(atom if last[atom] else f'!{atom}' for atom in mine)})"
        self.var_domain_values.add(formula)
        return formula


def main():
    env = DeliveryEnv()
    dimensions = [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]

    plans = ForbiddenBehaviorLTLPlanner(env, dimensions).plan(2)

    print(f"found {len(plans)} plans / {len(set(p.behaviour for p in plans))} behaviours")
    for plan in sorted(plans, key=lambda p: len(p.actions)):
        print("\n  route:     " + " -> ".join(map(str, plan.actions)))
        print(f"  behaviour: {plan.behaviour}")


if __name__ == "__main__":
    main()
