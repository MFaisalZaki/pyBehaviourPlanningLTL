"""Dependency-free simulators: the ``toy`` track.

They mirror the environments the core test suite plans over, so a sweep over
this track finishes in seconds with nothing installed beyond ``flloat`` — the
same role the ``tests/pddl`` fixtures play for aspbench's smoke test. Each
factory returns ``(env, dimensions)``.
"""

from __future__ import annotations

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch


class Move:
    def __init__(self, destination):
        self.destination = destination

    def __str__(self):
        return f"move({self.destination})"

    __repr__ = __str__

    def __eq__(self, other):
        return isinstance(other, Move) and other.destination == self.destination

    def __hash__(self):
        return hash(("move", self.destination))


class GraphState:
    def __init__(self, at, visited):
        self.at = at
        self.visited = frozenset(visited)
        self.literals = frozenset({f"at_{at}"} | {f"visited_{v}" for v in visited})

    def __repr__(self):
        return f"GraphState(at={self.at})"


class GraphEnv:
    """Two routes to the depot: exactly two behaviours under the route dimension."""

    EDGES = {"start": ["a1", "b1"], "a1": ["a2"], "a2": ["depot"], "b1": ["depot"], "depot": []}
    WAYPOINTS = ["a1", "a2", "b1"]
    GOALS = ("depot",)

    def reset(self):
        return GraphState("start", {"start"}), {}

    def successors(self, state):
        return [(Move(d), GraphState(d, state.visited | {d})) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at in self.GOALS

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = GraphState(action.destination, state.visited | {action.destination})
            trace.append(state)
        return trace


class ThreeRouteEnv(GraphEnv):
    """Two routes of cost 2 plus one of cost 3: separates forbid-behaviour from
    plain top-k under the cost dimension."""

    EDGES = {"start": ["a1", "b1", "c1"], "a1": ["a2"], "a2": ["depot"],
             "b1": ["depot"], "c1": ["depot"], "depot": []}
    WAYPOINTS = ["a1", "a2", "b1", "c1"]


class RevisitState:
    def __init__(self, at, has_key):
        self.at = at
        self.has_key = has_key
        self.literals = frozenset({f"at_{at}"} | ({"has_key"} if has_key else set()))

    def __repr__(self):
        return f"RevisitState(at={self.at}, has_key={self.has_key})"


class RevisitEnv:
    """The only plan passes back through an already-seen state — the shape the
    default IW novelty rule cannot solve (docs/05-troubleshooting.md)."""

    EDGES = {"start": ["hall"], "hall": ["key_room", "door"], "key_room": ["hall"], "door": []}

    def reset(self):
        return RevisitState("start", False), {}

    def successors(self, state):
        successors = []
        for destination in self.EDGES[state.at]:
            if destination == "door" and not state.has_key:
                continue
            successors.append(
                (Move(destination),
                 RevisitState(destination, state.has_key or destination == "key_room")))
        return successors

    def is_goal(self, state):
        return state.at == "door"

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = RevisitState(action.destination, state.has_key or action.destination == "key_room")
            trace.append(state)
        return trace


class PositionState:
    def __init__(self, at):
        self.at = at
        self.literals = frozenset({f"at_{at}"})

    def __repr__(self):
        return f"PositionState({self.at})"


class PassThroughEnv:
    """start -> g1 -> g2 with both g1 and g2 goals: the cost-2 plan must pass
    through the goal the cost-1 plan ends at. Separates the legacy behaviour cut
    from trap pruning (docs/06-search-configuration.md)."""

    EDGES = {"start": ["g1"], "g1": ["g2"], "g2": []}

    def reset(self):
        return PositionState("start"), {}

    def successors(self, state):
        return [(Move(d), PositionState(d)) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at in ("g1", "g2")

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = PositionState(action.destination)
            trace.append(state)
        return trace


class RouteTreeSearch(DimensionConstructorTreeSearch):
    """Behaviour = which waypoints the route passes through."""

    def __init__(self, additional_information):
        super().__init__("RouteTreeSearch", additional_information)
        self.waypoints = additional_information.get("waypoints", GraphEnv.WAYPOINTS)

    def extract_ltl(self, t, action_trace, states_trace):
        atoms = {f"visited_{w}": (f"visited_{w}" in states_trace.literals) for w in self.waypoints}
        atoms[self.plan_found_str] = self.env.is_goal(states_trace)
        return atoms

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        last = ltl_trace[-1]
        mine = [f"visited_{w}" for w in self.waypoints] + [self.plan_found_str]
        formula = f"FG({' & '.join(atom if last[atom] else f'!{atom}' for atom in mine)})"
        self.var_domain_values.add(formula)
        return formula


def make_toy_env(envname: str, index: int):
    """(env, dimensions) for a toy task. ``index`` is accepted for interface
    parity; every toy environment has a single instance."""
    if envname == 'toy-graph':
        env = GraphEnv()
        return env, [RouteTreeSearch({"env": env, "waypoints": GraphEnv.WAYPOINTS}),
                     CostBoundTreeSearch({"env": env})]
    if envname == 'toy-three-route':
        env = ThreeRouteEnv()
        return env, [CostBoundTreeSearch({"env": env})]
    if envname == 'toy-revisit':
        env = RevisitEnv()
        return env, [CostBoundTreeSearch({"env": env})]
    if envname == 'toy-pass-through':
        env = PassThroughEnv()
        return env, [CostBoundTreeSearch({"env": env})]
    raise ValueError(f'unknown toy environment: {envname!r}')
