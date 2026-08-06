"""Shared fixtures.

The simulators here are deliberately dependency-free: they implement the environment
interface the planner expects (reset/successors/is_goal/is_terminal/simulate) without
pddlgym or planiverse, so the core suite runs anywhere. See docs/03-custom-simulators.md.
"""

import pytest

from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan


class Move:
    """Actions are used as search-tree dict keys, so they need __eq__/__hash__.
    __str__ is sanitised into the action_* LTLf atoms."""

    def __init__(self, destination):
        self.destination = destination
        self.variables = []  # what ResourcesTreeSearch reads; a plain move uses nothing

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
    """Two routes to the depot, so exactly two behaviours exist.

        start ──> a1 ──> a2 ──┐
          │                   ├──> depot
          └────> b1 ──────────┘
    """

    EDGES = {"start": ["a1", "b1"], "a1": ["a2"], "a2": ["depot"], "b1": ["depot"], "depot": []}
    WAYPOINTS = ["a1", "a2", "b1"]
    goal_is_terminal = False

    def reset(self):
        return GraphState("start", {"start"}), {}

    def successors(self, state):
        return [(Move(d), GraphState(d, state.visited | {d})) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at == "depot"

    def is_terminal(self, state):
        return self.goal_is_terminal and self.is_goal(state)

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = GraphState(action.destination, state.visited | {action.destination})
            trace.append(state)
        return trace


class ThreeRouteEnv(GraphEnv):
    """Two routes of equal cost, plus a longer third one.

        start ──> a1 ──> a2 ──┐
          ├────> b1 ──────────┼──> depot
          └────> c1 ──────────┘

    Under the cost dimension the b and c routes share a behaviour (cost_is_2), so plain
    top-k can return two plans that are behaviourally identical while forbidding
    behaviours must reach for the cost_is_3 route. This is what separates the two.
    """

    EDGES = {
        "start": ["a1", "b1", "c1"],
        "a1": ["a2"],
        "a2": ["depot"],
        "b1": ["depot"],
        "c1": ["depot"],
        "depot": [],
    }
    WAYPOINTS = ["a1", "a2", "b1", "c1"]


class GoalIsTerminalEnv(GraphEnv):
    """Marks the goal terminal — the trap described in docs/03-custom-simulators.md."""

    goal_is_terminal = True


class UnsolvableEnv(GraphEnv):
    """No path reaches the depot."""

    EDGES = {"start": ["a1"], "a1": ["a2"], "a2": [], "b1": [], "depot": []}


class RevisitState:
    def __init__(self, at, has_key):
        self.at = at
        self.has_key = has_key
        self.literals = frozenset({f"at_{at}"} | ({"has_key"} if has_key else set()))

    def __repr__(self):
        return f"RevisitState(at={self.at}, has_key={self.has_key})"


class RevisitEnv:
    """A solution must pass back through a state it has already been in.

        start ──> hall ──> key_room
                   │
                   └────> door (needs the key)

    The only plan is start -> hall -> key_room -> hall -> door. Returning to `hall`
    introduces no literal that has not been seen along the path, which is exactly the
    shape the IW novelty rule discards (the same reason PDDLEnvGripper-v0 fails).
    """

    EDGES = {"start": ["hall"], "hall": ["key_room", "door"], "key_room": ["hall"], "door": []}

    def reset(self):
        return RevisitState("start", False), {}

    def successors(self, state):
        successors = []
        for destination in self.EDGES[state.at]:
            if destination == "door" and not state.has_key:
                continue
            successors.append(
                (Move(destination), RevisitState(destination, state.has_key or destination == "key_room"))
            )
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


class RouteTreeSearch(DimensionConstructorTreeSearch):
    """Behaviour = which waypoints the route passes through.

    Carries a value model (value = the visited-waypoint set) so archive-mode tests can
    discriminate routes; reachable_values() deliberately stays at the base-class TOP to
    keep exercising the default."""

    def __init__(self, additional_information):
        super().__init__("RouteTreeSearch", additional_information)

    def extract_ltl(self, t, action_trace, states_trace):
        atoms = {
            f"visited_{w}": (f"visited_{w}" in states_trace.literals) for w in GraphEnv.WAYPOINTS
        }
        atoms[self.plan_found_str] = self.env.is_goal(states_trace)
        return atoms

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        last = ltl_trace[-1]
        mine = [f"visited_{w}" for w in GraphEnv.WAYPOINTS] + [self.plan_found_str]
        formula = f"FG({' & '.join(atom if last[atom] else f'!{atom}' for atom in mine)})"
        self.var_domain_values.add(formula)
        return formula

    def init_summary(self):
        return frozenset()

    def update_summary(self, summary, t, action_trace, state):
        return frozenset(w for w in GraphEnv.WAYPOINTS if f"visited_{w}" in state.literals)

    def plan_value(self, action_trace, ltl_trace):
        return frozenset(w for w in GraphEnv.WAYPOINTS if ltl_trace[-1][f"visited_{w}"])


class GoalCountGraphEnv(GraphEnv):
    """GraphEnv plus the optional goal-count protocol, for the BFWS #g open-list key."""

    def unachieved_goals(self, state):
        return 0 if state.at == "depot" else 1


class Tool:
    """An action carrying `variables`, the attribute ResourcesTreeSearch reads."""

    def __init__(self, name, destination):
        self.name = name
        self.destination = destination
        self.variables = [name]

    def __str__(self):
        return f"pick({self.name})"

    __repr__ = __str__

    def __eq__(self, other):
        return isinstance(other, Tool) and other.name == self.name

    def __hash__(self):
        return hash(("tool", self.name))


class ForkJoinEnv:
    """Two actions that reach the *same* state via different resource choices.

        start ──pick(tool_a)──> ready ──finish──> done
          └────pick(tool_b)──────^

    The state after either pick has identical literals ({at_ready}); which tool was
    picked lives only in the action history. That is exactly the shape where the
    published closed list (keyed on literals alone) merges two different behaviour
    prefixes and loses one of the two used-resource behaviours.
    """

    RESOURCES = ["tool_a", "tool_b"]

    def reset(self):
        return GraphState("start", set()), {}

    def successors(self, state):
        if state.at == "start":
            return [
                (Tool("tool_a", "ready"), GraphState("ready", set())),
                (Tool("tool_b", "ready"), GraphState("ready", set())),
            ]
        if state.at == "ready":
            return [(Move("done"), GraphState("done", set()))]
        return []

    def is_goal(self, state):
        return state.at == "done"

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = GraphState(action.destination, set())
            trace.append(state)
        return trace


def bfs_reaches_goal(env):
    """Ground truth, independent of the planner: is a goal reachable at all?

    Useful in its own right — if this finds nothing, a missing plan is the environment's
    fault rather than the search's.
    """
    from collections import deque

    state, _ = env.reset()
    queue, seen = deque([(state, [])]), {state.literals}
    while queue:
        current, actions = queue.popleft()
        if env.is_goal(current):
            return actions
        for action, successor in env.successors(current):
            if successor.literals in seen:
                continue
            seen.add(successor.literals)
            queue.append((successor, actions + [action]))
    return None


def make_plan(env, destinations):
    """A plan with an empty state trace; plan_behaviour() fills it in via env.simulate()."""
    return TreeSearchSequentialPlan(env, [Move(d) for d in destinations], [])


def route_of(plan):
    return tuple(str(action) for action in plan.actions)


@pytest.fixture
def env():
    return GraphEnv()


@pytest.fixture
def dimensions(env):
    return [RouteTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]
