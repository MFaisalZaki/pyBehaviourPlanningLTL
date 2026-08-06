"""Dependency-free benchmark environments: the documented five-method interface
(reset/successors/is_goal/is_terminal/simulate), no pddlgym or planiverse.

These mirror the tutorial simulators in docs/03-custom-simulators.md and give the
harness a track that runs anywhere — the same role aspbench's tests/pddl fixtures play
for its smoke test. Self-contained on purpose: the benchmark package must not import
from the library's tests.
"""


class Move:
    def __init__(self, destination):
        self.destination = destination
        self.variables = []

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
    """Base: route networks where states track the visited set."""

    EDGES = {}

    def reset(self):
        return GraphState("start", {"start"}), {}

    def successors(self, state):
        return [(Move(d), GraphState(d, state.visited | {d})) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at == "depot"

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = GraphState(action.destination, state.visited | {action.destination})
            trace.append(state)
        return trace


class DeliveryEnv(GraphEnv):
    """Two routes to the depot: exactly two behaviours."""

    EDGES = {"start": ["a1", "b1"], "a1": ["a2"], "a2": ["depot"], "b1": ["depot"], "depot": []}


class ThreeRouteEnv(GraphEnv):
    """Two cost-2 routes plus a cost-3 route: separates forbid-behaviour from top-k."""

    EDGES = {
        "start": ["a1", "b1", "c1"],
        "a1": ["a2"],
        "a2": ["depot"],
        "b1": ["depot"],
        "c1": ["depot"],
        "depot": [],
    }


class WideDeliveryEnv(GraphEnv):
    """Five parallel routes of lengths 2..6: k behaviours for k up to 5, and enough
    breadth that search-order differences show up in the simulator-call counts."""

    EDGES = {
        "start": ["p1_1", "p2_1", "p3_1", "p4_1", "p5_1"],
        "p1_1": ["depot"],
        "p2_1": ["p2_2"], "p2_2": ["depot"],
        "p3_1": ["p3_2"], "p3_2": ["p3_3"], "p3_3": ["depot"],
        "p4_1": ["p4_2"], "p4_2": ["p4_3"], "p4_3": ["p4_4"], "p4_4": ["depot"],
        "p5_1": ["p5_2"], "p5_2": ["p5_3"], "p5_3": ["p5_4"], "p5_4": ["p5_5"], "p5_5": ["depot"],
        "depot": [],
    }


class ManyRouteEnv(GraphEnv):
    """Five cost-2 routes sharing one behaviour (under the cost dimension), plus a
    single cost-3 route. At the benchmark's k=5, plain top-k fills up on five
    behaviourally identical cheap plans while behaviour forbidding reaches the cost-3
    behaviour — the instance that separates the naive baseline at full k, where the
    smaller instances are simply exhausted by every planner."""

    EDGES = {
        "start": ["q1", "q2", "q3", "q4", "q5", "r1"],
        "q1": ["depot"], "q2": ["depot"], "q3": ["depot"], "q4": ["depot"], "q5": ["depot"],
        "r1": ["r2"], "r2": ["depot"],
        "depot": [],
    }


class RevisitState:
    def __init__(self, at, has_key):
        self.at = at
        self.has_key = has_key
        self.literals = frozenset({f"at_{at}"} | ({"has_key"} if has_key else set()))

    def __repr__(self):
        return f"RevisitState(at={self.at}, has_key={self.has_key})"


class RevisitEnv:
    """The only plan revisits a state — the shape the published novelty rule cannot
    solve (same root cause as PDDLEnvGripper-v0), so this instance separates the
    novelty-rule configurations."""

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


class Tool:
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
    """Two resource choices reaching the same state: behaviours live in the action
    history, the shape that separates the closed-list configurations."""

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


def build(env_name):
    envs = {
        "delivery": DeliveryEnv,
        "three-route": ThreeRouteEnv,
        "many-route": ManyRouteEnv,
        "wide-delivery": WideDeliveryEnv,
        "revisit": RevisitEnv,
        "fork-join": ForkJoinEnv,
    }
    return envs[env_name]()


def build_dimensions(env_name, env):
    """Dimension instances for a builtin env. Imports the library, so only the runner
    calls this."""
    from behaviour_planning_ltl.bss.features.base import DimensionConstructorTreeSearch
    from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
    from behaviour_planning_ltl.bss.features.resources import ResourcesTreeSearch

    class WaypointsTreeSearch(DimensionConstructorTreeSearch):
        """Behaviour = the set of waypoints the route passes through."""

        def __init__(self, additional_information):
            super().__init__("WaypointsTreeSearch", additional_information)
            self.waypoints = sorted(
                {node for node in type(env).EDGES if node not in ("start", "depot")}
            )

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

        def init_summary(self):
            return frozenset()

        def update_summary(self, summary, t, action_trace, state):
            return frozenset(w for w in self.waypoints if f"visited_{w}" in state.literals)

        def plan_value(self, action_trace, ltl_trace):
            return frozenset(w for w in self.waypoints if ltl_trace[-1][f"visited_{w}"])

    if env_name == "fork-join":
        return [ResourcesTreeSearch({"env": env, "resourceslist": ForkJoinEnv.RESOURCES})]
    if env_name == "revisit":
        return [CostBoundTreeSearch({"env": env})]
    if env_name in ("three-route", "many-route"):
        # Cost only, by design: their cheap routes share a behaviour, which is what
        # separates behaviour forbidding from plain top-k (a waypoint dimension would
        # make every route distinct and erase the separation).
        return [CostBoundTreeSearch({"env": env})]
    return [WaypointsTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]
