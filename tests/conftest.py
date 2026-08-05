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


class DiamondState:
    def __init__(self, at):
        self.at = at
        self.literals = frozenset({f"at_{at}"})

    def __repr__(self):
        return f"DiamondState(at={self.at})"


class DiamondEnv:
    """Two histories converge on the *same literals* at mid.

        start ──> a ──┐
          │           ├──> mid ──> end
          └────> b ───┘

    States remember only the current position, so the a-route and the b-route
    arrive at mid indistinguishable to a closed list keyed on literals alone —
    the second arrival is discarded even though its behaviour differs. This is
    the completeness leak the (literals, q) closed list repairs.
    """

    EDGES = {"start": ["a", "b"], "a": ["mid"], "b": ["mid"], "mid": ["end"], "end": []}

    def reset(self):
        return DiamondState("start"), {}

    def successors(self, state):
        return [(Move(d), DiamondState(d)) for d in self.EDGES[state.at]]

    def is_goal(self, state):
        return state.at == "end"

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = DiamondState(action.destination)
            trace.append(state)
        return trace


class PathTreeSearch(DimensionConstructorTreeSearch):
    """Behaviour = which entry arm the route took, read from the actions
    (the states cannot tell, by construction).

    The formula shape matters for what these fixtures demonstrate: the
    `(!plan_found U took_*)` conjunct makes the monitor state remember the
    arm (the two histories progress differently) while the guard keeps the
    formula from accepting before the goal — so the two arrivals at mid are
    distinguished *only* by q, never pruned early. A plain FG(took_a & ...)
    would not do: FG carries no history, both arrivals would share a state.
    """

    def __init__(self, additional_information):
        super().__init__("PathTreeSearch", additional_information)

    def extract_ltl(self, t, action_trace, states_trace):
        return {
            "took_a": any(action.destination == "a" for action in action_trace),
            "took_b": any(action.destination == "b" for action in action_trace),
            self.plan_found_str: self.env.is_goal(states_trace),
        }

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        last = ltl_trace[-1]
        arm = "took_a" if last["took_a"] else "took_b"
        formula = f"(!{self.plan_found_str} U {arm}) & FG({arm} & {self.plan_found_str})"
        self.var_domain_values.add(formula)
        return formula


class Collect:
    def __init__(self, token):
        self.token = token

    def __str__(self):
        return f"collect({self.token})"

    __repr__ = __str__

    def __eq__(self, other):
        return isinstance(other, Collect) and other.token == self.token

    def __hash__(self):
        return hash(("collect", self.token))


class TokenState:
    def __init__(self, collected):
        self.collected = frozenset(collected)
        self.literals = frozenset({f"has_{t}" for t in self.collected})

    def __repr__(self):
        return f"TokenState({sorted(self.collected)})"


class TokenEnv:
    """Collect every token, in any order; the order is the behaviour.
    With two tokens there are exactly two behaviours."""

    TOKENS = ("x", "y")

    def reset(self):
        return TokenState(()), {}

    def successors(self, state):
        return [
            (Collect(t), TokenState(state.collected | {t}))
            for t in self.TOKENS
            if t not in state.collected
        ]

    def is_goal(self, state):
        return state.collected == frozenset(self.TOKENS)

    def is_terminal(self, state):
        return False

    def simulate(self, actions):
        state, _ = self.reset()
        trace = [state]
        for action in actions:
            state = TokenState(state.collected | {action.token})
            trace.append(state)
        return trace


class TokenOrderingTreeSearch(DimensionConstructorTreeSearch):
    """A dimension implementing the full behaviour-value protocol.

    The LTLf part is guarded by plan_found, so formula pruning can only fire
    at the goal; any earlier prune observed in a test is attributable to
    reachable_values() (the R(n) ⊆ F check) alone.
    """

    def __init__(self, additional_information):
        super().__init__("TokenOrderingTreeSearch", additional_information)
        self.tokens = self.env.TOKENS

    def __order__(self, action_trace):
        seen = []
        for action in action_trace:
            if action.token not in seen:
                seen.append(action.token)
        return tuple(seen)

    def extract_ltl(self, t, action_trace, states_trace):
        order = self.__order__(action_trace)
        return {
            "first_is_x": len(order) > 0 and order[0] == "x",
            self.plan_found_str: self.env.is_goal(states_trace),
        }

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        last = ltl_trace[-1]
        atom = "first_is_x" if last["first_is_x"] else "!first_is_x"
        formula = f"FG({atom} & {self.plan_found_str})"
        self.var_domain_values.add(formula)
        return formula

    def extract_behaviour_value(self, action_trace, ltl_trace):
        return self.__order__(action_trace)

    def reachable_values(self, prefix, limit):
        from itertools import permutations
        import math

        committed = self.__order__(prefix["action_trace"])
        missing = [t for t in self.tokens if t not in committed]
        if math.factorial(len(missing)) > limit:
            return None
        return [committed + rest for rest in permutations(missing)]

    def distance_to_value(self, prefix, value):
        import math

        committed = self.__order__(prefix["action_trace"])
        if not isinstance(value, tuple) or value[: len(committed)] != committed:
            return math.inf
        return len(value) - len(committed)

    def cell_of(self, prefix):
        return self.__order__(prefix["action_trace"])

    def unachieved_goal_count(self, state):
        return len(set(self.tokens) - state.collected)


class RouteTreeSearch(DimensionConstructorTreeSearch):
    """Behaviour = which waypoints the route passes through."""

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
