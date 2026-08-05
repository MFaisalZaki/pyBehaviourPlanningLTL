"""Dependency-free environments for the `toy` suite.

Deliberately self-contained duplicates of the shapes the core test suite
uses (benchmarks must not import tests/): a two-route graph, the
three-route separation problem, the state-revisiting problem the legacy
novelty rule cannot solve, and a token-collection problem whose dimension
implements the full behaviour-value protocol. Together they exercise every
search configuration in seconds, which is what a smoke sweep is for.
"""

import math
from itertools import permutations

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
    """Two routes to the depot: exactly two behaviours."""

    EDGES = {"start": ["a1", "b1"], "a1": ["a2"], "a2": ["depot"], "b1": ["depot"], "depot": []}
    WAYPOINTS = ["a1", "a2", "b1"]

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


class ThreeRouteEnv(GraphEnv):
    """Two equal-cost routes plus a longer third: separates forbidding
    behaviours from plain top-k under the cost dimension."""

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
    """The only plan passes back through an already-seen state; expect
    NO_PLANS under the legacy novelty rule and SOLVED under the corrected
    one — the contrast this suite exists to show."""

    EDGES = {"start": ["hall"], "hall": ["key_room", "door"], "key_room": ["hall"], "door": []}

    def reset(self):
        return RevisitState("start", False), {}

    def successors(self, state):
        successors = []
        for destination in self.EDGES[state.at]:
            if destination == "door" and not state.has_key:
                continue
            successors.append(
                (Move(destination), RevisitState(destination, state.has_key or destination == "key_room")))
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
    """Behaviour = which waypoints the route passes through."""

    def __init__(self, additional_information):
        super().__init__("RouteTreeSearch", additional_information)

    def extract_ltl(self, t, action_trace, states_trace):
        atoms = {f"visited_{w}": (f"visited_{w}" in states_trace.literals) for w in self.env.WAYPOINTS}
        atoms[self.plan_found_str] = self.env.is_goal(states_trace)
        return atoms

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        last = ltl_trace[-1]
        mine = [f"visited_{w}" for w in self.env.WAYPOINTS] + [self.plan_found_str]
        formula = f"FG({' & '.join(atom if last[atom] else f'!{atom}' for atom in mine)})"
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
    """Collect all three tokens; the collection order is the behaviour
    (six of them), giving the early prune and h_B something to work on."""

    TOKENS = ("x", "y", "z")

    def reset(self):
        return TokenState(()), {}

    def successors(self, state):
        return [(Collect(t), TokenState(state.collected | {t}))
                for t in self.TOKENS if t not in state.collected]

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
    """Collection order as the behaviour, with the full value protocol
    (reachable_values / distance_to_value / cell_of / goal count)."""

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
        atoms = {f"first_is_{token}": (len(order) > 0 and order[0] == token) for token in self.tokens}
        atoms[self.plan_found_str] = self.env.is_goal(states_trace)
        return atoms

    def extract_behaviour_ltl(self, action_trace, ltl_trace):
        order = self.__order__(action_trace)
        chain = ' & '.join(
            f"(!first_is_{later} U first_is_{order[0]})" for later in order[1:]) or "true"
        formula = f"{chain} & FG(first_is_{order[0]} & {self.plan_found_str})" if order else "true"
        self.var_domain_values.add(formula)
        return formula

    def extract_behaviour_value(self, action_trace, ltl_trace):
        return self.__order__(action_trace)

    def reachable_values(self, prefix, limit):
        committed = self.__order__(prefix['action_trace'])
        missing = [t for t in self.tokens if t not in committed]
        if math.factorial(len(missing)) > limit:
            return None
        return [committed + rest for rest in permutations(missing)]

    def distance_to_value(self, prefix, value):
        committed = self.__order__(prefix['action_trace'])
        if not isinstance(value, tuple) or value[:len(committed)] != committed:
            return math.inf
        return len(value) - len(committed)

    def cell_of(self, prefix):
        return self.__order__(prefix['action_trace'])

    def unachieved_goal_count(self, state):
        return len(set(self.tokens) - state.collected)


def build(domain, instance):
    """(env, dimensions) for a toy task. `instance` is accepted for
    interface parity; each toy domain has one instance."""
    if domain == 'graph':
        env = GraphEnv()
        return env, [RouteTreeSearch({'env': env}), CostBoundTreeSearch({'env': env})]
    if domain == 'three-route':
        env = ThreeRouteEnv()
        return env, [CostBoundTreeSearch({'env': env})]
    if domain == 'revisit':
        env = RevisitEnv()
        return env, [CostBoundTreeSearch({'env': env})]
    if domain == 'tokens':
        env = TokenEnv()
        return env, [TokenOrderingTreeSearch({'env': env})]
    raise ValueError(f'unknown toy domain: {domain}')
