"""Hypothesis strategies for random simulators and LTLf dimensions, and a brute-force
enumeration of plans following docs/soundness.md: a plan stops at its first goal, never
passes a dead end, and has at most c actions."""
from dataclasses import dataclass
from itertools import combinations

from hypothesis import HealthCheck, assume, event, settings
from hypothesis import strategies as st
from planiverse.planners.width.result import Budget

from behaviour_planning_ltl import Behaviour, BehaviourSpace, LTLDimension, go, ru
from behaviour_planning_ltl.behaviour_space import Node

settings.register_profile('suite', derandomize=True, max_examples=30, deadline=None, database=None,
                          suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
settings.load_profile('suite')

FLAGS = ('p', 'q', 'r')         # state literals, so that events and atoms vary along a plan
ACTIONS = ('go(x)', 'go(y)', 'push(x)')
ATOMS = ('x', 'y', 'z')


@dataclass(frozen=True)
class State:
    index: int
    literals: frozenset


class GraphEnv:
    """A1 by construction: everything is a function of the state, and dead ends have no
    successors, so no goal is reachable from one."""

    def __init__(self, states, edges, goals, dead):
        self.states, self.edges, self.goals, self.dead = states, edges, goals, dead

    def reset(self):
        return self.states[0], {}

    def successors(self, state):
        return [(a, self.states[t]) for a, t in self.edges[state.index]]

    def is_goal(self, state):
        return state.index in self.goals

    def is_terminal(self, state):
        return state.index in self.dead

    def simulate(self, actions):
        trace = [self.states[0]]
        for action in actions:
            trace.append(dict(self.successors(trace[-1]))[action])
        return trace

    def __repr__(self):
        return f'GraphEnv(edges={self.edges}, goals={self.goals}, dead={self.dead}, ' \
               f'literals={[sorted(s.literals) for s in self.states]})'


@st.composite
def simulators(draw, max_states=6):
    """Every draw's simplest choice keeps the rich default: action k from state i leads to
    i + 1 + k, so plans of several lengths meet again; flags follow i's parity; the last
    state is a goal. Draws remove edges, redirect them, flip flags, add goals and dead ends."""
    n = 3 + draw(st.integers(0, max_states - 3))
    states = []
    for i in range(n):
        default = {f for f, on in (('p', i % 2), ('q', i % 3 == 2)) if on}
        flipped = draw(st.sets(st.sampled_from(FLAGS)))
        states.append(State(i, frozenset({f'at(s{i})'} | (default ^ flipped))))
    goals = {n - 1} | draw(st.sets(st.integers(1, n - 1)))
    dead = draw(st.sets(st.integers(1, n - 1))) - goals
    edges = [[] if i in dead else [(a, (i + 1 + k + draw(st.integers(0, n - 1))) % n)
                                   for k, a in enumerate(ACTIONS) if draw(st.integers(0, 3)) < 3]
             for i in range(n)]
    return GraphEnv(states, edges, goals, dead)


@st.composite
def formulas(draw, depth=3):
    """LTLf over ATOMS with !, &, |, X, F, G, U, nested at most `depth` deep."""
    op = draw(st.sampled_from(['F', 'U', '&', 'X', '!', 'G', '|', None])) if depth else None
    if op is None:
        return draw(st.sampled_from(ATOMS))
    if op in 'FXG!':
        return f'{op}({draw(formulas(depth - 1))})'
    return f'({draw(formulas(depth - 1))} {op} {draw(formulas(depth - 1))})'


def atoms(action, state):
    """x and z read the state, y the action (None at step 0)."""
    true = {'x'} if 'p' in state.literals else set()
    if 'q' in state.literals:
        true.add('z')
    if action is not None and action.startswith('go'):
        true.add('y')
    return true


@st.composite
def dimensions(draw, key):
    names = draw(st.lists(formulas(depth=2), min_size=1, max_size=3, unique=True))
    return LTLDimension(key, {f'phi{i}': f for i, f in enumerate(names)}, atoms)


@st.composite
def models(draw):
    """A list of dimensions: random LTLf ones, and the shipped `go` and `ru`."""
    model = [draw(dimensions(f'd{i}')) for i in range(draw(st.integers(1, 2)))]
    if not draw(st.booleans()):
        model.append(go(['p', 'q']))
    if not draw(st.booleans()):
        model.append(ru(r'\((\w+)\)', ['x', 'y']))
    return model or [draw(dimensions('d0'))]


@dataclass
class World:
    space: BehaviourSpace
    plans: dict          # {actions: Node of the plan's goal}
    prefixes: dict       # {actions: Node the prefix reaches}

    def __post_init__(self):
        self._completions = {}
        for plan in self.plans:
            for n in range(len(plan) + 1):
                self._completions.setdefault(plan[:n], []).append(plan)

    def completions(self, prefix):
        return self._completions.get(prefix, [])

    def reachable(self, prefix):
        """The behaviours of the prefix's completions."""
        return {self.behaviour(plan) for plan in self.completions(prefix)}

    def behaviour(self, actions):
        return self.space.behaviour(self.plans[actions])

    @property
    def behaviours(self):
        return {self.behaviour(a) for a in self.plans}

    def cheapest(self):
        best = {}
        for a in self.plans:
            b = self.behaviour(a)
            best[b] = min(best.get(b, len(a)), len(a))
        return best


def build_world(env, model, quality_bound, max_bound=6):
    """The space, prepared, and every plan and prefix within its bound; None when there is no
    plan or the bound is too large to enumerate."""
    space = BehaviourSpace(env, model, quality_bound=quality_bound)
    if space.prepare(Budget().start()) is not None or space.cost_bound > max_bound:
        return None
    features, plans, prefixes = space.features, {}, {}

    def visit(state, partials, actions):
        node = Node((state.literals, partials), state, partials, len(actions), env.is_goal(state))
        prefixes[actions] = node
        if node.goal:
            plans[actions] = node
        elif len(actions) < space.cost_bound:
            for action, child in env.successors(state):
                if env.is_goal(child) or not env.is_terminal(child):
                    visit(child, tuple(f.step(p, action, child) for f, p in zip(features, partials)),
                          actions + (action,))

    state, _ = env.reset()
    visit(state, tuple(f.start(env, state) for f in features), ())
    return World(space, plans, prefixes)


@st.composite
def worlds(draw):
    world = build_world(draw(simulators()), draw(models()), draw(st.sampled_from([2.0, 1.5, 3.0, 1.0])))
    assume(world is not None)
    lengths = {}
    for prefix, node in world.prefixes.items():
        lengths.setdefault(node.key, set()).add(len(prefix))
    event(f'behaviours: {min(len(world.behaviours), 4)}+' if len(world.behaviours) >= 4 else
          f'behaviours: {len(world.behaviours)}')
    event('plan lengths differ' if len({len(a) for a in world.plans}) > 1 else 'one plan length')
    event('a node is reached at two depths' if any(len(v) > 1 for v in lengths.values()) else 'no re-reach')
    return world


def trace_of(space, actions):
    """The plan's trace over every atom of the model, as flloat reads it."""
    states = space.env.simulate(actions)
    labels = {a for f in space.features for m in f.monitors for a in m.labels}
    steps = [set().union(*(f._true(a, s) for f in space.features)) for a, s in zip((None,) + tuple(actions), states)]
    return [{a: a in step for a in labels} for step in steps]


def pairs(n):
    return combinations(range(n), 2)


__all__ = ['Behaviour', 'World', 'build_world', 'formulas', 'models', 'pairs', 'simulators', 'trace_of', 'worlds']
