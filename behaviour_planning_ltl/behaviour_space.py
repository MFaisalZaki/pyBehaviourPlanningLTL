"""The behaviour space and its search. A node is a state with the features' partial values:
prefixes agreeing on both have the same completions, so a node is expanded once, but every
edge reaching it is kept, making the graph's root-to-goal paths distinct plans for the fill."""
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import floor, prod

from planiverse.planners.blind import BreadthFirstSearch
from planiverse.planners.common import SuccessorCache, remaining
from planiverse.planners.width.novelty import NoveltyTable

from behaviour_planning_ltl.features import make_feature


@dataclass(frozen=True)
class Behaviour:
    keys: tuple
    values: tuple

    def __getitem__(self, key):
        return self.values[self.keys.index(key)]

    def __str__(self):
        return '<' + ', '.join(f'{k}=' + ''.join('01'[t] for t in v) for k, v in zip(self.keys, self.values)) + '>'


@dataclass
class BehaviourPlan:
    actions: list
    states: list
    behaviour: Behaviour
    behaviour_str: str

    @property
    def cost(self):
        return len(self.actions)


@dataclass(eq=False)
class Node:
    key: tuple
    state: object
    partials: tuple
    depth: int
    goal: bool
    parents: dict = field(default_factory=dict)   # {(parent key, action): None}, ordered
    expanded: bool = False
    behaviour: object = None


class _Cached:
    """The environment with successors from the cache, which the reference planner warms."""

    def __init__(self, env, cache):
        self._env, self._cache = env, cache

    def __getattr__(self, name):
        return getattr(self._env, name)

    def successors(self, state):
        return self._cache.expand(state)


class BehaviourSpace:
    """Cost bound: `floor(length * quality_bound)`, `length` found by `reference`, a Planiverse
    planner (breadth-first search: the shortest; `IW()`: cheaper, not necessarily optimal).
    `width` adds IW-style novelty pruning over literals and partials: the search is then
    incomplete."""

    def __init__(self, env, features, quality_bound=1.0, width=None, reference=None):
        if quality_bound < 1.0:
            raise ValueError(f"The quality bound must be at least 1.0, got {quality_bound}")
        self.env = env
        self.features = [make_feature(spec) for spec in features]
        self.keys = tuple(f.key for f in self.features)
        self.quality_bound, self.width = quality_bound, width
        self.reference = reference or BreadthFirstSearch()
        self.cache = SuccessorCache(env)   # shared: B-MaxSum searches repeatedly
        self.root, self.graph, self.expanded, self._psi = None, {}, 0, {}
        self.shortest = self.cost_bound = None

    def prepare(self, budget):
        """Set up once; return 'unsolvable' or 'timeout' when there is no plan, else None."""
        if self.root is not None:
            return None
        result = self.reference.solve(_Cached(self.env, self.cache), remaining(budget, 0))
        if not result.solved:
            return 'timeout' if result.status == 'out_of_budget' else 'unsolvable'
        self.shortest = len(result.plan)
        self.cost_bound = floor(self.shortest * self.quality_bound)
        for f in self.features:
            f.bind(self.shortest, self.cost_bound)
        state, _ = self.env.reset()
        partials = tuple(f.start(self.env, state) for f in self.features)
        self.root = Node((state.literals, partials), state, partials, 0, self.env.is_goal(state))
        self.graph = {self.root.key: self.root}
        return None

    def behaviour(self, node):
        if node.behaviour is None:
            node.behaviour = Behaviour(self.keys, tuple(f.value(p) for f, p in zip(self.features, node.partials)))
        return node.behaviour

    def psi(self, b1, b2):
        """psi_M, the mean of the features' dissimilarities."""
        if (b1, b2) not in self._psi:
            self._psi[b1, b2] = sum(f.psi(x, y) for f, x, y in zip(self.features, b1.values, b2.values)) / (
                len(self.features) or 1)
        return self._psi[b1, b2]

    def upper(self, node, h):
        """An upper bound on psi_M(b, h) over the node's completions b (exact at a goal)."""
        if node.goal:
            return self.psi(self.behaviour(node), h)
        return sum(f.bound(p, v) for f, p, v in zip(self.features, node.partials, h.values)) / (len(self.features) or 1)

    def covered(self, node, held):
        """Whether every behaviour the node can still complete to is in `held`."""
        if node.goal:
            return self.behaviour(node) in held
        reach = [f.reach(p) for f, p in zip(self.features, node.partials)]
        if any(r is None for r in reach):
            return False
        # Held behaviours are distinct, so as many inside the reach as its size means all of it.
        inside = sum(all(v in r for v, r in zip(h.values, reach)) for h in held)
        return inside == prod(map(len, reach))

    def search(self, priority, prune, budget, seeds=None):
        """Yield goal nodes by (-priority, depth); `prune` is asked on generation and on pop.
        `seeds` resume the graph from those nodes. Raises TimeoutError."""
        table = NoveltyTable(self.width, strict=False) if self.width else None
        heap, tie = [], count()
        seen = set(self.graph) if seeds is not None else {self.root.key}

        def push(node):
            if not prune(node):
                heappush(heap, (-priority(node), node.depth, next(tie), node))

        for node in [self.root] if seeds is None else seeds:
            push(node)
        while heap:
            if budget.exhausted(0):
                raise TimeoutError
            node = heappop(heap)[-1]
            if prune(node):
                continue
            if node.goal:
                yield node
                continue
            node.expanded = True
            self.expanded += 1
            for action, state in self.cache.expand(node.state):
                self._reach(node, action, state, seen, table, push)

    def _reach(self, parent, action, state, seen, table, push):
        depth = parent.depth + 1
        partials = tuple(f.step(p, action, state) for f, p in zip(self.features, parent.partials))
        key = (state.literals, partials)
        child = self.graph.get(key)
        if key in seen:
            if depth < child.depth:   # a shorter prefix: expand again so the depths below follow
                child.depth = depth
                push(child)
        else:
            if child is None:
                goal = self.env.is_goal(state)
                # A non-goal at the cost bound has no completion within it.
                if not goal and (depth >= self.cost_bound or self.env.is_terminal(state)):
                    return
            if table is not None and table.evaluate_and_record(
                    {str(lit) for lit in state.literals}
                    | {f'{k}={p!r}' for k, p in zip(self.keys, partials)}) > self.width:
                return
            if child is None:
                child = self.graph[key] = Node(key, state, partials, depth, goal)
            child.depth = min(child.depth, depth)
            seen.add(key)
            push(child)
        child.parents[(parent.key, action)] = None

    def complete(self, budget):
        """Expand the nodes left unexpanded, so the graph holds every plan within the bound."""
        seeds = [n for n in self.graph.values() if not n.expanded and not n.goal]
        for _ in self.search(lambda node: 0, lambda node: False, budget, seeds):
            pass

    def shortest_plan(self, node):
        steps = []
        while node is not self.root:
            pkey, action = min(node.parents, key=lambda edge: self.graph[edge[0]].depth)
            steps.append((action, node))
            node = self.graph[pkey]
        return self._plan(steps[::-1])

    def plans_of(self, behaviour):
        """Every plan of the graph with this behaviour, shortest first."""
        goals = [n for n in self.graph.values() if n.goal and self.behaviour(n) == behaviour]
        for length in range(self.cost_bound + 1):
            for goal in goals:
                yield from map(self._plan, self._paths(goal, length))

    def _paths(self, node, length):
        if length == 0:
            if node is self.root:
                yield []
            return
        for pkey, action in node.parents:
            parent = self.graph[pkey]
            if parent.depth < length:
                for steps in self._paths(parent, length - 1):
                    steps.append((action, node))
                    yield steps

    def formula(self, behaviour):
        """The behaviour as one LTLf formula, which every plan with it satisfies."""
        return ' & '.join(filter(None, (f.ltl(v) for f, v in zip(self.features, behaviour.values)))) or 'true'

    def _plan(self, steps):
        behaviour = self.behaviour(steps[-1][1] if steps else self.root)
        return BehaviourPlan([a for a, _ in steps], [self.root.state] + [n.state for _, n in steps],
                             behaviour, self.formula(behaviour))
