"""The behaviour space of a simulator problem and the one search both planners run over it.

A search node is a state together with every feature's partial value. Two prefixes that
agree on both have the same completions and the same behaviours, so the node is expanded
once; every further edge that reaches it within the cost bound is still recorded, which
makes the explored graph one whose root-to-goal paths are distinct plans.
"""
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import floor

from planiverse.planners.blind import BreadthFirstSearch
from planiverse.planners.common import SuccessorCache, remaining
from planiverse.planners.width.novelty import NoveltyTable

from behaviour_planning_ltl.features import make_feature


@dataclass(frozen=True)
class Behaviour:
    """A cell of the behaviour space: one value per feature, in model order."""

    keys: tuple
    values: tuple

    def __getitem__(self, key):
        return self.values[self.keys.index(key)]

    def __str__(self):
        return '<' + ', '.join(f'{k}={v}' for k, v in zip(self.keys, self.values)) + '>'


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


class _Cached:
    """The environment with successors served from the space's cache, so that the
    reference planner's expansions are not paid for again by the diverse search."""

    def __init__(self, env, cache):
        self._env, self._cache = env, cache

    def __getattr__(self, name):
        return getattr(self._env, name)

    def successors(self, state):
        return self._cache.expand(state)


class BehaviourSpace:
    """A simulator problem, a list of features and the cost bound.

    `features` are Feature objects or specs (`'cost'`, `('go', {'events': [...]})`).
    The cost bound is `floor(length * quality_bound)`, `length` being the plan length found
    once by `reference`, any Planiverse planner. The default, breadth-first search, gives the
    shortest length; a cheaper planner such as `IW()` gives a reference length that need not
    be the optimum, so the bound is then relative to that plan rather than to the best one.
    `width` adds IW-style novelty pruning over the literals and the feature partials, for
    spaces too large to search exhaustively within the bound; None keeps the search complete.
    """

    def __init__(self, env, features, quality_bound=1.0, width=None, reference=None):
        if quality_bound < 1.0:
            raise ValueError(f"The quality bound must be at least 1.0, got {quality_bound}")
        self.env = env
        self.features = [make_feature(spec) for spec in features]
        self.keys = tuple(f.key for f in self.features)
        self.quality_bound, self.width = quality_bound, width
        self.reference = reference or BreadthFirstSearch()
        # Simulator expansions are the expensive part, and B-MaxSum searches repeatedly.
        self.cache = SuccessorCache(env)
        self.root, self.graph, self.expanded = None, {}, 0
        self.shortest = self.cost_bound = None

    def prepare(self, budget):
        """Find the reference length and the root once. Returns the status that ends the
        call when there is no plan ('unsolvable' or 'timeout'), else None."""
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

    # -- behaviours and bounds ------------------------------------------------

    def behaviour(self, node):
        return Behaviour(self.keys, tuple(f.value(p) for f, p in zip(self.features, node.partials)))

    def psi(self, b1, b2):
        """psi_M: the mean of the features' dissimilarities."""
        if not self.features:
            return 0.0
        return sum(f.psi(x, y) for f, x, y in zip(self.features, b1.values, b2.values)) / len(self.features)

    def upper(self, node, h):
        """An upper bound on psi_M(b, h) over the behaviours b of the node's completions;
        exact at a goal, which has no completion but itself. 0 means the node is doomed to h."""
        if node.goal:
            return self.psi(self.behaviour(node), h)
        if not self.features:
            return 0.0
        return sum(f.bound(p, v) for f, p, v in zip(self.features, node.partials, h.values)) / len(self.features)

    # -- search -------------------------------------------------------------

    def search(self, priority, prune, budget, seeds=None):
        """Best-first search yielding goal nodes in order of (-priority, depth).

        `priority(node)` is an upper bound of the caller's objective over the node's
        completions; `prune(node)` drops a node when it is generated and again when it is
        popped, as the caller's view may have changed in between. With `seeds`, the search
        resumes the explored graph from those nodes instead of starting at the root.
        Raises TimeoutError when the budget runs out.
        """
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
            if node.depth >= self.cost_bound:
                continue
            for action, state in self.cache.expand(node.state):
                self._reach(node, action, state, seen, table, push)

    def _reach(self, parent, action, state, seen, table, push):
        depth = parent.depth + 1
        partials = tuple(f.step(p, action, state) for f, p in zip(self.features, parent.partials))
        key = (state.literals, partials)
        child = self.graph.get(key)
        if key in seen:
            if depth < child.depth:
                # Reached by a shorter prefix: expand again so the depths below follow.
                child.depth = depth
                push(child)
        else:
            if child is None:
                goal = self.env.is_goal(state)
                if not goal and self.env.is_terminal(state):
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
        """Expand every node left unexpanded (those pruned as doomed), so that the graph
        holds every plan within the cost bound."""
        seeds = [n for n in self.graph.values() if not n.expanded and not n.goal]
        for _ in self.search(lambda node: 0, lambda node: False, budget, seeds):
            pass

    # -- plans --------------------------------------------------------------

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

    def _plan(self, steps):
        node = steps[-1][1] if steps else self.root
        behaviour = self.behaviour(node)
        rendering = ' & '.join(f.ltl(v) for f, v in zip(self.features, behaviour.values))
        return BehaviourPlan([a for a, _ in steps], [self.root.state] + [n.state for _, n in steps],
                             behaviour, rendering or 'true')
