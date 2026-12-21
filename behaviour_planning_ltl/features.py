"""Dimensions: finite lists of LTLf properties over atoms, monitored by their automata.

A plan's value on a dimension is the truth vector of its properties on the plan's trace, and
its behaviour formula the conjunction of each property or its negation. A search node carries
each property's DFA state; from it the monitors give a three-valued verdict per property, and
the verdicts together with which pairs of truths the automata admit give the reach: every
truth vector a completion of the prefix can still take.
"""
import re
from functools import cache
from itertools import combinations, product

import networkx as nx
from flloat.parser.ltlf import LTLfParser
from sympy import false

MAX_UNKNOWN = 12   # more unknown properties than this and the reach is not listed
MAX_PAIR_ATOMS = 10   # beyond this many atoms a pair of properties is assumed unconstrained


class Monitor:
    """A property's DFA with memoised steps and the verdict of each state for a trace that
    continues at least one more step (non-goal prefixes are the only ones asked)."""

    def __init__(self, formula):
        self.dfa = formula.to_automaton()
        self.labels = frozenset(formula.find_labels())
        graph = nx.DiGraph((s, t) for s, guard, t in self.dfa.get_transitions() if guard != false)
        graph.add_nodes_from(self.dfa.states)
        self.accepting = accepting = frozenset(self.dfa.accepting_states)
        self.verdict = {}
        for s in self.dfa.states:
            later = set(graph.successors(s)).union(*(nx.descendants(graph, t) for t in graph.successors(s)))
            self.verdict[s] = (True if later <= accepting else False if not later & accepting else None)
        self._next = {}

    def step(self, state, true):
        key = (state, true & self.labels)
        if key not in self._next:
            self._next[key] = self.dfa.get_successor(state, {a: a in key[1] for a in self.labels})
        return self._next[key]


@cache
def monitor(formula):
    return Monitor(LTLfParser()(formula))


@cache
def admitted(f1, f2):
    """The pairs of truths two properties can take on one trace: a product of their DFAs over
    every valuation of their atoms (all four pairs when they have too many atoms)."""
    m1, m2 = monitor(f1), monitor(f2)
    atoms = sorted(m1.labels | m2.labels)
    if len(atoms) > MAX_PAIR_ATOMS:
        return frozenset(product((False, True), repeat=2))
    valuations = [frozenset(c) for n in range(len(atoms) + 1) for c in combinations(atoms, n)]
    seen, frontier, truths = set(), [(m1.dfa.initial_state, m2.dfa.initial_state)], set()
    while frontier:
        s1, s2 = frontier.pop()
        for v in valuations:
            t = (m1.step(s1, v), m2.step(s2, v))
            truths.add((t[0] in m1.accepting, t[1] in m2.accepting))
            if t not in seen:
                seen.add(t)
                frontier.append(t)
    return frozenset(truths)


class LTLDimension:
    """`properties` maps names to LTLf formulas; `atoms(action, state)` gives the atoms true at
    a step (a set, or a dict to bools), with action None at the initial state."""

    def __init__(self, key, properties, atoms):
        self.key, self.atoms = key, atoms
        self.set_properties(properties)

    def set_properties(self, properties):
        self.properties = dict(properties)
        self.formulas = list(self.properties.values())
        self.monitors = [monitor(f) for f in self.formulas]
        self.pairs = {(i, j): admitted(self.formulas[i], self.formulas[j])
                      for i, j in combinations(range(len(self.formulas)), 2)}
        self._reach, self._listed, self._bound = {}, {}, {}

    def bind(self, shortest, cost_bound):
        """Told the shortest plan length and the cost bound once the space knows them."""

    def _true(self, action, state):
        true = self.atoms(action, state)
        return frozenset(a for a, v in true.items() if v) if isinstance(true, dict) else frozenset(true)

    def start(self, env, state):
        true = self._true(None, state)
        return tuple(m.step(m.dfa.initial_state, true) for m in self.monitors)

    def step(self, partial, action, state):
        true = self._true(action, state)
        return tuple(m.step(s, true) for m, s in zip(self.monitors, partial))

    def value(self, partial):
        return tuple(s in m.accepting for m, s in zip(self.monitors, partial))

    def psi(self, a, b):
        return sum(x != y for x, y in zip(a, b)) / len(a) if a else 0.0

    def verdicts(self, partial):
        return tuple(m.verdict[s] for m, s in zip(self.monitors, partial))

    def reach(self, partial):
        # Memoised on the DFA states, and the listing on the verdicts they give.
        if partial not in self._reach:
            verdicts = self.verdicts(partial)
            if verdicts not in self._listed:
                self._listed[verdicts] = (None if verdicts.count(None) > MAX_UNKNOWN
                                          else frozenset(self._vectors(verdicts)))
            self._reach[partial] = self._listed[verdicts]
        return self._reach[partial]

    def _vectors(self, verdicts, prefix=()):
        i = len(prefix)
        if i == len(verdicts):
            yield prefix
            return
        for t in (False, True) if verdicts[i] is None else (verdicts[i],):
            if all((prefix[j], t) in self.pairs[j, i] for j in range(i)):
                yield from self._vectors(verdicts, prefix + (t,))

    def bound(self, partial, v):
        if (partial, v) not in self._bound:
            values = self.reach(partial)
            self._bound[partial, v] = (
                sum(d is None or d != w for d, w in zip(self.verdicts(partial), v)) / len(v) if values is None
                else max((self.psi(w, v) for w in values), default=0.0))
        return self._bound[partial, v]

    def ltl(self, v):
        return ' & '.join(f'({f})' if t else f'!({f})' for f, t in zip(self.formulas, v))


def atom_name(text):
    name = re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')
    return name if name[:1].isalpha() else f'a_{name}'


def go(events):
    """Per event e, F(e); per ordered pair, a first achieved strictly before b. An event is a
    prefix of `str(literal)`, a compiled regex matched at its start, or a callable on the state."""
    names = [atom_name(e if isinstance(e, str) else getattr(e, 'pattern', None) or e.__name__) for e in events]
    if len(set(names)) < len(names):
        raise ValueError(f"Events {events} give clashing atom names {names}")
    tests = [e if callable(e) else (lambda state, p=re.compile(re.escape(e)) if isinstance(e, str) else e:
                                    any(p.match(str(lit)) for lit in state.literals)) for e in events]
    properties = {f'f_{a}': f'F({a})' for a in names}
    properties.update({f'{a}_before_{b}': f'(!{b} U ({a} & !{b}))' for a in names for b in names if a != b})
    return LTLDimension('go', properties, lambda action, state: {a for a, t in zip(names, tests) if t(state)})


def ru(pattern, resources):
    """Per listed resource x, F(uses_x): the set of resources used. A resource is a token of
    `str(action)` captured by `pattern` (its first group, else the match) or returned by a
    callable on the action."""
    tokens = pattern if callable(pattern) else (
        lambda action, p=re.compile(pattern): {m.group(m.lastindex or 0) for m in p.finditer(str(action))})
    names = {x: f'uses_{atom_name(x)}' for x in resources}
    return LTLDimension('ru', {names[x]: f'F({names[x]})' for x in resources},
                        lambda action, state: {names[x] for x in tokens(action) if x in names} if action else ())


class _Cost(LTLDimension):
    def bind(self, shortest, cost_bound):
        # "At least c actions" as c nested X(true): the implications between thresholds hold
        # in LTLf itself, so the pairwise table makes the reach a chain.
        self.set_properties({f'at_least_{c}': 'X(' * c + 'true' + ')' * c
                             for c in range(shortest + 1, cost_bound + 1)})


def cost():
    """Per c from shortest + 1 to the cost bound, "the plan has at least c actions"."""
    return _Cost('cost', {}, lambda action, state: ())


FEATURES = {'go': go, 'ru': ru, 'cost': cost}


def make_feature(spec):
    """A dimension from itself, a key (`'cost'`) or a key with options (`('go', {...})`)."""
    if isinstance(spec, LTLDimension):
        return spec
    key, options = (spec, {}) if isinstance(spec, str) else spec
    if key not in FEATURES:
        raise ValueError(f"Unknown dimension {key!r}; known: {sorted(FEATURES)}")
    return FEATURES[key](**options)
