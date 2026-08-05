"""Incremental LTLf monitoring: compile a behaviour formula once, then advance one
transition per search step instead of re-evaluating `truth()` over the whole prefix.

Two constructions, chosen automatically per formula:

* An **explicit DFA** built by subset construction over formula-progression states.
  Only attempted when the formula's vocabulary is small (the alphabet is the powerset
  of its atoms), it additionally yields *trap states* — states from which every
  completion satisfies the formula — and the distance from each state to the nearest
  accepting state.
* **Formula progression** (Bacchus & Kabanza) with memoised transitions for anything
  larger. Monitoring stays O(|formula|) per step and amortises to a table lookup,
  but trap detection and accepting distance are unavailable (`trap()` is `False`,
  `accepting_distance()` is `None`).

Neither path needs MONA or any external binary: progression walks flloat's AST.

Semantics are flloat's, bit for bit — the engine is differential-tested against
`LTLfFormula.truth()` (see tests/test_ltlf_monitor.py). The notable flloat corner
cases are mirrored deliberately:

* ``true`` is *positional*: it holds at a position, so it does not hold at the end
  of the trace (`LTLfTrue._delta(·, epsilon=True)` is `PLFalse`).
* ``!atom`` at the end of the trace is false (there is no position to evaluate at).
* Strong ``X f`` carries a not-yet-at-the-end obligation; weak ``WX f`` the converse.

The monitor treats the atom alphabet as **free**: it does not know that cost never
decreases or that a used resource is never retracted. Trap states therefore fire
late (for the built-in `FG(... & plan_found_*)` behaviour shapes: never, since a
completion can always leave the accepting set by walking off the goal). The
monotonicity knowledge lives in the dimensions' `reachable_values()` instead.
"""

import itertools
import re
from collections import deque

from flloat.ltlf import (
    LTLfAlways,
    LTLfAnd,
    LTLfAtomic,
    LTLfEquivalence,
    LTLfEventually,
    LTLfFalse,
    LTLfImplies,
    LTLfNext,
    LTLfNot,
    LTLfOr,
    LTLfRelease,
    LTLfTrue,
    LTLfUntil,
    LTLfWeakNext,
)


# ---------------------------------------------------------------------------
# Hash-consed AST. Nodes are interned so residual formulae obtained through
# different progression paths collapse to the *same object*, which is what makes
# progression states usable as DFA states (and as closed-list keys).
# ---------------------------------------------------------------------------

class _Node:
    __slots__ = ("kind", "args", "_hash")

    def __init__(self, kind, args):
        self.kind = kind
        self.args = args
        self._hash = hash((kind, args))

    def __hash__(self):
        return self._hash

    def __eq__(self, other):  # interning makes identity the common case
        return self is other or (
            isinstance(other, _Node) and self.kind == other.kind and self.args == other.args
        )

    def __repr__(self):
        return f"{self.kind}{list(self.args)}"


class _NodeFactory:
    """Interning constructors with the boolean simplifications that keep the
    progression state space finite: constant folding, flat idempotent AND/OR."""

    def __init__(self):
        self._table = {}
        self.TOP = self._mk("top", ())
        self.BOT = self._mk("bot", ())
        # `end` holds exactly on the empty suffix; `notend` on a non-empty one.
        # They carry the strong/weak next obligations across a step.
        self.END = self._mk("end", ())
        self.NOTEND = self._mk("notend", ())

    def _mk(self, kind, args):
        key = (kind, args)
        node = self._table.get(key)
        if node is None:
            node = self._table[key] = _Node(kind, args)
        return node

    def atom(self, name):
        return self._mk("atom", (name,))

    def natom(self, name):
        return self._mk("natom", (name,))

    def conj(self, parts):
        flat = set()
        for p in parts:
            if p.kind == "bot":
                return self.BOT
            if p.kind == "top":
                continue
            if p.kind == "and":
                flat.update(p.args)
            else:
                flat.add(p)
        if not flat:
            return self.TOP
        if len(flat) == 1:
            return next(iter(flat))
        return self._mk("and", frozenset(flat))

    def disj(self, parts):
        flat = set()
        for p in parts:
            if p.kind == "top":
                return self.TOP
            if p.kind == "bot":
                continue
            if p.kind == "or":
                flat.update(p.args)
            else:
                flat.add(p)
        if not flat:
            return self.BOT
        if len(flat) == 1:
            return next(iter(flat))
        return self._mk("or", frozenset(flat))

    def until(self, a, b):
        return self._mk("until", (a, b))

    def release(self, a, b):
        return self._mk("release", (a, b))

    def next_(self, f):
        return self._mk("next", (f,))

    def wnext(self, f):
        return self._mk("wnext", (f,))


def _translate(formula, fac):
    """flloat AST (any shape) -> interned NNF node."""
    formula = formula.to_nnf()

    def walk(f):
        # LTLfTrue/LTLfFalse subclass LTLfAtomic: test them first.
        if isinstance(f, LTLfTrue):
            return fac.atom("__true__")  # positional truth, see module docstring
        if isinstance(f, LTLfFalse):
            return fac.BOT
        if isinstance(f, LTLfAtomic):
            return fac.atom(str(f.s))
        if isinstance(f, LTLfNot):  # NNF: argument is atomic
            inner = f.f
            if isinstance(inner, LTLfTrue):
                return fac.BOT
            if isinstance(inner, LTLfFalse):
                return fac.atom("__true__")
            return fac.natom(str(inner.s))
        if isinstance(f, LTLfAnd):
            return fac.conj([walk(sub) for sub in f.formulas])
        if isinstance(f, LTLfOr):
            return fac.disj([walk(sub) for sub in f.formulas])
        if isinstance(f, (LTLfImplies, LTLfEquivalence, LTLfEventually, LTLfAlways)):
            return walk(f.to_nnf())  # to_nnf above already removed these; belt & braces
        if isinstance(f, LTLfUntil):
            node = walk(f.formulas[-1])
            for sub in reversed(f.formulas[:-1]):
                node = fac.until(walk(sub), node)
            return node
        if isinstance(f, LTLfRelease):
            node = walk(f.formulas[-1])
            for sub in reversed(f.formulas[:-1]):
                node = fac.release(walk(sub), node)
            return node
        if isinstance(f, LTLfNext):
            return fac.next_(walk(f.f))
        if isinstance(f, LTLfWeakNext):
            return fac.wnext(walk(f.f))
        raise TypeError(f"unsupported LTLf construct: {type(f).__name__}")

    return walk(formula)


class _ProgressionEngine:
    """Progress interned nodes through propositional interpretations."""

    def __init__(self, fac):
        self.fac = fac
        self._eps_memo = {}

    def progress(self, node, true_atoms):
        """One step: the residual obligation after seeing `true_atoms` (a frozenset)."""
        fac = self.fac
        kind = node.kind
        if kind == "top":
            return fac.TOP
        if kind == "bot":
            return fac.BOT
        if kind == "atom":
            name = node.args[0]
            if name == "__true__":
                return fac.TOP  # a position exists, so positional truth held
            return fac.TOP if name in true_atoms else fac.BOT
        if kind == "natom":
            return fac.BOT if node.args[0] in true_atoms else fac.TOP
        if kind == "end":
            return fac.BOT  # a step was taken, so this was not the end
        if kind == "notend":
            return fac.TOP
        if kind == "and":
            return fac.conj([self.progress(a, true_atoms) for a in node.args])
        if kind == "or":
            return fac.disj([self.progress(a, true_atoms) for a in node.args])
        if kind == "until":
            a, b = node.args
            return fac.disj([
                self.progress(b, true_atoms),
                fac.conj([self.progress(a, true_atoms), node, fac.NOTEND]),
            ])
        if kind == "release":
            a, b = node.args
            return fac.conj([
                self.progress(b, true_atoms),
                fac.disj([self.progress(a, true_atoms), node, fac.END]),
            ])
        if kind == "next":
            return fac.conj([node.args[0], fac.NOTEND])
        if kind == "wnext":
            return fac.disj([node.args[0], fac.END])
        raise AssertionError(kind)

    def accepts_empty(self, node):
        """Is the residual satisfied when the trace ends here? (flloat epsilon-delta)"""
        memo = self._eps_memo
        cached = memo.get(node)
        if cached is None:
            kind = node.kind
            if kind == "top" or kind == "end" or kind == "release" or kind == "wnext":
                cached = True
            elif kind == "and":
                cached = all(self.accepts_empty(a) for a in node.args)
            elif kind == "or":
                cached = any(self.accepts_empty(a) for a in node.args)
            else:
                # bot, atom (incl. __true__), natom, notend, until, next
                cached = False
            memo[node] = cached
        return cached


# ---------------------------------------------------------------------------
# Public monitor
# ---------------------------------------------------------------------------

class CompiledBehaviourMonitor:
    """One behaviour formula compiled for incremental monitoring.

    States (whether explicit-DFA integers or progression residuals) are hashable
    and interned, so they can key dictionaries and join closed-list tuples.
    """

    def __init__(self, formula, max_explicit_atoms=10, max_explicit_states=2000):
        """`formula` is a parsed flloat LTLf formula (parse once, outside)."""
        self.vocabulary = frozenset(map(str, formula.find_labels()))
        self._fac = _NodeFactory()
        self._engine = _ProgressionEngine(self._fac)
        self._root = _translate(formula, self._fac)
        self._step_memo = {}
        self._accept_memo = {}

        self.explicit = False
        self._traps = frozenset()
        self._distance = None
        if len(self.vocabulary) <= max_explicit_atoms:
            self._try_build_explicit(max_explicit_states)

    # -- construction -------------------------------------------------------

    def _try_build_explicit(self, max_states):
        """Subset construction over progression states; pure Python, no sympy.

        The alphabet is the powerset of the vocabulary, so this is only called
        for small vocabularies. On success, precomputes trap states (one
        backward reachability pass) and distance-to-accepting (backward BFS).
        """
        symbols = [frozenset(c) for r in range(len(self.vocabulary) + 1)
                   for c in itertools.combinations(sorted(self.vocabulary), r)]
        states = {self._root: 0}
        order = [self._root]
        edges = {}  # state index -> {symbol: state index}
        frontier = deque([self._root])
        while frontier:
            node = frontier.popleft()
            row = edges.setdefault(states[node], {})
            for symbol in symbols:
                succ = self._engine.progress(node, symbol)
                idx = states.get(succ)
                if idx is None:
                    if len(states) >= max_states:
                        return  # too big: stay in progression mode
                    idx = states[succ] = len(order)
                    order.append(succ)
                    frontier.append(succ)
                row[symbol] = idx

        accepting = frozenset(i for i, node in enumerate(order)
                              if self._engine.accepts_empty(node))

        # Backward reachability from the non-accepting states: anything that can
        # still escape is not a trap. Traps are the states whose every reachable
        # state (themselves included) is accepting — every completion satisfies
        # the formula.
        reverse = {i: set() for i in range(len(order))}
        for src, row in edges.items():
            for dst in row.values():
                reverse[dst].add(src)
        can_escape = set(i for i in range(len(order)) if i not in accepting)
        queue = deque(can_escape)
        while queue:
            node = queue.popleft()
            for pred in reverse[node]:
                if pred not in can_escape:
                    can_escape.add(pred)
                    queue.append(pred)

        # Backward BFS from the accepting states: how many more steps, at best,
        # until this behaviour would be satisfied.
        distance = {i: 0 for i in accepting}
        queue = deque(accepting)
        while queue:
            node = queue.popleft()
            for pred in reverse[node]:
                if pred not in distance:
                    distance[pred] = distance[node] + 1
                    queue.append(pred)

        self.explicit = True
        self._states = order
        self._edges = edges
        self._accepting = accepting
        self._traps = frozenset(i for i in range(len(order)) if i not in can_escape)
        self._distance = distance

    # -- monitoring ---------------------------------------------------------

    def initial(self):
        return 0 if self.explicit else self._root

    def restrict(self, atoms):
        """Project a full {atom: bool} trace entry onto this formula's vocabulary."""
        return frozenset(a for a in self.vocabulary if atoms.get(a, False))

    def step(self, state, atoms):
        """Advance one transition. `atoms` is a full {atom: bool} trace entry."""
        symbol = self.restrict(atoms)
        if self.explicit:
            return self._edges[state][symbol]
        key = (state, symbol)
        succ = self._step_memo.get(key)
        if succ is None:
            succ = self._step_memo[key] = self._engine.progress(state, symbol)
        return succ

    def accepting(self, state):
        """Would `truth()` hold if the trace ended here?"""
        if self.explicit:
            return state in self._accepting
        cached = self._accept_memo.get(state)
        if cached is None:
            cached = self._accept_memo[state] = self._engine.accepts_empty(state)
        return cached

    def trap(self, state):
        """Every completion from here satisfies the formula (explicit mode only;
        conservatively False otherwise)."""
        return self.explicit and state in self._traps

    def accepting_distance(self, state):
        """Fewest further steps to acceptance, or None (unreachable / progression mode)."""
        if not self.explicit:
            return None
        return self._distance.get(state)


class AssumptionMonitorBank:
    """The assumptions of one `check()` call, compiled for per-node monitoring.

    Mirrors `BehaviorSpaceLTL.__check_assumptions__` exactly:

    * with no 'behaviours' assumptions the bank is inactive and nothing is pruned
      (not even 'plans' — that is the legacy behaviour);
    * a node is pruned when its executed-action atoms contain some forbidden
      plan's whole conjunction, or when its prefix satisfies some forbidden
      behaviour — the latter now a state-table lookup instead of `truth(trace)`.

    Compiled monitors are cached across calls in `monitor_cache` (keyed by the
    formula string), so the outer forbid-loop compiles each behaviour once, when
    the assumption is first added.
    """

    def __init__(self, parser, assumptions, monitor_cache,
                 max_explicit_atoms=10, max_explicit_states=2000, trap_mode=False):
        behaviours = list(assumptions.get("behaviours", []))
        self.active = len(behaviours) > 0
        self.trap_mode = trap_mode
        self.monitors = []
        if self.active:
            for text in behaviours:
                monitor = monitor_cache.get(text)
                if monitor is None:
                    monitor = CompiledBehaviourMonitor(
                        parser(text),
                        max_explicit_atoms=max_explicit_atoms,
                        max_explicit_states=max_explicit_states,
                    )
                    monitor_cache[text] = monitor
                self.monitors.append(monitor)
        # A forbidden plan is a pure conjunction of positive action_* atoms, so
        # "the disjunction holds on [trace[-1]]" is a subset test per plan. In
        # trap mode a found plan blocks only its own *collection* (exact action-set
        # match at a goal): pruning at generation — subset or exact — would cut
        # every extension, re-losing the pass-through behaviours the trap cut
        # exists to keep.
        self.plan_atom_sets = [
            frozenset(re.findall(r"[a-z][a-z0-9_]*", text))
            for text in assumptions.get("plans", [])
        ]

    def initial(self):
        return tuple(m.initial() for m in self.monitors)

    def advance(self, q_vec, atoms):
        return tuple(m.step(q, atoms) for m, q in zip(self.monitors, q_vec))

    def plans_prune(self, atoms):
        """Generation-time cut for already-found plans (legacy mode only)."""
        if not self.active or not self.plan_atom_sets or self.trap_mode:
            return False
        true_atoms = {a for a, v in atoms.items() if v}
        return any(plan <= true_atoms for plan in self.plan_atom_sets)

    def collect_blocked(self, atoms):
        """Collection-time block for already-found plans (trap mode only): this
        exact action sequence was returned before, so it is not a solution again,
        but its extensions remain fair game."""
        if not self.active or not self.plan_atom_sets or not self.trap_mode:
            return False
        # The executed actions are exactly the action_* atoms the search injects
        # per step (see BehaviorSpaceLTL.rename_action).
        executed = frozenset(a for a, v in atoms.items() if v and a.startswith("action_"))
        return any(plan == executed for plan in self.plan_atom_sets)

    def behaviours_prune(self, q_vec):
        if not self.active:
            return False
        if self.trap_mode:
            return any(m.trap(q) for m, q in zip(self.monitors, q_vec))
        return any(m.accepting(q) for m, q in zip(self.monitors, q_vec))

    def prune(self, q_vec, atoms):
        """Legacy mode: the prefix satisfies an assumption right now (a lookup).
        Trap mode: every completion would — the sound cut."""
        return self.plans_prune(atoms) or self.behaviours_prune(q_vec)

    def trap(self, q_vec):
        """Every completion satisfies some single forbidden behaviour: sound to cut."""
        return self.active and any(m.trap(q) for m, q in zip(self.monitors, q_vec))

    def min_accepting_distance(self, q_vec):
        """Smallest distance-to-acceptance across behaviours, or None if unknown."""
        distances = [m.accepting_distance(q) for m, q in zip(self.monitors, q_vec)]
        distances = [d for d in distances if d is not None]
        return min(distances) if distances else None
