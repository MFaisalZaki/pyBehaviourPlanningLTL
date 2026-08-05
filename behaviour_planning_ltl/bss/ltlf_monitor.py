"""LTLf progression and DFA compilation over flloat ASTs — no external binaries.

`BehaviorSpaceLTL.__check_assumptions__` decides "prune this trace?" by re-evaluating every
forbidden formula over the whole prefix at every node: O(|prefix|) per node, no reusable
state. This module compiles each forbidden formula once into a stepping monitor, so the
search carries a single integer per formula and advances it with one table lookup per step.

The contract that keeps DFA mode output-identical to trace mode:

    monitor accepting after consuming sigma_1..sigma_t  <=>  formula.truth([sigma_1..sigma_t])

Progression here is defined over NON-EMPTY remaining suffixes only, which avoids the
empty-trace corner of LTLf semantics entirely: a state is the obligation the rest of the
trace must satisfy, and acceptance of "the trace ends here" is computed by `_eval_last`
(truth on a one-element suffix) while stepping. A monitor state is therefore the pair
(obligation formula, did the last step accept), which turns the Mealy-style acceptance
into ordinary accepting states that trap/universality analysis can run on.

When the formula's alphabet is small the whole DFA is built eagerly (`states`,
`transitions`) and one backward reachability pass classifies every state:

  - accepting:  the prefix consumed so far satisfies the formula — today's prune timing.
  - trap:       no accepting state is reachable (the formula can never be satisfied by
                any completion). Monitoring it further is pointless.
  - universal:  every reachable state, itself included, is accepting — every completion
                satisfies the formula, so a forbidden behaviour is unavoidable. This is
                the LTL3-style early prune. Note the DFA treats the alphabet as free: it
                does not know cost never decreases or that used_* atoms are never
                retracted, so for the guarded FG(... & plan_found_*) formulas the
                universal class fires no earlier than plain acceptance. The genuinely
                early prune comes from the dimensions' reachable_values() (see
                features/reachable.py), which carries exactly those monotonicity facts.
  - distance:   BFS distance to the nearest accepting state (None on traps) — free as a
                heuristic term or novelty feature.

Formulae whose alphabet or transition table would blow the budget fall back to pure
progression with memoised transitions: same interface, same acceptance bits, but trap and
universal are detected only when the obligation collapses syntactically to false/true
(a sound under-approximation), and distance is unknown (None).
"""

from itertools import combinations

from flloat.ltlf import (
    LTLfAlways,
    LTLfAnd,
    LTLfAtomic,
    LTLfEventually,
    LTLfFalse,
    LTLfNext,
    LTLfNot,
    LTLfOr,
    LTLfRelease,
    LTLfTrue,
    LTLfUntil,
    LTLfWeakNext,
)

TRUE = LTLfTrue()
FALSE = LTLfFalse()

_PARSER = None


def shared_parser():
    """One LTLfParser for the whole process. Building one compiles a lark grammar
    (tens of milliseconds) and the parser holds no per-formula state, so every
    consumer — monitors, behaviour spaces — can share it."""
    global _PARSER
    if _PARSER is None:
        from flloat.parser.ltlf import LTLfParser
        _PARSER = LTLfParser()
    return _PARSER


def parse_ltlf(formula):
    """Parse a formula string with the shared parser."""
    return shared_parser()(formula)


# --- canonical constructors -------------------------------------------------------------
# flloat's And/Or compare operands positionally, so identical states would multiply if the
# operand order drifted between progressions. Flatten, drop units, dedupe and sort by the
# printed form to get one representative per boolean state.

def _mk_and(operands):
    flat = []
    stack = list(operands)
    while stack:
        f = stack.pop()
        if isinstance(f, LTLfFalse):
            return FALSE
        if isinstance(f, LTLfTrue):
            continue
        if isinstance(f, LTLfAnd):
            stack.extend(f.formulas)
        else:
            flat.append(f)
    unique = {str(f): f for f in flat}
    if not unique:
        return TRUE
    ordered = [unique[key] for key in sorted(unique)]
    return ordered[0] if len(ordered) == 1 else LTLfAnd(ordered)


def _mk_or(operands):
    flat = []
    stack = list(operands)
    while stack:
        f = stack.pop()
        if isinstance(f, LTLfTrue):
            return TRUE
        if isinstance(f, LTLfFalse):
            continue
        if isinstance(f, LTLfOr):
            stack.extend(f.formulas)
        else:
            flat.append(f)
    unique = {str(f): f for f in flat}
    if not unique:
        return FALSE
    ordered = [unique[key] for key in sorted(unique)]
    return ordered[0] if len(ordered) == 1 else LTLfOr(ordered)


def _mk_not(f):
    if isinstance(f, LTLfTrue):
        return FALSE
    if isinstance(f, LTLfFalse):
        return TRUE
    if isinstance(f, LTLfNot):
        return f.f
    return LTLfNot(f)


def _tail(cls, formulas):
    """flloat's binary operators are stored n-ary and mean the right fold:
    U(a, b, c) is a U (b U c)."""
    rest = formulas[1:]
    return rest[0] if len(rest) == 1 else cls(list(rest))


def progress(formula, obs):
    """Obligation left for the remaining suffix after consuming one symbol.

    `obs` is a mapping atom -> bool; missing atoms are false (the same convention
    flloat's truth() applies to the per-step dicts the behaviour space produces).
    Defined for non-empty suffixes, which is why X and WX progress identically —
    they differ only at the end of the trace, and that is `_eval_last`'s job.
    """
    if isinstance(formula, (LTLfTrue, LTLfFalse)):
        return formula
    if isinstance(formula, LTLfAtomic):
        return TRUE if obs.get(formula.s, False) else FALSE
    if isinstance(formula, LTLfNot):
        return _mk_not(progress(formula.f, obs))
    if isinstance(formula, LTLfAnd):
        return _mk_and([progress(f, obs) for f in formula.formulas])
    if isinstance(formula, LTLfOr):
        return _mk_or([progress(f, obs) for f in formula.formulas])
    if isinstance(formula, (LTLfNext, LTLfWeakNext)):
        return formula.f
    if isinstance(formula, LTLfEventually):
        return _mk_or([progress(formula.f, obs), formula])
    if isinstance(formula, LTLfAlways):
        return _mk_and([progress(formula.f, obs), formula])
    if isinstance(formula, LTLfUntil):
        head, tail = formula.formulas[0], _tail(LTLfUntil, formula.formulas)
        return _mk_or([progress(tail, obs), _mk_and([progress(head, obs), formula])])
    if isinstance(formula, LTLfRelease):
        head, tail = formula.formulas[0], _tail(LTLfRelease, formula.formulas)
        return _mk_and([progress(tail, obs), _mk_or([progress(head, obs), formula])])
    raise TypeError(
        f"progression does not support {type(formula).__name__}; "
        "convert the formula with to_nnf() first"
    )


def _eval_last(formula, obs):
    """Truth of the formula on the one-element trace [obs] — the end-of-trace case."""
    if isinstance(formula, LTLfTrue):
        return True
    if isinstance(formula, LTLfFalse):
        return False
    if isinstance(formula, LTLfAtomic):
        return bool(obs.get(formula.s, False))
    if isinstance(formula, LTLfNot):
        return not _eval_last(formula.f, obs)
    if isinstance(formula, LTLfAnd):
        return all(_eval_last(f, obs) for f in formula.formulas)
    if isinstance(formula, LTLfOr):
        return any(_eval_last(f, obs) for f in formula.formulas)
    if isinstance(formula, LTLfNext):
        return False
    if isinstance(formula, LTLfWeakNext):
        return True
    if isinstance(formula, (LTLfEventually, LTLfAlways)):
        return _eval_last(formula.f, obs)
    if isinstance(formula, (LTLfUntil, LTLfRelease)):
        # Strong until must discharge its right side now; release must hold its right
        # side at every remaining position, of which this is the only one.
        return _eval_last(formula.formulas[-1], obs)
    raise TypeError(
        f"end-of-trace evaluation does not support {type(formula).__name__}; "
        "convert the formula with to_nnf() first"
    )


class CompiledMonitor:
    """One LTLf formula compiled to a stepping monitor.

    States are integers. `step(state, obs)` advances by one trace entry; `accepting(state)`
    says whether the trace consumed so far satisfies the formula — exactly
    `formula.truth(prefix)`, so swapping the trace-mode check for a monitor cannot change
    which nodes are pruned, only what the check costs.
    """

    def __init__(self, formula, dfa_atom_cap=12, dfa_transition_budget=200_000):
        if isinstance(formula, str):
            formula = parse_ltlf(formula)
        self.source = formula
        root = formula.to_nnf()
        # Run the constructors once over the parsed tree so the state key is canonical.
        root = _mk_and([root])
        self.atoms = tuple(sorted(str(a) for a in root.find_labels()))
        # State 0 is (root obligation, accepted=False); the initial bit is never queried
        # because the search checks successors only, and those have consumed >= 1 symbol.
        self._formulas = [root]
        self._bits = [False]
        self._index = {(str(root), False): 0}
        self._transitions = {}
        self.explicit = False
        self.trap_states = None
        self.universal_states = None
        self.distances = None
        if len(self.atoms) <= dfa_atom_cap:
            self._compile_explicit(dfa_transition_budget)

    # -- construction ---------------------------------------------------------------

    def _state_id(self, formula, bit):
        key = (str(formula), bit)
        sid = self._index.get(key)
        if sid is None:
            sid = len(self._formulas)
            self._index[key] = sid
            self._formulas.append(formula)
            self._bits.append(bit)
        return sid

    def _symbols(self):
        for r in range(len(self.atoms) + 1):
            for true_atoms in combinations(self.atoms, r):
                yield frozenset(true_atoms)

    def _compile_explicit(self, budget):
        """Build the full DFA now so trap/universal/distance become table lookups."""
        symbols = list(self._symbols())
        expanded = set()
        frontier = [0]
        while frontier:
            sid = frontier.pop()
            if sid in expanded:
                continue
            expanded.add(sid)
            formula = self._formulas[sid]
            for symbol in symbols:
                if len(self._formulas) * len(symbols) > budget:
                    # Too big to enumerate: stay lazy, keep what was memoised.
                    return
                obs = dict.fromkeys(symbol, True)
                nxt = self._state_id(progress(formula, obs), _eval_last(formula, obs))
                self._transitions[(sid, symbol)] = nxt
                if nxt not in expanded:
                    frontier.append(nxt)
        self.explicit = True
        self._classify()

    def _classify(self):
        n = len(self._formulas)
        accepting = [self._bits[sid] for sid in range(n)]
        reverse = [[] for _ in range(n)]
        for (src, _symbol), dst in self._transitions.items():
            reverse[dst].append(src)

        # Backward reachability from the accepting states: anything not reached can
        # never satisfy the formula again — a trap.
        distances = [None] * n
        queue = [sid for sid in range(n) if accepting[sid]]
        for sid in queue:
            distances[sid] = 0
        head = 0
        while head < len(queue):
            sid = queue[head]
            head += 1
            for prev in reverse[sid]:
                if distances[prev] is None:
                    distances[prev] = distances[sid] + 1
                    queue.append(prev)
        self.distances = distances
        self.trap_states = frozenset(sid for sid in range(n) if distances[sid] is None)

        # Backward reachability from the non-accepting states: anything not reached can
        # only ever visit accepting states — every completion satisfies the formula.
        tainted = [not accepting[sid] for sid in range(n)]
        queue = [sid for sid in range(n) if tainted[sid]]
        head = 0
        while head < len(queue):
            sid = queue[head]
            head += 1
            for prev in reverse[sid]:
                if not tainted[prev]:
                    tainted[prev] = True
                    queue.append(prev)
        self.universal_states = frozenset(sid for sid in range(n) if not tainted[sid])

    # -- runtime --------------------------------------------------------------------

    @property
    def initial(self):
        return 0

    def observation_key(self, obs):
        return frozenset(a for a in self.atoms if obs.get(a, False))

    def step(self, state, obs):
        key = (state, self.observation_key(obs))
        nxt = self._transitions.get(key)
        if nxt is None:
            formula = self._formulas[state]
            symbol = dict.fromkeys(key[1], True)
            nxt = self._state_id(progress(formula, symbol), _eval_last(formula, symbol))
            self._transitions[key] = nxt
        return nxt

    def accepting(self, state):
        return self._bits[state]

    def trap(self, state):
        """No completion can satisfy the formula from here. Sound in both modes: lazily
        it fires only once the obligation collapses to false."""
        if self.trap_states is not None:
            return state in self.trap_states
        return isinstance(self._formulas[state], LTLfFalse) and not self._bits[state]

    def universal(self, state):
        """Every completion (the empty one included) satisfies the formula from here."""
        if self.universal_states is not None:
            return state in self.universal_states
        return isinstance(self._formulas[state], LTLfTrue) and self._bits[state]

    def distance_to_acceptance(self, state):
        """Steps to the nearest accepting state; 0 if accepting, None on traps or when
        the DFA was too large to build."""
        if self.distances is not None:
            return self.distances[state]
        return 0 if self.accepting(state) else None

    def truth(self, trace):
        """Convenience for tests: run the monitor over a whole trace."""
        state = self.initial
        for obs in trace:
            state = self.step(state, obs)
        return self.accepting(state)


class AssumptionMonitors:
    """The forbidden-behaviour side of an assumption set, compiled once per check().

    The joint monitor state is a tuple of ints, one per forbidden formula — hashable, so
    it can extend the closed-list key (the S x Q fix). `prunes` reproduces
    __check_assumptions__'s behaviours loop; `prunes_early` is the sound LTL3-style cut.
    """

    def __init__(self, behaviours, dfa_atom_cap=12, dfa_transition_budget=200_000):
        self.monitors = [
            b if isinstance(b, CompiledMonitor)
            else CompiledMonitor(b, dfa_atom_cap=dfa_atom_cap, dfa_transition_budget=dfa_transition_budget)
            for b in behaviours
        ]

    def __len__(self):
        return len(self.monitors)

    @property
    def initial(self):
        return tuple(m.initial for m in self.monitors)

    def step(self, mstate, obs):
        return tuple(m.step(q, obs) for m, q in zip(self.monitors, mstate))

    def prunes(self, mstate):
        return any(m.accepting(q) for m, q in zip(self.monitors, mstate))

    def prunes_early(self, mstate):
        return any(m.universal(q) for m, q in zip(self.monitors, mstate))

    def all_dead(self, mstate):
        """Every forbidden behaviour is unmatchable from here: no check can ever fire."""
        return all(m.trap(q) for m, q in zip(self.monitors, mstate))

    def min_distance_to_acceptance(self, mstate):
        """The novelty/heuristic feature that falls out of compilation: how close the
        prefix is to matching its nearest forbidden behaviour. None if unknown."""
        distances = [
            m.distance_to_acceptance(q)
            for m, q in zip(self.monitors, mstate)
        ]
        known = [d for d in distances if d is not None]
        return min(known) if known else None
