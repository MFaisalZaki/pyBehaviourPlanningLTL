"""LTLf progression: the incremental monitor must agree with flloat's truth().

The monitor replaces per-node re-evaluation of forbidden formulae, so its
acceptance has to be *exactly* flloat's finite-trace semantics — these tests
pin that equivalence on the behaviour grammar the dimensions emit, plus the
operators they do not (X, WX, R), and the trap-state machinery on top.
"""

import math
import random
from itertools import product

import pytest
from flloat.parser.ltlf import LTLfParser

from behaviour_planning_ltl.bss.ltlf_progression import BehaviourMonitor, end_eval, progress

parser = LTLfParser()

BEHAVIOUR_SHAPES = [
    "FG(cost_is_2 & plan_found_cdts)",
    "(!seen_b U seen_a) & (!seen_c U seen_b)",
    "FG(!visited_a1 & visited_b1 & plan_found_rts) & FG(cost_is_2 & plan_found_cdts)",
    "true & FG(cost_is_5 & plan_found_cdts)",
    "false",
    "true",
]

OTHER_OPERATORS = [
    "X(G(a))",
    "WX(F(a))",
    "a R b",
    "a -> b",
    "a <-> b",
    "X(a)",
    "WX(a)",
    "G(a | X(b))",
]

ATOMS = ["a", "b", "seen_a", "seen_b", "seen_c", "cost_is_2", "cost_is_5",
         "plan_found_cdts", "visited_a1", "visited_b1", "plan_found_rts"]


def random_traces(count, max_len, seed):
    rng = random.Random(seed)
    return [
        [{atom: rng.random() < 0.4 for atom in ATOMS} for _ in range(rng.randint(1, max_len))]
        for _ in range(count)
    ]


@pytest.mark.parametrize("formula_str", BEHAVIOUR_SHAPES + OTHER_OPERATORS)
def test_monitor_acceptance_equals_flloat_truth(formula_str):
    formula = parser(formula_str)
    monitor = BehaviourMonitor(formula)
    for trace in random_traces(15, 5, seed=hash(formula_str) % 10_000):
        assert monitor.accepts(trace) == formula.truth(trace), (formula_str, trace)


@pytest.mark.parametrize("formula_str", BEHAVIOUR_SHAPES)
def test_lazy_monitor_agrees_with_explicit(formula_str):
    """max_atoms=0 forces the lazy path (for any formula that has atoms at
    all); decisions must not depend on it."""
    formula = parser(formula_str)
    explicit = BehaviourMonitor(formula)
    lazy = BehaviourMonitor(formula, max_atoms=0)
    assert lazy.explicit == (len(lazy.labels) == 0)
    for trace in random_traces(10, 4, seed=1):
        assert explicit.accepts(trace) == lazy.accepts(trace)


def test_strong_next_is_not_discharged_at_trace_end():
    """X φ needs a successor position: on a length-1 trace it is false even
    when φ would hold vacuously (the classic progression pitfall)."""
    formula = parser("X(G(a))")
    assert formula.truth([{"a": True}]) is False
    assert BehaviourMonitor(formula).accepts([{"a": True}]) is False


def test_weak_next_is_discharged_at_trace_end():
    formula = parser("WX(F(a))")
    assert formula.truth([{"a": False}]) is True
    assert BehaviourMonitor(formula).accepts([{"a": False}]) is True


def test_guarded_behaviour_accepts_only_at_matching_goal_states():
    """The §1 semantics finding, as a regression: FG(cost & found) fires
    exactly when the prefix ends at a goal state with that cost — never
    mid-way, and an extension past the goal escapes again."""
    monitor = BehaviourMonitor(parser("FG(cost_is_2 & plan_found_cdts)"))
    q = monitor.step(monitor.initial, {"cost_is_1": True})
    assert not monitor.is_accepting(q)
    q = monitor.step(q, {"cost_is_2": True, "plan_found_cdts": True})
    assert monitor.is_accepting(q)
    q = monitor.step(q, {"cost_is_3": True})
    assert not monitor.is_accepting(q)


def test_ordering_behaviour_fires_before_the_goal():
    """The unguarded-but-latched case: once the full order is witnessed the
    monitor accepts, well before any goal state."""
    monitor = BehaviourMonitor(parser("(!seen_b U seen_a) & (!seen_c U seen_b)"))
    q = monitor.step(monitor.initial, {"seen_a": True})
    assert not monitor.is_accepting(q)
    q = monitor.step(q, {"seen_a": True, "seen_b": True})
    assert monitor.is_accepting(q), "commits as soon as the order is decided"


# --- trap states ----------------------------------------------------------


def exhaustive_symbols(labels):
    for bits in product((False, True), repeat=len(labels)):
        yield dict(zip(labels, bits))


@pytest.mark.parametrize("formula_str", [
    "(!seen_b U seen_a)",
    "(!seen_b U seen_a) & (!seen_c U seen_b)",
    "FG(cost_is_2 & plan_found_cdts)",
    "G(a)",
    "F(a) & G(!a)",
])
def test_trap_states_never_have_a_satisfiable_completion(formula_str):
    """A dead verdict claims no completion can satisfy the behaviour; verify
    it exhaustively over every trace up to length 3 from every reachable
    state. A wrong trap would silently re-admit a forbidden behaviour."""
    formula = parser(formula_str)
    monitor = BehaviourMonitor(formula)
    symbols = list(exhaustive_symbols(monitor.labels))

    reachable = {monitor.initial}
    frontier = [monitor.initial]
    while frontier:
        state = frontier.pop()
        for symbol in symbols:
            nxt = monitor.step(state, symbol)
            if nxt not in reachable:
                reachable.add(nxt)
                frontier.append(nxt)

    for state in reachable:
        if not monitor.is_dead(state):
            continue
        assert not monitor.is_accepting(state)
        for depth in (1, 2, 3):
            for completion in product(symbols, repeat=depth):
                q = state
                for symbol in completion:
                    q = monitor.step(q, symbol)
                assert not monitor.is_accepting(q), (
                    f"{formula_str}: completion {completion} accepted from a state "
                    "declared dead")


def test_order_violation_is_a_trap():
    monitor = BehaviourMonitor(parser("(!seen_b U seen_a)"))
    q = monitor.step(monitor.initial, {"seen_b": True})
    assert monitor.is_dead(q)
    assert monitor.distance_to_accept(q) == math.inf


def test_distance_to_accept_counts_steps():
    monitor = BehaviourMonitor(parser("(!seen_b U seen_a) & (!seen_c U seen_b)"))
    assert monitor.explicit
    assert monitor.distance_to_accept(monitor.initial) == 1  # one lucky symbol commits both
    q = monitor.step(monitor.initial, {"seen_a": True})
    assert monitor.distance_to_accept(q) == 1
    q = monitor.step(q, {"seen_b": True})
    assert monitor.distance_to_accept(q) == 0


def test_unsatisfiable_formula_is_dead_at_the_start():
    monitor = BehaviourMonitor(parser("false"))
    assert monitor.is_dead(monitor.initial)
    assert not monitor.is_accepting(monitor.initial)


def test_explicit_compile_gives_up_gracefully_on_state_blowup():
    """Formulae outside the behaviour grammar may not close syntactically;
    the monitor must fall back to lazy stepping, not hang."""
    formula = parser("((a U b) U (b U c)) U ((c U a) U (a U c))")
    monitor = BehaviourMonitor(formula, max_atoms=3, max_states=8)
    for trace in random_traces(10, 4, seed=7):
        assert monitor.accepts(trace) == formula.truth(trace)


def test_progress_resolves_atoms_immediately():
    formula = parser("seen_a")
    assert str(progress(formula, {"seen_a"})) == "true"
    assert str(progress(formula, set())) == "false"


def test_end_eval_discharges_weak_and_rejects_strong():
    assert end_eval(parser("G(a)"))
    assert not end_eval(parser("F(a)"))
    assert not end_eval(parser("a U b"))
    assert end_eval(parser("a R b"))
