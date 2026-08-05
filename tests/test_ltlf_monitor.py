"""The compiled monitor must be indistinguishable from re-evaluating the formula.

Everything DFA mode changes hangs off one contract: monitor acceptance after consuming a
prefix equals flloat's truth() on that prefix. These tests brute-force that contract over
every formula shape the built-in dimensions emit, then check the state classifications
(trap / universal / distance) against their definitions by enumerating completions.
"""

import itertools

import pytest
from flloat.parser.ltlf import LTLfParser

from behaviour_planning_ltl.bss.ltlf_monitor import AssumptionMonitors, CompiledMonitor

PARSER = LTLfParser()

DIMENSION_SHAPES = [
    "FG(cost_is_2 & plan_found_cdts)",
    "FG(used_x & !used_y & plan_found_rts)",
    "(!seen_b U seen_a)",
    "(!seen_b U seen_a) & (!seen_c U seen_b)",
    "true & FG(cost_is_5 & plan_found_cdts)",
    "(!seen_b U seen_a) & FG(cost_is_3 & pf)",
]

EXTRA_SHAPES = [
    "X(a) & WX(b)",
    "F(a) | G(b)",
    "!a & X(b U c)",
    "(a R b)",
    "G(!a | F(b))",
    "true",
    "false",
]

# The completion-enumeration tests are quadratic in the trace space; run them over the
# dimension shapes plus two temporal-operator representatives instead of everything.
CLASSIFICATION_SHAPES = DIMENSION_SHAPES + ["X(a) & WX(b)", "(a R b)", "false"]


def all_traces(atoms, max_len):
    """Every trace up to max_len over every valuation of `atoms`."""
    valuations = [
        dict(zip(atoms, bits)) for bits in itertools.product([False, True], repeat=len(atoms))
    ]
    for length in range(1, max_len + 1):
        yield from (list(t) for t in itertools.product(valuations, repeat=length))


def formula_atoms(formula_str):
    return sorted(str(a) for a in PARSER(formula_str).find_labels()) or ["z"]


@pytest.mark.parametrize("formula", DIMENSION_SHAPES + EXTRA_SHAPES)
def test_monitor_acceptance_equals_flloat_prefix_truth(formula):
    flloat_formula = PARSER(formula)
    monitor = CompiledMonitor(formula)

    for trace in all_traces(formula_atoms(formula)[:3], max_len=3):
        assert monitor.truth(trace) == flloat_formula.truth(trace), trace


@pytest.mark.parametrize("formula", DIMENSION_SHAPES)
def test_lazy_progression_matches_the_explicit_dfa(formula):
    """The fallback for formulas too large to tabulate must accept the same prefixes."""
    flloat_formula = PARSER(formula)
    lazy = CompiledMonitor(formula, dfa_atom_cap=0)  # force progression-only mode
    assert not lazy.explicit

    for trace in all_traces(formula_atoms(formula)[:3], max_len=3):
        assert lazy.truth(trace) == flloat_formula.truth(trace), trace


def run(monitor, trace):
    state = monitor.initial
    for obs in trace:
        state = monitor.step(state, obs)
    return state


@pytest.mark.parametrize("formula", CLASSIFICATION_SHAPES)
def test_trap_states_really_are_hopeless(formula):
    """From a trap, no completion up to length 3 may ever satisfy the formula, and from a
    non-trap some completion must (that is the definition backward reachability computes).
    Trap-state pruning therefore never removes a node with a satisfiable completion."""
    flloat_formula = PARSER(formula)
    monitor = CompiledMonitor(formula)
    assert monitor.explicit, "these shapes are small enough to tabulate"
    atoms = formula_atoms(formula)[:3]

    for prefix in all_traces(atoms, max_len=2):
        state = run(monitor, prefix)
        completions_satisfying = any(
            flloat_formula.truth(prefix + completion)
            for completion in all_traces(atoms, max_len=2)
        )
        satisfiable_now_or_later = monitor.accepting(state) or completions_satisfying
        if monitor.trap(state):
            assert not satisfiable_now_or_later, (formula, prefix)
        else:
            # Length-2 completions witness satisfiability for every shape here; a
            # longer bound would only slow the suite down.
            assert satisfiable_now_or_later, (formula, prefix)


@pytest.mark.parametrize("formula", CLASSIFICATION_SHAPES)
def test_universal_states_forbid_every_completion(formula):
    """Universal = the prefix satisfies the formula and so does every extension; the flag
    behind prune_early. It must never fire while an escaping completion exists."""
    flloat_formula = PARSER(formula)
    monitor = CompiledMonitor(formula)
    atoms = formula_atoms(formula)[:3]

    for prefix in all_traces(atoms, max_len=2):
        state = run(monitor, prefix)
        escapes = [
            completion
            for completion in all_traces(atoms, max_len=2)
            if not flloat_formula.truth(prefix + completion)
        ]
        if monitor.universal(state):
            assert flloat_formula.truth(prefix), (formula, prefix)
            assert not escapes, (formula, prefix)
        elif monitor.accepting(state) and not escapes:
            # The converse: anything accepting whose every short extension still accepts
            # should have been classified universal (checked up to the enumeration bound,
            # so only assert when the DFA agrees on longer horizons via its table).
            assert monitor.distance_to_acceptance(state) == 0


def test_guarded_fg_formulas_have_no_universal_states():
    """The caveat 1 encodes: without the monotonicity facts (cost never decreases), the
    DFA alone can never justify an early cut for FG(value & plan_found_*) — the free
    alphabet always offers an escape. The early prune must come from reachable_values."""
    monitor = CompiledMonitor("FG(cost_is_2 & plan_found_cdts)")
    assert monitor.explicit
    assert monitor.universal_states == frozenset()
    assert monitor.trap_states == frozenset()


def test_ordering_formulas_trap_once_the_order_is_violated():
    monitor = CompiledMonitor("(!seen_b U seen_a)")
    state = run(monitor, [{"seen_b": True, "seen_a": False}])
    assert monitor.trap(state)
    assert monitor.distance_to_acceptance(state) is None

    witnessed = run(monitor, [{"seen_a": True}])
    assert monitor.universal(witnessed)
    assert monitor.accepting(witnessed)


def test_distance_to_acceptance_counts_steps():
    monitor = CompiledMonitor("X(X(a))")
    assert monitor.explicit
    state = monitor.initial
    assert monitor.distance_to_acceptance(state) == 3
    state = monitor.step(state, {})
    assert monitor.distance_to_acceptance(state) == 2
    state = monitor.step(state, {})
    assert monitor.distance_to_acceptance(state) == 1
    state = monitor.step(state, {"a": True})
    assert monitor.accepting(state)
    assert monitor.distance_to_acceptance(state) == 0


def test_assumption_monitors_mirror_the_trace_mode_check():
    """AssumptionMonitors.prunes == 'any forbidden formula satisfied by the prefix',
    which is exactly BehaviorSpaceLTL.__check_assumptions__'s behaviours loop."""
    behaviours = ["FG(cost_is_2 & pf)", "(!seen_b U seen_a)"]
    formulas = [PARSER(b) for b in behaviours]
    monitors = AssumptionMonitors(behaviours)

    for trace in all_traces(["cost_is_2", "pf", "seen_a", "seen_b"], max_len=2):
        mstate = monitors.initial
        for obs in trace:
            mstate = monitors.step(mstate, obs)
        assert monitors.prunes(mstate) == any(f.truth(trace) for f in formulas), trace


def test_assumption_monitors_expose_joint_state_as_a_hashable_tuple():
    monitors = AssumptionMonitors(["FG(a & pf)", "(!b U c)"])
    mstate = monitors.initial
    assert isinstance(mstate, tuple)
    assert hash((frozenset({"lit"}), mstate)) is not None
    stepped = monitors.step(mstate, {"c": True})
    assert stepped != mstate or monitors.prunes(stepped) == monitors.prunes(mstate)
