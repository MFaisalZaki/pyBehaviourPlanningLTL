import pytest
from flloat.parser.ltlf import LTLfParser

from conftest import ALL_FEATURES, behaviour_of, enumerate_plans, prepared_space

parse = LTLfParser()


def trace_of(space, actions):
    """The plan's trace as flloat reads it: every atom's truth at every step."""
    states = space.env.simulate(actions)
    steps = [[f._true(a, s) for a, s in zip((None,) + actions, states)] for f in space.features]
    atoms = {a for f in space.features for m in f.monitors for a in m.labels}
    return [{a: any(a in d[t] for d in steps) for a in atoms} for t in range(len(states))]


def test_monitors_agree_with_ltlf_semantics():
    space = prepared_space(ALL_FEATURES, 1.5)
    plans, _ = enumerate_plans(space)
    formulas = {behaviour_of(space, p): parse(space.formula(behaviour_of(space, p))) for p in plans.values()}
    assert len(formulas) > 1
    for actions, partials in plans.items():
        trace = trace_of(space, actions)
        for f, p in zip(space.features, partials):
            assert tuple(parse(g).truth(trace, 0) for g in f.formulas) == f.value(p), (f.key, actions)
        mine = behaviour_of(space, partials)
        for behaviour, formula in formulas.items():
            assert formula.truth(trace, 0) == (behaviour == mine), (actions, behaviour)


@pytest.mark.parametrize('quality_bound', [1.0, 1.5, 2.0])
def test_verdicts_reach_and_bound_are_sound(quality_bound):
    space = prepared_space(ALL_FEATURES, quality_bound)
    plans, prefixes = enumerate_plans(space)
    completions = {}
    for actions, partials in plans.items():
        for n in range(len(actions) + 1):
            completions.setdefault(actions[:n], []).append(partials)
    for i, f in enumerate(space.features):
        values = {f.value(p[i]) for p in plans.values()}
        for prefix, partials in prefixes.items():
            if prefix in plans:
                continue   # goals are judged exactly, never by verdict, reach or bound
            finals = {f.value(p[i]) for p in completions.get(prefix, ())}
            for j, verdict in enumerate(f.verdicts(partials[i])):
                assert verdict is None or all(w[j] == verdict for w in finals), (f.key, prefix, j)
            reach = f.reach(partials[i])
            assert reach is None or finals <= set(reach), (f.key, prefix)
            for v in values:
                worst = max((f.psi(w, v) for w in finals), default=0.0)
                assert f.bound(partials[i], v) >= worst - 1e-12, (f.key, prefix, v)


def test_cost_reach_is_a_chain_and_psi_the_length_difference():
    space = prepared_space(ALL_FEATURES, 2.0)
    cost = space.features[-1]
    assert (space.shortest, space.cost_bound, len(cost.formulas)) == (3, 6, 3)
    partial = cost.start(space.env, space.env.reset()[0])
    assert sorted(cost.reach(partial)) == [(False,) * 3, (True, False, False), (True, True, False), (True,) * 3]
    assert cost.psi((True, False, False), (True, True, True)) == pytest.approx(2 / 3)
