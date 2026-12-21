import pytest

from conftest import ALL_FEATURES, enumerate_plans, prepared_space


@pytest.mark.parametrize('quality_bound', [1.0, 1.5, 2.0])
def test_every_bound_is_admissible(quality_bound):
    space = prepared_space(ALL_FEATURES, quality_bound)
    plans, prefixes = enumerate_plans(space)
    completions = {}
    for actions, partials in plans.items():
        for n in range(len(actions) + 1):
            completions.setdefault(actions[:n], []).append(partials)
    for i, f in enumerate(space.features):
        values = {f.value(p[i]) for p in plans.values()}
        for prefix, partials in prefixes.items():
            finals = {f.value(p[i]) for p in completions.get(prefix, ())}
            for v in values:
                worst = max((f.psi(w, v) for w in finals), default=0.0)
                assert f.bound(partials[i], v) >= worst - 1e-12, (f.key, prefix, v)


def test_dissimilarities_match_the_definitions():
    space = prepared_space(ALL_FEATURES, 2.0)
    go, ru, cost = space.features
    assert go.psi((0, 1, None), (1, 0, None)) == pytest.approx(2 / 3)
    assert go.psi((0, 1, None), (0, 1, 2)) == pytest.approx(1 / 3)
    assert ru.psi(1, 3) == 1.0 and ru.psi(1, 2) == 0.5
    assert (space.shortest, space.cost_bound) == (3, 6)
    assert cost.psi(3, 6) == 1.0 and cost.psi(4, 5) == pytest.approx(1 / 3)
    assert go.ltl((1, 0, None)) == '(!has(pA) U has(pB)) & G(!has(pC))'
