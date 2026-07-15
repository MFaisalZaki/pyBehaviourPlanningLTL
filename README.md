# pyBehaviourPlanningLTL

Diverse planning over **simulators** using Linear Temporal Logic over finite traces (LTLf).

Classical diverse planners need a declarative domain model. This planner does not: it only needs a
simulator you can reset, step, and ask "is this a goal?". It finds plans that are diverse in
**behaviour** — meaningfully different in ways *you* define, such as which resources they consume or
the order in which they achieve goals — rather than plans that merely differ by a few actions.

Reference implementation for [Diverse Planning with Simulators via Linear Temporal Logic](https://arxiv.org/abs/2510.17418).

## How it works

1. **You define behaviour dimensions.** Each dimension maps a state/action trace to LTLf atoms
   (e.g. `cost_is_5`, `used_truck0_truck`). A plan's **behaviour** is the conjunction of the LTLf
   formulae the dimensions extract from its trace.
2. **The planner searches with Iterated Width (IW)** over the simulator to find a plan.
3. **It forbids that behaviour** by adding its formula as an assumption, then searches again. Any
   trace satisfying an already-seen behaviour is pruned. Repeat until `k` plans or no new behaviour
   exists.
4. **Leftover plans** (if behaviours run out before `k`) are filled in by a top-k pass that forbids
   the exact plans already found, without requiring new behaviours.

The result: `k` plans that differ along the dimensions you care about.

## Installation

Requires **Python 3.12**.

> [!IMPORTANT]
> Use the recipe below rather than a plain `pip install .`. The `pyproject.toml` declares `pyrosm`,
> which fails to build on Python 3.12, and Planiverse pins a `scipy` version that will not compile on
> current toolchains. Neither is needed for PDDLGym-based planning. See
> [Troubleshooting](docs/05-troubleshooting.md) for the full story.

```bash
python3.12 -m venv venv
source venv/bin/activate

# Runtime dependencies actually used by the library.
pip install tqdm flloat numpy pddlgym pylogics

# Simulator wrappers. --no-deps skips the heavy optional stack (jax, pyboy, nasim...).
pip install --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"

# This package.
pip install --no-deps .
```

Verify:

```bash
python examples/quickstart.py
```

This installs everything needed for the ~80 PDDLGym domains and for your own simulators. The
non-PDDL Planiverse environments (`nasim`, `pandemic`, `mfgrl`, `puzznic`, `urban_planning`) need
Planiverse's full dependency stack — install it without `--no-deps`, which currently requires an
older Python. The `paper_experiments/init-benchmark*.sh` scripts target a SLURM cluster and are
documented in [Reproducing the paper experiments](docs/04-paper-experiments.md).

## Quickstart

```python
import pddlgym
from planiverse.simulator.wrappers.pddlgymenv import PDDLGymEnv

from behaviour_planning_ltl.bss.features.cost_bound import CostBoundTreeSearch
from behaviour_planning_ltl.bss.features.goal_predicate_ordering import GoalPredicatesOrderingTreeSearch
from behaviour_planning_ltl.fbi.planner import ForbiddenBehaviorLTLPlanner

gym_env = pddlgym.make("PDDLEnvBaking-v0")
gym_env.fix_problem_index(0)
gym_env.env.seed(0)
gym_env.reset()
env = PDDLGymEnv("PDDLEnvBaking-v0", gym_env)

dimensions = [GoalPredicatesOrderingTreeSearch({"env": env}), CostBoundTreeSearch({"env": env})]

for plan in ForbiddenBehaviorLTLPlanner(env, dimensions).plan(3):
    print(" -> ".join(map(str, plan.actions)))
    print("  behaviour:", plan.behaviour)
```

Two plans, two behaviours — one bakes directly, the other cleans the pan first:

```
putegginpan(...) -> putflourinpan(...) -> mix(...) -> putpaninoven(...) -> bakecake(...)
  behaviour: true & FG(cost_is_5 & plan_found_cdts)
cleanpan(...) -> putegginpan(...) -> putflourinpan(...) -> mix(...) -> putpaninoven(...) -> bakecake(...)
  behaviour: true & FG(cost_is_6 & plan_found_cdts)
```

`plan(k)` returns **at most** `k` plans. Fewer means the problem has fewer reachable behaviours than
requested — that is a normal result, not an error.

## Tutorials

| # | Tutorial | What it covers |
|---|----------|----------------|
| 1 | [Getting started](docs/01-getting-started.md) | Install, first diverse plan, reading a behaviour formula |
| 2 | [Behaviour dimensions](docs/02-behaviour-dimensions.md) | The three built-in dimensions and how behaviours are assembled |
| 3 | [Custom simulators & dimensions](docs/03-custom-simulators.md) | Plan over your own environment; write a dimension |
| 4 | [Reproducing the paper experiments](docs/04-paper-experiments.md) | Task files, the runner, SLURM, the analyser |
| 5 | [Troubleshooting & known issues](docs/05-troubleshooting.md) | Install failures, empty results, the IW novelty rule |

Runnable versions of the tutorial code live in [`examples/`](examples/).

## Running the tests

```bash
pip install pytest
pytest                       # everything
pytest -m "not integration"  # core only: no pddlgym/planiverse needed, ~1s
pytest -m integration        # end-to-end over real PDDLGym domains
```

The core suite plans over small hand-written simulators in
[`tests/conftest.py`](tests/conftest.py), so it needs only `flloat` and `tqdm`; the integration tests
skip themselves if `pddlgym`/`planiverse` are missing.

[`tests/test_known_issues.py`](tests/test_known_issues.py) pins the bugs listed below as strict
`xfail`s: they assert the behaviour the planner *should* have, so fixing one turns the test into a
failure that asks to be updated rather than passing unnoticed.

## Repository layout

```
behaviour_planning_ltl/
  fbi/planner.py                  ForbiddenBehaviorLTLPlanner — the forbid-behaviour loop
  bss/behaviour_space.py          BehaviorSpaceLTL — traces -> LTLf, assumption checking
  bss/behaviour_diversity_count.py  BehaviourDiversityCount — the paper's diversity metric
  bss/tree_search_planners/
    iw_planner.py                 IWPlanner — width-based search with behaviour pruning
    sequential_plan.py            TreeSearchSequentialPlan — a plan (actions + state trace)
  bss/features/
    base.py                       DimensionConstructorTreeSearch — subclass this
    cost_bound.py                 Behaviour = plan cost
    goal_predicate_ordering.py    Behaviour = order goal predicates are achieved
    resources.py                  Behaviour = which resources are used
paper_experiments/                Benchmark generation, SLURM runner, results analyser
examples/                         Runnable tutorial scripts
```

## Known limitations

These are properties of the current code, not of your setup. Details and workarounds in
[Troubleshooting](docs/05-troubleshooting.md).

- **The IW novelty rule is inverted.** [`iw_planner.py`](behaviour_planning_ltl/bss/tree_search_planners/iw_planner.py#L77)
  prunes successors adding *fewer* than `i` new literals, so a larger `i` searches *less*. Because
  `search` iterates `i` upward hoping to widen, domains needing state-revisiting (e.g.
  `PDDLEnvGripper-v0`) return no plans at all. Carries the author's own `check this with the authors`
  note.
- **No plans found leads to a crash, not an empty result.** With an empty plan set the top-k pass
  parses an empty LTL string, raising `lark.exceptions.UnexpectedToken: Token('$END', '')`.
- **`timeout` and `memorylimit` are not enforced.** `BehaviorSpaceLTL.check` accepts them and ignores
  them; `ForbiddenBehaviorLTLPlanner`'s 1800s/16GB attributes have no effect.
- **Resource behaviour strings are not reproducible across runs.**
  [`ResourcesTreeSearch`](behaviour_planning_ltl/bss/features/resources.py) builds its formula by
  iterating a `set` of atom names, so the atom order inside the emitted LTLf string varies with
  `PYTHONHASHSEED`. Behaviours are compared and recorded as strings, so two runs of the same task can
  write different formulae. Counts within a single run are unaffected.
- **The `pybehaviourplanning_domain_models` console script is broken.** It points at
  `behaviour_planning.*`, a module from a sibling project that this package does not ship.

## Citation

```bibtex
@article{abdelwahed2025diverse,
  title={Diverse Planning with Simulators via Linear Temporal Logic},
  author={Abdelwahed, Mustafa F and Toniolo, Alice and Espasa, Joan and Gent, Ian P},
  journal={arXiv preprint arXiv:2510.17418},
  year={2025}
}
```

## License

MIT
