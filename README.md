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

The planner itself only needs `flloat`, so the core install is just:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install .
```

That is enough to plan over [your own simulators](docs/03-custom-simulators.md). To use the ~80
PDDLGym domains as well:

```bash
pip install '.[pddlgym]'
# Simulator wrappers. --no-deps is required: Planiverse's optional stack (jax, pyboy, nasim...)
# pins a scipy that will not build on Python 3.12.
pip install --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"
```

Verify:

```bash
python examples/custom_simulator.py   # core only
python examples/quickstart.py         # needs the PDDLGym extra
```

The non-PDDL Planiverse environments (`nasim`, `pandemic`, `mfgrl`, `puzznic`, `urban_planning`) need
Planiverse's full dependency stack, which currently requires an older Python. The
`paper_experiments/init-benchmark*.sh` scripts target a SLURM cluster and are documented in
[Reproducing the paper experiments](docs/04-paper-experiments.md).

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
requested — that is a normal result, not an error. An unsolvable problem returns an empty set.

Each `plan(k)` call gets a wall-clock budget of `solver_timeout` seconds (default 1800) and raises
`TimeoutError` when it runs out; plans found before that are still on `planner.plan_set`. Set it to
`None` to disable:

```python
planner = ForbiddenBehaviorLTLPlanner(env, dimensions)
planner.solver_timeout = 60   # or None for no limit
```

## Tutorials

| # | Tutorial | What it covers |
|---|----------|----------------|
| 1 | [Getting started](docs/01-getting-started.md) | Install, first diverse plan, reading a behaviour formula |
| 2 | [Behaviour dimensions](docs/02-behaviour-dimensions.md) | The three built-in dimensions and how behaviours are assembled |
| 3 | [Custom simulators & dimensions](docs/03-custom-simulators.md) | Plan over your own environment; write a dimension |
| 4 | [Reproducing the paper experiments](docs/04-paper-experiments.md) | Task files, the runner, SLURM, the analyser |
| 5 | [Troubleshooting & known issues](docs/05-troubleshooting.md) | Install failures, empty results, the IW novelty rule |
| 6 | [Search configurations](docs/06-search-configurations.md) | The flagged search improvements: progression monitor, (state, q) closed list, R(n) ⊆ F pruning, h_B, BFWS, corrected novelty |

Runnable versions of the tutorial code live in [`examples/`](examples/). For benchmarking planner
configurations against each other, see [`benchmarks/`](benchmarks/README.md) (`ltlbench`, modelled on
ASPPlanners' `aspbench`). `benchmarks/setup_benchmark.sh` sets up a sweep over the full planner
matrix — IW with the old/new novelty rule crossed with behaviours as LTL formulae or compiled DFAs,
BFWS with and without the behaviour heuristic, and the naive top-k counterpart of each search — each
swept over k = 5, 10, 100 and 1000, in a virtualenv or inside an Apptainer container.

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
  bss/search_config.py            SearchConfig — every non-default search behaviour, flagged
  bss/ltl_progression.py          In-house LTLf progression + DFA analysis (no MONA/sympy)
  bss/behaviour_monitor.py        Incremental monitoring of the forbidden set
  bss/behaviour_values.py         Behaviour value space: R(n) ⊆ F prune, h_B, cell archive
  bss/metrics.py                  Simulator-call and pruning counters
  bss/tree_search_planners/
    iw_planner.py                 IWPlanner — width-based search with behaviour pruning
    bfws_planner.py               BFWSPlanner — best-first width search over behaviour space
    sequential_plan.py            TreeSearchSequentialPlan — a plan (actions + state trace)
  bss/features/
    base.py                       DimensionConstructorTreeSearch — subclass this
    cost_bound.py                 Behaviour = plan cost
    goal_predicate_ordering.py    Behaviour = order goal predicates are achieved
    resources.py                  Behaviour = which resources are used
paper_experiments/                The published benchmark generation, SLURM runner, analyser
benchmarks/                       ltlbench — benchmark harness (modelled on ASPPlanners' aspbench)
examples/                         Runnable tutorial scripts
```

## Known limitations

**The default IW novelty rule is inverted.**
[`iw_planner.py`](behaviour_planning_ltl/bss/tree_search_planners/iw_planner.py) prunes
successors adding *fewer* than `i` new literals, so a larger `i` searches *less*, while `search`
iterates `i` upward expecting to widen. Domains that need to revisit a state — `PDDLEnvGripper-v0` is
the clearest case — therefore return no plans at all under the defaults.

The **default** is left as-is on purpose: correcting it in place would change which plans the planner
finds and move the numbers in the published paper. It is pinned by a strict `xfail` in
[`tests/test_known_issues.py`](tests/test_known_issues.py) and explained in
[Troubleshooting](docs/05-troubleshooting.md#cause-the-iw-novelty-rule-is-inverted), which also lists
the domains that do work. The corrected rule (and a BFWS planner, an incremental behaviour monitor,
value-space pruning and the h_B heuristic) exist behind flags whose defaults preserve the published
behaviour — see [Search configurations](docs/06-search-configurations.md).

There is no in-process memory bound: cap memory with SLURM or `ulimit` around the run.
`solver_timeout` *is* enforced (see below).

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
