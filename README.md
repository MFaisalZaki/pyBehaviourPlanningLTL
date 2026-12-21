# pyBehaviourPlanningLTL

Behaviour planning over **simulators**: diverse plans for problems that have no declarative
model, only a simulator you can reset and expand (`reset`, `successors`, `is_goal`,
`is_terminal`, `simulate`), such as the [Planiverse](https://github.com/MFaisalZaki/Planiverse)
environments.

User-defined features map each plan to a **behaviour**, and the planner searches the
behaviour space directly for a plan set that maximises a diversity indicator: **B-Coverage**
(as many distinct behaviours as possible) or **B-MaxSum** (behaviours far apart), within a
cost bound. The vocabulary, the planners and the result type mirror
[pyBehaviourPlanningASP](https://github.com/MFaisalZaki/pyBehaviourPlanningASP); the
indicators are those of [Behaviour Spaces](https://github.com/MFaisalZaki/BehaviourSpaces4DiversityPlanning).
Each behaviour is also rendered as an LTLf-style formula for reading; the search itself does
not evaluate formulas.

## Install

Python 3.11 to 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
# Planiverse is installed without its dependencies: its declared list covers every simulator it
# wraps. The pure-Python games and the planners used here need only numpy and pillow.
pip install --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"
pip install numpy pillow
```

Check with `python examples/quickstart.py` (a Planiverse game) and
`python examples/custom_simulator.py` (a hand-written simulator).

## Usage

```python
from planiverse.environments import make
from behaviour_planning_ltl import BehaviourSpace, BCoveragePlanner, BMaxSumPlanner, Indicators

env = make('puzznic', index=0)
space = BehaviourSpace(env, [
    ('go', {'events': ['cleared(box-1', 'cleared(box-2']}),                      # which colour is cleared first
    ('ru', {'pattern': r'^[a-z]+', 'resources': ['left', 'right', 'up', 'down']}),  # directions used
    'cost',                                                                       # plan length
], quality_bound=1.2)

result = BMaxSumPlanner(space).plan(k=5, timeout=60)     # or BCoveragePlanner(space)
print(result.status, result.optimal_length, result.horizon, result.expansions)
for plan in result:
    print(plan.behaviour, plan.behaviour_str, plan.actions)
print(Indicators(space).b_maxsum(result.plans))
```

`quality_bound` sets the cost bound as a factor of the reference plan length: plans of up to
`floor(length * quality_bound)` actions are admitted. The reference length comes from
`reference`, any Planiverse planner, by default breadth-first search (the shortest length);
`reference=IW()` is cheaper on large problems but gives a length that need not be optimal.
`width=k` adds IW(k)-style novelty pruning over the state's literals and the features' partial
values, for spaces too large to search exhaustively. The search is then **incomplete**:
`exhausted` or `unsolvable` only means none were found, and the result's logs say so.

`plan(k, timeout=None, on_plan=None)` returns a `DiversePlanningResult` whose `status` is
`complete` (k plans), `exhausted` (fewer exist within the bound), `unsolvable` or `timeout`
(the plans found so far are returned; `on_plan` sees each one as it is taken). Each plan has
`actions`, `states`, `behaviour` (a `Behaviour`, indexable by feature key) and `behaviour_str`.
Plans stop at their goal. When the bound admits fewer than `k` behaviours, further distinct
plans are added round-robin over the held behaviours. An empty feature list is the top-k
version: every plan has the same behaviour, so the planners return k distinct plans,
shortest first.

## Features and early pruning

A feature is computed incrementally along a plan:

```python
class Feature:
    key: str
    def start(self, env, state): ...          # partial value at the initial state
    def step(self, partial, action, state): ...
    def value(self, partial): ...             # the value of a plan ending here, at a goal
    def psi(self, a, b): ...                  # dissimilarity in [0, 1], 0 iff a == b
    def reach(self, partial): ...             # every value a completion can take, or None
    def bound(self, partial, v): ...          # >= psi(w, v) for every such value w
    def ltl(self, v): ...                     # readable rendering
```

`reach` and `bound` are asked only about prefixes that are not goals, and must never miss a
value or underestimate. A feature that states `reach` gets `bound` for free (the largest psi
over the reach); `go` lists its reach only once at most one event is left, and keeps its own
`bound` for the rest.

They are what let the planners prune early. When every feature can list its reach, the
behaviours a prefix can still complete to are the product of those reaches; when all of them
are already held, the prefix cannot add a behaviour and is not expanded (the held behaviours
inside the reach are counted, the product is never enumerated). For B-MaxSum, the mean of the
features' bounds caps psi_M to each held behaviour, which gives the branch-and-bound
priority. Search nodes are (state, partial values) pairs, so prefixes that agree on both are
expanded once.

| key | value | psi | options |
|---|---|---|---|
| `go` | first-achievement rank of each event (None if never) | fraction of events whose rank differs | `events`: literal prefixes, compiled regexes or callables on the state |
| `ru` | number of distinct resources the actions use | count difference over n - 1, at most 1 | `pattern` (regex on `str(action)`, or a callable), `resources` or `max` |
| `cost` | plan length | difference over (cost bound - shortest length) | none |

New features subclass `behaviour_planning_ltl.Feature` and can be passed as objects.

## Planners

* `BCoveragePlanner`: one breadth-first pass. Each goal with a new behaviour is taken, and
  being met first it is a cheapest plan of that behaviour. Prefixes whose possible
  behaviours are all held are pruned when they are generated.
* `BMaxSumPlanner`: greedy extract_B-MaxSum. The first plan is a shortest one. Each next one
  is found by branch and bound: it is the plan with a new behaviour that maximises the
  marginal gain (the sum of psi_M to the held behaviours), and the shortest among equals.
  The same pruning applies, as held behaviours are excluded. On
  timeout the best plan found so far is taken and the log says it may not be the best gain.

All successors go through one Planiverse `SuccessorCache` per space, so repeated searches do
not call the simulator again for states it has already expanded.

`Indicators(space)` scores any plan set with B-Coverage, B-MaxSum, B-MaxMin and B-Novelty and
offers pool selection (`extract`). It is Behaviour Spaces' `BehaviourSpace` with the plan's
behaviour, cost and dissimilarity taken from this package.

## Tests

```bash
pip install pytest
pytest -q
```

## Paper experiments

`paper_experiments/` and [docs/04-paper-experiments.md](docs/04-paper-experiments.md)
describe the implementation used in the paper (forbidding LTLf behaviours, one IW search per
behaviour). They need that version of this package and the old Planiverse API.

## Evaluation

[eval/README.md](eval/README.md): the current planners and a pool-then-select baseline on
Planiverse's games, run with [up-lab](https://github.com/MFaisalZaki/uplab) through the UP
engine `behaviour_planning_ltl.up_engine:BehaviourPlannerSim` (which needs up-lab's
`up-lab-worker` and Python 3.13; its tests are skipped without them).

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
