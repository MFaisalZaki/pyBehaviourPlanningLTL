# pyBehaviourPlanningLTL

Behaviour planning over **simulators**: diverse plans for problems that have no declarative
model, only a simulator you can reset and expand (`reset`, `successors`, `is_goal`,
`is_terminal`, `simulate`), such as the [Planiverse](https://github.com/MFaisalZaki/Planiverse)
environments.

Behaviours are **LTLf formulas**. Each dimension is a list of LTLf properties, and a plan's
behaviour is the conjunction of each property or its negation, as its trace makes them. The
planner searches the behaviour space directly for a plan set that maximises a diversity
indicator: **B-Coverage** (as many distinct behaviours as possible) or **B-MaxSum**
(behaviours far apart), within a cost bound. It prunes with the properties' automata as soon
as their verdicts show that a prefix can no longer add anything. The vocabulary, the planners
and the result type mirror
[pyBehaviourPlanningASP](https://github.com/MFaisalZaki/pyBehaviourPlanningASP); the
indicators are those of [Behaviour Spaces](https://github.com/MFaisalZaki/BehaviourSpaces4DiversityPlanning).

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

flloat depends on the `lark-parser` 0.12 distribution and Behaviour Spaces on `lark` 1.x. Both
install a `lark` module, so whichever is installed last provides it. Both libraries have been
checked to work with either version.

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
`width=k` adds IW(k)-style novelty pruning over the state's literals and the automata states,
, for spaces too large to search exhaustively. The search is then **incomplete**:
`exhausted` or `unsolvable` only means none were found, and the result's logs say so.

`plan(k, timeout=None, on_plan=None)` returns a `DiversePlanningResult` whose `status` is
`complete` (k plans), `exhausted` (fewer exist within the bound), `unsolvable` or `timeout`
(the plans found so far are returned; `on_plan` sees each one as it is taken). Each plan has
`actions`, `states`, `behaviour` (a `Behaviour`: one truth vector per dimension, indexable by
key) and `behaviour_str` (the behaviour formula, which flloat parses and the plan's trace
satisfies).
Plans stop at their goal. When the bound admits fewer than `k` behaviours, further distinct
plans are added round-robin over the held behaviours. An empty dimension list is the top-k
version: every plan has the same behaviour, so the planners return k distinct plans,
shortest first.

## Concept

**Traces.** A plan a_1 ... a_m from s_0 visits s_0 ... s_m and stops at its first goal. A
dimension's *atom extractor* gives the atoms true at each step: at step 0 from s_0, at step
t from a_t and s_t. The plan's trace on the dimension is the sequence of those m + 1
valuations, read with LTLf semantics.

**Dimensions, values, behaviours.** A dimension D is a finite list of LTLf properties
phi_1 ... phi_n over its atoms. The value of a plan pi on D is the truth vector
v_D(pi) = (pi |= phi_1, ..., pi |= phi_n). Its behaviour formula on D is the conjunction of
phi_i where v_i holds and !phi_i otherwise; the plan's behaviour is the conjunction over the
dimensions of the model. Two plans have the same behaviour iff they have the same truth vectors,
and every plan satisfies its own behaviour formula and no other.

**Dissimilarity.** psi_D(v, w) = |{i : v_i != w_i}| / n, the normalised Hamming distance;
psi_M is the mean of psi_D over the dimensions.

**Monitors.** Each property is compiled once to a DFA (flloat). A search node is a state with
the DFA state of every property, so prefixes that agree on both are expanded once. From a DFA
state q the verdict on any completion (at least one more step) is *true* if no rejecting state
is reachable from q in one or more steps, *false* if no accepting state is, *unknown* otherwise.

**Consistency.** For each pair of properties of a dimension, the product of their two DFAs over
every valuation of their atoms gives which of the four truth pairs some trace realises. This is
decided by the automata: no implication between properties is declared.

**Reach.** The reach of a prefix on D is the set of truth vectors that agree with every
determined verdict and whose pairs are all realisable. It is listed when at most 12 properties
are unknown; otherwise it is "anything", and the bound below falls back to counting.

**Bound.** bound_D(prefix, w) = max over v in the reach of psi_D(v, w), or, when the reach is
not listed, (determined positions that differ from w + unknown positions) / n. The mean over
dimensions bounds psi_M(b, h) for every behaviour b of a completion.

**Proposition 1 (pruning is sound).** A prefix is pruned only when every behaviour in the
product of its reaches is held. Then no completion has an unheld behaviour. *Argument:* a
completion's truth vector agrees with every determined verdict (the verdict is about all
continuations of the DFA state) and realises each of its pairs, so it lies in the reach. Its
behaviour therefore lies in the product, all of which is held.

**Proposition 2 (B-MaxSum's first goal is the best gain).** Nodes are popped by the upper bound
of the marginal gain sum_h psi_M(b, h) (exact at a goal), then by depth. *Argument:* every
ancestor of a goal with gain g has priority at least g (the bounds are admissible, by
Proposition 1's argument), so it is popped before any goal of smaller gain. The first goal
popped therefore has the largest gain, and among equal gains the smallest depth.

**What is over-approximated.** Only pairs of properties are checked for consistency, not
larger sets; dimensions are treated as independent of each other; the automata do not know the
simulator, so a combination they admit may be impossible in it; and the reach is not listed
when too many properties are open. Each of these makes the reach larger than the truth. That
costs pruning, never correctness.

### Shipped dimensions

| key | properties | options |
|---|---|---|
| `go` | per event e, `F(e)`; per ordered pair, a first achieved strictly before b: `(!b U (a & !b))` | `events`: literal prefixes of `str(literal)`, compiled regexes or callables on the state |
| `ru` | per listed resource x, `F(uses_x)`: the set of resources used | `pattern` (regex on `str(action)`, or a callable), `resources` |
| `cost` | per c from shortest + 1 to the cost bound, "at least c actions": c nested `X(true)` | none |

The `cost` thresholds imply each other in LTLf itself, so the consistency table makes its
reach a chain, and its psi is the length difference over the range. Event and resource names
become atoms by lowering them and replacing other characters with `_` (`cleared(box-1` gives
`cleared_box_1`).

A dimension of your own needs no subclass:

```python
from behaviour_planning_ltl import LTLDimension

route = LTLDimension('route', {'via_c': 'F(at_c)', 'back_at_hub': 'X(F(at_hub))'},
                     atoms=lambda action, state: {f'at_{state.at.lower()}'})
space = BehaviourSpace(env, ['cost', route])
```

`atoms(action, state)` returns the set of true atoms (or a dict to bools); action is None at
step 0.

## Planners

* `BCoveragePlanner`: one breadth-first pass. Each goal with a new behaviour is taken, and
  being met first it is a cheapest plan of that behaviour. Prefixes pruned by Proposition 1
  are dropped when they are generated.
* `BMaxSumPlanner`: greedy extract_B-MaxSum. The first plan is a shortest one. Each next one
  is found by branch and bound: it is the plan with a new behaviour that maximises the
  marginal gain (the sum of psi_M to the held behaviours), and the shortest among equals.
  The same pruning applies, as held behaviours are excluded (Proposition 2). On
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
behaviour, `FG(...)` formulas over the last state). They need that version of this package and the old Planiverse API.

## Evaluation

[eval/README.md](eval/README.md): the current planners and a pool-then-select baseline on
Planiverse's games, run with [up-lab](https://github.com/MFaisalZaki/uplab) through the UP
engine `behaviour_planning_ltl.up_engine:BehaviourPlannerSim` (which needs up-lab's
`up-lab-worker` and Python 3.13; its tests are skipped without them). Each task names its behaviour
space there as `go` events, `ru` resources and `cost`, and every variant's plans are scored
under it by `behaviour_planning_ltl.up_engine:score`, with each plan's behaviour exported as its
LTLf formula.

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
