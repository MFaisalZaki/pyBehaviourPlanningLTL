# Evaluation

The evaluation runs on [up-lab](https://github.com/MFaisalZaki/uplab), as that of
[pyBehaviourPlanningASP](https://github.com/MFaisalZaki/pyBehaviourPlanningASP/tree/main/eval).
Each task is a Planiverse game presented as a Unified Planning problem by `planiverse.up`, so
up-lab needs no change: every run goes through `plan` (the engine
`behaviour_planning_ltl.up_engine:BehaviourPlannerSim`), `validate` (UP's validator replays
each plan on the simulator; its cost is its length) and `behaviour-spaces` (the diversity of
the plan set).

## Install

From this checkout, with `uv` and Python 3.13, and up-lab and Planiverse checked out next to it:

```bash
uv venv eval/.venv --python 3.13
uv pip install --python eval/.venv/bin/python -e ../uplab/packages/up-lab-worker -e ../uplab/packages/up-lab
# `validate` runs in up-lab's own Python and builds the problems there: Planiverse without the
# simulators it wraps.
uv pip install --python eval/.venv/bin/python --no-deps ../Planiverse numpy pillow
```

up-lab builds the planner's and the scoring stage's environments itself, with uv:
`experiment.yaml` installs this checkout (editable) and the Planiverse checkout next to it with
the overrides of `planiverse-overrides.txt`, which drop the dependencies of the simulators the
games do not use (up-lab passes a planner's `source` to `uv pip install` as it stands).
The overrides also drop `lark-parser` (flloat's declared parser, which installs a module `lark`
as Behaviour Spaces' `lark` 1.x does), so the environments hold lark 1.x only, which flloat
runs on.

## Run

```bash
eval/.venv/bin/uplab all eval/smoke.yaml        # three tasks, k = 5, 60 s per run: about a minute
eval/.venv/bin/uplab all eval/experiment.yaml   # everything, two runs at a time
```

On a cluster, set `executor.kind: slurm` (and the partition) in `experiment.yaml`, then
`eval/.venv/bin/uplab resolve eval/experiment.yaml`, `build`, `run` (which queues the
controller job), `status`, and when it has ended `collect`, `report`, `export`; the steps and
what to do when something stops are those of the ASP evaluation's README. Locally no limits are
enforced.

Results go to `eval/experiments/<name>/`: `runs/<run-id>/` (the plans, `validation.json`,
`stages/behaviour-spaces/result.json`), `reports/plansets.csv` and `errors.csv`, and
`exports/runs.csv` and `plans.csv`, where the scores are the columns
`behaviour-spaces.b_coverage`, `b_maxsum`, `b_maxmin`, `b_novelty` and each plan's behaviour is
`behaviour-spaces.behaviour`. The engine's metrics are the `engine.*` columns: `behaviours`,
`features`, `optimal_length`, `cost_bound`, `outcome` (`complete`, `exhausted`, `timeout`,
`unsolvable`), `expansions`, `simulator_expansions`, and for the pool variants `pool`,
`pool_behaviours`, `pool_outcome`.

## What is run

| | |
|---|---|
| Tasks | `tasks.yaml`: puzznic 0, 1, 3, 7; lolo 0, 4, 5; flipull 0, 2; amazing_tater 0, 1 |
| Variants | `bp-sim-topk` (no features: k distinct plans, shortest first), `bp-sim-coverage`, `bp-sim-maxsum`, and the baselines `pool-coverage`, `pool-maxsum` |
| Requests | k = 5, 10, 100 shortest plans (`quality_bound: 1.0`) |
| Stages | `plan`, `validate`, `behaviour-spaces` |
| Limits | 1800 s and 16 GB per run, enforced by Slurm only |

The instances are a handful of those a breadth-first search solves in under 3 s and 70 MB
(measured one at a time over indices 0 to 7 of each game; puzznic 2 does not finish in 20 s,
lolo 6 and 7 have no plan, and amazing_tater 3 takes 16 s and 450 MB). Their shortest lengths
are `reference_cost`. Building a task's property automata takes 0.4 to 1.3 s.

**At the bound 1.0 every task has a single behaviour.** Counted with the top-k version (at most
1000 plans) and replayed under the task's `go` and `ru`:

| Task | shortest plans | behaviours |
|---|---|---|
| puzznic 0, 1, 3, 7 | 1, 3, 3, 12 | 1 each |
| lolo 0, 4, 5 | 24, 1, 1 | 1 each |
| flipull 0, 2 | 1, 1 | 1 each |
| amazing_tater 0, 1 | 1, 4 | 1 each |

Six tasks have one shortest plan. In the others the shortest plans only interleave the same
moves differently: no literal other than the agent's or cursor's position is first reached in a
different order (in amazing_tater 1 one block push happens a step later), and every plan uses
the same movement words, so no other choice of `go` events or `ru` resources tells them apart
without naming positions. The same holds for the other cheap instances (puzznic 4, 6; lolo 1 to
3; flipull 1, 3 to 7: 1 to 24 shortest plans, one behaviour each). A run then returns every
shortest plan, at most k, and ends `exhausted`; up-lab records it as `SOLVED` with
`claimed_complete` true, and its `coverage` column counts it as solved even with fewer than k
plans.

The baselines are those of the ASP evaluation with the top-k version in place of Forbid
Iterative: it finds `pool_factor * k` (10k) plans within the bound and Behaviour Spaces'
`extract` selects k of them for B-Coverage or B-MaxSum under the task's features.

Each task's `features` attribute is its behaviour space; the planners plan for it and the
scoring stage scores every variant's plans under it, `bp-sim-topk` included:

A behaviour is an LTLf formula: each dimension is a list of LTLf properties, a plan's value
on it is the truth vector of those properties on its trace, and its behaviour is the
conjunction of each property or its negation (the per-plan `behaviour` column holds it).
`go` has F(e) per event and, per ordered pair, e first achieved strictly before f; `ru` has
F(uses_x) per listed resource.

| Game | `go` events | `ru` resources |
|---|---|---|
| puzznic | `cleared(box-<colour>` for each colour of the level | left, right, up, down |
| lolo | `hearts-left(1)`, `at(egg`, `door-open` | left, right, up, down, shoot |
| flipull | `holding(block-1` to `holding(block-4`: which colour comes into hand | up, down, throw |
| amazing_tater | the first three non-positional literals the shortest plan makes true (turnstiles turned in 0, blocks pushed in 1) | left, right, up, down |

The scoring stage is
`behaviour_planning_ltl.up_engine:score`: `Indicators` over the run's valid, distinct plans,
with the result shape of up-lab's built-in `behaviour-spaces` stage, whose name it takes so
that the columns match those of the ASP evaluation.
