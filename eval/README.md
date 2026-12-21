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

## Run

```bash
eval/.venv/bin/uplab all eval/smoke.yaml        # three tasks, k = 5, 60 s per run: about a minute
eval/.venv/bin/uplab all eval/experiment.yaml   # everything, two runs at a time
```

On a cluster, set `executor.kind: slurm` (and the partition) in `experiment.yaml`, then
`eval/.venv/bin/uplab resolve eval/experiment.yaml`, `build`, `run` (which queues the
controller job), `status`, and when it has ended `collect`, `report`, `export`; the steps and
what to do when something stops are those of the ASP evaluation's README. Locally no limits are
enforced: lolo p04 and p05 grow by about 25 MB a second under `bp-sim-maxsum`.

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
| Requests | k = 5, 10, 100, plans of at most 1.5 times the shortest length |
| Stages | `plan`, `validate`, `behaviour-spaces` |
| Limits | 1800 s and 16 GB per run, enforced by Slurm only |

The instances are a handful of those a breadth-first search solves in under 3 s and 70 MB
(measured one at a time over indices 0 to 7 of each game; puzznic 2 does not finish in 20 s,
lolo 6 and 7 have no plan, and amazing_tater 3 takes 16 s and 450 MB). Their shortest lengths
are `reference_cost`. With k = 10 and the bound 1.5, `bp-sim-coverage` and `bp-sim-maxsum`
finish on every task within 15 s and 200 MB, except lolo 4 and 5 (`bp-sim-coverage` 13 s and
530 MB, `bp-sim-maxsum` stopped at 60 s with 1.5 GB and 2 or 3 plans).

The baselines are those of the ASP evaluation with the top-k version in place of Forbid
Iterative: it finds `pool_factor * k` (10k) plans within the bound and Behaviour Spaces'
`extract` selects k of them for B-Coverage or B-MaxSum under the task's features.

Each task's `features` attribute is its behaviour space; the planners plan for it and the
scoring stage scores every variant's plans under it, `bp-sim-topk` included:

| Game | `go` events (order of first achievement) | `ru` resources |
|---|---|---|
| puzznic | `cleared(box-<colour>` for each colour of the level | left, right, up, down |
| lolo | `hearts-left(1)`, `at(egg`, `door-open` | left, right, up, down, shoot |
| flipull | `holding(block-1` to `holding(block-4`: which colour comes into hand | up, down, throw |
| amazing_tater | the first three non-positional literals the shortest plan makes true (turnstiles turned in 0, blocks pushed in 1) | left, right, up, down |

and `cost`, the plan length, in all of them. The scoring stage is
`behaviour_planning_ltl.up_engine:score`: `Indicators` over the run's valid, distinct plans,
with the result shape of up-lab's built-in `behaviour-spaces` stage, whose name it takes so
that the columns match those of the ASP evaluation.
