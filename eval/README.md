# Evaluation

The evaluation runs on [up-lab](https://github.com/MFaisalZaki/uplab), as that of
[pyBehaviourPlanningASP](https://github.com/MFaisalZaki/pyBehaviourPlanningASP/tree/main/eval).
Each task is a Planiverse game presented as a Unified Planning problem by `planiverse.up`, so
up-lab needs no change: every run goes through `plan` (the engine
`behaviour_planning_ltl.up_engine:BehaviourPlannerSim`), `validate` (UP's validator replays
each plan on the simulator; its cost is its length) and `behaviour-spaces` (the diversity of
the plan set).

```bash
eval/run.sh --smoke                  # three small tasks on this machine: about a minute
eval/setup.sh --partition compute    # clone and prepare everything for Slurm
eval/run.sh --local --include 'puzznic/*'
```

## Setup

`eval/setup.sh` clones and installs what the evaluation needs, prepares the experiment and
stops before submitting. It needs `git`, the network and either `uv` or a `python3`, and can be
repeated: what is there is kept.

| | |
|---|---|
| `eval/.uv` | `uv`, only when it is not on `PATH`; it downloads Python 3.13 where there is none |
| `eval/.uplab` | up-lab, cloned at the commit pinned in `setup.sh` (`UPLAB_URL` and `UPLAB_REV` change it, `UPLAB_DIR` names a checkout of your own) |
| `eval/.venv` | up-lab installed, with Planiverse, on which `validate` replays the plans |
| `eval/experiments/bp-sim` | the experiment: the environments of the planner and the scoring stage, and one directory per run |

Planiverse is pinned once, in `experiment.yaml`, to a commit of its branch
`claude/affectionate-ritchie-xj39mq`, which has `planiverse.up`. To use a later one, change the
commit there (in the one `source` list, which the scoring stage shares) and call `setup.sh`
again: the environments are rebuilt. Do not do so while runs are queued.

up-lab builds the environments with the overrides of `planiverse-overrides.txt`, which drop the
dependencies of the simulators the games do not use. The overrides also drop `lark-parser`
(flloat's declared parser, which installs a module `lark` as Behaviour Spaces' `lark` 1.x does),
so the environments hold lark 1.x only, which flloat runs on.

`eval/run.sh` is `setup.sh --install-only` followed by `run.py`, as in the ASP evaluation;
`--help` lists the options, which `setup.sh` takes too.

## The whole evaluation, step by step

On the cluster, from the checkout, on a login node. The checkout must be on a filesystem the
compute nodes see.

1. Check the pipeline: `eval/run.sh --smoke`.
2. Prepare the experiment. `--partition`, `--qos` and `--account` are stored with it and used for
   every job:

   ```bash
   eval/setup.sh --partition <name>
   ```

3. Submit it. This queues one small controller job, which submits every stage as job arrays and
   collects the results when the last one has ended (`setup.sh --submit` does 2 and 3 in one go):

   ```bash
   eval/.venv/bin/uplab run eval/experiments/bp-sim
   ```

4. Follow it; `PENDING` runs have no result yet:

   ```bash
   eval/.venv/bin/uplab status eval/experiments/bp-sim
   ```

5. When it has ended, write the reports:

   ```bash
   eval/run.sh --report --dir eval/experiments/bp-sim
   ```

Slurm enforces the time and memory limits; with `--smoke` and `--local` there are none. A run
that has a result is never run again, so every command can be repeated. What to do when a job
stops, how to submit the runs yourself, and why an experiment directory cannot be moved are in
the [ASP evaluation's README](https://github.com/MFaisalZaki/pyBehaviourPlanningASP/tree/main/eval#when-something-stops)
and hold here too. The checkout is installed editable: `git pull` while runs are queued changes
the planner under them.

## Results

Results go to `eval/experiments/<name>/`: `runs/<run-id>/` (the plans, `validation.json`,
`stages/behaviour-spaces/result.json`), `exports/` (`runs.csv`, `plans.csv`, `tasks.csv`,
`metrics.csv`) and `reports/`:

| | |
|---|---|
| `plansets.csv`, `errors.csv` | per run: plans asked, returned, valid, distinct; the runs that failed |
| `coverage.csv` | per request, variant and game: instances solved, i.e. with at least k distinct valid plans |
| `diversity.csv`, `diversity-summary.csv` | the indicators on the instances every variant solved, and their means |

In the exports the scores are the columns `behaviour-spaces.b_coverage`, `b_maxsum`, `b_maxmin`,
`b_novelty` and each plan's behaviour is `behaviour-spaces.behaviour`. The engine's metrics are
the `engine.*` columns: `behaviours`, `features`, `optimal_length`, `cost_bound`, `outcome`
(`complete`, `exhausted`, `timeout`, `unsolvable`), `expansions`, `simulator_expansions`, and for
the pool variants `pool`, `pool_behaviours`, `pool_outcome`.

"Solved" is the ASP evaluation's rule, and few tasks here have k shortest plans (see below): by
the counts in the table only puzznic 7 and lolo 0 can be solved at k = 5 and 10, and none at
k = 100. The other runs end `exhausted` with every plan there is; their scores are in
`exports/runs.csv` and not in the diversity reports.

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
`claimed_complete` true even with fewer than k plans, while `reports/coverage.csv` counts it as
not solved.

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
