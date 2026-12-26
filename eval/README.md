# Evaluation

The evaluation runs on [up-lab](https://github.com/MFaisalZaki/uplab), as that of
[pyBehaviourPlanningASP](https://github.com/MFaisalZaki/pyBehaviourPlanningASP/tree/main/eval).
Each task is a Planiverse environment (four games and NASim's networks) or a problem of a
[PDDLGym](https://github.com/tomsilver/pddlgym) environment, presented as a Unified Planning
problem by `planiverse.up`, so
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
| `eval/.venv` | up-lab installed, with Planiverse, PDDLGym and NASim, on which `validate` replays the plans |
| `eval/experiments/bp-sim` | the experiment: the environments of the planner and the scoring stage, and one directory per run |

PDDLGym and Planiverse are each pinned once, in `experiment.yaml`; Planiverse to a commit of its branch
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

5. When it has ended, write the tables and figures:

   ```bash
   eval/run.sh --report --dir eval/experiments/bp-sim
   ```

Slurm enforces the time and memory limits; with `--smoke` and `--local` there are none. A run
that has a result is never run again, so every command can be repeated. What to do when a job
stops, how to submit the runs yourself, and why an experiment directory cannot be moved are in
the [ASP evaluation's README](https://github.com/MFaisalZaki/pyBehaviourPlanningASP/tree/main/eval#when-something-stops)
and hold here too. The checkout is installed editable: `git pull` while runs are queued changes
the planner under them.

### Adding tasks or values of k

Add them to `tasks.yaml` or to the `requests` of `experiment.yaml`, update the checkout on the
cluster and, when no job of the experiment is queued, repeat steps 2 to 4 on the same experiment
directory. Only the runs without a result are planned and validated. Scoring is repeated for all of
them when its environment has changed, with the same scores.

The directory then holds the old and the new runs. To analyse it on another machine, copy it over
the older copy there; `runs/index.jsonl` has to come from the newer one, as it lists the runs:

```bash
rsync -a --exclude envs <cluster>:<checkout>/eval/experiments/bp-sim/ eval/experiments/bp-sim/
eval/run.sh --report --dir eval/experiments/bp-sim
```

## Results

Results go to `eval/experiments/<name>/`: `runs/<run-id>/` has the plans, `validation.json` and
`stages/behaviour-spaces/result.json` of each run. `eval/run.sh --report --dir <directory>` compares
the planners with up-lab's `uplab-plansets` and writes tables (CSV and LaTeX) and figures (PDF) to
`analysis/plansets/`. It only reads the runs, so it also works on a copy of the directory made on
another machine.

| | |
|---|---|
| `results`, `outcomes-*` | how the runs ended: solved, fewer than k plans, error, out of time or memory |
| `coverage.csv`, `domain-coverage.csv`, `survival-*` | the instances solved |
| `diversity.csv`, `pairwise.csv` | the mean scores on the instances every variant solved; every pair of variants |
| `totals`, `versus-*`, `violin-*`, `domain-wins*`, `gain*` | FBI against FBI naive (the `pool-*` variants), on B-Coverage and on B-MaxSum |
| `significance*`, `runtime*` | the tests of these comparisons, and the wall times |
| `fbi-vs-topk/`, `fbi-coverage-vs-maxsum/`, `naive-coverage-vs-maxsum/` | the same files for the comparisons of `analysis.yaml` |

`labels.yaml` has the planners' names in the figures and LaTeX tables. up-lab's
[README](https://github.com/MFaisalZaki/uplab#comparing-plan-sets) describes every file.

`eval/.venv/bin/uplab export <directory>` writes the runs and plans as tables to `exports/`, once the
results are collected and on the machine they were made on. There
the scores are the columns `behaviour-spaces.b_coverage`, `b_maxsum`, `b_maxmin`,
`b_novelty` and each plan's behaviour is `behaviour-spaces.behaviour`. The engine's metrics are
the `engine.*` columns: `behaviours`, `features`, `optimal_length`, `cost_bound`, `outcome`
(`complete`, `exhausted`, `timeout`, `unsolvable`), `expansions`, `simulator_expansions`, and for
the pool variants `pool`, `pool_behaviours`, `pool_outcome`.

An instance is solved by a run that returned at least k distinct valid plans, the ASP evaluation's
rule. A run that ends `exhausted` with every plan there is, but fewer than k, is not solved
("Fewer" in the tables).

**Change the experiment's `name` when you change what is run.** up-lab names a run by its task,
variant and request names and never repeats one that has a result, so after a change of the bound,
a variant's parameters or a task's features the old results would be kept. `run.py` stops when it
finds such runs; adding tasks, variants or requests is fine.

## What is run

| | |
|---|---|
| Tasks | the 602 of `tasks.yaml`. Planiverse, 372, bundled + generated: puzznic 19 + 53, lolo 39 + 61, flipull 100 + 0, amazing_tater 53 + 47. NASim networks (`network_attack`), 97. PDDLGym, 133 of 25 domains |
| Variants | `bp-sim-topk` (no features: k distinct plans, shortest first), `bp-sim-coverage`, `bp-sim-maxsum`, and the baselines `pool-coverage`, `pool-maxsum`, called FBI naive in the figures and LaTeX tables |
| Requests | k = 1, 5, 10, 100, 1000 shortest plans (`quality_bound: 1.0`); k = 1 is the cost of solving the task at all |
| Stages | `plan`, `validate`, `behaviour-spaces` |
| Limits | 1800 s and 16 GB per run, enforced by Slurm only |
| Runs | 602 x 5 x 5 = 15050 |

`tasks.yaml` is written by `make_tasks.py`, which runs breadth-first search on the first 100
levels of each game and keeps those it solves in 10 CPU seconds (`pNN`; on an Apple M-series
machine, three minutes on ten cores). Of the others, 146 reached the limit and 43, nearly all in lolo,
have no plan. `eval/.venv/bin/python eval/make_tasks.py --time 300` keeps harder levels too.

Levels from Planiverse's generators (`sNNN`, drawn from seed NNN) then fill each game up to 100:
the first seeds' that are distinct, need at least 15 actions (many draws are trivial) and are
drawn and solved in 5 CPU seconds, as every run and stage draws its level again. Puzznic stops at
72: 600 seeds gave no more. The generators keep only levels a small search solves, so generated
levels are shorter than the bundled ones; report the two apart where that matters.

**NASim.** Planiverse's `network_attack`: NASim's 18 benchmark networks and 82 generated ones, on
which the planner takes the attacker's part until every sensitive host is rooted. Search solves 97
in 10 CPU seconds, in 4 to 12 actions; not 8, 15 and 17. NASim's pin in `experiment.yaml` is
repeated in `planiverse-overrides.txt`, as Planiverse asks for it unpinned: change both.

**PDDLGym.** `pddlgym_tasks.py` puts PDDLGym's environments behind the simulator interface the
planners search: PDDLGym's action space gives the actions of a state and its transition function
the next one. One variant is taken of each domain that is deterministic (not navigation,
tireworld, exploding blocks or river) and that PDDLGym runs without Prolog (not fridge or the
quantified and equality blocks). Of the first 30 problems and the first 30 test problems of a
domain that breadth-first search solves in 10 CPU seconds, the 10 with the longest shortest
plans are kept, of at least 5 actions; `pNN` and `tNN` are the environment's own numbers.
Six of the 31 domains tried have none: conditionalferry, footwear, manygrid, manygripper,
manymiconic and slidetile, whose problems reach the limit or have no plan.

Many levels have a single behaviour among their shortest plans, and fewer than k of them. A run
then returns every shortest plan and ends `exhausted`.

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
| puzznic | per colour: its first match (`cleared(box-c,`) and its last block going (`all-boxes-matched(box-c)`) | left, right, up, down |
| lolo | per heart: Lolo reaching its cell, which collects it; an enemy shot into an egg | left, right, up, down, shoot |
| flipull | per colour: it comes into hand; the player climbing to rows 4 and 2 | up, down, throw |
| amazing_tater | per turnstile: turned a quarter either way; per block: the tater entering its first cell, which pushes it | left, right, up, down |
| network_attack | per sensitive host: it is rooted; per other host, in address order: a foothold on it | the kinds of action, and the services and processes attacked |
| PDDLGym | per goal fact not true at the start: it is achieved, so `go` is the order of the goals | the operators |

The events are read off the level's initial state (PDDLGym: and goal) by one rule per game (`events` in
`make_tasks.py`), at most 6 per level, as `go` has a property for every ordered pair; no plan is
looked at.

The scoring stage is
`behaviour_planning_ltl.up_engine:score`: `Indicators` over the run's valid, distinct plans,
with the result shape of up-lab's built-in `behaviour-spaces` stage, whose name it takes so
that the columns match those of the ASP evaluation.
