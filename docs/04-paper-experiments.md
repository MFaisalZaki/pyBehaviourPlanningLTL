# 4. Reproducing the paper experiments

The [`paper_experiments/`](../paper_experiments) directory holds the harness behind
[Diverse Planning with Simulators via Linear Temporal Logic](https://arxiv.org/abs/2510.17418). The
pipeline is:

```
generate-benchmark-slurm-tasks.py  ->  task JSON + SLURM scripts
run-benchmark.py --taskfile ...    ->  one result JSON per task
analyser.py                        ->  summary tables + violin plots
```

You can run a single task locally without SLURM, which is the best way to start.

## Running one task locally

A task is a JSON file. Write one directly:

```json
{
  "envname": "PDDLEnvBaking-v0",
  "index": 0,
  "planner": "fbi-ltl",
  "k": 2,
  "rundir": "/tmp/bench/runs/baking",
  "outputdir": "/tmp/bench/results",
  "taskname": "2-PDDLEnvBaking-v0-0-fbi-ltl",
  "errordir": "/tmp/bench/errors"
}
```

| Field | Meaning |
|-------|---------|
| `envname` | PDDLGym env id, or one of `puzznic`, `nasim`, `pandemic`, `mfgrl`, `urban_planning` |
| `index` | Problem instance index |
| `planner` | `fbi-ltl` (with dimensions) or `fbi-ltl-naive` (top-k baseline) |
| `k` | Number of plans requested |
| `outputdir` | Where `<taskname>-results.json` is written |
| `taskname` | Result filename stem; convention is `<k>-<envname>-<index>-<planner>` |
| `errordir` | Created on startup; errors from the profiled run land here |

> [!TIP]
> Use **absolute paths**. `outputdir`, `rundir`, and `errordir` are resolved against the current
> working directory, so relative paths scatter output wherever you happened to run from.

Run it:

```bash
cd paper_experiments
python run-benchmark.py --taskfile /tmp/bench/tasksdir/2-PDDLEnvBaking-v0-0-fbi-ltl.json
```

`run-benchmark.py` imports `env_dependent_dims` as a top-level module, so run it from inside
`paper_experiments/` (or add that directory to `PYTHONPATH`).

The result:

```json
{
    "plans": [
        "putegginpan(egg-0:ingredient,pan-0:pan)->...->bakecake(new-0:ingredient,oven-0:oven)\n;behaviour: true & FG(cost_is_5 & plan_found_cdts)",
        "cleanpan(pan-0:pan,soap-0:soap)->...->bakecake(new-0:ingredient,oven-0:oven)\n;behaviour: true & FG(cost_is_6 & plan_found_cdts)"
    ],
    "diversity-scores": { "behaviour-count": 2 },
    "info": {
        "domain": "PDDLEnvBaking-v0", "problem": 0,
        "planner": "fbi-ltl", "tag": "fbi-ltl",
        "planning-type": "simulation", "k": 2, "q": 1.0
    },
    "total-time-seconds": 0.14252305030822754
}
```

`behaviour-count` is the headline metric: distinct behaviours among the returned plans. Comparing
`fbi-ltl` against `fbi-ltl-naive` at the same `k` is the paper's central experiment.

> [!NOTE]
> `run-benchmark.py`'s `__main__` calls `solve(args)` once directly (an uncommented debugging line)
> and then **again** under `cProfile`. Every task runs twice and the results file is written twice.
> The first call is unguarded, so an exception escapes rather than being logged to `errordir`.

## Which dimensions each domain gets

`get_env_and_dims` in [`run-benchmark.py`](../paper_experiments/run-benchmark.py) hardcodes the
mapping. PDDLGym domains get `GoalPredicatesOrderingTreeSearch` + `CostBoundTreeSearch`; the
simulator domains get bespoke dimensions from
[`env_dependent_dims.py`](../paper_experiments/env_dependent_dims.py):

| Domain | Dimensions |
|--------|-----------|
| any `PDDLEnv*` | goal-predicate ordering, cost |
| `puzznic` | `ScoreTreeSearch`, `MatchedBoxesTreeSearch` |
| `nasim` | `CompromisedHostsTreeSearch` |
| `pandemic` | `InterventionsDeployedTreeSearch`, `InfectionUtilityTreeSearch` |
| `mfgrl` | manufacturing cost / utility / resources |
| `urban_planning` | `SustainabilityTreeSearch`, `DiversityTreeSearch` |

These are worth reading as dimension examples: they show how to bucket a continuous quantity into
atoms (`sustainability_is_high`), encode a ratio as a name (`infection_factor_0_5`), and express
"first time each host was compromised" as an ordering.

`env_dependent_dims.py` also monkey-patches `flloat`'s `LTLfImplies.truth`, which it notes is buggy.
The patch applies on import, so it is only active for the experiment harness.

> [!IMPORTANT]
> The non-PDDL domains need Planiverse's **full** dependency stack (jax, pyboy, nasim, scipy), which
> the install recipe in the README deliberately skips with `--no-deps`. The PDDLGym domains — the
> bulk of the benchmark — work with the light install.

## Generating the full benchmark

```bash
python paper_experiments/generate-benchmark-slurm-tasks.py \
    --venv-dir  $(pwd)/venv \
    --sandbox-dir $(pwd)/sandbox-benchmark
```

This writes, under `--sandbox-dir`:

```
tasksdir/       one JSON per task
slurm-dumps/    one .sh per task
resultsdir/     where results land
profiling/      cProfile output
errors/  runs/
simulator-tasks-summary.csv
```

The sweep is every registered PDDLGym domain plus `puzznic`/`nasim`/`pandemic`, over every problem
instance, for `k ∈ {1, 2, 5, 10, 100, 1000}` and both planners (`k=1` is naive-only) — tens of
thousands of tasks. For a smaller sweep, edit `kvalues`, `planners`, and `get_envs()` at the bottom
of the script.

Use `--use-conda --conda-name <env>` to emit conda activation instead of venv activation.

> [!WARNING]
> On the conda path, `construct_run_cmd` uses the bare name `rundir` instead of `task["rundir"]`.
> That resolves to a module-level global left behind by the generation loop, so **every** generated
> script `cd`s into the *last* task's run directory — one shared working directory across all of
> them, rather than one per task. It fails silently: each script still has the right job name and
> `--taskfile`. The venv path uses `task["rundir"]` correctly and is unaffected.

## Submitting to SLURM

`split-slurm.sh` batches the per-task scripts into array jobs of 1000:

```bash
sh paper_experiments/split-slurm.sh \
    $(pwd)/sandbox-benchmark/slurm-dumps \
    $(pwd)/sandbox-benchmark/splitted-slurm-dumps \
    simulators <partition-name>
```

`init-benchmark.sh <partition>` / `init-benchmark-conda.sh <partition>` chain the venv/conda setup,
task generation, and splitting. Both call a plain `pip install .`, which fails on Python 3.12 for the
reasons in [Troubleshooting](05-troubleshooting.md#installation) — apply the README's recipe instead,
or patch that line. Each task defaults to a 30-minute, 16GB SLURM allocation.

> [!NOTE]
> The 1800s/16GB limits on `ForbiddenBehaviorLTLPlanner` are **not enforced in-process**:
> `BehaviorSpaceLTL.check` accepts `timeout` and `memorylimit` and ignores both. Only SLURM's limits
> actually stop a runaway task, which is why timeouts show up as SLURM kills rather than clean
> results.

## Analysing results

```bash
python paper_experiments/analyser.py \
    --sandbox-dir $(pwd)/sandbox-benchmark \
    --outputdir   $(pwd)/sandbox-benchmark/results-analysis
```

Needs `pandas`, `seaborn`, `matplotlib`, and `scipy`, which are not declared anywhere — install them
separately.

It reads `resultsdir/`, drops tasks that returned fewer than `k` plans or took zero time, and writes:

- `summary_tables.json` — coverage, execution time, behaviour counts, and a paired t-test (ANOVA for
  3+ planners) over instances **all** planners solved
- `perdomain_summary_tables.json` — the same, per domain
- `plots/violin-bdc-*.pdf` — behaviour-count violin plots (skipping `k ∈ {1, 1000}`)

Two things to know before trusting its output:

- **It cannot read `run-benchmark.py`'s filenames as-is.** `parse_filename` recovers `k` by splitting
  on the last `_`, but the runner emits hyphen-separated names like
  `2-PDDLEnvBaking-v0-0-fbi-ltl-results.json`, which contain no underscore. It raises
  `ValueError: invalid literal for int() with base 10`. Its `planner_name_map` is also keyed on
  `iwk1-k` / `iwk1-diverse` while the runner writes the tags `fbi-ltl` / `fbi-ltl-naive`. The
  analyser was last used against an older naming scheme; reconcile the names (or the parser) before
  running it on fresh results.
- `remove_noisy_entries` unconditionally drops `nasim` instance 12 as "buggy".
