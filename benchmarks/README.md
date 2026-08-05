# ltlbench — benchmark harness for pyBehaviourPlanningLTL

The FBI_LTL counterpart of ASPPlanners'
[aspbench](https://github.com/MFaisalZaki/ASPPlanners/tree/master/benchmarks):
the same experiment layout, the same stages, one slurm job per
(planner-configuration, task) pair, and a results tree that aggregates into
coverage and behaviour-diversity tables. If you have driven aspbench, this
drives the same way; where the two differ it is because the planners differ —
what varies here is the *search configuration* of one planner, and the
headline number is behaviour diversity rather than validated plans.

The whole thing is one script away:

```bash
cd benchmarks
./setup_benchmark.sh              # venv, installs, default experiment, job arrays
```

## The stages

```
ltlbench init      → an experiment directory (limits + planner configurations)
ltlbench discover  → what tasks the selected suites hold
ltlbench generate  → one run command per (planner, task), plus slurm arrays
ltlbench solve     → run ONE pair under its limits, dump a JSON result   (slurm calls this)
ltlbench analyze   → results.csv + coverage / diversity report
```

Everything except `solve` is stdlib-only — none of it imports
`behaviour_planning_ltl` — so you can generate a sweep on a laptop and let
only the compute nodes carry the planner (and pddlgym/planiverse).

## Where the tasks come from

A task is (suite, domain, instance): a simulator plus a problem index,
matching how `paper_experiments/run-benchmark.py` addresses the paper
benchmarks. Three suites are built in:

| suite | contents | needs |
|---|---|---|
| `toy` | dependency-free simulators shipped with the harness | nothing |
| `pddlgym` | the PDDLGym domains the paper sweeps (Baking, Blocks, Depot, Gripper, ...) | `pip install '.[pddlgym]'` + the `--no-deps` Planiverse install from the [README](../README.md#installation) |
| `planiverse` | the non-PDDL simulators (puzznic, nasim, pandemic, mfgrl, urban_planning) | Planiverse's full stack |

`--tasks-file mine.json` replaces the built-ins with your own list (same
shape `discover --json` emits) — nothing in the harness is specific to them.

The `pddlgym` suite deliberately includes Gripper, which the *default*
novelty rule cannot solve (docs/05-troubleshooting.md): expect `NO_PLANS`
rows under legacy configurations and `SOLVED` under
`novelty_rule='standard'` ones. That contrast is a result, not a bug — the
toy suite's `revisit` domain shows the same thing in miniature.

## Experiment configuration

An experiment is a directory, the same shape aspbench uses:

```
experiment/
├── exp-details.json        limits + task selection
└── planners/
    ├── fbi-ltl.json
    ├── fbi-ltl-naive.json
    ├── fbi-ltl-dfa.json
    └── fbi-ltl-bfws.json
```

A planner configuration is a `SearchConfig` for `ForbiddenBehaviorLTLPlanner`
plus the number of plans to ask for:

```jsonc
// planners/fbi-ltl-bfws.json
{
    "planner-tag": "fbi-ltl-bfws",
    "search-config": {"search": "bfws", "monitor": "dfa", "early_prune": true},
    "k": 5,
    "dimensions": "default",     // "naive" = no dimensions, the top-k baseline
    "suites": ["toy", "pddlgym"] // optional: restrict this configuration
}
```

**Every `.json` in `planners/` is benchmarked.** To leave one out, delete its
file. `init` copies in any starter configuration the experiment does not have
yet; existing files are never overwritten, so local edits survive a re-run.
The four starters cover the axes of the implementation: the published
defaults, the naive top-k baseline, compiled DFA monitors with the corrected
novelty rule, and BFWS with the early prune.

`dimensions: "naive"` runs the planner with no dimensions but still *scores*
the returned plans on the task's default dimensions — the paper's
methodology, so the baseline is comparable.

## Sandbox layout

```
sandbox/
├── tasks.json                       the resolved task list (what "attempted" means)
├── cmds/<planner>.txt               one ltlbench-solve command per line
├── slurm/ltlbench-<planner>.sbatch  job array, one index per line of that file
├── slurm/submit_all.sh
├── run_local.sh                     the same commands through xargs -P, no scheduler
├── results/<planner>/<task>.json
├── errors/<planner>/                tracebacks of crashed tasks
└── analysis/                        results.csv, summary.txt, summary.json
```

## What a run records

Each result JSON carries the task and planner identity, the limits it ran
under, timings, the plans with their behaviour formulae, and:

* **`behaviour-count`** — `BehaviourDiversityCount` over the returned plans,
  the score the paper reports;
* **`expansions-per-behaviour`** — simulator calls (env.successors()
  invocations) per behaviour found;
* **`plans-per-1000-expansions`** — plans found per search budget, the
  number that catches a heuristic steering into behaviourally novel but
  plan-free regions (more behaviours per plan is no gain if fewer plans come
  back per simulator call).

| status | meaning |
|---|---|
| `SOLVED` | at least one plan came back |
| `NO_PLANS` | the search exhausted honestly: under this configuration, nothing further exists — for the forbid loop this is a *claim*, not a failure |
| `TIMEOUT` / `MEMOUT` | the task's own limit fired; plans found so far are in the result |
| `ERROR` | it crashed; the traceback is in `errors/` |
| `KILLED` | the scheduler killed the job before it could report |
| `MISSING` | the pair never produced a result at all |

Two aspbench decisions carried over deliberately:

* **Limits are enforced twice.** The runner arms its own alarm and
  address-space limit under what slurm gets (the headroom in
  `exp-details.json`), and the planner's `solver_timeout` sits under both, so
  a timeout comes back as a `TIMEOUT` row that still carries the plans found
  so far, rather than as a missing file.
* **`MISSING` is counted.** `tasks.json` records what was attempted, so a
  coverage percentage is never computed over a quietly smaller denominator.

## Running and collecting

```bash
bash sandbox/slurm/submit_all.sh          # one job array per planner configuration
bash sandbox/run_local.sh 8               # or locally, 8 at a time
ltlbench analyze --sandbox-dir sandbox --per-domain
```

`analyze` prints (and writes to `analysis/`) coverage per configuration, an
outcome breakdown, behaviour totals with the effort metrics, a head-to-head
restricted to the tasks *every* configuration solved, and — with
`--per-domain` — a behaviours-per-domain table.

`generate --skip-existing` drops the pairs that already have a result, so
after a partial sweep (or a new planner configuration) you regenerate and
submit again without redoing finished work.

## Smoke test

The `toy` suite makes a sweep that finishes in seconds and needs nothing
installed beyond the core package:

```bash
ltlbench generate --exp-dir exp-configurations/default --sandbox-dir /tmp/smoke --suites toy
bash /tmp/smoke/run_local.sh 4
ltlbench analyze --sandbox-dir /tmp/smoke --per-domain
```

Expect the `revisit` row to split the field: `NO_PLANS` under the legacy
novelty rule, `SOLVED` under the corrected one.
