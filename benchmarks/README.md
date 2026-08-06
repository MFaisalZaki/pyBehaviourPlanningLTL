# ltlbench — benchmarking behaviour_planning_ltl

A benchmark harness for the diverse-planning library in this repository, modelled on
[ASPPlanners' `aspbench`](https://github.com/MFaisalZaki/ASPPlanners/tree/master/benchmarks):
the same six-stage flow, sandbox layout, status vocabulary and correctness rules,
adapted to planning over simulators — a run's payload is a *plan set*, so the metrics
are set-level (behaviour count, simulator calls per behaviour, plans per call budget)
rather than a single plan's length.

## Quickstart

```bash
./setup_benchmark.sh                  # interactive: configurations, limits, venv or container
./setup_benchmark.sh --yes            # same, all defaults
./setup_benchmark.sh --apptainer --yes  # build an image and run every task inside it
```

or by hand:

```bash
pip install -e ..                     # the library (only `ltlbench solve` needs it)
pip install -e .                      # this harness (stdlib-only otherwise)
ltlbench generate --exp-dir exp-configurations/all-configurations --sandbox ../benchmark-run
../benchmark-run/run_local.sh 4       # or: bash ../benchmark-run/slurm/submit_all.sh
ltlbench analyze  --sandbox ../benchmark-run --per-domain
ltlbench report   --sandbox ../benchmark-run
```

**The default sweep is the whole benchmark**: all three tracks, every instance of every
domain, no per-domain cap, at k = 5, 10, 100, 1000. That is 1371 tasks x 10 planners x
4 k = **54,840 runs**, and it needs pddlgym and planiverse installed (the setup script
does that for you). Nothing is capped unless you cap it.

For a fast check that the pipeline works before you spend cluster time:

```bash
./setup_benchmark.sh --tracks builtin --k-values 5 --yes    # 60 runs, seconds, no extras
```

The **builtin** track is six dependency-free simulators from this repository's docs and
tests, so it runs anywhere — the same role aspbench's fixture smoke test plays. To trim
the real sweep instead of replacing it, use `--max-instances N` (first N problems per
domain) rather than dropping tracks.

## k is a sweep axis

A run is a **(planner, task, k) triple**. Every experiment sweeps

```jsonc
"cfgs": { "k-values": [5, 10, 100, 1000] }
```

so each planner runs each task once per k, and k appears in every path
(`results/<tag>/k<K>/<slug>.json`), every command (`--k <K>`), every job array
(`ltlbench-<tag>-k<K>.sbatch`) and every aggregate. Change it once, in the experiment —
`./setup_benchmark.sh --k-values "5 10"` writes it for you.

A planner configuration may narrow the set with its own `"k-values": [5]`. When one
does, `generate` names it and reports how many combinations are therefore missing —
a narrowed sweep that printed the experiment's k values would read as complete when it
is not.

A scalar `"k"` on a planner is **rejected**, not read as a one-element narrowing. It
predates the sweep, and `setup_benchmark.sh` reuses an existing experiment's planner
files rather than overwriting them — so a work directory created by the older script
would keep `"k": 5` and generate a quarter of the sweep while every summary line still
said 5, 10, 100, 1000. Re-running `setup_benchmark.sh` over such a directory strips the
stale field and says so; a hand-written one gets an error naming the fix.

**k is never pooled away in the analysis.** `behaviour-count` is a count, not a rate:
5 behaviours out of 5 requested and 5 out of 1000 are opposite results, and averaging
them would make a planner that saturates immediately look like one that keeps finding
behaviours. So:

- `analysis/summary.txt` leads with the per-k table; the summed-over-k table is a
  coverage figure, not a comparison, and nothing should be quoted from it alone.
- head-to-head is computed **within** a k (`summary["head-to-head"]["100"]`).
- the diversity score normalises against the best behaviour count at that **(task, k)**,
  since the best reachable count grows with k.
- `report/` writes both `.tex` tables with a `$k$` column, and `report.json` carries
  `diversity-scores-by-k`.

Job arrays are split per (planner, k) rather than per planner alone: k=1000 is where the
budget goes, and `scancel` on its array leaves the k=5 results standing. Commands are
emitted smallest-k first, so a sweep cut short has every planner at the small k rather
than half the planners at all of them.

Expect the cost to be dominated by large k. Once a task's behaviours are exhausted the
outer loop stops and the top-k *fill* pass takes over, which forbids each returned plan
as an explicit LTLf disjunct — so its per-node check grows with the number of plans
already found, and wall-clock grows faster than k. On the builtin track that is visible
between k=100 and k=1000; budget the 30-minute per-task limit accordingly, and read
`TIMEOUT` rows at k=1000 as a measurement rather than a failure.

## Stages

| stage | what it does | needs the library? |
|---|---|---|
| `init` | writes `exp-details.json` + `planners/*.json` (`--matrix all` for the full set) | no |
| `catalog` | shows the instance catalog; `--refresh` rediscovers it from the installed environments | only for `--refresh` |
| `tasks` | lists the task catalog the experiment selects | no |
| `generate` | writes the sandbox: `tasks.json`, one command per (planner, task, k), slurm job arrays, `run_local.sh` | no |
| `solve` | runs ONE (planner, task, k) under time/memory limits, writes one result JSON | **yes** |
| `analyze` | collects results into `analysis/results.csv`, `summary.txt`, `summary.json` | no |
| `report` | writes `report/results.txt`, booktabs `.tex` tables, `report.json` | no |

Only `solve` imports the planning stack (and per track, pddlgym/planiverse); every
other stage is stdlib. Generate a sweep on a laptop; only compute nodes need installs.

## The planner matrix

`exp-configurations/all-configurations/` is the full sweep: every search the library can
run, laid out so each pair of rows differs in exactly one thing. Three axes:

| axis | values | `SearchConfig` field |
|---|---|---|
| search | IW / BFWS | `planner` |
| novelty rule | old (published) / new (corrected) | `novelty_rule` |
| behaviour representation | LTL formula over the prefix / compiled DFA | `monitor` |

IW crosses novelty rule × representation. BFWS is DFA-monitored and keyed on
`(state, q)` *by construction* — `SearchConfig` forces those two fields — so it has no
representation axis; its axis is the behaviour heuristic h_B instead. Each search then
gets a naive counterpart: the same search with no behaviour dimensions handed to the
planner, so nothing is ever forbidden and it degenerates into plain top-k.

| tag | planner | `search-config` | what it is |
|---|---|---|---|
| `iw-old-ltl` | `fbi-ltl` | `{}` | the published planner, unchanged — the baseline |
| `iw-old-dfa` | `fbi-ltl` | `{"monitor": "progression"}` | old IW, behaviours compiled to DFAs |
| `iw-new-ltl` | `fbi-ltl` | `{"novelty_rule": "standard"}` | corrected IW, behaviours as LTL over the prefix |
| `iw-new-dfa` | `fbi-ltl` | `{"monitor": "progression", "novelty_rule": "standard"}` | corrected IW, DFA-monitored |
| `bfws-plain` | `fbi-ltl` | `{"planner": "bfws", "heuristic": "none"}` | BFWS ordered by ⟨w, #g⟩ alone |
| `bfws-hb` | `fbi-ltl` | `{"planner": "bfws", "heuristic": "attract"}` | BFWS with the behaviour heuristic h_B |
| `naive-iw` | `fbi-ltl-naive` | `{}` | top-k over the published IW |
| `naive-bfws` | `fbi-ltl-naive` | `{"planner": "bfws"}` | top-k over BFWS |
| `bfws-hb-coverage` | `fbi-ltl` | `{"planner": "bfws", "heuristic": "coverage"}` | the other h_B (repulsion, not attraction) |
| `bfws-hb-archive` | `fbi-ltl` | `{"planner": "bfws", "heuristic": "attract", "reachable_prune": true, "collect": "archive"}` | everything on |

The last two are extras rather than ablation partners; delete their files to drop them.
`tests/test_benchmark_harness.py::TestAllConfigurationsRun` pins the one-field diffs and
runs every row, so the matrix cannot drift into comparing two things at once.

### How to read it

- **`naive-*` vs its search.** The naive rows run the *same* search; only the dimensions
  differ, and naive is still *scored* against the full dimension set exactly like the
  paper's `fbi-ltl-naive`. The **`behaviours`** column between `naive-iw` and
  `iw-old-ltl` is therefore the value of behaviour forbidding itself. The `many-route`
  instance exists to keep this informative at small k: five cost-2 routes
  share one behaviour, so top-k fills up on behaviourally identical plans (5 plans,
  1 behaviour) while forbidding reaches the cost-3 behaviour. Smaller instances are
  exhausted by every planner by k=5 and tie — which is the other reason to read the
  k=100 and k=1000 rows: they are where the instances stop saturating.
- **LTL vs DFA (`iw-old-ltl`/`iw-old-dfa`, `iw-new-ltl`/`iw-new-dfa`).** These make
  *identical pruning decisions by construction* — by the progression theorem the
  per-step residual verdict equals `truth()` on the whole prefix — so solved,
  behaviours, plans, nodes and simulator calls must match row for row. **A mismatch is a
  bug, not a finding**, and the test suite asserts the equality. The isolated difference
  is monitoring *cost*: read **`mean-s`** / `solve_seconds` at equal simulator calls.
  Expect the DFA path to pay off on long prefixes with many forbidden behaviours (the
  real tracks under a 30-minute budget) and to be a wash or slightly behind on toy
  instances where compilation is not amortised.
- **old vs new novelty rule (`iw-old-*`/`iw-new-*`).** The new rule reaches instances
  the old one cannot — `revisit` is UNSOLVABLE for both `iw-old-*` rows and SOLVED for
  both `iw-new-*` rows, the same shape as `PDDLEnvGripper-v0`. It also finds **fewer
  plans** everywhere else, and that is worth understanding before quoting it: `IWPlanner`
  pins `self.i` at the first width that succeeded and reuses it for every later
  forbid-iteration. Under the old path-relative rule that is harmless; under the
  corrected rule the atom-tuple table is a search-global filter, so at the pinned width
  the second search prunes the alternative route away and returns nothing. On the
  builtin track every `iw-new-*` row therefore stops at one plan; re-running the width
  iteration per forbid-round recovers 2/3/5 plans on delivery/three-route/wide-delivery.
  This is a property of the library, not of the harness — the suite measures it, it does
  not work around it.
- **`bfws-plain` vs `bfws-hb`.** One field, so **`calls/behaviour`** is the impact
  column. Watch `behaviours` and `plans/1k-calls` alongside it: the failure mode for h_B
  is steering into behaviourally novel but plan-free regions, which trades plans for
  novelty and ends up with *less* diversity.
- **IW vs BFWS.** These additionally differ in completeness — BFWS uses novelty as a
  sort key rather than a filter, so nothing is discarded.

## Tracks and the instance catalog

| track | domains | instances | needs |
|---|--:|--:|---|
| `builtin` | 6 | 6 | nothing |
| `pddlgym` | 82 | 1290 | `pip install '..[pddlgym]'` + planiverse's `PDDLGymEnv` wrapper |
| `planiverse` | 3 | 75 | planiverse |

- **builtin** — `delivery`, `three-route`, `many-route`, `wide-delivery`, `revisit`,
  `fork-join` (see `ltlbench/builtin_envs.py`). Runs anywhere. `revisit` separates the
  novelty-rule configurations (the `PDDLEnvGripper-v0` failure shape), `fork-join`
  separates the closed-list configurations, and `many-route` separates the naive
  baseline at small k.
- **pddlgym** — **every** non-Test `PDDL*` environment in the gym registry, each with
  **all** its problems, exactly as
  `paper_experiments/generate-benchmark-slurm-tasks.py` enumerates them (`'PDDL' in
  name and not 'Test' in name`, then `len(env.problems)`). That is 82 domains and 1290
  instances, not a hand-picked handful. Three `Manyblocks*` domains ship no problem
  files and contribute nothing rather than a phantom instance 0.
- **planiverse** — puzznic (50), nasim (18), pandemic (7): the three environments and
  the counts that generator hard-codes. `mfgrl` and `urban_planning` are supported by
  `run-benchmark.py` but are not in its env list and have no published instance count,
  so they are **omitted rather than given an invented one** — add them to
  `ltlbench/catalog.json` if you know theirs.

Instance counts live in `ltlbench/catalog.json`, one count per (track, domain), from
which the instances are `0`..`n-1` — the indices `fix_problem_index` / `fix_index`
expect. They are **discovered, not written by hand**:

```bash
ltlbench catalog              # what the sweep will cover
ltlbench catalog --refresh    # re-import pddlgym and rewrite the counts
```

Keeping them in a file is what lets `tasks` and `generate` stay stdlib-only: the counts
are discovered once, on a machine with the environments installed, instead of importing
pddlgym every time a sweep is generated. Refresh after upgrading pddlgym.

**Scale.** The default — every track, every instance — is 1371 tasks x 10 planners x
4 k = **54,840 runs**. Cap it with `tasks.max-instances-per-domain` (`--max-instances
N`), which takes the first N problems of each domain: at N=2 the same sweep is 6,160
runs. Drop planner configurations by deleting their files, and narrow k with
`--k-values`.

`setup_benchmark.sh` installs the pddlgym extra and the planiverse wrappers
automatically when the tracks you pick call for them, into the venv or into the image.

### Behaviour dimensions per track

The runner builds the same dimensions `paper_experiments/run-benchmark.py` does, since
a behaviour count computed over a different dimension set is not comparable with the
paper's:

- **pddlgym** — goal-predicate ordering + cost. (`run-benchmark.py` also defines
  `get_resources_env()`, but never calls it on this branch; `tasks.PDDLGYM_RESOURCES`
  keeps the object map for anyone who wants resources as a separate experiment.)
- **planiverse** — the per-environment dimensions in
  `paper_experiments/env_dependent_dims.py`, loaded through that module.
- **builtin** — per environment, see `builtin_envs.build_dimensions`.

## Running inside a container

`setup_benchmark.sh` asks whether to build and run the sweep inside an
[Apptainer](https://apptainer.org/) container:

```
Build and run the sweep inside an Apptainer container? (yes/no) [no]:
```

Answer `yes` (or pass `--apptainer`, or `--no-apptainer` to skip the prompt) and it
stages the sources, builds `<work-dir>/ltlbench.sif` from `apptainer/ltlbench.def`, and
generates commands of the form

```bash
apptainer exec --cleanenv --bind <sandbox> --bind <experiment> ltlbench.sif \
    ltlbench solve --planner-cfg ... --task-id builtin:delivery:0 ...
```

instead of ones that source a virtualenv. Everything downstream is unchanged: the same
sbatch arrays, the same `run_local.sh`, the same result layout and analyzer — the two
runtimes differ only in the prefix on each command, which is what makes a sweep movable
between them.

| flag | effect |
|---|---|
| `--apptainer` / `--no-apptainer` | answer the prompt up front |
| `--apptainer-image PATH` | build into, or reuse, this `.sif` (default `<work-dir>/ltlbench.sif`) |
| `--rebuild-image` | rebuild even if the image exists |
| `--bind PATH[:DEST]` | extra bind mount, repeatable |

The image installs the pddlgym extra and the Planiverse wrappers whenever the tracks
call for them. That path needs a compiler and headers in the image: `pddlgym 0.0.7`
pins `pillow <10`, the newest Pillow under that cap is 9.5.0, and Pillow only began
publishing cp312 wheels at 10.0 — so on Python 3.12 pip *must* build Pillow from source,
which the `python:3.12-slim` base cannot do unaided (`RequiredDependencyException:
zlib`). `ltlbench.def` installs `build-essential zlib1g-dev libjpeg-dev
libfreetype6-dev` on that branch only, so an image built without the extras stays slim.

Notes:

- The sandbox and experiment directories are always bound **at their host paths**, so
  the results the container writes are the results the analyzer reads. Anything else the
  run touches (a shared scratch filesystem, a dataset) needs its own `--bind`.
- Either `apptainer` or `singularity` on `PATH` will do. The build tries unprivileged
  first and retries with `--fakeroot`, since which of the two works is a site decision.
  If neither is installed the script says so **as soon as you answer the prompt**,
  rather than after the remaining questions, and stops without writing anything.
- **Build there, generate here.** Neither macOS nor most laptops run Apptainer. Build
  the image once on the cluster, then generate the sweep locally against it:

  ```bash
  # on the cluster
  ./setup_benchmark.sh --apptainer --skip-install=false --yes   # or apptainer build by hand
  # on your laptop, pointing at the image's path on the shared filesystem
  ./setup_benchmark.sh --apptainer-image /shared/ltlbench.sif --skip-install
  ```

  Generation is stdlib-only, so the second command needs no planner install at all — it
  just writes commands that will run inside that image.
- Already have an image? `--apptainer-image /shared/ltlbench.sif --skip-install` skips
  the build and just generates against it.
- Generation still runs on the host — it is stdlib-only by design, so only the compute
  nodes need the image.
- The image ships `exp-configurations/`, so `apptainer exec ltlbench.sif ltlbench init
  --exp-dir ... --matrix all` works inside it too.

Build the image by hand if you prefer; `apptainer/ltlbench.def` documents the staging
layout it expects at the top of the file.

## The other shipped experiments

- `exp-configurations/ablation/` — a five-way cut of the matrix (`naive`, `iw-legacy`,
  `iw-dfa`, `bfws-plain`, `bfws-hb`) for when the full ten rows are more than a question
  needs.
- `exp-configurations/default/` — the four-row set the harness has always shipped
  (`fbi-ltl`, `fbi-ltl-naive`, `fbi-ltl-bfws`, `fbi-ltl-bfws-archive`), matching the
  planner names in `paper_experiments/`.

Pick one with `./setup_benchmark.sh --configurations <name>`.

## Configuration

`exp-details.json`:

```jsonc
{ "name": "all-configurations",
  "cfgs": { "timelimit": "00:30:00", "memorylimit": "8GB",          // "30m" / 1800 also fine
            "slurm-time-headroom": "00:05:00", "slurm-memory-headroom": "1GB",
            "slurm": { "cpus-per-task": 1, "partition": null, "account": null, "qos": null,
                       "max-parallel-jobs": 50, "max-array-size": 1000, "extra-directives": [] } },
  "tasks": { "tracks": ["builtin"], "max-instances-per-domain": 0,   // 0 = all
             "include-domains": [], "exclude-domains": [] } }
```

`planners/<name>.json` — one file per configuration; **every `.json` in the directory
is benchmarked** (delete the file to drop one):

```jsonc
{ "planner-tag": "bfws-hb",               // unique; names the results dir + CSV column
  "planner": "fbi-ltl",                   // "fbi-ltl" | "fbi-ltl-naive" (top-k baseline)
  "search-config": { "planner": "bfws", "heuristic": "attract" },
  "tracks": ["builtin", "pddlgym"],       // optional; omit = all tracks
  "k-values": [5, 10],                    // optional; omit = the experiment's sweep
  "comment": ["free-form, ignored"] }
```

`search-config` is passed verbatim to `SearchConfig.from_dict` — every flag documented
in `docs/06-search-configurations.md` is benchmarkable, so the matrix above is a
starting point rather than a limit. `{}` is the published planner.
`./setup_benchmark.sh --k-values "5 10 100 1000"` sets the sweep for the whole experiment.

## Sandbox layout

```
sandbox/
├── tasks.json                        the attempted (planner, task, k) runs — the denominator,
│                                     plus which experiment and runtime produced them
├── cmds/<planner-tag>-k<K>.txt       one command per line
├── cmds/generated_cmds.sh            all of them, smallest k first
├── slurm/ltlbench-<tag>-k<K>[.N].sbatch  one array per (planner, k); index N runs line N
├── slurm/submit_all.sh, slurm/logs/
├── run_local.sh                      GNU parallel when present, else a hand-rolled throttle
├── results/<planner-tag>/k<K>/<slug>.json  (+ .running markers while a run is live)
├── errors/<tag>__k<K>__<slug>.log    tracebacks for ERROR rows
├── analysis/                         results.csv, summary.txt, summary.json
└── report/                           results.txt, coverage.tex, diversity-score.tex, report.json
```

## Statuses and correctness rules

`SOLVED` (returned ≥ 1 plan), `UNSOLVABLE` (search exhausted, 0 plans), `TIMEOUT`,
`MEMOUT`, `ERROR`, plus `KILLED` (stale `.running` marker, no result) and `MISSING`
(run in `tasks.json` with neither) synthesized by the analyzer.

- Limits are enforced twice: in-process (`signal.alarm` + rlimits, and the remaining
  budget is handed to `planner.solver_timeout`) and by slurm with headroom on top, so
  runs report their own TIMEOUT/MEMOUT instead of vanishing.
- `solve` always exits 0 — a recorded TIMEOUT is a successful measurement.
- A run that times out with a partial plan set is still `SOLVED`; the metrics record
  what the budget bought, which is the quantity the diversity comparison needs.
- Coverage is computed over everything `tasks.json` says was attempted; `MISSING` is
  counted, never silently dropped.
- `analyze` and `report` share `load_rows`/`is_solved`, so they cannot disagree.

## Metrics

Per run: `behaviour-count` (the paper's `BehaviourDiversityCount`, always scored
against the full dimension set — the naive baseline too), `plans-found`, `k-satisfied`,
`plan-lengths`, `simulator-calls` (successor expansions + resets + replays),
`simulator-calls-per-behaviour`, `plans-per-1k-simulator-calls`, `nodes-generated`,
`searches`, `peak-memory-mb`.

The report's diversity score is the analogue of aspbench's IPC quality score: per
(task, k), `behaviour_count / best_behaviour_count at that (task, k)`, summed per
track. `k-satisfied` (did the run return the k plans it was asked for) is the column
that shows where a track stops saturating.

Not ported from aspbench: the matplotlib figure suite — the tables carry the numbers,
and `report.json` has everything a plotting script needs.

## Resuming a sweep

`generate --skip-existing` emits commands that skip runs whose result JSON already
exists, so re-submitting after a partial run only computes what is missing.
`setup_benchmark.sh` always passes it, and reuses an existing venv, image and
experiment, so re-running the script resumes rather than restarts.
