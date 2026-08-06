"""Experiment configuration: exp-details.json + planners/*.json.

Schema (kept deliberately close to aspbench's, so tooling habits transfer):

exp-details.json
    { "name": "default",
      "cfgs": { "timelimit": "00:30:00", "memorylimit": "8GB",
                "k-values": [5, 10, 100, 1000],
                "slurm-time-headroom": "00:05:00", "slurm-memory-headroom": "1GB",
                "slurm": { "cpus-per-task": 1, "partition": null, "account": null,
                           "qos": null, "max-parallel-jobs": 50,
                           "max-array-size": 1000, "extra-directives": [] } },
      "tasks": { "tracks": ["builtin", "pddlgym", "planiverse"],
                 "max-instances-per-domain": 0,           // 0 = every instance
                 "include-domains": [], "exclude-domains": [] } }

planners/<name>.json — one file per configuration; every .json in the directory is
benchmarked (to drop one, delete the file):
    { "planner-tag": "fbi-ltl-bfws",       // names the result dir; must be unique
      "planner": "fbi-ltl",                // "fbi-ltl" | "fbi-ltl-naive"
      "search-config": {"planner": "bfws"},  // SearchConfig fields, verbatim
      "tracks": ["builtin", "pddlgym"],    // optional; omit = all tracks
      "k-values": [5, 10],                 // optional; omit = the experiment's
      "comment": ["free-form, ignored"] }

k is a sweep axis, not a constant: a run is a (planner, task, k) triple and every pair
is run once per value of `cfgs["k-values"]`. A planner may narrow that set with its own
"k-values" (a filter, exactly like "tracks"), and `generate` reports it when one does.
A scalar "k" is rejected — see PlannerConfig.load.

The default sweep is every track and every instance: `discover` caps nothing unless
"max-instances-per-domain" says so.

Limits accept "HH:MM:SS" / "30m" / plain seconds, and "8GB" / plain MiB.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# The k sweep every experiment runs unless it says otherwise. Diversity is only
# comparable within a k — a planner that reaches 5 behaviours out of 5 requested and one
# that reaches 5 out of 1000 are not the same result — so k is an axis of the sweep and
# of the aggregation, never pooled away.
DEFAULT_K_VALUES = [5, 10, 100, 1000]

DEFAULT_EXP_DETAILS = {
    "name": "default",
    "cfgs": {
        "timelimit": "00:30:00",
        "memorylimit": "8GB",
        "k-values": list(DEFAULT_K_VALUES),
        "slurm-time-headroom": "00:05:00",
        "slurm-memory-headroom": "1GB",
        "slurm": {
            "cpus-per-task": 1,
            "partition": None,
            "account": None,
            "qos": None,
            "max-parallel-jobs": 50,
            "max-array-size": 1000,
            "extra-directives": [],
        },
    },
    # Every track, every instance, no cap: the default sweep is the whole benchmark,
    # because a default that quietly covered a corner of it is how you end up quoting
    # numbers from six toy simulators. `--tracks builtin --k-values 5` is the fast
    # smoke check; "max-instances-per-domain" caps a trial run.
    "tasks": {
        "tracks": ["builtin", "pddlgym", "planiverse"],
        "max-instances-per-domain": 0,
        "include-domains": [],
        "exclude-domains": [],
    },
}

DEFAULT_PLANNERS = {
    "fbi-ltl": {
        "planner-tag": "fbi-ltl",
        "planner": "fbi-ltl",
        "search-config": {},
        "comment": ["The published planner: all SearchConfig defaults."],
    },
    "fbi-ltl-naive": {
        "planner-tag": "fbi-ltl-naive",
        "planner": "fbi-ltl-naive",
        "search-config": {},
        "comment": ["Top-k baseline: no behaviour dimensions, behaviours all 'false'."],
    },
    "fbi-ltl-bfws": {
        "planner-tag": "fbi-ltl-bfws",
        "planner": "fbi-ltl",
        "search-config": {"planner": "bfws", "heuristic": "attract", "reachable_prune": True},
        "comment": ["BFWS with the attract h_B and the R(n) subseteq F prune."],
    },
    "fbi-ltl-bfws-archive": {
        "planner-tag": "fbi-ltl-bfws-archive",
        "planner": "fbi-ltl",
        "search-config": {"planner": "bfws", "collect": "archive", "heuristic": "attract", "reachable_prune": True},
        "comment": ["One search fills many behaviour cells (collect=archive)."],
    },
}

# The full planner matrix: every search the library can run, laid out so that each pair
# of rows differs in exactly one axis. Three axes, read off SearchConfig:
#
#   search        IW (planner="iw")            vs  BFWS (planner="bfws")
#   novelty rule  old (novelty_rule="legacy")  vs  new (novelty_rule="standard")
#   behaviour     LTL   (monitor="trace")      vs  DFA  (monitor="progression")
#
# IW crosses novelty rule x behaviour representation (4). BFWS is DFA-monitored by
# construction — SearchConfig forces monitor="progression" and closed_list="state_q" —
# so its axis is the behaviour heuristic h_B instead: without vs with (2). Each search
# then gets its naive counterpart: the same search with no behaviour dimensions handed
# to the planner, so nothing is ever forbidden and it degenerates into plain top-k (2).
#
# Ten rows, ten result directories; the comparisons they license are in benchmarks/README.md.
ALL_CONFIGURATIONS = {
    # -- IW: old/new novelty rule x LTL/DFA behaviour representation ------------------
    "iw-old-ltl": {
        "planner-tag": "iw-old-ltl",
        "planner": "fbi-ltl",
        "search-config": {},
        "comment": [
            "The published planner, unchanged: IW with the old novelty rule and",
            "behaviours checked as LTLf formulas re-evaluated over the whole prefix at",
            "every node. Every SearchConfig field at its default - this is the baseline",
            "every other row is read against.",
        ],
    },
    "iw-old-dfa": {
        "planner-tag": "iw-old-dfa",
        "planner": "fbi-ltl",
        "search-config": {"monitor": "progression"},
        "comment": [
            "Same search, same novelty rule; behaviours compiled to DFAs once and",
            "monitored incrementally by LTLf progression. Pruning decisions are identical",
            "to iw-old-ltl by construction, so plans, behaviours and simulator calls must",
            "match row for row - the isolated difference is monitoring cost, so read",
            "mean-solve-seconds. A mismatch in any other column is a bug, not a result.",
        ],
    },
    "iw-new-ltl": {
        "planner-tag": "iw-new-ltl",
        "planner": "fbi-ltl",
        "search-config": {"novelty_rule": "standard"},
        "comment": [
            "IW with the corrected novelty rule (a state is novel iff it contains an",
            "unseen atom tuple of size <= i), behaviours still checked as LTLf over the",
            "prefix. Differs from iw-old-ltl in the novelty rule alone: it reaches the",
            "revisiting instances the published rule cannot, and finds fewer plans on the",
            "rest (see benchmarks/README.md - the width IW pins on its first success is",
            "reused by every later forbid-iteration).",
        ],
    },
    "iw-new-dfa": {
        "planner-tag": "iw-new-dfa",
        "planner": "fbi-ltl",
        "search-config": {"monitor": "progression", "novelty_rule": "standard"},
        "comment": [
            "The corrected novelty rule with DFA-monitored behaviours: the fourth corner",
            "of the IW square. Its pair with iw-new-ltl isolates the monitor exactly as",
            "iw-old-dfa/iw-old-ltl does, under the other novelty rule.",
        ],
    },
    # -- BFWS: without vs with the behaviour heuristic --------------------------------
    "bfws-plain": {
        "planner-tag": "bfws-plain",
        "planner": "fbi-ltl",
        "search-config": {"planner": "bfws", "heuristic": "none"},
        "comment": [
            "Best-first width search with novelty as a sort key rather than a filter,",
            "ordered by <w, #g> only: no behaviour heuristic, h_B = 0, ties FIFO. The",
            "control for bfws-hb. BFWS is DFA-monitored and keyed on (state, q) by",
            "construction, so there is no LTL/DFA axis here.",
        ],
    },
    "bfws-hb": {
        "planner-tag": "bfws-hb",
        "planner": "fbi-ltl",
        "search-config": {"planner": "bfws", "heuristic": "attract"},
        "comment": [
            "The same BFWS with the attract h_B (steps to the nearest unfilled behaviour",
            "cell) breaking ties. The ONLY field that differs from bfws-plain, so the pair",
            "isolates the heuristic - read simulator-calls-per-behaviour, and watch",
            "plans-per-1k-simulator-calls for the failure mode where h_B steers into",
            "behaviourally novel but plan-free regions.",
        ],
    },
    # -- the naive counterpart of each search -----------------------------------------
    "naive-iw": {
        "planner-tag": "naive-iw",
        "planner": "fbi-ltl-naive",
        "search-config": {},
        "comment": [
            "Top-k baseline over IW: no behaviour dimensions are handed to the planner,",
            "so every behaviour is 'false', nothing is ever forbidden and the search",
            "degenerates into plain top-k over the same published IW as iw-old-ltl.",
            "Diversity is still scored against the full dimension set, exactly as the",
            "paper's fbi-ltl-naive, so naive-iw against iw-old-ltl is the value of",
            "behaviour forbidding itself.",
        ],
    },
    "naive-bfws": {
        "planner-tag": "naive-bfws",
        "planner": "fbi-ltl-naive",
        "search-config": {"planner": "bfws"},
        "comment": [
            "The same top-k baseline over BFWS: the control for bfws-plain, and what",
            "separates 'BFWS finds more behaviours' from 'BFWS finds more plans'.",
        ],
    },
    # -- optional extras, in the same experiment so one sweep covers them --------------
    "bfws-hb-coverage": {
        "planner-tag": "bfws-hb-coverage",
        "planner": "fbi-ltl",
        "search-config": {"planner": "bfws", "heuristic": "coverage"},
        "comment": [
            "The other h_B: share of reachable completions already forbidden, rather than",
            "distance to an unfilled cell. Repulsion from filled cells instead of",
            "attraction to empty ones - the variant the paper argues against, kept here so",
            "the argument is measured rather than asserted. Delete this file to drop it.",
        ],
    },
    "bfws-hb-archive": {
        "planner-tag": "bfws-hb-archive",
        "planner": "fbi-ltl",
        "search-config": {"planner": "bfws", "heuristic": "attract", "reachable_prune": True, "collect": "archive"},
        "comment": [
            "The fully-loaded configuration: attract h_B, the R(n) subseteq F prune, and",
            "one search filling many behaviour cells (collect=archive) so the outer forbid",
            "loop collapses into the search. Not a minimal diff against anything - it is",
            "the 'everything on' row, read against bfws-hb for what the extras buy.",
        ],
    },
}

MATRICES = {"default": DEFAULT_PLANNERS, "all": ALL_CONFIGURATIONS}


def parse_time(value):
    """'HH:MM:SS' | '30m' | '90s' | plain number (seconds) -> seconds (int)."""
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().lower()
    if re.fullmatch(r"\d+:\d{2}:\d{2}", text):
        h, m, s = text.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)
    match = re.fullmatch(r"(\d+)\s*(h|m|s)?", text)
    if not match:
        raise ValueError(f"Unparseable time limit: {value!r}")
    amount, unit = int(match.group(1)), match.group(2) or "s"
    return amount * {"h": 3600, "m": 60, "s": 1}[unit]


def parse_memory(value):
    """'8GB' | '512MB' | plain number (MiB) -> MiB (int)."""
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().upper()
    match = re.fullmatch(r"(\d+)\s*(GB|G|MB|M)?", text)
    if not match:
        raise ValueError(f"Unparseable memory limit: {value!r}")
    amount, unit = int(match.group(1)), match.group(2) or "M"
    return amount * (1024 if unit in ("GB", "G") else 1)


def format_time(seconds):
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def parse_k_values(value, where=""):
    """[5, 10, 100, 1000] -> the same, validated. Rejects empties and non-positives:
    a k of 0 asks for no plans, and an empty sweep silently benchmarks nothing."""
    values = [value] if isinstance(value, (int, float, str)) else list(value)
    parsed = []
    for entry in values:
        k = int(entry)
        if k <= 0:
            raise ValueError(f"{where}k-values must be positive, got {entry!r}")
        if k not in parsed:
            parsed.append(k)
    if not parsed:
        raise ValueError(f"{where}k-values is empty; the sweep would run nothing")
    return parsed


@dataclass
class PlannerConfig:
    tag: str
    planner: str
    search_config: dict
    tracks: list
    k_values: list  # empty = whatever the experiment sweeps
    path: str

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        tag = data.get("planner-tag")
        if not tag:
            raise ValueError(f"{path}: missing planner-tag")
        planner = data.get("planner", "fbi-ltl")
        if planner not in ("fbi-ltl", "fbi-ltl-naive"):
            raise ValueError(f"{path}: unknown planner {planner!r}")
        # A scalar "k" predates the k sweep. Reading it as a one-element narrowing was
        # the obvious back-compat move and it is a trap: setup_benchmark.sh reuses an
        # existing experiment's planner files, so a directory created by the older
        # script keeps its "k": 5 and quietly runs a quarter of the sweep while every
        # summary line still says 5, 10, 100, 1000. Refuse it and say what to do.
        if "k" in data:
            raise ValueError(
                f"{path}: 'k' is no longer a planner field — k is the experiment's sweep "
                f"(cfgs['k-values'] in exp-details.json), and one configuration silently "
                f"pinning itself to k={data['k']!r} would run a fraction of the sweep "
                f"under a summary that says otherwise. Delete the field to sweep every k, "
                f"or write \"k-values\": [{data['k']}] to mean it deliberately."
            )
        raw_k = data.get("k-values")
        return cls(
            tag=tag,
            planner=planner,
            search_config=data.get("search-config", {}) or {},
            tracks=data.get("tracks") or [],
            k_values=parse_k_values(raw_k, f"{path}: ") if raw_k is not None else [],
            path=str(path),
        )

    def runs_track(self, track):
        return not self.tracks or track in self.tracks

    def runs_k(self, experiment_k_values):
        """The k values this configuration is actually swept over: a filter on the
        experiment's, so the experiment stays the single statement of what the sweep is."""
        if not self.k_values:
            return list(experiment_k_values)
        return [k for k in experiment_k_values if k in self.k_values]


@dataclass
class Experiment:
    name: str
    path: str
    time_limit: int
    memory_limit: int
    k_values: list
    slurm_time_headroom: int
    slurm_memory_headroom: int
    slurm: dict
    tracks: list
    max_instances_per_domain: int
    include_domains: list
    exclude_domains: list
    planners: list = field(default_factory=list)

    @classmethod
    def load(cls, exp_dir):
        exp_dir = Path(exp_dir)
        details = json.loads((exp_dir / "exp-details.json").read_text())
        cfgs = details.get("cfgs", {})
        tasks = details.get("tasks", {})
        planners = sorted((exp_dir / "planners").glob("*.json"))
        if not planners:
            raise ValueError(f"{exp_dir}: no planner configurations in planners/")
        loaded = [PlannerConfig.load(p) for p in planners]
        tags = [p.tag for p in loaded]
        duplicates = {t for t in tags if tags.count(t) > 1}
        if duplicates:
            raise ValueError(f"Duplicate planner tags (would overwrite result dirs): {sorted(duplicates)}")
        k_values = parse_k_values(cfgs.get("k-values", DEFAULT_K_VALUES), f"{exp_dir}: ")
        # A configuration whose own k-values miss the experiment's would be generated
        # with no commands at all and quietly vanish from the comparison.
        starved = [p.tag for p in loaded if not p.runs_k(k_values)]
        if starved:
            raise ValueError(
                f"{exp_dir}: {sorted(starved)} restrict k to values the experiment does not "
                f"sweep ({k_values}); they would run nothing"
            )
        return cls(
            name=details.get("name", exp_dir.name),
            path=str(exp_dir),
            time_limit=parse_time(cfgs.get("timelimit", "00:30:00")),
            memory_limit=parse_memory(cfgs.get("memorylimit", "8GB")),
            k_values=k_values,
            slurm_time_headroom=parse_time(cfgs.get("slurm-time-headroom", "00:05:00")),
            slurm_memory_headroom=parse_memory(cfgs.get("slurm-memory-headroom", "1GB")),
            slurm=cfgs.get("slurm", {}),
            tracks=tasks.get("tracks", ["builtin"]),
            max_instances_per_domain=int(tasks.get("max-instances-per-domain", 0)),
            include_domains=tasks.get("include-domains", []),
            exclude_domains=tasks.get("exclude-domains", []),
            planners=loaded,
        )


def write_default_experiment(exp_dir, force=False, matrix="default"):
    """Write exp-details.json + planners/ for one of the shipped matrices.

    `matrix="all"` writes the full planner matrix (old/new IW x LTL/DFA behaviours,
    BFWS without/with h_B, and the naive counterpart of each search); `"default"` writes
    the four-row set the harness has always shipped.
    """
    if matrix not in MATRICES:
        raise ValueError(f"unknown matrix {matrix!r}; expected one of {sorted(MATRICES)}")
    exp_dir = Path(exp_dir)
    details_path = exp_dir / "exp-details.json"
    if details_path.exists() and not force:
        raise FileExistsError(f"{details_path} exists (use --force to overwrite)")
    (exp_dir / "planners").mkdir(parents=True, exist_ok=True)
    details = dict(DEFAULT_EXP_DETAILS, name=exp_dir.name)
    details_path.write_text(json.dumps(details, indent=2) + "\n")
    for name, config in MATRICES[matrix].items():
        (exp_dir / "planners" / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")
    return details_path
