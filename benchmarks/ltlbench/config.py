"""Experiment configuration: exp-details.json + planners/*.json.

Schema (kept deliberately close to aspbench's, so tooling habits transfer):

exp-details.json
    { "name": "default",
      "cfgs": { "timelimit": "00:30:00", "memorylimit": "8GB",
                "slurm-time-headroom": "00:05:00", "slurm-memory-headroom": "1GB",
                "slurm": { "cpus-per-task": 1, "partition": null, "account": null,
                           "qos": null, "max-parallel-jobs": 50,
                           "max-array-size": 1000, "extra-directives": [] } },
      "tasks": { "tracks": ["builtin"], "max-instances-per-domain": 0,
                 "include-domains": [], "exclude-domains": [] } }

planners/<name>.json — one file per configuration; every .json in the directory is
benchmarked (to drop one, delete the file):
    { "planner-tag": "fbi-ltl-bfws",       // names the result dir; must be unique
      "planner": "fbi-ltl",                // "fbi-ltl" | "fbi-ltl-naive"
      "k": 5,                              // plans requested per task
      "search-config": {"planner": "bfws"},  // SearchConfig fields, verbatim
      "tracks": ["builtin", "pddlgym"],    // optional; omit = all tracks
      "comment": ["free-form, ignored"] }

Limits accept "HH:MM:SS" / "30m" / plain seconds, and "8GB" / plain MiB.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_EXP_DETAILS = {
    "name": "default",
    "cfgs": {
        "timelimit": "00:30:00",
        "memorylimit": "8GB",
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
    "tasks": {
        "tracks": ["builtin"],
        "max-instances-per-domain": 0,
        "include-domains": [],
        "exclude-domains": [],
    },
}

DEFAULT_PLANNERS = {
    "fbi-ltl": {
        "planner-tag": "fbi-ltl",
        "planner": "fbi-ltl",
        "k": 5,
        "search-config": {},
        "comment": ["The published planner: all SearchConfig defaults."],
    },
    "fbi-ltl-naive": {
        "planner-tag": "fbi-ltl-naive",
        "planner": "fbi-ltl-naive",
        "k": 5,
        "search-config": {},
        "comment": ["Top-k baseline: no behaviour dimensions, behaviours all 'false'."],
    },
    "fbi-ltl-bfws": {
        "planner-tag": "fbi-ltl-bfws",
        "planner": "fbi-ltl",
        "k": 5,
        "search-config": {"planner": "bfws", "heuristic": "attract", "reachable_prune": True},
        "comment": ["BFWS with the attract h_B and the R(n) subseteq F prune."],
    },
    "fbi-ltl-bfws-archive": {
        "planner-tag": "fbi-ltl-bfws-archive",
        "planner": "fbi-ltl",
        "k": 5,
        "search-config": {"planner": "bfws", "collect": "archive", "heuristic": "attract", "reachable_prune": True},
        "comment": ["One search fills many behaviour cells (collect=archive)."],
    },
}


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


@dataclass
class PlannerConfig:
    tag: str
    planner: str
    k: int
    search_config: dict
    tracks: list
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
        return cls(
            tag=tag,
            planner=planner,
            k=int(data.get("k", 5)),
            search_config=data.get("search-config", {}) or {},
            tracks=data.get("tracks") or [],
            path=str(path),
        )

    def runs_track(self, track):
        return not self.tracks or track in self.tracks


@dataclass
class Experiment:
    name: str
    path: str
    time_limit: int
    memory_limit: int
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
        return cls(
            name=details.get("name", exp_dir.name),
            path=str(exp_dir),
            time_limit=parse_time(cfgs.get("timelimit", "00:30:00")),
            memory_limit=parse_memory(cfgs.get("memorylimit", "8GB")),
            slurm_time_headroom=parse_time(cfgs.get("slurm-time-headroom", "00:05:00")),
            slurm_memory_headroom=parse_memory(cfgs.get("slurm-memory-headroom", "1GB")),
            slurm=cfgs.get("slurm", {}),
            tracks=tasks.get("tracks", ["builtin"]),
            max_instances_per_domain=int(tasks.get("max-instances-per-domain", 0)),
            include_domains=tasks.get("include-domains", []),
            exclude_domains=tasks.get("exclude-domains", []),
            planners=loaded,
        )


def write_default_experiment(exp_dir, force=False):
    exp_dir = Path(exp_dir)
    details_path = exp_dir / "exp-details.json"
    if details_path.exists() and not force:
        raise FileExistsError(f"{details_path} exists (use --force to overwrite)")
    (exp_dir / "planners").mkdir(parents=True, exist_ok=True)
    details_path.write_text(json.dumps(DEFAULT_EXP_DETAILS, indent=2) + "\n")
    for name, config in DEFAULT_PLANNERS.items():
        (exp_dir / "planners" / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")
    return details_path
