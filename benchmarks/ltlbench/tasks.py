"""Task discovery: the benchmark catalog.

aspbench discovers tasks by walking cloned PDDL repositories; here the "domains" are
simulators, so discovery reads ``catalog.json`` instead — one instance *count* per
(track, domain), from which the instances are ``"0"``..``"n-1"``. That indexing is what
``paper_experiments/run-benchmark.py`` expects: it passes the index straight to
``fix_problem_index`` / ``fix_index``.

The counts are **discovered, not hand-listed**. ``ltlbench catalog --refresh`` imports
pddlgym, enumerates every non-Test ``PDDLEnv*`` in the gym registry and records
``len(env.problems)`` for each — the same enumeration
``paper_experiments/generate-benchmark-slurm-tasks.py`` performs. Writing the result to
a JSON file rather than importing pddlgym here is what keeps ``tasks``/``generate``
stdlib-only, so a sweep is still generated on a laptop and only compute nodes need the
environments.

Three tracks:

- builtin    dependency-free simulators from this repo (runs anywhere; the smoke track)
- pddlgym    every PDDLGym domain the paper sweeps (needs the pddlgym extra)
- planiverse the Planiverse environments that generator sweeps (needs planiverse)

A Task is identified by "track:domain:instance".
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

CATALOG_PATH = Path(__file__).with_name("catalog.json")


def load_catalog(path=None):
    """{track: {domain: instance-count}}. Read at call time so a refreshed catalog is
    picked up without reimporting the package."""
    data = json.loads(Path(path or CATALOG_PATH).read_text())
    return data["tracks"]


CATALOG = load_catalog()

# Resource objects per pddlgym domain, from run-benchmark.py's env_object_map. Kept for
# custom experiments: the paper's pddlgym runs use goal-ordering and cost only (see
# runner._build_pddlgym), so nothing in the shipped tracks reads this.
PDDLGYM_RESOURCES = {
    "PDDLEnvGripper-v0": ["right:default", "left:default"],
    "PDDLEnvEasygripper-v0": ["left:gripper", "right:gripper"],
    "PDDLEnvDepot-v0": ["truck1:truck", "truck0:truck"],
    "PDDLEnvBaking-v0": ["oven-0:oven", "oven-1:oven"],
    "PDDLEnvTravel-v0": [
        "car-3:car", "car-1:car", "plane-1:plane", "plane-6:plane", "plane-2:plane",
        "plane-3:plane", "plane-7:plane", "plane-0:plane", "plane-5:plane",
        "car-2:car", "plane-4:plane", "plane-8:plane",
    ],
    "PDDLEnvMeetpass-v0": ["train1:default", "train2:default"],
}


@dataclass(frozen=True)
class Task:
    track: str
    domain: str
    instance: str

    @property
    def task_id(self):
        return f"{self.track}:{self.domain}:{self.instance}"


def discover(tracks, include_domains=(), exclude_domains=(), max_instances_per_domain=0,
             catalog=None):
    catalog = catalog if catalog is not None else CATALOG
    tasks = []
    for track in tracks:
        for domain, count in sorted(catalog.get(track, {}).items()):
            if include_domains and domain not in include_domains:
                continue
            if domain in exclude_domains:
                continue
            # A domain the environment ships with no problem files (pddlgym has three)
            # contributes nothing rather than a phantom instance 0 that would ERROR.
            picked = min(count, max_instances_per_domain) if max_instances_per_domain > 0 else count
            tasks.extend(Task(track, domain, str(index)) for index in range(picked))
    return tasks


def summarize(tasks):
    by_track = {}
    for task in tasks:
        by_track.setdefault(task.track, set()).add(task.domain)
    return {
        "tasks": len(tasks),
        "tracks": {
            track: {"domains": len(domains), "instances": sum(1 for t in tasks if t.track == track)}
            for track, domains in sorted(by_track.items())
        },
    }


def to_json(task):
    return asdict(task) | {"task-id": task.task_id}


def refresh_catalog(path=None, tracks=("pddlgym",)):
    """Rediscover instance counts from the installed environments and rewrite the
    catalog. Imports pddlgym — the one function in this module that does, and it is
    never on the generate path."""
    path = Path(path or CATALOG_PATH)
    data = json.loads(path.read_text())
    changes = {}
    if "pddlgym" in tracks:
        import warnings

        warnings.filterwarnings("ignore")
        import pddlgym

        counts = {}
        for name in sorted(e for e in pddlgym.gym.envs.registry.keys()
                           if "PDDL" in e and "Test" not in e):
            try:
                counts[name] = len(pddlgym.make(name).env.problems)
            except Exception as exc:  # a domain that will not load is not a task source
                changes.setdefault("skipped", {})[name] = f"{type(exc).__name__}: {exc}"
        before = data["tracks"].get("pddlgym", {})
        changes["pddlgym"] = {
            "domains": len(counts), "instances": sum(counts.values()),
            "was": {"domains": len(before), "instances": sum(before.values())},
        }
        data["tracks"]["pddlgym"] = counts
        # pddlgym exposes no __version__; the installed distribution's metadata does.
        try:
            from importlib.metadata import version

            data["pddlgym-version"] = version("pddlgym")
        except Exception:
            data["pddlgym-version"] = "unknown"
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path, changes
