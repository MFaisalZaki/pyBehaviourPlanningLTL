"""Task discovery: the benchmark catalog.

aspbench discovers tasks by walking cloned PDDL repositories; here the "domains" are
simulators, so discovery reads a static catalog instead — one entry per (track, domain)
with its instances and the dimension recipe the runner should build. Three tracks:

- builtin    dependency-free simulators from this repo (runs anywhere; the smoke track)
- pddlgym    the paper's PDDLGym domains (needs the pddlgym extra)
- planiverse the paper's Planiverse environments (needs planiverse; see README)

A Task is identified by "track:domain:instance". Instance indices for pddlgym /
planiverse mirror paper_experiments/run-benchmark.py.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Task:
    track: str
    domain: str
    instance: str

    @property
    def task_id(self):
        return f"{self.track}:{self.domain}:{self.instance}"


# domain -> instances. Builtin instances are the env names themselves (one instance
# each); gym-style domains list problem indices.
CATALOG = {
    "builtin": {
        "delivery": ["0"],
        "three-route": ["0"],
        "many-route": ["0"],
        "wide-delivery": ["0"],
        "revisit": ["0"],
        "fork-join": ["0"],
    },
    "pddlgym": {
        "PDDLEnvBaking-v0": ["0", "1", "2"],
        "PDDLEnvBlocks-v0": ["0", "1", "2"],
        "PDDLEnvDepot-v0": ["0", "1"],
        "PDDLEnvGripper-v0": ["0", "1"],
        "PDDLEnvEasygripper-v0": ["0", "1"],
        "PDDLEnvTravel-v0": ["0", "1"],
        "PDDLEnvMeetpass-v0": ["0", "1"],
    },
    "planiverse": {
        "puzznic": ["0", "1"],
        "nasim": ["0"],
        "pandemic": ["0"],
        "mfgrl": ["0"],
        "urban_planning": ["0"],
    },
}

# Resource objects per pddlgym domain, mirroring run-benchmark.py's env_object_map;
# domains listed here additionally get a ResourcesTreeSearch dimension.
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


def discover(tracks, include_domains=(), exclude_domains=(), max_instances_per_domain=0):
    tasks = []
    for track in tracks:
        for domain, instances in sorted(CATALOG.get(track, {}).items()):
            if include_domains and domain not in include_domains:
                continue
            if domain in exclude_domains:
                continue
            picked = instances[:max_instances_per_domain] if max_instances_per_domain > 0 else instances
            tasks.extend(Task(track, domain, instance) for instance in picked)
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
