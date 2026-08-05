"""The task catalogue: which (environment, problem index) pairs a sweep covers.

A task's *track* says what it needs installed:

    toy         nothing beyond the core install — the harness's own simulators
    pddlgym     the PDDLGym extra plus the Planiverse wrappers (see the README)
    planiverse  Planiverse's full dependency stack (non-PDDL environments)

The pddlgym instance counts below are a static catalogue so ``generate`` runs
anywhere; ``discover --probe`` imports pddlgym and replaces them with the real
problem counts. An index that turns out not to exist comes back from ``solve``
as an ERROR row rather than being silently dropped.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

TRACKS = ('toy', 'pddlgym', 'planiverse')

# Verified-working domains (docs/05-troubleshooting.md) plus the revisit-bound
# ones (Gripper family): the latter return no plans under the default rule and
# exist here precisely so configurations that fix that can show it.
PDDLGYM_CATALOG: Dict[str, int] = {
    'PDDLEnvBaking-v0': 3,
    'PDDLEnvBlocks-v0': 3,
    'PDDLEnvDepot-v0': 3,
    'PDDLEnvDoors-v0': 3,
    'PDDLEnvEasygripper-v0': 3,
    'PDDLEnvGripper-v0': 3,
    'PDDLEnvHiking-v0': 3,
    'PDDLEnvMeetpass-v0': 3,
    'PDDLEnvMinecraft-v0': 3,
    'PDDLEnvTravel-v0': 3,
}

PLANIVERSE_CATALOG: Dict[str, int] = {
    'puzznic': 3,
    'nasim': 3,
    'pandemic': 1,
    'mfgrl': 1,
    'urban_planning': 1,
}

TOY_CATALOG: Dict[str, int] = {
    'toy-graph': 1,
    'toy-three-route': 1,
    'toy-revisit': 1,
    'toy-pass-through': 1,
}

_TRACK_CATALOGS = {
    'toy': TOY_CATALOG,
    'pddlgym': PDDLGYM_CATALOG,
    'planiverse': PLANIVERSE_CATALOG,
}


@dataclass(frozen=True)
class Task:
    envname: str
    index: int
    track: str

    @property
    def task_id(self) -> str:
        return f'{self.envname}__p{self.index:02d}'

    @property
    def slug(self) -> str:
        return re.sub(r'[^A-Za-z0-9._-]+', '_', self.task_id)

    def to_dict(self) -> Dict:
        return {'task-id': self.task_id, 'envname': self.envname,
                'index': self.index, 'track': self.track}

    @classmethod
    def from_dict(cls, raw: Dict) -> 'Task':
        return cls(envname=raw['envname'], index=int(raw['index']), track=raw['track'])


def discover(tracks: Optional[Sequence[str]] = None, probe: bool = False) -> List[Task]:
    """Every catalogued task on the requested tracks, sorted for determinism."""
    tasks: List[Task] = []
    for track in tracks or TRACKS:
        if track not in _TRACK_CATALOGS:
            raise ValueError(f'unknown track {track!r}; expected one of {TRACKS}')
        catalog = _TRACK_CATALOGS[track]
        if probe and track == 'pddlgym':
            catalog = _probe_pddlgym(catalog)
        for envname in sorted(catalog):
            for index in range(catalog[envname]):
                tasks.append(Task(envname=envname, index=index, track=track))
    return tasks


def _probe_pddlgym(catalog: Dict[str, int]) -> Dict[str, int]:
    """Replace the static instance counts with the installed problem counts."""
    import pddlgym  # deliberately here: discover --probe is the only caller

    probed = {}
    for envname in catalog:
        try:
            env = pddlgym.make(envname)
            probed[envname] = len(env.problems)
        except Exception as error:  # noqa: BLE001 — reported, not swallowed
            print(f'note: cannot probe {envname} ({type(error).__name__}: {error}); '
                  f'keeping the catalogued {catalog[envname]}')
            probed[envname] = catalog[envname]
    return probed


def filter_tasks(tasks: Sequence[Task], include: Optional[Sequence[str]] = None,
                 exclude: Optional[Sequence[str]] = None) -> List[Task]:
    selected = list(tasks)
    if include:
        selected = [t for t in selected
                    if any(fnmatch.fnmatch(t.envname, pattern) for pattern in include)]
    if exclude:
        selected = [t for t in selected
                    if not any(fnmatch.fnmatch(t.envname, pattern) for pattern in exclude)]
    return selected


def limit_per_domain(tasks: Sequence[Task], cap: int) -> List[Task]:
    """At most ``cap`` instances per environment (0 or negative: no cap),
    smallest indices first so a smoke run touches the easy instances."""
    if cap is None or cap <= 0:
        return list(tasks)
    limited: List[Task] = []
    seen: Dict[str, int] = {}
    for task in sorted(tasks, key=lambda t: (t.track, t.envname, t.index)):
        if seen.get(task.envname, 0) < cap:
            limited.append(task)
            seen[task.envname] = seen.get(task.envname, 0) + 1
    return limited


def summarize(tasks: Sequence[Task]) -> Dict:
    per_track: Dict[str, int] = {}
    domains: Dict[str, set] = {}
    for task in tasks:
        per_track[task.track] = per_track.get(task.track, 0) + 1
        domains.setdefault(task.track, set()).add(task.envname)
    return {
        'total': len(tasks),
        'instances_per_track': per_track,
        'domains_per_track': {track: len(envs) for track, envs in domains.items()},
    }
