"""What a "task" is and where the built-in suites come from.

A task is (suite, domain, instance): a simulator environment plus a problem
index, matching how `paper_experiments/run-benchmark.py` addresses the paper
benchmarks. Three suites are built in:

    toy        dependency-free environments shipped with this harness —
               the smoke-test suite, runnable anywhere in seconds
    pddlgym    the PDDLGym domains the paper sweeps (needs pddlgym +
               planiverse's PDDLGymEnv wrapper)
    planiverse the non-PDDL simulators (puzznic, nasim, pandemic, mfgrl,
               urban_planning; needs planiverse's full stack)

A custom suite is a JSON file of the same shape as `to_dict` emits, passed
with --tasks-file; nothing in the harness is specific to the built-ins.
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

SUITES = ('toy', 'pddlgym', 'planiverse')

# One entry per domain: how many instances the sweep addresses. PDDLGym
# domains are the ones docs/05 verifies against the default novelty rule
# (plus Gripper, which the corrected rule unlocks — expect NO_PLANS rows
# under configurations that keep the legacy default: that contrast is the
# point of benchmarking it).
_PDDLGYM_DOMAINS: Dict[str, int] = {
    'PDDLEnvBaking-v0': 5,
    'PDDLEnvBlocks-v0': 5,
    'PDDLEnvDepot-v0': 3,
    'PDDLEnvEasygripper-v0': 3,
    'PDDLEnvGripper-v0': 3,
    'PDDLEnvHiking-v0': 3,
    'PDDLEnvMeetpass-v0': 3,
    'PDDLEnvMinecraft-v0': 3,
    'PDDLEnvTravel-v0': 3,
}

_PLANIVERSE_DOMAINS: Dict[str, int] = {
    'puzznic': 3,
    'nasim': 3,
    'pandemic': 1,
    'mfgrl': 1,
    'urban_planning': 1,
}

_TOY_DOMAINS: Dict[str, int] = {
    'graph': 1,
    'three-route': 1,
    'revisit': 1,
    'tokens': 1,
}


@dataclass(frozen=True)
class Task:
    suite: str
    domain: str
    instance: int

    @property
    def task_id(self) -> str:
        return f'{self.suite}__{self.domain}__{self.instance:02d}'

    def to_dict(self) -> Dict[str, Any]:
        return {'suite': self.suite, 'domain': self.domain,
                'instance': self.instance, 'task-id': self.task_id}

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> 'Task':
        return cls(suite=raw['suite'], domain=raw['domain'], instance=int(raw['instance']))


def builtin_tasks(suite: str) -> List[Task]:
    domains = {'toy': _TOY_DOMAINS, 'pddlgym': _PDDLGYM_DOMAINS,
               'planiverse': _PLANIVERSE_DOMAINS}[suite]
    return [Task(suite, domain, index)
            for domain, count in sorted(domains.items())
            for index in range(count)]


def collect_tasks(selection: Dict[str, Any],
                  tasks_file: Optional[str] = None,
                  suites: Optional[List[str]] = None) -> List[Task]:
    """The resolved task list of a sweep: what "attempted" means.

    `selection` is the experiment's tasks block; command-line `suites`
    overrides its 'suites'. A tasks file replaces the built-ins entirely.
    """
    if tasks_file:
        with open(tasks_file, 'r') as handle:
            tasks = [Task.from_dict(raw) for raw in json.load(handle)]
    else:
        wanted = suites or selection.get('suites') or list(SUITES)
        unknown = [s for s in wanted if s not in SUITES]
        if unknown:
            raise ValueError(f'unknown suites {unknown}; built-ins are {list(SUITES)} '
                             '(use --tasks-file for a custom suite)')
        tasks = [task for suite in wanted for task in builtin_tasks(suite)]

    include = selection.get('include-domains') or []
    exclude = selection.get('exclude-domains') or []
    if include:
        tasks = [t for t in tasks if any(fnmatch.fnmatch(t.domain, pat) for pat in include)]
    if exclude:
        tasks = [t for t in tasks if not any(fnmatch.fnmatch(t.domain, pat) for pat in exclude)]

    cap = int(selection.get('max-instances-per-domain') or 0)
    if cap > 0:
        per_domain: Dict[str, int] = {}
        capped = []
        for task in tasks:
            key = f'{task.suite}/{task.domain}'
            if per_domain.get(key, 0) >= cap:
                continue
            per_domain[key] = per_domain.get(key, 0) + 1
            capped.append(task)
        tasks = capped
    return tasks


def summarize(tasks: List[Task]) -> str:
    lines = [f'{len(tasks)} tasks']
    grouped: Dict[tuple, int] = {}
    for task in tasks:
        grouped[(task.suite, task.domain)] = grouped.get((task.suite, task.domain), 0) + 1
    lines.append(f'{"suite":<12}{"domain":<32}{"instances":>10}')
    lines.append('-' * 54)
    for (suite, domain), count in sorted(grouped.items()):
        lines.append(f'{suite:<12}{domain[:31]:<32}{count:>10}')
    return '\n'.join(lines)
