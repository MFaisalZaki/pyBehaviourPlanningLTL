"""Task model and discovery.

A task is one (suite, environment, problem index) triple. Two sources:

* ``discover --suite pddlgym`` enumerates the installed PDDLGym registry — the tasks
  live inside the package, so unlike aspbench's cloned benchmark repositories this is
  the one stage besides ``solve`` that needs the heavy dependencies importable.
* ``discover --task-list file.json`` reads an explicit list (the escape hatch for
  Planiverse environments and custom simulators), entries shaped like
  ``{"suite": "planiverse", "env": "puzznic", "index": 0}``.

Selection (include/exclude globs, per-environment caps, even/first spread) happens
after discovery, over the merged list, and ``generate`` records the survivors in
``sandbox/tasks.json`` — the denominator every coverage number is computed over.
"""

from __future__ import annotations

import fnmatch
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class Task:
    suite: str
    env: str
    index: int

    @property
    def task_id(self) -> str:
        return f'{self.suite}__{self.env}__{self.index}'

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def task_from_dict(payload: Dict[str, Any]) -> Task:
    return Task(suite=str(payload['suite']), env=str(payload['env']), index=int(payload['index']))


# A default worth having: the PDDLGym environments the paper sweeps (problems counted at
# discovery time, so upstream changes to the problem sets are picked up automatically).
PAPER_PDDLGYM_ENVS = [
    'PDDLEnvBaking-v0', 'PDDLEnvBlocks-v0', 'PDDLEnvDepot-v0', 'PDDLEnvEasygripper-v0',
    'PDDLEnvGripper-v0', 'PDDLEnvHiking-v0', 'PDDLEnvMeetpass-v0', 'PDDLEnvMinecraft-v0',
    'PDDLEnvTravel-v0',
]


def discover_pddlgym(env_names: Optional[List[str]] = None) -> List[Task]:
    """One task per (environment, problem index) in the installed PDDLGym."""
    import warnings
    warnings.filterwarnings('ignore')  # pddlgym pulls in the retired `gym` package
    import pddlgym

    names = env_names or PAPER_PDDLGYM_ENVS
    tasks: List[Task] = []
    for name in names:
        try:
            env = pddlgym.make(name)
            problem_count = len(env.env.problems)
        except Exception as error:  # noqa: BLE001 -- a broken env must not hide the rest
            print(f'note: no tasks from {name} ({type(error).__name__}: {error})',
                  file=sys.stderr)
            continue
        tasks.extend(Task(suite='pddlgym', env=name, index=i) for i in range(problem_count))
    return tasks


def load_task_list(path: str) -> List[Task]:
    with open(path) as handle:
        entries = json.load(handle)
    return [task_from_dict(entry) for entry in entries]


def select_tasks(tasks: Iterable[Task], selection: Dict[str, Any]) -> List[Task]:
    """Apply the experiment's task selection; deterministic for a given input."""
    chosen = list(tasks)

    suites = selection.get('suites') or []
    if suites:
        chosen = [t for t in chosen if t.suite in suites]

    include = selection.get('include-envs') or []
    if include:
        chosen = [t for t in chosen
                  if any(fnmatch.fnmatch(t.env, pattern) for pattern in include)]
    exclude = selection.get('exclude-envs') or []
    if exclude:
        chosen = [t for t in chosen
                  if not any(fnmatch.fnmatch(t.env, pattern) for pattern in exclude)]

    cap = int(selection.get('max-instances-per-env') or 0)
    if cap > 0:
        per_env: Dict[str, List[Task]] = {}
        for task in sorted(chosen, key=lambda t: (t.suite, t.env, t.index)):
            per_env.setdefault(f'{task.suite}/{task.env}', []).append(task)
        chosen = []
        for group in per_env.values():
            if len(group) <= cap:
                chosen.extend(group)
            elif selection.get('selection', 'first') == 'even':
                # Spread the cap across the index range instead of taking the smallest.
                step = (len(group) - 1) / (cap - 1) if cap > 1 else 0
                picks = sorted({round(i * step) for i in range(cap)})
                chosen.extend(group[p] for p in picks)
            else:
                chosen.extend(group[:cap])

    return sorted(chosen, key=lambda t: (t.suite, t.env, t.index))


def summarize(tasks: List[Task]) -> Dict[str, Dict[str, int]]:
    per_env: Dict[str, int] = {}
    per_suite: Dict[str, int] = {}
    for task in tasks:
        per_env[f'{task.suite}/{task.env}'] = per_env.get(f'{task.suite}/{task.env}', 0) + 1
        per_suite[task.suite] = per_suite.get(task.suite, 0) + 1
    return {'instances_per_env': per_env, 'instances_per_suite': per_suite}
