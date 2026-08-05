"""Experiment configuration: resource limits, task selection, planner set.

An experiment directory holds

    <exp-dir>/exp-details.json      limits + task selection
    <exp-dir>/planners/*.json       one planner configuration per file

the same layout ASPPlanners' aspbench (and pyPMTEvalToolkit before it) uses, so the
sweeps feel identical to drive. Every ``.json`` in ``planners/`` is benchmarked —
nothing filters the set; to leave a planner out, delete its file.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

DEFAULT_EXP_DETAILS: Dict[str, Any] = {
    'name': 'default',
    'cfgs': {
        'timelimit': '00:30:00',
        'memorylimit': '8GB',
        # Head-room the scheduler gets on top of the task's own limits, so the runner
        # hits its limit first and records TIMEOUT/MEMOUT rather than the job vanishing
        # into a slurm cancellation with no result file.
        'slurm-time-headroom': '00:05:00',
        'slurm-memory-headroom': '1GB',
        'slurm': {
            'cpus-per-task': 1,
            'partition': None,
            'account': None,
            'qos': None,
            'max-parallel-jobs': 50,
            'max-array-size': 1000,
            'extra-directives': [],
        },
    },
    'tasks': {
        'suites': [],                    # empty: everything discovered
        'include-envs': [],              # glob patterns on the environment name
        'exclude-envs': [],
        'max-instances-per-env': 5,      # 0 or negative: no cap
        'selection': 'first',            # 'even' spreads across the index range
    },
}

# The published planner, the naive top-k baseline, and the two flagged upgrades.
# planner-params.config goes to SearchConfiguration(**...) verbatim, so anything the
# library accepts works here; an empty dict is the published behaviour exactly.
DEFAULT_PLANNERS: Dict[str, Dict[str, Any]] = {
    'fbi-ltl': {
        'planner-tag': 'fbi-ltl',
        'planner': 'fbi-ltl',
        'k': 5,
        'dimensions': ['goal-ordering', 'cost'],
        'search-configuration': {},
    },
    'fbi-ltl-naive': {
        'planner-tag': 'fbi-ltl-naive',
        'planner': 'fbi-ltl-naive',
        'k': 5,
        'dimensions': ['goal-ordering', 'cost'],
        'search-configuration': {},
    },
    'fbi-ltl-dfa': {
        'planner-tag': 'fbi-ltl-dfa',
        'planner': 'fbi-ltl',
        'k': 5,
        'dimensions': ['goal-ordering', 'cost'],
        'search-configuration': {
            'monitor': 'dfa',
            'closed_list': 'literals-and-monitor',
            'prune_early': True,
        },
    },
    'fbi-ltl-bfws': {
        'planner-tag': 'fbi-ltl-bfws',
        'planner': 'fbi-ltl',
        'k': 5,
        'dimensions': ['goal-ordering', 'cost'],
        'search-configuration': {
            'search': 'bfws',
            'closed_list': 'literals-and-monitor',
            'prune_early': True,
            'heuristic': 'hb-attract',
        },
    },
}


@dataclass
class Experiment:
    root: str
    details: Dict[str, Any] = field(default_factory=dict)
    planners: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def time_limit_seconds(self) -> int:
        return parse_time_limit(self.details.get('cfgs', {}).get('timelimit', '00:30:00'))

    @property
    def memory_limit_mb(self) -> int:
        return parse_memory_limit(self.details.get('cfgs', {}).get('memorylimit', '8GB'))

    @property
    def slurm_time_seconds(self) -> int:
        headroom = parse_time_limit(
            self.details.get('cfgs', {}).get('slurm-time-headroom', '00:05:00'))
        return self.time_limit_seconds + headroom

    @property
    def slurm_memory_mb(self) -> int:
        headroom = parse_memory_limit(
            self.details.get('cfgs', {}).get('slurm-memory-headroom', '1GB'))
        return self.memory_limit_mb + headroom

    @property
    def slurm(self) -> Dict[str, Any]:
        return dict(self.details.get('cfgs', {}).get('slurm', {}) or {})

    @property
    def task_selection(self) -> Dict[str, Any]:
        merged = dict(DEFAULT_EXP_DETAILS['tasks'])
        merged.update(self.details.get('tasks', {}) or {})
        return merged


def parse_time_limit(value: Any) -> int:
    """Seconds from ``1800``, ``"30m"``, ``"2h"``, ``"90s"`` or ``"00:30:00"``."""
    if value is None:
        raise ValueError('missing time limit')
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().lower()
    if re.fullmatch(r'\d+', text):
        return int(text)
    match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(s|m|h)', text)
    if match:
        scale = {'s': 1, 'm': 60, 'h': 3600}[match.group(2)]
        return int(float(match.group(1)) * scale)
    match = re.fullmatch(r'(\d+):(\d\d):(\d\d)', text)
    if match:
        hours, minutes, seconds = (int(g) for g in match.groups())
        return hours * 3600 + minutes * 60 + seconds
    raise ValueError(f'cannot parse time limit {value!r}')


def parse_memory_limit(value: Any) -> int:
    """MB from ``8192``, ``"8GB"``, ``"512MB"``."""
    if value is None:
        raise ValueError('missing memory limit')
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().lower()
    if re.fullmatch(r'\d+', text):
        return int(text)
    match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(mb|gb|g|m)', text)
    if match:
        amount = float(match.group(1))
        return int(amount * 1024) if match.group(2) in ('gb', 'g') else int(amount)
    raise ValueError(f'cannot parse memory limit {value!r}')


def format_slurm_time(seconds: int) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}'


def load_experiment(exp_dir: str) -> Experiment:
    details_path = os.path.join(exp_dir, 'exp-details.json')
    if not os.path.isfile(details_path):
        raise FileNotFoundError(
            f'{details_path} not found — run `ltlbench init --exp-dir {exp_dir}` first')
    with open(details_path) as handle:
        details = json.load(handle)

    planners: List[Dict[str, Any]] = []
    planners_dir = os.path.join(exp_dir, 'planners')
    for name in sorted(os.listdir(planners_dir)) if os.path.isdir(planners_dir) else []:
        if not name.endswith('.json'):
            continue
        path = os.path.join(planners_dir, name)
        with open(path) as handle:
            planner = json.load(handle)
        planner.setdefault('planner-tag', os.path.splitext(name)[0])
        planner['config-file'] = os.path.abspath(path)
        planners.append(planner)
    if not planners:
        raise FileNotFoundError(f'no planner configurations in {planners_dir}')
    return Experiment(root=os.path.abspath(exp_dir), details=details, planners=planners)


def write_default_experiment(exp_dir: str,
                             time_limit: Optional[str] = None,
                             memory_limit: Optional[str] = None) -> str:
    """Write exp-details.json and the starter planner set. Existing files are never
    overwritten, so local edits survive a re-run of init."""
    os.makedirs(os.path.join(exp_dir, 'planners'), exist_ok=True)
    details = json.loads(json.dumps(DEFAULT_EXP_DETAILS))
    if time_limit:
        details['cfgs']['timelimit'] = format_slurm_time(parse_time_limit(time_limit))
    if memory_limit:
        details['cfgs']['memorylimit'] = f'{parse_memory_limit(memory_limit)}MB'

    details_path = os.path.join(exp_dir, 'exp-details.json')
    if not os.path.exists(details_path):
        with open(details_path, 'w') as handle:
            json.dump(details, handle, indent=4)
            handle.write('\n')
    for name, planner in DEFAULT_PLANNERS.items():
        path = os.path.join(exp_dir, 'planners', f'{name}.json')
        if not os.path.exists(path):
            with open(path, 'w') as handle:
                json.dump(planner, handle, indent=4)
                handle.write('\n')
    return details_path
