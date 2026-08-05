"""Generate one solve command per (planner, task) pair, plus the slurm job arrays.

Job arrays rather than one sbatch file per task: a full sweep is thousands of pairs,
slow to submit one at a time and hostile to schedulers with a submission-rate limit.
One array per planner; arrays longer than ``max-array-size`` split automatically, each
chunk reading its own slice of the command file. ``run_local.sh`` pushes the same
command file through ``xargs -P`` for machines without a scheduler.

The resolved task list lands in ``sandbox/tasks.json`` — what "attempted" means; the
analyzer computes every coverage denominator from it, so a pair that never produced a
result is counted as MISSING instead of quietly shrinking the percentages.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .config import Experiment, format_slurm_time, load_experiment
from .tasks import Task, discover_pddlgym, load_task_list, select_tasks


@dataclass
class Sandbox:
    root: str

    @property
    def cmds_dir(self):
        return os.path.join(self.root, 'cmds')

    @property
    def slurm_dir(self):
        return os.path.join(self.root, 'slurm')

    @property
    def results_dir(self):
        return os.path.join(self.root, 'results')

    @property
    def errors_dir(self):
        return os.path.join(self.root, 'errors')

    def ensure(self):
        for path in (self.root, self.cmds_dir, self.slurm_dir, self.results_dir, self.errors_dir):
            os.makedirs(path, exist_ok=True)


def collect_tasks(args) -> List[Task]:
    tasks: List[Task] = []
    for path in (getattr(args, 'task_list', None) or []):
        tasks.extend(load_task_list(path))
    if getattr(args, 'pddlgym', False):
        tasks.extend(discover_pddlgym(getattr(args, 'envs', None) or None))
    if not tasks:
        raise SystemExit('no tasks: pass --pddlgym and/or --task-list file.json')
    return tasks


def generate(args) -> int:
    experiment = load_experiment(args.exp_dir)
    sandbox = Sandbox(os.path.abspath(args.sandbox_dir))
    sandbox.ensure()

    selection = experiment.task_selection
    tasks = select_tasks(collect_tasks(args), selection)
    if not tasks:
        raise SystemExit('the experiment task selection matched nothing')

    with open(os.path.join(sandbox.root, 'tasks.json'), 'w') as handle:
        json.dump([t.to_dict() for t in tasks], handle, indent=2)
        handle.write('\n')

    launcher = _launcher(args)
    per_planner: Dict[str, List[str]] = {}
    skipped = 0
    for planner in experiment.planners:
        tag = planner['planner-tag']
        results_dir = os.path.join(sandbox.results_dir, tag)
        lines = []
        for task in tasks:
            if getattr(args, 'skip_existing', False):
                slug = task.task_id.replace('/', '_')
                if os.path.exists(os.path.join(results_dir, f'{slug}.json')):
                    skipped += 1
                    continue
            lines.append(_solve_command(launcher, planner, task, results_dir,
                                        sandbox.errors_dir, experiment))
        per_planner[tag] = lines
        cmd_file = os.path.join(sandbox.cmds_dir, f'{tag}.txt')
        with open(cmd_file, 'w') as handle:
            handle.write('\n'.join(lines) + ('\n' if lines else ''))

    _write_slurm_arrays(sandbox, experiment, per_planner, args)
    _write_run_local(sandbox, args)

    total = sum(len(lines) for lines in per_planner.values())
    print(f'{len(tasks)} tasks x {len(experiment.planners)} planners -> {total} commands '
          f'({skipped} skipped as already done)')
    print(f'submit:  bash {os.path.join(sandbox.slurm_dir, "submit_all.sh")}')
    print(f'locally: bash {os.path.join(sandbox.root, "run_local.sh")} '
          f'{getattr(args, "local_jobs", 4)}')
    return 0


def _launcher(args) -> str:
    """How a compute node reaches ltlbench: activate the venv if one was given, then
    call this same interpreter's module entry (no console-script assumption)."""
    parts = []
    venv = getattr(args, 'venv_dir', None)
    if venv:
        activate = os.path.join(os.path.abspath(venv), 'bin', 'activate')
        parts.append(f'. {shlex.quote(activate)} &&')
        parts.append('python -m ltlbench.cli')
    else:
        parts.append(f'{shlex.quote(sys.executable)} -m ltlbench.cli')
    return ' '.join(parts)


def _solve_command(launcher: str, planner: Dict[str, Any], task: Task,
                   results_dir: str, errors_dir: str, experiment: Experiment) -> str:
    arguments = [
        'solve',
        '--planner-cfg', planner['config-file'],
        '--suite', task.suite,
        '--env', task.env,
        '--index', str(task.index),
        '--task-id', task.task_id,
        '--results-dir', results_dir,
        '--errors-dir', errors_dir,
        '--time-limit', str(experiment.time_limit_seconds),
        '--memory-limit', str(experiment.memory_limit_mb),
    ]
    return f'{launcher} {" ".join(shlex.quote(a) for a in arguments)}'


def _write_slurm_arrays(sandbox: Sandbox, experiment: Experiment,
                        per_planner: Dict[str, List[str]], args) -> None:
    slurm = experiment.slurm
    chunk_size = int(slurm.get('max-array-size') or 1000)
    throttle = slurm.get('max-parallel-jobs')
    scripts = []
    for tag, lines in per_planner.items():
        if not lines:
            continue
        cmd_file = os.path.join(sandbox.cmds_dir, f'{tag}.txt')
        for chunk_index, start in enumerate(range(0, len(lines), chunk_size)):
            end = min(start + chunk_size, len(lines))
            suffix = f'-{chunk_index}' if len(lines) > chunk_size else ''
            job_name = f'ltlbench-{tag}{suffix}'
            array = f'0-{end - start - 1}'
            if throttle:
                array += f'%{int(throttle)}'
            directives = [
                f'#SBATCH --job-name={job_name}',
                f'#SBATCH --array={array}',
                f'#SBATCH --time={format_slurm_time(experiment.slurm_time_seconds)}',
                f'#SBATCH --mem={experiment.slurm_memory_mb}M',
                f'#SBATCH --cpus-per-task={int(slurm.get("cpus-per-task") or 1)}',
                f'#SBATCH --output={sandbox.slurm_dir}/%x-%A_%a.log',
            ]
            for key in ('partition', 'account', 'qos'):
                if slurm.get(key):
                    directives.append(f'#SBATCH --{key}={slurm[key]}')
            directives.extend(slurm.get('extra-directives') or [])
            body = [
                '#!/bin/bash',
                *directives,
                '',
                '# Each array index picks its own line out of the command file, so the',
                '# array and the file stay in one-to-one correspondence.',
                f'LINE=$((SLURM_ARRAY_TASK_ID + 1 + {start}))',
                f'CMD=$(sed -n "${{LINE}}p" {shlex.quote(cmd_file)})',
                '# A failed pair is reported but not propagated: it must not fail the',
                '# rest of the array.',
                'bash -c "$CMD" || echo "ltlbench: command on line $LINE failed" >&2',
                '',
            ]
            path = os.path.join(sandbox.slurm_dir, f'{job_name}.sbatch')
            with open(path, 'w') as handle:
                handle.write('\n'.join(body))
            scripts.append(path)

    submit = os.path.join(sandbox.slurm_dir, 'submit_all.sh')
    with open(submit, 'w') as handle:
        handle.write('#!/bin/bash\n# Submit every generated job array.\nset -euo pipefail\n')
        for path in scripts:
            handle.write(f'sbatch {shlex.quote(path)}\n')
    os.chmod(submit, 0o755)


def _write_run_local(sandbox: Sandbox, args) -> None:
    path = os.path.join(sandbox.root, 'run_local.sh')
    jobs = int(getattr(args, 'local_jobs', 4) or 4)
    with open(path, 'w') as handle:
        handle.write('\n'.join([
            '#!/bin/bash',
            '# Run the whole sweep locally, N tasks at a time. Usage: ./run_local.sh [jobs]',
            'set -uo pipefail',
            f'JOBS="${{1:-{jobs}}}"',
            f'cat {shlex.quote(sandbox.cmds_dir)}/*.txt | xargs -P "$JOBS" -I "{{}}" bash -c "{{}}"',
            '',
        ]))
    os.chmod(path, 0o755)
