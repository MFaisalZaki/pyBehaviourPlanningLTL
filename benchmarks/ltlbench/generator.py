"""Generate one run command per (planner, task), plus slurm arrays.

Sandbox layout, mirroring aspbench:

    sandbox/
    ├── tasks.json                       the resolved task list (what "attempted" means)
    ├── cmds/<planner>.txt               one ltlbench-solve command per line
    ├── slurm/ltlbench-<planner>.sbatch  job array, one index per line of that file
    ├── slurm/submit_all.sh
    ├── run_local.sh                     the same commands through xargs -P, no scheduler
    ├── results/<planner>/<task>.json
    ├── errors/<planner>/
    └── analysis/                        results.csv, summary.txt, summary.json
"""

from __future__ import annotations

import json
import os
import shlex
import stat
import sys
from typing import List

from .config import Experiment
from .tasks import collect_tasks, summarize


def generate(args) -> int:
    experiment = Experiment.load(args.exp_dir)
    sandbox = os.path.abspath(os.path.expanduser(args.sandbox_dir))
    os.makedirs(sandbox, exist_ok=True)

    tasks = collect_tasks(experiment.task_selection,
                          tasks_file=getattr(args, 'tasks_file', None),
                          suites=getattr(args, 'suites', None))
    if not tasks:
        print('No tasks selected; nothing to generate.')
        return 1

    with open(os.path.join(sandbox, 'tasks.json'), 'w') as handle:
        json.dump([t.to_dict() for t in tasks], handle, indent=2)
        handle.write('\n')

    python = _python_command(getattr(args, 'venv_dir', None))
    commands_dir = os.path.join(sandbox, 'cmds')
    slurm_dir = os.path.join(sandbox, 'slurm')
    os.makedirs(commands_dir, exist_ok=True)
    os.makedirs(slurm_dir, exist_ok=True)

    total = skipped = 0
    all_command_files = []
    for planner in experiment.planners:
        lines: List[str] = []
        for task in tasks:
            if not planner.runs_suite(task.suite):
                continue
            result_file = os.path.join(sandbox, 'results', planner.tag, f'{task.task_id}.json')
            if getattr(args, 'skip_existing', False) and os.path.exists(result_file):
                skipped += 1
                continue
            command = [
                python, '-m', 'ltlbench.cli', 'solve',
                '--planner-cfg', planner.path,
                '--task-id', task.task_id,
                '--suite', task.suite,
                '--domain', task.domain,
                '--instance', str(task.instance),
                '--results-dir', os.path.join(sandbox, 'results', planner.tag),
                '--errors-dir', os.path.join(sandbox, 'errors', planner.tag),
                '--time-limit', str(experiment.time_limit_seconds),
                '--memory-limit', str(experiment.memory_limit_mb),
            ]
            lines.append(' '.join(shlex.quote(part) for part in command))
        if not lines:
            continue
        command_file = os.path.join(commands_dir, f'{planner.tag}.txt')
        with open(command_file, 'w') as handle:
            handle.write('\n'.join(lines) + '\n')
        all_command_files.append(command_file)
        _write_sbatch(slurm_dir, planner.tag, command_file, len(lines), experiment)
        total += len(lines)

    _write_submit_all(slurm_dir)
    _write_run_local(sandbox, all_command_files, getattr(args, 'local_jobs', 4))

    print(summarize(tasks))
    print()
    print(f'{total} (planner, task) pairs'
          + (f' ({skipped} skipped, already have results)' if skipped else ''))
    print(f'Start the sweep with:  bash {os.path.join(slurm_dir, "submit_all.sh")}')
    print(f'          or locally:  bash {os.path.join(sandbox, "run_local.sh")} 4')
    return 0


def _python_command(venv_dir) -> str:
    if venv_dir:
        return os.path.join(os.path.abspath(os.path.expanduser(venv_dir)), 'bin', 'python')
    return sys.executable


def _write_sbatch(slurm_dir: str, tag: str, command_file: str, count: int,
                  experiment: Experiment) -> None:
    slurm = experiment.slurm
    max_parallel = slurm.get('max-parallel-jobs') or 50
    lines = [
        '#!/bin/bash',
        f'#SBATCH --job-name=ltlbench-{tag}',
        f'#SBATCH --array=1-{count}%{max_parallel}',
        f'#SBATCH --time={experiment.slurm_time}',
        f'#SBATCH --mem={experiment.slurm_memory}',
        f'#SBATCH --cpus-per-task={slurm.get("cpus-per-task") or 1}',
        f'#SBATCH --output={slurm_dir}/logs/{tag}-%A_%a.out',
    ]
    for key in ('partition', 'account', 'qos'):
        if slurm.get(key):
            lines.append(f'#SBATCH --{key}={slurm[key]}')
    lines.extend(slurm.get('extra-directives') or [])
    lines += [
        '',
        f'mkdir -p {shlex.quote(os.path.join(slurm_dir, "logs"))}',
        f'CMD=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {shlex.quote(command_file)})',
        'echo "$CMD"',
        'eval "$CMD"',
    ]
    path = os.path.join(slurm_dir, f'ltlbench-{tag}.sbatch')
    with open(path, 'w') as handle:
        handle.write('\n'.join(lines) + '\n')


def _write_submit_all(slurm_dir: str) -> None:
    path = os.path.join(slurm_dir, 'submit_all.sh')
    with open(path, 'w') as handle:
        handle.write('#!/bin/bash\n'
                     f'mkdir -p {shlex.quote(os.path.join(slurm_dir, "logs"))}\n'
                     f'for f in {shlex.quote(slurm_dir)}/*.sbatch; do\n'
                     '    echo "sbatch $f"\n'
                     '    sbatch "$f"\n'
                     'done\n')
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def _write_run_local(sandbox: str, command_files, default_jobs: int) -> None:
    path = os.path.join(sandbox, 'run_local.sh')
    quoted = ' '.join(shlex.quote(f) for f in command_files)
    with open(path, 'w') as handle:
        handle.write('#!/bin/bash\n'
                     '# Run the whole sweep without a scheduler: run_local.sh [jobs]\n'
                     f'JOBS="${{1:-{default_jobs}}}"\n'
                     f'cat {quoted} | xargs -P "$JOBS" -I CMD bash -c CMD\n')
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
