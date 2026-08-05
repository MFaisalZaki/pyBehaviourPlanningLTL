"""Command generation: tasks x planners -> one run command each, plus slurm.

The unit of work is a single (planner, task) pair, run by ``ltlbench solve``.
One job array per planner rather than one sbatch per task: a sweep is thousands
of pairs, arrays keep squeue readable, and a planner's whole sweep cancels with
one scancel. Arrays longer than ``max-array-size`` split automatically, each
chunk reading its own slice of the command file.
"""

from __future__ import annotations

import json
import os
import shlex
import stat
from typing import Dict, List, Optional, Sequence

from .config import Experiment, PlannerConfig
from .tasks import Task, discover, filter_tasks, limit_per_domain, summarize


class Sandbox:
    """The directory layout every stage agrees on."""

    def __init__(self, root: str):
        self.root = os.path.abspath(os.path.expanduser(root))
        self.tasks_file = os.path.join(self.root, 'tasks.json')
        self.cmds_dir = os.path.join(self.root, 'cmds')
        self.slurm_dir = os.path.join(self.root, 'slurm')
        self.slurm_logs_dir = os.path.join(self.slurm_dir, 'logs')
        self.results_dir = os.path.join(self.root, 'results')
        self.errors_dir = os.path.join(self.root, 'errors')

    def create(self) -> None:
        for path in (self.root, self.cmds_dir, self.slurm_dir, self.slurm_logs_dir,
                     self.results_dir, self.errors_dir):
            os.makedirs(path, exist_ok=True)

    def planner_results_dir(self, tag: str) -> str:
        return os.path.join(self.results_dir, tag)

    def result_file(self, tag: str, slug: str) -> str:
        return os.path.join(self.planner_results_dir(tag), f'{slug}.json')


def generate(args) -> int:
    experiment = Experiment.load(args.exp_dir)
    sandbox = Sandbox(args.sandbox_dir)
    sandbox.create()

    tasks = collect_tasks(experiment, args)
    if not tasks:
        print('No tasks matched the experiment selection; nothing to generate.')
        return 1

    with open(sandbox.tasks_file, 'w') as handle:
        json.dump({'summary': summarize(tasks), 'tasks': [t.to_dict() for t in tasks]},
                  handle, indent=2)

    prefix = _launcher_prefix(args)
    time_limit = experiment.time_limit_seconds
    memory_limit = experiment.memory_limit_mb

    per_planner: Dict[str, List[str]] = {}
    skipped_done = 0
    for planner in experiment.planners:
        commands: List[str] = []
        os.makedirs(sandbox.planner_results_dir(planner.tag), exist_ok=True)
        for task in tasks:
            if not planner.runs_track(task.track):
                continue
            if getattr(args, 'skip_existing', False) and \
                    os.path.exists(sandbox.result_file(planner.tag, task.slug)):
                skipped_done += 1
                continue
            commands.append(prefix + solve_command(
                planner, task, sandbox, time_limit, memory_limit))
        if commands:
            per_planner[planner.tag] = commands

    if not per_planner:
        print('Every (planner, task) pair already has a result; nothing to generate.')
        return 0

    command_files = _write_command_files(sandbox, per_planner)
    _write_slurm_arrays(sandbox, experiment, command_files, per_planner)
    _write_local_runner(sandbox, per_planner, getattr(args, 'local_jobs', 4))

    total = sum(len(cmds) for cmds in per_planner.values())
    print(f'{total} (planner, task) pairs over {len(tasks)} tasks and '
          f'{len(per_planner)} planners -> {sandbox.root}')
    if skipped_done:
        print(f'  ({skipped_done} pairs skipped: results already present)')
    print(f'  slurm:  bash {os.path.join(sandbox.slurm_dir, "submit_all.sh")}')
    print(f'  local:  bash {os.path.join(sandbox.root, "run_local.sh")} [jobs]')
    return 0


def collect_tasks(experiment: Optional[Experiment], args) -> List[Task]:
    selection = experiment.task_selection if experiment else {}
    tracks = getattr(args, 'tracks', None) or selection.get('tracks')
    include = getattr(args, 'envs', None) or selection.get('include-envs')
    exclude = getattr(args, 'exclude_envs', None) or selection.get('exclude-envs')
    cap = getattr(args, 'max_instances_per_domain', None)
    if cap is None:
        cap = selection.get('max-instances-per-domain', 0)

    tasks = discover(tracks, probe=getattr(args, 'probe', False))
    tasks = filter_tasks(tasks, include, exclude)
    return limit_per_domain(tasks, cap)


def solve_command(planner: PlannerConfig, task: Task, sandbox: Sandbox,
                  time_limit: int, memory_limit: int) -> str:
    # Plain `python`: the launcher prefix (venv activation / apptainer) decides
    # which interpreter that resolves to on the compute node.
    parts = [
        'python', '-m', 'ltlbench.cli', 'solve',
        '--planner-cfg', planner.path,
        '--envname', task.envname,
        '--index', str(task.index),
        '--track', task.track,
        '--task-id', task.task_id,
        '--results-dir', sandbox.planner_results_dir(planner.tag),
        '--errors-dir', sandbox.errors_dir,
        '--time-limit', str(time_limit),
        '--memory-limit', str(memory_limit),
    ]
    return ' '.join(shlex.quote(p) for p in parts)


def _launcher_prefix(args) -> str:
    """Activate a venv (or enter an apptainer image) before each command."""
    venv = getattr(args, 'venv_dir', None)
    image = getattr(args, 'apptainer_image', None)
    if image:
        return f'apptainer exec {shlex.quote(os.path.abspath(image))} '
    if venv:
        activate = os.path.join(os.path.abspath(os.path.expanduser(venv)), 'bin', 'activate')
        return f'source {shlex.quote(activate)} && '
    return ''


def _write_command_files(sandbox: Sandbox, per_planner: Dict[str, List[str]]) -> Dict[str, str]:
    files = {}
    for tag, commands in per_planner.items():
        path = os.path.join(sandbox.cmds_dir, f'{tag}.txt')
        with open(path, 'w') as handle:
            handle.write('\n'.join(commands) + '\n')
        files[tag] = path
    return files


def _slurm_directives(experiment: Experiment, job_name: str, sandbox: Sandbox) -> List[str]:
    slurm = experiment.slurm
    directives = [
        f'#SBATCH --job-name={job_name}',
        f'#SBATCH --time={experiment.slurm_time}',
        f'#SBATCH --mem={experiment.slurm_memory}',
        f'#SBATCH --cpus-per-task={slurm.get("cpus-per-task", 1)}',
        f'#SBATCH --output={sandbox.slurm_logs_dir}/%x_%A_%a.out',
        f'#SBATCH --error={sandbox.slurm_logs_dir}/%x_%A_%a.err',
    ]
    for key in ('partition', 'account', 'qos'):
        if slurm.get(key):
            directives.append(f'#SBATCH --{key}={slurm[key]}')
    directives.extend(slurm.get('extra-directives') or [])
    return directives


def _write_slurm_arrays(sandbox: Sandbox, experiment: Experiment,
                        command_files: Dict[str, str],
                        per_planner: Dict[str, List[str]]) -> None:
    slurm = experiment.slurm
    max_parallel = slurm.get('max-parallel-jobs') or 0
    max_array = slurm.get('max-array-size') or 1000
    submit_path = os.path.join(sandbox.slurm_dir, 'submit_all.sh')
    with open(submit_path, 'w') as submit_handle:
        submit_handle.write('#!/bin/bash\n# Submit one job array per planner.\n'
                            f'cd {shlex.quote(sandbox.root)}\n')
        for tag, commands in per_planner.items():
            chunks = [(start, min(start + max_array, len(commands)))
                      for start in range(0, len(commands), max_array)]
            for chunk_index, (start, stop) in enumerate(chunks):
                suffix = f'-{chunk_index}' if len(chunks) > 1 else ''
                job_name = f'ltlbench-{tag}{suffix}'
                array = f'1-{stop - start}'
                if max_parallel:
                    array += f'%{max_parallel}'
                lines = ['#!/bin/bash']
                lines.extend(_slurm_directives(experiment, job_name, sandbox))
                lines.append(f'#SBATCH --array={array}')
                lines.append('')
                lines.append(f'line=$((SLURM_ARRAY_TASK_ID + {start}))')
                lines.append(f'cmd=$(sed -n "${{line}}p" {shlex.quote(command_files[tag])})')
                lines.append('echo "$cmd"')
                lines.append('eval "$cmd"')
                path = os.path.join(sandbox.slurm_dir, f'{job_name}.sbatch')
                with open(path, 'w') as handle:
                    handle.write('\n'.join(lines) + '\n')
                submit_handle.write(f'sbatch {shlex.quote(path)}\n')
    _make_executable(submit_path)


def _write_local_runner(sandbox: Sandbox, per_planner: Dict[str, List[str]], jobs: int) -> None:
    """The same commands through ``xargs -P``, no scheduler needed."""
    path = os.path.join(sandbox.root, 'run_local.sh')
    with open(path, 'w') as handle:
        handle.write('#!/bin/bash\n'
                     '# Run the whole sweep locally: run_local.sh [parallel-jobs]\n'
                     f'jobs="${{1:-{jobs}}}"\n'
                     f'cat {shlex.quote(sandbox.cmds_dir)}/*.txt | '
                     'xargs -d "\\n" -P "$jobs" -I {} bash -c {}\n')
    _make_executable(path)


def _make_executable(path: str) -> None:
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
