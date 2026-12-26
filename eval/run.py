#!/usr/bin/env python3
"""Prepare and run the evaluation described by experiment.yaml with up-lab.

    eval/run.sh --smoke                  # three small tasks, on this machine
    eval/run.sh --partition compute      # everything, prepared for Slurm; prints how to submit
    eval/run.sh --report                 # the tables and figures of an experiment that has run

Resolves the experiment (reads the tasks, builds the environments of the
planner and of the behaviour-spaces stage) and writes one run directory
per task, variant and k. Every run goes through up-lab's stages: plan,
validate, behaviour-spaces. On this machine (--smoke, --local) the script then
executes them and writes the tables and figures. For Slurm it submits nothing and prints
the command that does: it starts up-lab's controller job, which submits every
stage as job arrays and collects the results when the last one has ended.
--submit starts it right away; --report writes the tables and figures
afterwards, with up-lab's uplab-plansets.

Runs and stages that have a result are kept, so the command can be repeated
after adding tasks, variants or requests. After changing one, change the
experiment's name: the script stops rather than mix the results.

Use eval/run.sh, which installs up-lab first; this script needs its environment.
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import yaml
from up_lab.build import expand, read_lock
from up_lab.config import load_config
from up_lab.experiment import Experiment
from up_lab_stats import plansets

HERE = Path(__file__).resolve().parent

# --smoke: a small instance of three of the games in tasks.yaml.
SMOKE_TASKS = ['puzznic/p00', 'lolo/p00', 'flipull/p02']
SMOKE_TIME = 60
SMOKE_REQUESTS = ['k5']

# --report: FBI compared with FBI naive (pool-*); analysis.yaml has the other pairs.
VERSUS = [('b_coverage', 'bp-sim-coverage', 'pool-coverage'), ('b_maxsum', 'bp-sim-maxsum', 'pool-maxsum')]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment', type=Path, default=HERE / 'experiment.yaml',
                        help='the experiment file (default: experiment.yaml next to this script)')
    parser.add_argument('--dir', type=Path, default=None,
                        help='the experiment directory (default: eval/experiments/<name>)')
    parser.add_argument('--smoke', action='store_true',
                        help=f'a check of the whole pipeline: three small tasks of tasks.yaml, '
                             f'k = 5, {SMOKE_TIME} s per run, on this machine, in its own experiment directory')
    parser.add_argument('--local', action='store_true', help='run on this machine instead of Slurm')
    parser.add_argument('--workers', type=int, default=None, help='runs at a time on this machine')
    parser.add_argument('--submit', action='store_true',
                        help='also submit to Slurm: start the controller job that submits the job arrays')
    parser.add_argument('--report', action='store_true',
                        help='only write the tables and figures of an experiment that has run')
    parser.add_argument('--partition', help='Slurm partition')
    parser.add_argument('--qos', help='Slurm QOS')
    parser.add_argument('--account', help='Slurm account')
    parser.add_argument('--include', action='append', default=[], metavar='PATTERN',
                        help="run only the tasks of tasks.yaml matching this fnmatch pattern on "
                             "'<domain>/<problem>', e.g. 'puzznic/*'; repeatable")
    parser.add_argument('--max-per-domain', type=int, default=None, help='at most this many tasks per domain')
    return parser.parse_args(argv)


def configure(args: argparse.Namespace):
    """The experiment of experiment.yaml with the command line's changes."""
    config = load_config(args.experiment)
    if args.smoke:
        config.name += '-smoke'
        config.limits.time = SMOKE_TIME
        config.requests = [r for r in config.requests if r.name in SMOKE_REQUESTS]
    if args.smoke or args.local:
        config.executor.kind = 'local'
    if args.workers:
        config.executor.workers = args.workers
    for option in ('partition', 'qos', 'account'):
        if getattr(args, option):
            setattr(config.executor.slurm, option, getattr(args, option))
    for benchmark in config.benchmarks:
        if args.include:
            benchmark.include = args.include
        elif args.smoke:
            benchmark.include = SMOKE_TASKS
        if args.max_per_domain:
            benchmark.max_per_domain = args.max_per_domain
    return config


def stale(experiment: Experiment) -> list[str]:
    """The runs that have a result for another question than the experiment now asks.
    up-lab names a run by its task, variant and request names and keeps its result, so
    changing what is behind a name (quality_bound, features) would mix old and new."""
    found = []
    for run in expand(experiment.config, read_lock(experiment.exp_dir)):
        run_dir = experiment.exp_dir / 'runs' / run['run_id']
        if (run_dir / 'result.json').exists():
            kept, now = json.loads((run_dir / 'run.json').read_text()), json.loads(json.dumps(run))
            for spec in (kept, now):   # the commit of the checkout, which every `git pull` changes
                spec['task'].pop('source_rev', None)
            if any(kept[part] != now[part] for part in ('task', 'variant', 'request')):
                found.append(run['run_id'])
    return found


def report(exp_dir: Path) -> None:
    """The tables and figures of uplab-plansets in <exp_dir>/analysis/plansets. It only
    reads the files of the runs, so it also works on a copy of the directory."""
    runs = [json.loads(line) for line in (exp_dir / 'runs' / 'index.jsonl').read_text().splitlines()]
    requests = {run['request'] for run in runs}
    # uplab-plansets refuses the label of a request the experiment does not have (--smoke).
    labels = {name: label for name, label in yaml.safe_load((HERE / 'labels.yaml').read_text()).items()
              if not re.fullmatch(r'k\d+', name) or name in requests}
    # The legends of the narrow figures cut the longest names off; a task is <benchmark>/<domain>/<problem>.
    domains = {run['task'].split('/')[1] for run in runs}
    labels |= {name: name.removeprefix('pddlgym_') for name in domains if name.startswith('pddlgym_')}
    with tempfile.TemporaryDirectory() as tmp:
        names = Path(tmp) / 'labels.yaml'
        names.write_text(yaml.safe_dump(labels))
        options = [str(exp_dir), '--labels', str(names), '--config', str(HERE / 'analysis.yaml')]
        for versus in VERSUS:
            options += ['--versus', *versus]
        plansets.main(options)


def main(argv=None) -> None:
    args = parse_args(argv)
    config = configure(args)
    exp_dir = args.dir or HERE / 'experiments' / config.name
    print(f'experiment directory: {exp_dir}')
    if args.report:   # before Experiment(), which writes the experiment file to the directory
        report(exp_dir)
        return
    experiment = Experiment(config, exp_dir)
    experiment.resolve()
    if old := stale(experiment):
        sys.exit(f'{len(old)} runs in {experiment.exp_dir} have results for other tasks, parameters or '
                 'requests than the experiment file now gives them. Change its `name`, or give another --dir.')
    print(f'{len(experiment.build())} runs')
    uplab = HERE / '.venv' / 'bin' / 'uplab'
    after = (f'  {uplab} status {experiment.exp_dir}\n'
             f'  {HERE / "run.sh"} --report --dir {experiment.exp_dir}')
    if config.executor.kind != 'local' and not args.submit:
        print(f'Nothing was submitted. To submit the runs, start up-lab\'s controller job:\n'
              f'  {uplab} run {experiment.exp_dir}\n'
              f'It submits every stage as job arrays and collects the results when every run has '
              f'ended. Then:\n{after}')
        return
    experiment.run()
    if config.executor.kind != 'local':
        print(f'The controller job is queued; it collects the results when every run has ended.\n{after}')
        return
    experiment.collect(jobs=config.executor.workers)
    experiment.export()
    report(experiment.exp_dir)


if __name__ == '__main__':
    main()
