"""The benchmark harness, end to end on the toy suite.

ltlbench lives in benchmarks/ as its own package (mirroring ASPPlanners'
aspbench); these tests drive its real pipeline — init → generate → solve →
analyze — through the CLI entry points on the dependency-free toy suite, so
the harness stays runnable without pddlgym or a scheduler.
"""

import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / 'benchmarks'
sys.path.insert(0, str(BENCHMARKS_DIR))

from ltlbench import analyzer, tasks  # noqa: E402
from ltlbench.cli import main as ltlbench_main  # noqa: E402
from ltlbench.config import Experiment, parse_memory, parse_time, write_default_experiment  # noqa: E402


@pytest.fixture
def experiment_dir(tmp_path):
    exp_dir = tmp_path / 'experiment'
    write_default_experiment(str(exp_dir))
    # One fast configuration is enough for a pipeline test.
    for extra in ('fbi-ltl-naive.json', 'fbi-ltl-bfws.json'):
        (exp_dir / 'planners' / extra).unlink()
    return exp_dir


def test_limit_parsing_accepts_the_aspbench_grammar():
    assert parse_time('00:30:00') == 1800
    assert parse_time('30m') == 1800
    assert parse_time(90) == 90
    assert parse_memory('8GB') == 8192
    assert parse_memory(512) == 512


def test_default_experiment_loads_with_all_starter_planners(tmp_path):
    write_default_experiment(str(tmp_path / 'exp'))
    experiment = Experiment.load(str(tmp_path / 'exp'))
    assert {p.tag for p in experiment.planners} == {
        'fbi-ltl', 'fbi-ltl-naive', 'fbi-ltl-dfa', 'fbi-ltl-bfws'}
    assert experiment.time_limit_seconds == 1800


def test_toy_suite_has_the_revisit_contrast():
    toy = tasks.collect_tasks({'suites': ['toy']})
    assert {t.domain for t in toy} == {'graph', 'three-route', 'revisit', 'tokens'}


def test_pipeline_generate_solve_analyze(experiment_dir, tmp_path, capsys):
    sandbox = tmp_path / 'sandbox'

    assert ltlbench_main(['generate', '--exp-dir', str(experiment_dir),
                          '--sandbox-dir', str(sandbox), '--suites', 'toy']) == 0
    tasks_file = sandbox / 'tasks.json'
    assert tasks_file.is_file()
    command_files = sorted((sandbox / 'cmds').glob('*.txt'))
    assert {f.stem for f in command_files} == {'fbi-ltl', 'fbi-ltl-dfa'}
    assert (sandbox / 'run_local.sh').is_file()
    assert sorted(p.name for p in (sandbox / 'slurm').glob('*.sbatch')) == [
        'ltlbench-fbi-ltl-dfa.sbatch', 'ltlbench-fbi-ltl.sbatch']

    # Run every generated command in-process (run_local.sh minus the shell).
    for command_file in command_files:
        for line in command_file.read_text().splitlines():
            argv = shlex.split(line)
            assert argv[1:3] == ['-m', 'ltlbench.cli']
            assert ltlbench_main(argv[3:]) == 0

    assert ltlbench_main(['analyze', '--sandbox-dir', str(sandbox), '--per-domain']) == 0
    report = capsys.readouterr().out
    assert 'Coverage' in report

    with open(sandbox / 'analysis' / 'results.csv') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8, 'two configurations x four toy tasks'

    by_key = {(r['planner'], r['domain']): r for r in rows}
    # The revisit contrast: legacy default finds nothing, the corrected
    # novelty rule (fbi-ltl-dfa) solves it.
    assert by_key[('fbi-ltl', 'revisit')]['status'] == 'NO_PLANS'
    assert by_key[('fbi-ltl-dfa', 'revisit')]['status'] == 'SOLVED'
    # And on the domains both solve, both report the same diversity.
    for domain, expected in (('graph', '2'), ('three-route', '2')):
        assert by_key[('fbi-ltl', domain)]['behaviour_count'] == expected
        assert by_key[('fbi-ltl-dfa', domain)]['behaviour_count'] == expected
    # The effort metrics the report leads with are populated.
    solved = by_key[('fbi-ltl', 'graph')]
    assert float(solved['expansions']) > 0
    assert float(solved['expansions_per_behaviour']) > 0

    summary = json.loads((sandbox / 'analysis' / 'summary.json').read_text())
    assert summary['fbi-ltl']['attempted'] == 4
    assert summary['fbi-ltl-dfa']['solved'] == 4


def test_missing_results_are_counted_not_dropped(experiment_dir, tmp_path):
    sandbox = tmp_path / 'sandbox'
    ltlbench_main(['generate', '--exp-dir', str(experiment_dir),
                   '--sandbox-dir', str(sandbox), '--suites', 'toy'])
    # Solve exactly one pair, leave the rest unattempted.
    line = (sandbox / 'cmds' / 'fbi-ltl.txt').read_text().splitlines()[0]
    ltlbench_main(shlex.split(line)[3:])

    rows = analyzer.load_rows(str(sandbox))
    statuses = {(r['planner'], r.get('task_id')): r['status'] for r in rows}
    assert sum(1 for s in statuses.values() if s == 'MISSING') == 7, \
        'the unattempted pairs appear as MISSING, keeping the denominator honest'


def test_skip_existing_resumes_a_sweep(experiment_dir, tmp_path):
    sandbox = tmp_path / 'sandbox'
    ltlbench_main(['generate', '--exp-dir', str(experiment_dir),
                   '--sandbox-dir', str(sandbox), '--suites', 'toy'])
    line = (sandbox / 'cmds' / 'fbi-ltl.txt').read_text().splitlines()[0]
    ltlbench_main(shlex.split(line)[3:])

    ltlbench_main(['generate', '--exp-dir', str(experiment_dir),
                   '--sandbox-dir', str(sandbox), '--suites', 'toy', '--skip-existing'])
    regenerated = (sandbox / 'cmds' / 'fbi-ltl.txt').read_text().splitlines()
    assert len(regenerated) == 3, 'the solved pair is not re-issued'


def test_solve_writes_an_error_result_instead_of_crashing(experiment_dir, tmp_path):
    results = tmp_path / 'results'
    code = ltlbench_main([
        'solve', '--planner-cfg', str(experiment_dir / 'planners' / 'fbi-ltl.json'),
        '--task-id', 'toy__no-such-domain__00', '--suite', 'toy',
        '--domain', 'no-such-domain', '--instance', '0',
        '--results-dir', str(results), '--time-limit', '30', '--memory-limit', '0'])
    assert code == 0
    payload = json.loads((results / 'toy__no-such-domain__00.json').read_text())
    assert payload['status'] == 'ERROR'
    assert 'unknown toy domain' in '\n'.join(payload['logs'])


def test_cli_is_runnable_as_a_module_from_benchmarks_dir():
    """The generated commands call `python -m ltlbench.cli`; make sure that
    entry point actually exists wherever PYTHONPATH includes benchmarks/."""
    result = subprocess.run(
        [sys.executable, '-m', 'ltlbench.cli', '--version'],
        capture_output=True, text=True, cwd=BENCHMARKS_DIR)
    assert result.returncode == 0
    assert 'ltlbench' in result.stdout
