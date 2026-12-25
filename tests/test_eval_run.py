"""eval/run.py: what the command line changes in experiment.yaml, and the reports' rules."""
import importlib.util
import json
from pathlib import Path

import pytest

pd = pytest.importorskip('pandas')
pytest.importorskip('up_lab', reason='eval/run.py drives up-lab')

spec = importlib.util.spec_from_file_location(
    'eval_run', Path(__file__).resolve().parent.parent / 'eval' / 'run.py')
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def configure(*argv):
    return run.configure(run.parse_args(list(argv)))


def test_the_default_is_the_whole_evaluation_on_slurm():
    config = configure('--partition', 'compute', '--qos', 'long', '--account', 'acc')
    slurm = config.executor.slurm
    assert config.executor.kind == 'slurm'
    assert (slurm.partition, slurm.qos, slurm.account) == ('compute', 'long', 'acc')
    assert config.benchmarks[0].include == [] and len(config.requests) == 3


def test_smoke_is_small_local_and_in_a_directory_of_its_own():
    config = configure('--smoke')
    assert config.name == 'bp-sim-q1.5-smoke' and config.executor.kind == 'local'
    assert config.limits.time == run.SMOKE_TIME and [r.name for r in config.requests] == ['k5']
    assert config.benchmarks[0].include == run.SMOKE_TASKS


def test_include_selects_among_the_listed_tasks():
    (benchmark,) = configure('--include', 'lolo/*', '--max-per-domain', '2').benchmarks
    assert benchmark.include == ['lolo/*'] and benchmark.max_per_domain == 2
    assert benchmark.manifest.endswith('tasks.yaml')


def test_an_instance_is_common_when_every_variant_returned_k_plans():
    runs = pd.DataFrame(
        [('t1', 'k5', 0, 'a', 'd', 5, 5), ('t1', 'k5', 0, 'b', 'd', 5, 5),
         ('t2', 'k5', 0, 'a', 'd', 5, 5), ('t2', 'k5', 0, 'b', 'd', 5, 4),       # one plan short
         ('t3', 'k5', 0, 'a', 'd', 5, 5), ('t3', 'k5', 0, 'b', 'd', 5, None)],   # no result
        columns=['task', 'request', 'seed', 'variant', 'domain', 'k', 'plans_distinct_valid'])
    runs['run'] = range(len(runs))
    assert set(run.common_instances(runs)['task']) == {'t1'}
    report = run.coverage_report(runs).set_index(['variant', 'domain'])
    assert report.loc[('a', 'TOTAL'), 'solved'] == 3 and report.loc[('b', 'TOTAL'), 'solved'] == 1


def test_results_of_a_changed_request_are_stale(tmp_path):
    config = configure('--smoke')
    experiment = run.Experiment(config, tmp_path)
    (tmp_path / 'lock.json').write_text(json.dumps({
        'benchmarks': {'planiverse': {'path': str(run.HERE)}},
        'planners': {'bp-sim': {'python': 'python'}}, 'stages': {}}))
    first, *_ = experiment.build()
    assert run.stale(experiment) == []
    (tmp_path / 'runs' / first / 'result.json').write_text('{}')
    assert run.stale(experiment) == []
    config.requests[0].quality_bound = 1.0
    assert run.stale(experiment) == [first]
