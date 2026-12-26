"""eval/run.py: what the command line changes in experiment.yaml, and what it reports."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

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
    assert config.benchmarks[0].include == [] and [r.k for r in config.requests] == [1, 5, 10, 100, 1000]


def test_smoke_is_small_local_and_in_a_directory_of_its_own():
    config = configure('--smoke')
    assert config.name == 'bp-sim-smoke' and config.executor.kind == 'local'
    assert config.limits.time == run.SMOKE_TIME and [r.name for r in config.requests] == ['k5']
    assert config.benchmarks[0].include == run.SMOKE_TASKS


def test_include_selects_among_the_listed_tasks():
    (benchmark,) = configure('--include', 'lolo/*', '--max-per-domain', '2').benchmarks
    assert benchmark.include == ['lolo/*'] and benchmark.max_per_domain == 2
    assert benchmark.manifest.endswith('tasks.yaml')


def test_report_only_reads_the_experiment_directory(tmp_path, monkeypatch):
    """The directory's own experiment file must survive: it says what was run."""
    (tmp_path / 'experiment.yaml').write_text('what was run')
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'runs' / 'index.jsonl').write_text(
        '{"request": "k5", "task": "planiverse/pddlgym_depot/p00"}\n')
    called = {}

    def main(options):
        called['dir'] = options[0]
        called['labels'] = yaml.safe_load(Path(options[options.index('--labels') + 1]).read_text())

    monkeypatch.setattr(run.plansets, 'main', main)
    run.main(['--report', '--dir', str(tmp_path)])
    assert called['dir'] == str(tmp_path)
    assert 'k5' in called['labels'] and 'k10' not in called['labels']   # only the requests it has
    assert called['labels']['pddlgym_depot'] == 'depot'
    assert (tmp_path / 'experiment.yaml').read_text() == 'what was run'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['experiment.yaml', 'runs']


def test_the_compared_and_labelled_variants_are_those_of_the_experiment():
    config = configure()
    variants = {variant.name for variant in config.variants}
    labels = yaml.safe_load((run.HERE / 'labels.yaml').read_text())
    comparisons = yaml.safe_load((run.HERE / 'analysis.yaml').read_text())['comparisons']
    for _, *pair in [*run.VERSUS, *(pair for pairs in comparisons.values() for pair in pairs)]:
        assert set(pair) <= variants
    assert {name.split(':')[-1] for name in labels} == variants | {r.name for r in config.requests}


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
    lock = json.loads((tmp_path / 'lock.json').read_text())
    lock['benchmarks']['planiverse']['rev'] = 'a later commit'
    (tmp_path / 'lock.json').write_text(json.dumps(lock))
    assert run.stale(experiment) == []          # new tasks and requests come with a new commit
    config.requests[0].quality_bound = 2.0
    assert run.stale(experiment) == [first]
