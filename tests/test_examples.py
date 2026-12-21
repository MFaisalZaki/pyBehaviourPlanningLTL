import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / 'examples'


@pytest.mark.parametrize('name', ['custom_simulator.py', 'quickstart.py'])
def test_example_runs(name, capsys):
    if name == 'quickstart.py':
        pytest.importorskip('planiverse.environments')
    runpy.run_path(str(EXAMPLES / name), run_name='__main__')
    assert 'plans' in capsys.readouterr().out
