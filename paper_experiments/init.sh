#!/bin/bash

python3.11 -m venv venv
source venv/bin/activate
pip install tqdm
pip install flloat
pip install numpy
pip install pddlgym
pip install pylogics

pip install .

python3 $(pwd)/paper_experiments/generator.py --venv-dir $(pwd)/venv --sandbox-dir $(pwd)/sandbox-dump --exp-dir $(pwd)/paper_experiments/exp-1
./paper_experiments/split-slurm.sh $(pwd)/sandbox-dump-default/cmds $(pwd)/sandbox-dump-default/splitted-cmds simulators

deactivate
