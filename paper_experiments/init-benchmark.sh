#!/bin/bash
if [ $# -gt 0 ]; then
    slurmpartname=$1
else
    echo "Usage: $0 <slurmpartname>"
    exit 1
fi

python3.12 -m venv venv
source venv/bin/activate
pip install tqdm
pip install flloat
pip install numpy
pip install pddlgym
pip install pylogics

pip install .

python $(pwd)/paper_experiments/generate-benchmark-slurm-tasks-apptainer.py --venv-dir $(pwd)/venv --sandbox-dir $(pwd)/sandbox-dump
sh $(pwd)/paper_experiments/split-slurm.sh $(pwd)/sandbox-benchmark/slurm-dumps $(pwd)/sandbox-benchmark/splitted-slurm-dumps simulators $slurmpartname

deactivate
