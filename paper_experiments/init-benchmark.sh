#!/bin/bash
if [ $# -gt 0 ]; then
    slurmpartname=$1
else
    echo "Usage: $0 <slurmpartname>"
    exit 1
fi

python3.12 -m venv venv
source venv/bin/activate

# The planner plus PDDLGym.
pip install '.[pddlgym]'
# Planiverse supplies the simulator wrappers; --no-deps because its optional stack pins a
# scipy that will not build on Python 3.12.
pip install --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"
# Only the domain-specific dimensions in env_dependent_dims.py need numpy.
pip install numpy

python $(pwd)/paper_experiments/generate-benchmark-slurm-tasks.py --venv-dir $(pwd)/venv --sandbox-dir $(pwd)/sandbox-benchmark
sh $(pwd)/paper_experiments/split-slurm.sh $(pwd)/sandbox-benchmark/slurm-dumps $(pwd)/sandbox-benchmark/splitted-slurm-dumps simulators $slurmpartname

deactivate
