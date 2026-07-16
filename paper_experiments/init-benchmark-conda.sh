#!/bin/bash
if [ $# -gt 0 ]; then
    slurmpartname=$1
else
    echo "Usage: $0 <slurmpartname>"
    exit 1
fi

condaenvname=behaviour_planning_ltl

conda remove -n $condaenvname --all -y
conda create -n $condaenvname python=3.12 -y
conda init
source ~/.bash_profile
conda activate $condaenvname

conda install anaconda::tk

# The planner plus PDDLGym.
python -m pip install '.[pddlgym]'
# Planiverse supplies the simulator wrappers; --no-deps because its optional stack pins a
# scipy that will not build on Python 3.12.
python -m pip install --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"
# Only the domain-specific dimensions in env_dependent_dims.py need numpy.
python -m pip install numpy

python $(pwd)/paper_experiments/generate-benchmark-slurm-tasks.py --use-conda --conda-name $condaenvname --sandbox-dir $(pwd)/sandbox-benchmark
sh $(pwd)/paper_experiments/split-slurm.sh $(pwd)/sandbox-benchmark/slurm-dumps $(pwd)/sandbox-benchmark/splitted-slurm-dumps simulators $slurmpartname

conda deactivate