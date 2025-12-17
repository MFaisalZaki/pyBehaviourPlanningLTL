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
python -m pip install tqdm
python -m pip install flloat
python -m pip install numpy
python -m pip install pddlgym
python -m pip install pylogics
python -m pip install .

python $(pwd)/paper_experiments/generate-benchmark-slurm-tasks.py --use-conda --conda-name $condaenvname --sandbox-dir $(pwd)/sandbox-benchmark
sh $(pwd)/paper_experiments/split-slurm.sh $(pwd)/sandbox-benchmark/slurm-dumps $(pwd)/sandbox-benchmark/splitted-slurm-dumps simulators $slurmpartname

conda deactivate