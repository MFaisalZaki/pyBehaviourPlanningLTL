#!/bin/bash
if [ $# -gt 0 ]; then
    slurmpartname=$1
else
    echo "Usage: $0 <slurmpartname>"
    exit 1
fi

sifimagename=behaviour_planning_ltl.sif

rm $sifimagename
apptainer build $sifimagename Singularity.def

python3.12 -m venv venv
source venv/bin/activate
pip install pddlgym

python $(pwd)/paper_experiments/generate-benchmark-slurm-tasks-apptainer.py --sandbox-dir $(pwd)/sandbox-dump --apptainer-sifs $(pwd)/$sifimagename
sh $(pwd)/paper_experiments/split-slurm.sh $(pwd)/sandbox-benchmark/slurm-dumps $(pwd)/sandbox-benchmark/splitted-slurm-dumps simulators $slurmpartname
deactivate