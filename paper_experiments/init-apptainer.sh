#!/bin/bash

rm behaviour_planning_ltl.sif
apptainer build behaviour_planning_ltl.sif Singularity.def

python3.12 -m venv venv
source venv/bin/activate
pip install pddlgym

python3 $(pwd)/paper_experiments/generator_apptainer.py --sandbox-dir $(pwd)/sandbox-dump --exp-dir $(pwd)/paper_experiments/exp-1

deactivate