#!/bin/bash

python3.12 -m venv venv
source venv/bin/activate

python3 $(pwd)/paper_experiments/generator_podman.py --sandbox-dir $(pwd)/sandbox-dump --exp-dir $(pwd)/paper_experiments/exp-1

deactivate