#!/bin/bash

python3.11 -m venv venv
source venv/bin/activate
pip install tqdm
pip install flloat
pip install numpy
pip install pddlgym
pip install pylogics
# pip install git+https://github.com/ImparaAI/monte-carlo-tree-search.git

git apply patches/register_envs.patch

# clone pddl files.
git clone https://github.com/AI-Planning/classical-domains.git 

# List of domains to process
declare -a domains=("rovers" "satellite" "logistics98" "zenotravel")

# Source and destination base paths
src_base="$(pwd)/classical-domains/classical"
dest_base="$(pwd)/venv/lib/$(python -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')/site-packages/pddlgym/pddl"

# Loop through each domain and move + rename
for domain in "${domains[@]}"; do
    src_dir="${src_base}/${domain}"
    dest_dir="${dest_base}"

    # Move and rename domain.pddl file
    $(pwd)/paper_experiments/scripts/move_and_rename.sh "$src_dir" "$dest_dir"

    # Move the renamed domain file to the final destination
    mv "${dest_dir}/${domain}/${domain}.pddl" "${dest_dir}/"
done

rm -fr classical-domains

python3 $(pwd)/paper_experiments/generator.py --parition sturm-part --dump-dir $(pwd)/sandbox-dump --cmds-dir $(pwd)/sandbox-cmds --slurmdumpdir $(pwd)/sandbox-slurmdump --timelimit 00:30:00 --memorylimit 16GB --venv-dir $(pwd)/venv

pip install $(pwd)/behaviour_planning_simulators/.

deactivate
