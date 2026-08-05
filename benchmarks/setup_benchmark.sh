#!/bin/bash
# One-command benchmark setup for ltlbench (the aspbench pattern):
# creates a virtualenv, installs the planner and this harness into it, writes an
# experiment with the limits you give, and generates the slurm job arrays. Ends
# by printing the sbatch command that starts the sweep.
#
#   ./setup_benchmark.sh                                   # interactive
#   ./setup_benchmark.sh --time-limit 30m --memory-limit 8GB \
#                        --tracks "pddlgym toy" --max-instances 3 \
#                        --partition compute --yes         # scripted
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$here")"

time_limit=""
memory_limit=""
tracks=""
max_instances=""
partition=""
assume_yes=0
venv_dir="$here/venv"
exp_dir="$here/experiment"
sandbox_dir="$here/sandbox"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --time-limit)     time_limit="$2"; shift 2 ;;
        --memory-limit)   memory_limit="$2"; shift 2 ;;
        --tracks)         tracks="$2"; shift 2 ;;
        --max-instances)  max_instances="$2"; shift 2 ;;
        --partition)      partition="$2"; shift 2 ;;
        --venv-dir)       venv_dir="$2"; shift 2 ;;
        --exp-dir)        exp_dir="$2"; shift 2 ;;
        --sandbox-dir)    sandbox_dir="$2"; shift 2 ;;
        --yes|-y)         assume_yes=1; shift ;;
        -h|--help)        grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

ask() {  # ask <prompt> <default> -> answer
    local prompt="$1" default="$2" answer
    if [[ $assume_yes -eq 1 ]]; then echo "$default"; return; fi
    read -r -p "$prompt [$default]: " answer
    echo "${answer:-$default}"
}

time_limit="${time_limit:-$(ask 'Per-task time limit' '30m')}"
memory_limit="${memory_limit:-$(ask 'Per-task memory limit' '8GB')}"
tracks="${tracks:-$(ask 'Tracks to sweep (toy pddlgym planiverse)' 'pddlgym toy')}"
max_instances="${max_instances:-$(ask 'Max instances per environment (0 = all)' '0')}"

echo "== virtualenv: $venv_dir"
if [[ ! -d "$venv_dir" ]]; then
    python3.12 -m venv "$venv_dir" 2>/dev/null || python3 -m venv "$venv_dir"
fi
# shellcheck disable=SC1091
source "$venv_dir/bin/activate"
pip install --quiet --upgrade pip

echo "== installing the planner (editable) and the harness"
pip install --quiet -e "$repo_root"
pip install --quiet -e "$here"
if [[ " $tracks " == *" pddlgym "* || " $tracks " == *" planiverse "* ]]; then
    echo "== installing the pddlgym extra + Planiverse wrappers (--no-deps; see README)"
    pip install --quiet -e "$repo_root[pddlgym]" || echo "   (pddlgym install failed; the pddlgym track will report UNSUPPORTED)"
    pip install --quiet --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git" \
        || echo "   (Planiverse install failed; the pddlgym/planiverse tracks will report UNSUPPORTED)"
fi

echo "== experiment: $exp_dir"
ltlbench init --exp-dir "$exp_dir" --time-limit "$time_limit" --memory-limit "$memory_limit"
if [[ -n "$partition" ]]; then
    python - "$exp_dir/exp-details.json" "$partition" <<'PY'
import json, sys
path, partition = sys.argv[1], sys.argv[2]
with open(path) as handle:
    details = json.load(handle)
details.setdefault('cfgs', {}).setdefault('slurm', {})['partition'] = partition
with open(path, 'w') as handle:
    json.dump(details, handle, indent=4)
    handle.write('\n')
PY
fi

echo "== generating the sweep: $sandbox_dir"
# shellcheck disable=SC2086
ltlbench generate --exp-dir "$exp_dir" --sandbox-dir "$sandbox_dir" \
    --venv-dir "$venv_dir" --tracks $tracks --max-instances-per-domain "$max_instances"

echo
echo "Start the sweep with:"
echo "  bash $sandbox_dir/slurm/submit_all.sh      # on the cluster"
echo "  bash $sandbox_dir/run_local.sh 8           # or locally, 8 at a time"
echo "Then collect the results with:"
echo "  ltlbench analyze --sandbox-dir $sandbox_dir --per-domain"
