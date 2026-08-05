#!/bin/bash
# Set up an ltlbench sweep from scratch: virtualenv, installs, an experiment
# with the limits you give, and the generated job arrays. The aspbench
# counterpart provisions benchmark repositories too; here the suites are
# built in, so this stays short.
#
#   ./setup_benchmark.sh [--time-limit 30m] [--memory-limit 8GB]
#                        [--suites "toy pddlgym"] [--partition NAME] [--yes]
set -euo pipefail

cd "$(dirname "$0")"

TIME_LIMIT="00:30:00"
MEMORY_LIMIT="8GB"
SUITES="toy pddlgym"
PARTITION=""
ASSUME_YES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --time-limit)   TIME_LIMIT="$2"; shift 2 ;;
        --memory-limit) MEMORY_LIMIT="$2"; shift 2 ;;
        --suites)       SUITES="$2"; shift 2 ;;
        --partition)    PARTITION="$2"; shift 2 ;;
        --yes)          ASSUME_YES=1; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ $ASSUME_YES -eq 0 ]]; then
    read -r -p "time limit  [$TIME_LIMIT]: " reply;  TIME_LIMIT="${reply:-$TIME_LIMIT}"
    read -r -p "memory limit [$MEMORY_LIMIT]: " reply; MEMORY_LIMIT="${reply:-$MEMORY_LIMIT}"
    read -r -p "suites      [$SUITES]: " reply;      SUITES="${reply:-$SUITES}"
fi

PYTHON="${PYTHON:-python3.12}"
command -v "$PYTHON" >/dev/null || PYTHON=python3

echo "== virtualenv =="
[[ -d venv ]] || "$PYTHON" -m venv venv
./venv/bin/pip install --quiet --upgrade pip
./venv/bin/pip install --quiet -e ..            # behaviour_planning_ltl
./venv/bin/pip install --quiet -e .             # ltlbench
if [[ " $SUITES " == *" pddlgym "* ]]; then
    echo "== pddlgym suite dependencies (see ../README.md if this fails) =="
    ./venv/bin/pip install --quiet pillow
    ./venv/bin/pip install --quiet --no-deps pddlgym
    ./venv/bin/pip install --quiet gym imageio matplotlib networkx scikit-image
    ./venv/bin/pip install --quiet --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git"
fi

echo "== experiment =="
./venv/bin/ltlbench init --exp-dir experiment \
    --time-limit "$TIME_LIMIT" --memory-limit "$MEMORY_LIMIT"
if [[ -n "$PARTITION" ]]; then
    ./venv/bin/python - "$PARTITION" <<'EOF'
import json, sys
with open('experiment/exp-details.json') as handle:
    details = json.load(handle)
details['cfgs']['slurm']['partition'] = sys.argv[1]
with open('experiment/exp-details.json', 'w') as handle:
    json.dump(details, handle, indent=4)
    handle.write('\n')
EOF
fi

echo "== job arrays =="
# shellcheck disable=SC2086
./venv/bin/ltlbench generate --exp-dir experiment --sandbox-dir sandbox \
    --venv-dir venv --suites $SUITES

echo
echo "Start the sweep with:  bash sandbox/slurm/submit_all.sh"
echo "          or locally:  bash sandbox/run_local.sh 8"
