#!/usr/bin/env bash
#
# One-shot setup for an ltlbench sweep (the shape of ASPPlanners' setup_benchmark.sh,
# trimmed: there are no benchmark repositories to clone — tracks are simulator
# catalogs):
#
#   1. create a virtualenv and install behaviour_planning_ltl + this harness into it,
#   2. write the experiment configuration with the limits you pick,
#   3. generate one run command per (planner, task) and the slurm job arrays.
#
# Every prompt has a matching flag, so the same script drives an interactive setup and
# a scripted one (--yes). Re-running is safe: an existing venv or experiment is reused.
#
# Usage:
#   ./setup_benchmark.sh                      # interactive
#   ./setup_benchmark.sh --yes                # all defaults
#   ./setup_benchmark.sh --time-limit 30m --memory-limit 8GB --tracks "builtin pddlgym" --yes
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

WORK_DIR="${REPO_DIR}/benchmark-run"
VENV_DIR=""
EXP_DIR="${SCRIPT_DIR}/exp-configurations/default"
TIME_LIMIT="00:30:00"
MEMORY_LIMIT="8GB"
TRACKS="builtin"
WITH_PDDLGYM="no"
SKIP_INSTALL="no"
ASSUME_YES="no"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() { grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --venv) VENV_DIR="$2"; shift 2 ;;
        --exp-dir) EXP_DIR="$2"; shift 2 ;;
        --time-limit) TIME_LIMIT="$2"; shift 2 ;;
        --memory-limit) MEMORY_LIMIT="$2"; shift 2 ;;
        --tracks) TRACKS="$2"; shift 2 ;;
        --with-pddlgym) WITH_PDDLGYM="yes"; shift ;;
        --skip-install) SKIP_INSTALL="yes"; shift ;;
        --yes) ASSUME_YES="yes"; shift ;;
        -h|--help) usage ;;
        *) echo "unknown flag: $1" >&2; exit 2 ;;
    esac
done

ask() { # ask <prompt> <default-var-name>
    local prompt="$1" var="$2" current answer
    current="${!var}"
    if [[ "$ASSUME_YES" == "yes" ]]; then return; fi
    read -r -p "${prompt} [${current}]: " answer || true
    if [[ -n "${answer}" ]]; then printf -v "$var" '%s' "$answer"; fi
}

ask "Working directory (sandbox)" WORK_DIR
ask "Per-task time limit" TIME_LIMIT
ask "Per-task memory limit" MEMORY_LIMIT
ask "Tracks (space-separated: builtin pddlgym planiverse)" TRACKS

VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"
mkdir -p "${WORK_DIR}"

if [[ "$SKIP_INSTALL" != "yes" ]]; then
    if [[ ! -d "${VENV_DIR}" ]]; then "${PYTHON_BIN}" -m venv "${VENV_DIR}"; fi
    # shellcheck disable=SC1091
    . "${VENV_DIR}/bin/activate"
    pip install --quiet --upgrade pip
    pip install --quiet -e "${REPO_DIR}"
    pip install --quiet -e "${SCRIPT_DIR}"
    if [[ "$WITH_PDDLGYM" == "yes" || "$TRACKS" == *pddlgym* ]]; then
        pip install --quiet -e "${REPO_DIR}[pddlgym]" || echo "WARNING: pddlgym install failed; the pddlgym track will record ERROR rows" >&2
        echo "NOTE: the pddlgym/planiverse tracks also need planiverse (install with --no-deps; see the repository README)." >&2
    fi
else
    # shellcheck disable=SC1091
    . "${VENV_DIR}/bin/activate"
fi

if [[ ! -f "${EXP_DIR}/exp-details.json" ]]; then
    ltlbench init --exp-dir "${EXP_DIR}"
fi

# Patch the experiment with the chosen limits and tracks (stdlib python, no jq).
python - "$EXP_DIR" "$TIME_LIMIT" "$MEMORY_LIMIT" "$TRACKS" <<'PY'
import json, sys
from pathlib import Path
exp_dir, time_limit, memory_limit, tracks = sys.argv[1:5]
path = Path(exp_dir) / "exp-details.json"
details = json.loads(path.read_text())
details["cfgs"]["timelimit"] = time_limit
details["cfgs"]["memorylimit"] = memory_limit
details["tasks"]["tracks"] = tracks.split()
path.write_text(json.dumps(details, indent=2) + "\n")
print(f"experiment: {path} (tracks={tracks}, time={time_limit}, mem={memory_limit})")
PY

ltlbench generate --exp-dir "${EXP_DIR}" --sandbox "${WORK_DIR}" --venv "${VENV_DIR}" --skip-existing

cat <<EOF

Next steps:
  local:   ${WORK_DIR}/run_local.sh 4
  slurm:   ${WORK_DIR}/slurm/submit_all.sh
  collect: ltlbench analyze --sandbox ${WORK_DIR} --per-domain
           ltlbench report  --sandbox ${WORK_DIR}
EOF
