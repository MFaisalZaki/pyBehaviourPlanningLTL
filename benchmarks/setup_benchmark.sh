#!/usr/bin/env bash
#
# One-shot setup for a pyBehaviourPlanningLTL benchmark sweep:
#
#   1. ask for the per-task time and memory limits (and a few other knobs),
#   2. create a virtualenv and install the library + this harness into it,
#   3. write the experiment configuration with those limits,
#   4. generate one run command per (planner, task) and the slurm job arrays.
#
# Every prompt has a matching flag, so the same script drives an interactive
# setup and a scripted one (--yes). Re-running it is safe: an existing venv or
# experiment is reused, and existing planner configurations are never overwritten.
#
# Usage:
#   ./setup_benchmark.sh                      # interactive
#   ./setup_benchmark.sh --yes                # all defaults, no prompts
#   ./setup_benchmark.sh --time-limit 30m --memory-limit 8GB --max-instances 5 --yes
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------------------------------------------------------------- defaults --
WORK_DIR="${REPO_DIR}/benchmark-run"
VENV_DIR=""
SANDBOX_DIR=""
EXP_DIR=""
TIME_LIMIT="00:30:00"
MEMORY_LIMIT="8GB"
MAX_INSTANCES="5"
ENVS=""
PARTITION=""
ACCOUNT=""
MAX_PARALLEL="50"
SKIP_INSTALL="no"
ASSUME_YES="no"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

usage() {
    sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    cat <<'EOF'
Flags:
  --work-dir DIR        everything below lands here (default: ../benchmark-run)
  --time-limit T        per-task time limit (30m, 1800, 00:30:00)
  --memory-limit M      per-task memory limit (8GB, 8192)
  --max-instances N     cap per environment (0: no cap)
  --envs "A B"          PDDLGym environments (default: the paper set)
  --partition P         slurm partition
  --account A           slurm account
  --max-parallel N      job-array throttle (%N)
  --skip-install        reuse the existing virtualenv as-is
  --yes                 accept every default without prompting
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --time-limit) TIME_LIMIT="$2"; shift 2 ;;
        --memory-limit) MEMORY_LIMIT="$2"; shift 2 ;;
        --max-instances) MAX_INSTANCES="$2"; shift 2 ;;
        --envs) ENVS="$2"; shift 2 ;;
        --partition) PARTITION="$2"; shift 2 ;;
        --account) ACCOUNT="$2"; shift 2 ;;
        --max-parallel) MAX_PARALLEL="$2"; shift 2 ;;
        --skip-install) SKIP_INSTALL="yes"; shift ;;
        --yes|-y) ASSUME_YES="yes"; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "unknown flag: $1" >&2; usage; exit 2 ;;
    esac
done

ask() { # ask VAR "prompt" default
    local var="$1" prompt="$2" default="$3" answer
    if [[ "${ASSUME_YES}" == "yes" ]]; then
        printf -v "${var}" '%s' "${default}"
        return
    fi
    read -r -p "${prompt} [${default}]: " answer || true
    printf -v "${var}" '%s' "${answer:-${default}}"
}

ask TIME_LIMIT "Per-task time limit" "${TIME_LIMIT}"
ask MEMORY_LIMIT "Per-task memory limit" "${MEMORY_LIMIT}"
ask MAX_INSTANCES "Max instances per environment (0 = all)" "${MAX_INSTANCES}"
ask PARTITION "Slurm partition (empty = cluster default)" "${PARTITION}"

VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"
SANDBOX_DIR="${SANDBOX_DIR:-${WORK_DIR}/sandbox}"
EXP_DIR="${EXP_DIR:-${WORK_DIR}/experiment}"
mkdir -p "${WORK_DIR}"

# ------------------------------------------------------------------- venv --
if [[ "${SKIP_INSTALL}" != "yes" ]]; then
    if [[ ! -d "${VENV_DIR}" ]]; then
        echo ">> creating virtualenv ${VENV_DIR}"
        "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    fi
    # shellcheck disable=SC1091
    . "${VENV_DIR}/bin/activate"
    pip install --quiet --upgrade pip
    echo ">> installing behaviour_planning_ltl (with the pddlgym extra) + ltlbench"
    pip install --quiet -e "${REPO_DIR}[pddlgym]" -e "${SCRIPT_DIR}"
    # Planiverse's optional stack pins a scipy that will not build on 3.12; --no-deps
    # keeps the wrappers the PDDLGym environments need. The git URL is load-bearing:
    # PyPI's "planiverse" is an unrelated name-squatted package (see the repo README).
    pip install --quiet --no-deps "git+https://github.com/MFaisalZaki/Planiverse.git" || \
        echo "note: planiverse install failed; PDDLGym tasks need it -- install manually" >&2
else
    # shellcheck disable=SC1091
    . "${VENV_DIR}/bin/activate"
fi

# ------------------------------------------------------------- experiment --
echo ">> writing experiment ${EXP_DIR}"
ltlbench init --exp-dir "${EXP_DIR}" --time-limit "${TIME_LIMIT}" --memory-limit "${MEMORY_LIMIT}"

python - "$EXP_DIR" "$MAX_INSTANCES" "$PARTITION" "$ACCOUNT" "$MAX_PARALLEL" <<'PY'
import json, sys
exp_dir, max_instances, partition, account, max_parallel = sys.argv[1:6]
path = f'{exp_dir}/exp-details.json'
with open(path) as handle:
    details = json.load(handle)
details['tasks']['max-instances-per-env'] = int(max_instances)
details['cfgs']['slurm']['partition'] = partition or None
details['cfgs']['slurm']['account'] = account or None
details['cfgs']['slurm']['max-parallel-jobs'] = int(max_parallel)
with open(path, 'w') as handle:
    json.dump(details, handle, indent=4)
    handle.write('\n')
PY

# ---------------------------------------------------------------- generate --
GENERATE_ARGS=(--exp-dir "${EXP_DIR}" --sandbox-dir "${SANDBOX_DIR}" --venv-dir "${VENV_DIR}" --pddlgym)
if [[ -n "${ENVS}" ]]; then
    # shellcheck disable=SC2086
    GENERATE_ARGS+=(--envs ${ENVS})
fi
echo ">> generating commands and job arrays in ${SANDBOX_DIR}"
ltlbench generate "${GENERATE_ARGS[@]}"

cat <<EOF

Done. Start the sweep with:

    bash ${SANDBOX_DIR}/slurm/submit_all.sh       # slurm
    bash ${SANDBOX_DIR}/run_local.sh 8            # or locally

then collect the results with:

    ltlbench analyze --sandbox-dir ${SANDBOX_DIR} --per-env
EOF
