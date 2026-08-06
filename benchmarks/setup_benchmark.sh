#!/usr/bin/env bash
#
# One-shot setup for an ltlbench sweep (the shape of ASPPlanners' setup_benchmark.sh;
# there are no benchmark repositories to clone here — a "domain" is a simulator, so the
# tracks are catalogs rather than checkouts):
#
#   1. ask for the planner configurations, the per-task limits and where to run,
#   2. build the runtime: a virtualenv, or an Apptainer image if you ask for one,
#   3. copy the chosen experiment into the work directory and write the limits into it,
#   4. generate one run command per (planner, task, k), the slurm arrays and run_local.sh.
#
# Every prompt has a matching flag, so the same script drives an interactive setup and a
# scripted one (--yes). Re-running is safe: an existing venv, image or experiment is
# reused, and --skip-existing means generated commands skip runs that already have a
# result, so a re-run resumes rather than restarts.
#
# Usage:
#   ./setup_benchmark.sh                          # interactive
#   ./setup_benchmark.sh --yes                    # all defaults, no prompts
#   ./setup_benchmark.sh --apptainer --yes        # build and run inside a container
#   ./setup_benchmark.sh --configurations ablation --tracks "builtin pddlgym" --yes
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------------------------------------------------------------- defaults --
WORK_DIR="${REPO_DIR}/benchmark-run"
VENV_DIR=""
EXP_DIR=""
CONFIGURATIONS="all-configurations"
TIME_LIMIT="00:30:00"
MEMORY_LIMIT="8GB"
TRACKS="builtin pddlgym planiverse"
MAX_INSTANCES="0"
K_VALUES="5 10 100 1000"
PARTITION=""
ACCOUNT=""
QOS=""
MAX_PARALLEL="50"
USE_APPTAINER=""            # empty = ask; "yes"/"no" once decided
APPTAINER_IMAGE=""
REBUILD_IMAGE="no"
APPTAINER_BINDS=()
SKIP_INSTALL="no"
ASSUME_YES="no"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
    cat <<'EOF'
One-shot setup for an ltlbench sweep.

Usage:
  ./setup_benchmark.sh                          # interactive
  ./setup_benchmark.sh --yes                    # all defaults, no prompts
  ./setup_benchmark.sh --apptainer --yes        # build and run inside a container

Options:
  --work-dir DIR           sandbox root: commands, results, logs   (default: <repo>/benchmark-run)
  --configurations NAME    a directory under exp-configurations/   (default: all-configurations)
                           shipped: all-configurations, default, ablation
  --exp-dir DIR            experiment copy to write and use  (default: <work-dir>/experiment)
  --venv DIR               virtualenv location               (default: <work-dir>/venv)
  --time-limit VALUE       per task, e.g. 00:30:00 or 30m
  --memory-limit VALUE     per task, e.g. 8GB
  --tracks "a b c"         subset of: builtin pddlgym planiverse (default: all three;
                           "--tracks builtin" is the dependency-free smoke track)
  --max-instances N        first N problems per domain, 0 for all (pddlgym has 1290
                           instances across 82 domains -- cap it for a trial sweep)
  --k-values "5 10 100"    the k sweep: every task is run once per value
  --partition NAME         slurm partition
  --account NAME           slurm account
  --qos NAME               slurm QOS
  --max-parallel N         cap on concurrently running array jobs
  --apptainer              run every task inside an Apptainer container
  --no-apptainer           run every task in a virtualenv (skips the prompt)
  --apptainer-image PATH   use (or build into) this .sif  (default: <work-dir>/ltlbench.sif)
  --rebuild-image          rebuild the image even if it exists
  --bind PATH[:DEST]       extra bind mount for the container (repeatable)
  --skip-install           do not create the venv or build the image
  -y, --yes                accept every default, never prompt
  -h, --help               this message
EOF
}

# ------------------------------------------------------------------- args ---
while [ $# -gt 0 ]; do
    case "$1" in
        --work-dir)         WORK_DIR="$2"; shift 2 ;;
        --configurations)   CONFIGURATIONS="$2"; shift 2 ;;
        --exp-dir)          EXP_DIR="$2"; shift 2 ;;
        --venv)             VENV_DIR="$2"; shift 2 ;;
        --time-limit)       TIME_LIMIT="$2"; shift 2 ;;
        --memory-limit)     MEMORY_LIMIT="$2"; shift 2 ;;
        --tracks)           TRACKS="$2"; shift 2 ;;
        --max-instances)    MAX_INSTANCES="$2"; shift 2 ;;
        --k-values)         K_VALUES="$2"; shift 2 ;;
        --partition)        PARTITION="$2"; shift 2 ;;
        --account)          ACCOUNT="$2"; shift 2 ;;
        --qos)              QOS="$2"; shift 2 ;;
        --max-parallel)     MAX_PARALLEL="$2"; shift 2 ;;
        --apptainer)        USE_APPTAINER="yes"; shift ;;
        --no-apptainer)     USE_APPTAINER="no"; shift ;;
        --apptainer-image)  APPTAINER_IMAGE="$2"; USE_APPTAINER="yes"; shift 2 ;;
        --rebuild-image)    REBUILD_IMAGE="yes"; USE_APPTAINER="yes"; shift ;;
        --bind)             APPTAINER_BINDS+=("$2"); shift 2 ;;
        --skip-install)     SKIP_INSTALL="yes"; shift ;;
        -y|--yes)           ASSUME_YES="yes"; shift ;;
        -h|--help)          usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# ---------------------------------------------------------------- helpers ---
say()  { printf '\033[1m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33m warning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[31m error:\033[0m %s\n' "$*" >&2; exit 1; }

# ask <prompt> <default> <variable-name>
#
# The locals are __-prefixed, and writing to a name this function shadows is a hard
# error rather than a silent one. Bash scoping is dynamic: a `local answer` here hides a
# caller's `answer`, so `printf -v answer` would assign to the local and the value would
# be gone the moment the function returns. ask_yes_no passes a variable through ask
# exactly that way, so this is the difference between the prompt working and the prompt
# always returning its default.
ask() {
    local __prompt="$1" __default="$2" __var="$3" __value=""
    case "$__var" in
        __prompt|__default|__var|__value)
            printf 'internal error: ask() would shadow the target variable %s\n' "$__var" >&2
            exit 70 ;;
    esac
    if [ "$ASSUME_YES" = "yes" ] || [ ! -t 0 ]; then
        __value="$__default"
    else
        read -r -p "$(printf '%s [%s]: ' "$__prompt" "$__default")" __value || __value=""
        __value="${__value:-$__default}"
    fi
    printf -v "$__var" '%s' "$__value"
}

ask_yes_no() {
    local __reply=""
    ask "$1 (yes/no)" "$2" __reply
    # tr rather than ${reply,,}: macOS still ships bash 3.2.
    case "$(printf '%s' "$__reply" | tr '[:upper:]' '[:lower:]')" in
        y|yes|true|1) printf -v "$3" '%s' 'yes' ;;
        *)            printf -v "$3" '%s' 'no' ;;
    esac
}

# Prints the container runtime to use, or nothing. Sites ship one or the other, and
# singularity still answers to the same build/exec verbs.
find_container_runtime() {
    local candidate
    for candidate in apptainer singularity; do
        if command -v "$candidate" >/dev/null 2>&1; then printf '%s' "$candidate"; return 0; fi
    done
    return 1
}

# --------------------------------------------------------------- prompting --
if [ "$ASSUME_YES" != "yes" ] && [ -t 0 ]; then
    echo
    echo "ltlbench benchmark setup -- press enter to accept a default."
    echo
fi

ask "Work directory (commands, results, logs)"  "$WORK_DIR"        WORK_DIR
ask "Planner configurations"                    "$CONFIGURATIONS"  CONFIGURATIONS
ask "Tracks (builtin pddlgym planiverse)"       "$TRACKS"          TRACKS
ask "Per-task time limit (HH:MM:SS or 30m)"     "$TIME_LIMIT"      TIME_LIMIT
ask "Per-task memory limit (e.g. 8GB)"          "$MEMORY_LIMIT"    MEMORY_LIMIT
ask "Instances per domain (0 = all)"            "$MAX_INSTANCES"   MAX_INSTANCES
ask "Plans per task, k (swept)"                 "$K_VALUES"        K_VALUES

# The container question. Asked before anything is installed, because the answer decides
# what "installed" means: an image built once and shipped to every node, or a virtualenv
# on a filesystem all the nodes can see.
if [ -z "$USE_APPTAINER" ]; then
    ask_yes_no "Build and run the sweep inside an Apptainer container?" "no" USE_APPTAINER
fi

# Say so here rather than after the remaining prompts: answering yes on a machine with
# no apptainer is a normal thing to do (build on the cluster, generate here), but
# finding out about it several questions later reads like the answer was ignored.
if [ "$USE_APPTAINER" = "yes" ] && ! find_container_runtime >/dev/null; then
    warn "neither apptainer nor singularity is on PATH."
    warn "  build the image on a machine that has one, then re-run here with"
    warn "  --apptainer-image /path/to/ltlbench.sif --skip-install"
    warn "  (or --no-apptainer to run the sweep in a virtualenv instead)"
    if [ "$SKIP_INSTALL" != "yes" ] && [ -z "$APPTAINER_IMAGE" ]; then
        ask_yes_no "Continue anyway (the build will fail)?" "no" CONTINUE_WITHOUT_RUNTIME
        [ "$CONTINUE_WITHOUT_RUNTIME" = "yes" ] || die "stopping before the prompts; nothing has been written"
    fi
fi

ask "Slurm partition (blank = site default)"    "$PARTITION"       PARTITION
ask "Slurm account (blank = site default)"      "$ACCOUNT"         ACCOUNT
ask "Slurm QOS (blank = site default)"          "$QOS"             QOS
ask "Max array jobs running at once"            "$MAX_PARALLEL"    MAX_PARALLEL

VENV_DIR="${VENV_DIR:-${WORK_DIR}/venv}"
EXP_DIR="${EXP_DIR:-${WORK_DIR}/experiment}"
TEMPLATE_DIR="${SCRIPT_DIR}/exp-configurations/${CONFIGURATIONS}"
[ -d "$TEMPLATE_DIR" ] || die "no such configuration set: ${TEMPLATE_DIR}
available: $(ls "${SCRIPT_DIR}/exp-configurations" | tr '\n' ' ')"

for track in $TRACKS; do
    case "$track" in
        builtin|pddlgym|planiverse) ;;
        *) die "unknown track '${track}' (expected: builtin, pddlgym, planiverse)" ;;
    esac
done

WANT_PDDLGYM="no"
case " $TRACKS " in *" pddlgym "*|*" planiverse "*) WANT_PDDLGYM="yes" ;; esac

if [ "$USE_APPTAINER" = "yes" ]; then
    APPTAINER_IMAGE="${APPTAINER_IMAGE:-${WORK_DIR}/ltlbench.sif}"
    ask "Apptainer image path" "$APPTAINER_IMAGE" APPTAINER_IMAGE
    if [ -f "$APPTAINER_IMAGE" ] && [ "$REBUILD_IMAGE" != "yes" ]; then
        ask_yes_no "Image exists; rebuild it?" "no" REBUILD_IMAGE
    fi
fi

echo
say "work dir       ${WORK_DIR}"
say "configurations ${CONFIGURATIONS}"
say "experiment     ${EXP_DIR}"
say "tracks         ${TRACKS}"
say "limits         ${TIME_LIMIT} / ${MEMORY_LIMIT} per task"
if [ "$USE_APPTAINER" = "yes" ]; then
    say "runtime        apptainer image ${APPTAINER_IMAGE}"
else
    say "runtime        virtualenv ${VENV_DIR}"
fi
echo

mkdir -p "$WORK_DIR"

# ------------------------------------------------------------- experiment --
# Set up before installing: the planner configurations are what the sweep is, and the
# template is copied rather than edited in place so the repository's shipped
# configurations stay pristine across runs.
if [ ! -f "${EXP_DIR}/exp-details.json" ]; then
    say "creating experiment at ${EXP_DIR} from ${CONFIGURATIONS}"
    mkdir -p "${EXP_DIR}/planners"
    cp "${TEMPLATE_DIR}/exp-details.json" "${EXP_DIR}/"
else
    say "reusing experiment at ${EXP_DIR}"
fi

# Copy in any configuration the experiment does not have yet, without touching the ones
# it does: a configuration added to the template after the experiment was first created
# would otherwise never reach it, while local edits to an existing one survive a re-run.
mkdir -p "${EXP_DIR}/planners"
for template in "${TEMPLATE_DIR}"/planners/*.json; do
    name="$(basename "$template")"
    if [ ! -f "${EXP_DIR}/planners/${name}" ]; then
        cp "$template" "${EXP_DIR}/planners/"
        say "added planner configuration ${name}"
    fi
done

# Every configuration in the directory is benchmarked. To leave one out, delete its
# file -- nothing here filters the set.
PLANNER_COUNT=$(find "${EXP_DIR}/planners" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')
[ "$PLANNER_COUNT" -gt 0 ] || die "no planner configuration in ${EXP_DIR}/planners"
say "planners (${PLANNER_COUNT}): $(ls "${EXP_DIR}/planners" | sed 's/\.json$//' | tr '\n' ' ')"

# A work directory created before k became a sweep has planner files carrying a scalar
# "k". Those files are reused, not overwritten, so without this the experiment would
# claim four k values and generate one. Strip the field here -- this is the script's own
# copy in the work directory, and exp-details.json is the authority on k either way.
if grep -l '"k"[[:space:]]*:' "${EXP_DIR}/planners/"*.json >/dev/null 2>&1; then
    say "updating planner configurations left over from before k was swept"
    for planner in "${EXP_DIR}/planners/"*.json; do
        "${PYTHON_BIN}" - "$planner" <<'PY'
import json, sys
from pathlib import Path

path = Path(sys.argv[1])
config = json.loads(path.read_text())
if "k" in config:
    removed = config.pop("k")
    path.write_text(json.dumps(config, indent=2) + "\n")
    print(f'  {path.name}: dropped "k": {removed} (k now comes from the experiment sweep)')
PY
    done
fi

# ----------------------------------------------------------------- install --
build_apptainer_image() {
    local runtime=""
    runtime="$(find_container_runtime)" \
        || die "neither apptainer nor singularity is on PATH; build the image elsewhere and
 re-run with --apptainer-image /path/to/ltlbench.sif --skip-install, or use --no-apptainer"

    if [ -f "$APPTAINER_IMAGE" ] && [ "$REBUILD_IMAGE" != "yes" ]; then
        say "reusing image ${APPTAINER_IMAGE}"
        return
    fi

    # %files paths resolve against the build's working directory, so stage exactly what
    # the image needs: pointing the definition at the repository would copy .git and any
    # previous benchmark-run/ into the image.
    local stage="${WORK_DIR}/apptainer-build"
    say "staging sources for the image at ${stage}"
    rm -rf "${stage}"
    mkdir -p "${stage}/src/benchmarks"
    cp -R "${REPO_DIR}/behaviour_planning_ltl" "${stage}/src/"
    cp -R "${REPO_DIR}/paper_experiments" "${stage}/src/"
    cp "${REPO_DIR}/pyproject.toml" "${REPO_DIR}/README.md" "${stage}/src/"
    # Named rather than `cp -R "${SCRIPT_DIR}"`: a work directory placed under
    # benchmarks/ would otherwise bake a whole sandbox of results into the image.
    cp -R "${SCRIPT_DIR}/ltlbench" "${SCRIPT_DIR}/exp-configurations" "${stage}/src/benchmarks/"
    cp "${SCRIPT_DIR}/pyproject.toml" "${SCRIPT_DIR}/README.md" "${stage}/src/benchmarks/"
    find "${stage}/src" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
    if [ "$WANT_PDDLGYM" = "yes" ]; then
        echo "pddlgym" > "${stage}/src/.ltlbench-extras"
        say "the image will also install pddlgym + planiverse (tracks: ${TRACKS})"
    fi
    cp "${SCRIPT_DIR}/apptainer/ltlbench.def" "${stage}/"

    mkdir -p "$(dirname "$APPTAINER_IMAGE")"
    say "building ${APPTAINER_IMAGE} with ${runtime} (this takes a few minutes)"
    # Unprivileged builds need --fakeroot on most clusters, but --fakeroot fails where
    # subuid ranges are not configured, so try the plain build first and fall back.
    if ! ( cd "$stage" && "$runtime" build "$APPTAINER_IMAGE" ltlbench.def ); then
        warn "plain build failed; retrying with --fakeroot"
        ( cd "$stage" && "$runtime" build --fakeroot "$APPTAINER_IMAGE" ltlbench.def ) \
            || die "could not build ${APPTAINER_IMAGE}; build it on a machine where you can, then re-run with --apptainer-image"
    fi
    say "built ${APPTAINER_IMAGE}"
}

if [ "$USE_APPTAINER" = "yes" ]; then
    if [ "$SKIP_INSTALL" = "yes" ]; then
        say "skipping the image build (--skip-install)"
        [ -f "$APPTAINER_IMAGE" ] || warn "no image at ${APPTAINER_IMAGE}; the sweep will fail"
    else
        build_apptainer_image
    fi
    # Generation is stdlib-only by design (only `ltlbench solve` imports the planning
    # stack), so the sweep is written by the host interpreter and only the compute nodes
    # need the image.
    command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "python interpreter not found: ${PYTHON_BIN}"
    # Any 3.9+ interpreter will do -- the harness is stdlib only outside `solve`, and
    # the planning stack lives in the image. 3.9 is the floor because the generator
    # merges dicts with `|`.
    "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' \
        || die "${PYTHON_BIN} is older than 3.9; set PYTHON_BIN to a newer interpreter"
    HOST_PYTHON="$PYTHON_BIN"
    ltlbench() { PYTHONPATH="${SCRIPT_DIR}" "$HOST_PYTHON" -m ltlbench.cli "$@"; }
else
    if [ "$SKIP_INSTALL" = "yes" ]; then
        say "skipping installation (--skip-install)"
        [ -x "${VENV_DIR}/bin/ltlbench" ] || warn "no ltlbench in ${VENV_DIR}; generation will fail"
    else
        command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "python interpreter not found: ${PYTHON_BIN}"
        if [ ! -d "$VENV_DIR" ]; then
            say "creating virtualenv at ${VENV_DIR}"
            "$PYTHON_BIN" -m venv "$VENV_DIR"
        else
            say "reusing virtualenv at ${VENV_DIR}"
        fi
        say "installing behaviour_planning_ltl and the benchmark harness"
        "${VENV_DIR}/bin/python" -m pip install --quiet --upgrade pip setuptools wheel
        "${VENV_DIR}/bin/python" -m pip install --quiet -e "${REPO_DIR}"
        "${VENV_DIR}/bin/python" -m pip install --quiet -e "${SCRIPT_DIR}"
        if [ "$WANT_PDDLGYM" = "yes" ]; then
            say "installing the pddlgym extra and the planiverse wrappers (tracks: ${TRACKS})"
            "${VENV_DIR}/bin/python" -m pip install --quiet -e "${REPO_DIR}[pddlgym]" \
                || warn "pddlgym install failed; the pddlgym track will record ERROR rows"
            # --no-deps is required: Planiverse's optional stack pins a scipy that will
            # not build on Python 3.12 (see the repository README).
            "${VENV_DIR}/bin/python" -m pip install --quiet --no-deps \
                "git+https://github.com/MFaisalZaki/Planiverse.git" \
                || warn "planiverse install failed; the pddlgym/planiverse tracks will record ERROR rows"
        fi
    fi
    HOST_PYTHON="${VENV_DIR}/bin/python"
    [ -x "${VENV_DIR}/bin/ltlbench" ] || die "ltlbench was not installed into ${VENV_DIR}"
    ltlbench() { "${VENV_DIR}/bin/ltlbench" "$@"; }
fi

# ------------------------------------------------------- experiment limits --
say "writing the limits into ${EXP_DIR}/exp-details.json"
LTLBENCH_TIME="$TIME_LIMIT" LTLBENCH_MEM="$MEMORY_LIMIT" LTLBENCH_TRACKS="$TRACKS" \
LTLBENCH_MAXINST="$MAX_INSTANCES" LTLBENCH_PARTITION="$PARTITION" \
LTLBENCH_ACCOUNT="$ACCOUNT" LTLBENCH_QOS="$QOS" LTLBENCH_PARALLEL="$MAX_PARALLEL" \
LTLBENCH_K="$K_VALUES" "$HOST_PYTHON" - "$EXP_DIR" <<'PY'
import json, os, sys
from pathlib import Path

exp_dir = Path(sys.argv[1])
path = exp_dir / 'exp-details.json'
details = json.loads(path.read_text())

cfgs = details.setdefault('cfgs', {})
cfgs['timelimit'] = os.environ['LTLBENCH_TIME']
cfgs['memorylimit'] = os.environ['LTLBENCH_MEM']
# k is the experiment's sweep: one statement here, and every planner configuration is
# run once per value. A configuration may still narrow it with its own "k-values".
k_values = [int(k) for k in os.environ['LTLBENCH_K'].replace(',', ' ').split()]
if not k_values:
    raise SystemExit('error: --k-values is empty; the sweep would run nothing')
cfgs['k-values'] = k_values
slurm = cfgs.setdefault('slurm', {})
slurm['partition'] = os.environ['LTLBENCH_PARTITION'] or None
slurm['account'] = os.environ['LTLBENCH_ACCOUNT'] or None
slurm['qos'] = os.environ['LTLBENCH_QOS'] or None
slurm['max-parallel-jobs'] = int(os.environ['LTLBENCH_PARALLEL'] or 0)

tasks = details.setdefault('tasks', {})
tasks['tracks'] = os.environ['LTLBENCH_TRACKS'].split()
tasks['max-instances-per-domain'] = int(os.environ['LTLBENCH_MAXINST'] or 0)
details['name'] = exp_dir.resolve().name

path.write_text(json.dumps(details, indent=4) + '\n')

print(f'  time={cfgs["timelimit"]} memory={cfgs["memorylimit"]} k={k_values} '
      f'tracks={tasks["tracks"]} instances/domain={tasks["max-instances-per-domain"]}')
PY

# --------------------------------------------------------------- generate --
GENERATE_ARGS=(generate --exp-dir "$EXP_DIR" --sandbox "$WORK_DIR" --skip-existing)
if [ "$USE_APPTAINER" = "yes" ]; then
    GENERATE_ARGS+=(--apptainer-image "$APPTAINER_IMAGE")
    for bind in ${APPTAINER_BINDS[@]+"${APPTAINER_BINDS[@]}"}; do
        GENERATE_ARGS+=(--apptainer-bind "$bind")
    done
else
    GENERATE_ARGS+=(--venv "$VENV_DIR")
fi

echo
say "generating run commands"
ltlbench "${GENERATE_ARGS[@]}"

if [ "$USE_APPTAINER" = "yes" ]; then
    COLLECT="PYTHONPATH=${SCRIPT_DIR} ${HOST_PYTHON} -m ltlbench.cli"
else
    COLLECT="${VENV_DIR}/bin/ltlbench"
fi

cat <<EOF

Next steps
  run it locally        bash ${WORK_DIR}/run_local.sh 8
  or submit the sweep   bash ${WORK_DIR}/slurm/submit_all.sh
  watch it              squeue -u \$USER -n ltlbench-'*'
  collect the results   ${COLLECT} analyze --sandbox ${WORK_DIR} --per-domain
                        ${COLLECT} report  --sandbox ${WORK_DIR}

  re-generate after editing the experiment (finished runs are skipped):
    ${COLLECT} generate --exp-dir ${EXP_DIR} --sandbox ${WORK_DIR} \\
$(if [ "$USE_APPTAINER" = "yes" ]; then echo "        --apptainer-image ${APPTAINER_IMAGE} --skip-existing"; else echo "        --venv ${VENV_DIR} --skip-existing"; fi)
EOF
