#!/usr/bin/env bash
# Clones and prepares everything the evaluation needs, up to the point of submitting jobs.
#
#   eval/setup.sh --partition compute      everything, prepared for Slurm; prints the
#                                          command that submits
#   eval/setup.sh --install-only           only up-lab and the simulators (what run.sh calls)
#
# Any other option is one of run.py's: see eval/run.sh --help. Run it on a login node: it
# needs git and the network, which the jobs do not. It can be repeated; what is there is kept.
#
#   eval/.uv       uv, when it is not on PATH (up-lab builds the environments with it, and
#                  it downloads Python 3.13 where there is none)
#   eval/.uplab    a clone of up-lab, UPLAB_URL at UPLAB_REV (by default the commit pinned
#                  below); UPLAB_DIR names a checkout of your own to use instead
#   eval/.venv     up-lab, and Planiverse, PDDLGym and NASim at the commits pinned in experiment.yaml, which
#                  the validate stage builds the problems with
#
# The planner's own environment is built by up-lab, from experiment.yaml, inside the
# experiment directory.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="$here/.venv"
url="${UPLAB_URL:-https://github.com/MFaisalZaki/uplab.git}"
rev="${UPLAB_REV:-4b4b672791ca1293fde6986a04ff09a4c7e24261}"   # the commit the ASP evaluation pins: uplab-plansets

install_only=false
if [ "${1:-}" = "--install-only" ]; then install_only=true; shift; fi

command -v git >/dev/null || { echo "git is needed and not on PATH" >&2; exit 1; }

export PATH="$here/.uv/bin:$PATH"
if ! command -v uv >/dev/null; then
    command -v python3 >/dev/null || { echo "uv is not on PATH, and there is no python3 to install it with" >&2; exit 1; }
    python3 -m venv "$here/.uv"
    "$here/.uv/bin/python" -m pip install --quiet --disable-pip-version-check uv
    echo "uv installed in $here/.uv"
fi

if [ -n "${UPLAB_DIR:-}" ]; then
    uplab="$UPLAB_DIR"                         # a checkout of your own, used as it is
    installed="$uplab"
else
    uplab="$here/.uplab"
    if [ ! -d "$uplab" ]; then git clone --quiet "$url" "$uplab"; fi
    if [ "$(git -C "$uplab" rev-parse HEAD)" != "$(git -C "$uplab" rev-parse --verify --quiet "$rev^{commit}" || true)" ]; then
        git -C "$uplab" fetch --quiet origin
        git -C "$uplab" checkout --quiet "$rev"
    fi
    installed="$(git -C "$uplab" rev-parse HEAD)"
fi

# The pins are said once, in experiment.yaml, so that validation replays the plans on the
# simulator they were found on.
pin() { sed -n "s/^ *- *\"\($1 @ [^\"]*\)\".*/\1/p" "$here/experiment.yaml"; }
planiverse="$(pin planiverse)"
pddlgym="$(pin pddlgym)"
nasim="$(pin nasim)"
if [ -z "$planiverse" ] || [ -z "$pddlgym" ] || [ -z "$nasim" ]; then
    echo "$here/experiment.yaml does not pin planiverse, pddlgym and nasim" >&2; exit 1
fi

if [ ! -x "$venv/bin/uplab" ] || [ "$(cat "$venv/.installed" 2>/dev/null)" != "$installed $planiverse $pddlgym $nasim" ]; then
    python="$(uv python find --system 3.13 2>/dev/null || true)"
    if [ -z "$python" ]; then
        uv python install 3.13
        python="$(uv python find --system 3.13)"
    fi
    "$uplab/setup.sh" --python "$python" --venv "$venv" >/dev/null
    # Without its dependencies, which cover every simulator it wraps; the games need these two.
    uv pip install --quiet --python "$venv/bin/python" --no-deps "$planiverse" numpy pillow
    uv pip install --quiet --python "$venv/bin/python" --override "$here/planiverse-overrides.txt" \
        "$pddlgym" "$nasim"
    echo "$installed $planiverse $pddlgym $nasim" > "$venv/.installed"
    echo "up-lab installed in $venv from $uplab, with $planiverse, $pddlgym and $nasim"
fi

if $install_only; then exit 0; fi
exec "$venv/bin/python" "$here/run.py" "$@"
