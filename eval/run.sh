#!/usr/bin/env bash
# Runs the evaluation of the simulator behaviour planners with up-lab.
#
#   eval/run.sh --smoke                    three small tasks on this machine
#   eval/run.sh --partition compute        the whole evaluation, prepared for
#                                          Slurm; prints the command that submits
#   eval/run.sh --help                     every option
#
# setup.sh installs up-lab first, when it is not there or its pinned commit has changed.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$here/setup.sh" --install-only
export PATH="$here/.uv/bin:$PATH"              # up-lab builds the environments with uv
exec "$here/.venv/bin/python" "$here/run.py" "$@"
