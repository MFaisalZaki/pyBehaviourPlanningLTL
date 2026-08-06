"""Sweep generation: the sandbox layout, one command per (planner, task), slurm job
arrays, and a local runner.

Sandbox layout (the single source of truth for paths — analyzer/report go through it):

    sandbox/
    ├── tasks.json                       {"summary": ..., "pairs": [...]}  — the attempted denominator
    ├── cmds/<planner-tag>.txt           one shell command per line
    ├── cmds/generated_cmds.sh           all of them
    ├── slurm/ltlbench-<tag>[.N].sbatch  one job array per planner
    ├── slurm/submit_all.sh
    ├── slurm/logs/
    ├── run_local.sh
    ├── results/<planner-tag>/<slug>.json  (+ <slug>.running markers)
    ├── errors/<tag>__<slug>.log
    └── analysis/ , report/

One job array per planner (not one job per pair): tens of thousands of pairs are slow
to submit individually and hostile to rate-limited schedulers, and one scancel kills a
planner's sweep. Each array index runs its own line of cmds/<tag>.txt via sed -n.
"""

import json
import re
import shlex
import stat
from pathlib import Path

from .tasks import to_json


def slug_of(task_id):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", task_id)


class Sandbox:
    def __init__(self, root):
        self.root = Path(root)

    @property
    def tasks_json(self):
        return self.root / "tasks.json"

    @property
    def cmds_dir(self):
        return self.root / "cmds"

    @property
    def slurm_dir(self):
        return self.root / "slurm"

    @property
    def errors_dir(self):
        return self.root / "errors"

    @property
    def analysis_dir(self):
        return self.root / "analysis"

    @property
    def report_dir(self):
        return self.root / "report"

    def results_dir(self, planner_tag):
        return self.root / "results" / planner_tag

    def result_path(self, planner_tag, task_id):
        return self.results_dir(planner_tag) / f"{slug_of(task_id)}.json"

    def running_marker(self, planner_tag, task_id):
        return self.results_dir(planner_tag) / f"{slug_of(task_id)}.running"

    def create(self):
        for path in (self.cmds_dir, self.slurm_dir / "logs", self.errors_dir, self.analysis_dir, self.report_dir):
            path.mkdir(parents=True, exist_ok=True)


def solve_command(experiment, planner, task, sandbox, venv=None, skip_existing=False):
    parts = []
    if venv:
        parts.append(f". {shlex.quote(str(Path(venv) / 'bin' / 'activate'))} &&")
    parts.append("ltlbench solve")
    parts.append(f"--planner-cfg {shlex.quote(planner.path)}")
    parts.append(f"--task-id {shlex.quote(task.task_id)}")
    parts.append(f"--results-dir {shlex.quote(str(sandbox.results_dir(planner.tag)))}")
    parts.append(f"--errors-dir {shlex.quote(str(sandbox.errors_dir))}")
    parts.append(f"--time-limit {experiment.time_limit}")
    parts.append(f"--memory-limit {experiment.memory_limit}")
    if skip_existing:
        parts.append("--skip-existing")
    return " ".join(parts)


def generate(experiment, tasks, sandbox, venv=None, skip_existing=False):
    sandbox.create()
    pairs = []
    commands_by_planner = {}
    for planner in experiment.planners:
        sandbox.results_dir(planner.tag).mkdir(parents=True, exist_ok=True)
        lines = []
        for task in tasks:
            if not planner.runs_track(task.track):
                continue
            pairs.append({"planner": planner.tag, "task": to_json(task)})
            lines.append(solve_command(experiment, planner, task, sandbox, venv, skip_existing))
        commands_by_planner[planner.tag] = lines
        (sandbox.cmds_dir / f"{planner.tag}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    all_lines = [line for lines in commands_by_planner.values() for line in lines]
    (sandbox.cmds_dir / "generated_cmds.sh").write_text("\n".join(["#!/usr/bin/env bash"] + all_lines) + "\n")

    from .tasks import summarize

    sandbox.tasks_json.write_text(json.dumps({
        "summary": summarize(tasks) | {"pairs": len(pairs)},
        "pairs": pairs,
    }, indent=2) + "\n")

    _write_slurm_arrays(experiment, commands_by_planner, sandbox)
    _write_local_runner(sandbox)
    return pairs


def _slurm_directives(experiment, tag, array_spec, log_prefix):
    slurm = experiment.slurm or {}
    time_budget = experiment.time_limit + experiment.slurm_time_headroom
    memory_budget = experiment.memory_limit + experiment.slurm_memory_headroom
    lines = [
        f"#SBATCH --job-name=ltlbench-{tag}",
        f"#SBATCH --output={log_prefix}-%A_%a.out",
        f"#SBATCH --error={log_prefix}-%A_%a.err",
        f"#SBATCH --cpus-per-task={slurm.get('cpus-per-task', 1)}",
        f"#SBATCH --mem={memory_budget}M",
        f"#SBATCH --time={time_budget // 3600:02d}:{time_budget % 3600 // 60:02d}:{time_budget % 60:02d}",
        f"#SBATCH --array={array_spec}",
    ]
    for key in ("partition", "account", "qos"):
        if slurm.get(key):
            lines.append(f"#SBATCH --{key}={slurm[key]}")
    lines.extend(slurm.get("extra-directives", []))
    return lines


def _write_slurm_arrays(experiment, commands_by_planner, sandbox):
    slurm = experiment.slurm or {}
    max_array = int(slurm.get("max-array-size", 1000))
    throttle = int(slurm.get("max-parallel-jobs", 50))
    scripts = []
    for tag, lines in commands_by_planner.items():
        if not lines:
            continue
        cmd_file = sandbox.cmds_dir / f"{tag}.txt"
        chunks = [(start, min(start + max_array, len(lines))) for start in range(0, len(lines), max_array)]
        for index, (start, end) in enumerate(chunks):
            suffix = f".{index}" if len(chunks) > 1 else ""
            array_spec = f"0-{end - start - 1}%{throttle}"
            script_path = sandbox.slurm_dir / f"ltlbench-{tag}{suffix}.sbatch"
            log_prefix = sandbox.slurm_dir / "logs" / f"{tag}{suffix}"
            body = "\n".join([
                "#!/usr/bin/env bash",
                *_slurm_directives(experiment, tag, array_spec, log_prefix),
                "",
                f"OFFSET={start}",
                'LINE=$((SLURM_ARRAY_TASK_ID + OFFSET + 1))',
                f'CMD=$(sed -n "${{LINE}}p" {shlex.quote(str(cmd_file))})',
                'echo "$CMD"',
                'eval "$CMD"',
                "exit 0  # a recorded TIMEOUT/ERROR is a successful measurement",
            ])
            script_path.write_text(body + "\n")
            scripts.append(script_path)
    submit = sandbox.slurm_dir / "submit_all.sh"
    submit.write_text("\n".join(["#!/usr/bin/env bash", "set -e"] + [f"sbatch {shlex.quote(str(s))}" for s in scripts]) + "\n")
    submit.chmod(submit.stat().st_mode | stat.S_IXUSR)


def _write_local_runner(sandbox):
    script = sandbox.root / "run_local.sh"
    script.write_text(f"""#!/usr/bin/env bash
# Run the whole sweep locally: ./run_local.sh [parallel-jobs]
set -u
JOBS=${{1:-1}}
CMDS={shlex.quote(str(sandbox.cmds_dir / 'generated_cmds.sh'))}
if command -v parallel >/dev/null 2>&1; then
    grep -v '^#' "$CMDS" | parallel -j "$JOBS"
else
    # xargs -I caps replacements at 255 bytes, so throttle by hand instead.
    while IFS= read -r line; do
        [ -z "$line" ] && continue
        case "$line" in '#'*) continue ;; esac
        while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 0.2; done
        bash -c "$line" &
    done < "$CMDS"
    wait
fi
""")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
