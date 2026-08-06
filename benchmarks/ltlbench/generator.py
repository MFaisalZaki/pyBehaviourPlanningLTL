"""Sweep generation: the sandbox layout, one command per (planner, task), slurm job
arrays, and a local runner.

A *run* is a (planner, task, k) triple: k is swept, not fixed, so the same pair appears
once per requested plan count and k is part of every on-disk path.

Sandbox layout (the single source of truth for paths — analyzer/report go through it):

    sandbox/
    ├── tasks.json                          {"summary": ..., "runs": [...]}  — the attempted denominator
    ├── cmds/<planner-tag>-k<K>.txt         one shell command per line
    ├── cmds/generated_cmds.sh              all of them
    ├── slurm/ltlbench-<tag>-k<K>[.N].sbatch  one job array per (planner, k)
    ├── slurm/submit_all.sh
    ├── slurm/logs/
    ├── run_local.sh
    ├── results/<planner-tag>/k<K>/<slug>.json  (+ <slug>.running markers)
    ├── errors/<tag>__k<K>__<slug>.log
    └── analysis/ , report/

One job array per (planner, k), not one job per run: tens of thousands of runs are slow
to submit individually and hostile to rate-limited schedulers. Splitting on k as well as
planner keeps the arrays small and makes the expensive end of the sweep separately
cancellable — k=1000 is where the budget goes, and scancel on its array leaves the k=5
results standing. Each array index runs its own line of cmds/<tag>-k<K>.txt via sed -n.

A command reaches `ltlbench` one of two ways (`_launcher_prefix`): by sourcing a
virtualenv, or by running inside an Apptainer image. Only the prefix differs — the
sbatch arrays, run_local.sh and the result layout are identical either way, so a sweep
can be moved between the two without regenerating anything downstream.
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

    def results_dir(self, planner_tag, k):
        return self.root / "results" / planner_tag / f"k{k}"

    def result_path(self, planner_tag, task_id, k):
        return self.results_dir(planner_tag, k) / f"{slug_of(task_id)}.json"

    def running_marker(self, planner_tag, task_id, k):
        return self.results_dir(planner_tag, k) / f"{slug_of(task_id)}.running"

    def create(self):
        for path in (self.cmds_dir, self.slurm_dir / "logs", self.errors_dir, self.analysis_dir, self.report_dir):
            path.mkdir(parents=True, exist_ok=True)


def _launcher_prefix(sandbox, experiment, venv=None, apptainer_image=None, apptainer_binds=()):
    """What has to happen before `ltlbench` is on PATH on the compute node.

    The image wins when both are given: inside the container the host virtualenv is not
    on the filesystem, so sourcing it would fail. Every path the run touches — the
    sandbox it writes into, the experiment it reads the planner config from — is bound
    in at its host path, so the commands, the result files and the analyzer all keep
    talking about the same paths whether or not a container is involved.
    """
    if apptainer_image:
        binds = [str(Path(sandbox.root).resolve()), str(Path(experiment.path).resolve())]
        binds += [str(Path(b).resolve()) if ":" not in str(b) else str(b) for b in apptainer_binds]
        parts = ["apptainer", "exec", "--cleanenv"]
        for bind in dict.fromkeys(binds):  # ordered, de-duplicated
            parts += ["--bind", bind]
        parts.append(str(Path(apptainer_image).resolve()))
        return " ".join(shlex.quote(part) for part in parts) + " "
    if venv:
        return f". {shlex.quote(str(Path(venv) / 'bin' / 'activate'))} && "
    return ""


def solve_command(experiment, planner, task, k, sandbox, launcher="", skip_existing=False):
    parts = []
    if launcher:
        parts.append(launcher.rstrip())
    parts.append("ltlbench solve")
    parts.append(f"--planner-cfg {shlex.quote(planner.path)}")
    parts.append(f"--task-id {shlex.quote(task.task_id)}")
    parts.append(f"--k {k}")
    parts.append(f"--results-dir {shlex.quote(str(sandbox.results_dir(planner.tag, k)))}")
    parts.append(f"--errors-dir {shlex.quote(str(sandbox.errors_dir))}")
    parts.append(f"--time-limit {experiment.time_limit}")
    parts.append(f"--memory-limit {experiment.memory_limit}")
    if skip_existing:
        parts.append("--skip-existing")
    return " ".join(parts)


def generate(experiment, tasks, sandbox, venv=None, skip_existing=False,
             apptainer_image=None, apptainer_binds=()):
    sandbox.create()
    launcher = _launcher_prefix(sandbox, experiment, venv, apptainer_image, apptainer_binds)
    runs = []
    commands_by_group = {}  # (planner tag, k) -> command lines
    for planner in experiment.planners:
        for k in planner.runs_k(experiment.k_values):
            sandbox.results_dir(planner.tag, k).mkdir(parents=True, exist_ok=True)
            lines = []
            for task in tasks:
                if not planner.runs_track(task.track):
                    continue
                runs.append({"planner": planner.tag, "k": k, "task": to_json(task)})
                lines.append(solve_command(experiment, planner, task, k, sandbox, launcher, skip_existing))
            commands_by_group[(planner.tag, k)] = lines
            (sandbox.cmds_dir / f"{planner.tag}-k{k}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else "")
            )

    # Ordered by k, then planner: run_local.sh walks this file top to bottom, so the
    # cheap end of the sweep lands first and a run interrupted halfway still has every
    # planner at the small k rather than half the planners at all of them.
    all_lines = [line for group in sorted(commands_by_group, key=lambda g: (g[1], g[0]))
                 for line in commands_by_group[group]]
    (sandbox.cmds_dir / "generated_cmds.sh").write_text("\n".join(["#!/usr/bin/env bash"] + all_lines) + "\n")

    from .tasks import summarize

    sandbox.tasks_json.write_text(json.dumps({
        "summary": summarize(tasks) | {"runs": len(runs), "k-values": experiment.k_values},
        # Provenance: which experiment produced these runs and how the commands reach
        # the planner. A sweep is otherwise indistinguishable from one run in a venv.
        "experiment": {"name": experiment.name, "path": str(Path(experiment.path).resolve())},
        "launcher": {
            "kind": "apptainer" if apptainer_image else ("venv" if venv else "path"),
            "apptainer-image": str(Path(apptainer_image).resolve()) if apptainer_image else None,
            "venv": str(Path(venv).resolve()) if venv else None,
        },
        "runs": runs,
    }, indent=2) + "\n")

    _write_slurm_arrays(experiment, commands_by_group, sandbox)
    _write_local_runner(sandbox)
    return runs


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


def _write_slurm_arrays(experiment, commands_by_group, sandbox):
    slurm = experiment.slurm or {}
    max_array = int(slurm.get("max-array-size", 1000))
    throttle = int(slurm.get("max-parallel-jobs", 50))
    scripts = []
    # Submitted smallest k first: the cheap arrays clear the queue while the expensive
    # ones are still running, and a sweep cut short has every planner at the small k.
    for (tag, k) in sorted(commands_by_group, key=lambda g: (g[1], g[0])):
        lines = commands_by_group[(tag, k)]
        if not lines:
            continue
        group = f"{tag}-k{k}"
        cmd_file = sandbox.cmds_dir / f"{group}.txt"
        chunks = [(start, min(start + max_array, len(lines))) for start in range(0, len(lines), max_array)]
        for index, (start, end) in enumerate(chunks):
            suffix = f".{index}" if len(chunks) > 1 else ""
            array_spec = f"0-{end - start - 1}%{throttle}"
            script_path = sandbox.slurm_dir / f"ltlbench-{group}{suffix}.sbatch"
            log_prefix = sandbox.slurm_dir / "logs" / f"{group}{suffix}"
            body = "\n".join([
                "#!/usr/bin/env bash",
                *_slurm_directives(experiment, group, array_spec, log_prefix),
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
