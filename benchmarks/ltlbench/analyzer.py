"""Collect result JSONs into analysis/results.csv + summary.txt + summary.json.

Correctness rules mirrored from aspbench:
- is_solved(row) := status == SOLVED — and report.py imports it from here, so the two
  outputs can never disagree on the denominator;
- a leftover .running marker with no result JSON becomes KILLED;
- a run listed in tasks.json with neither becomes MISSING;
so coverage is always computed over everything the sweep attempted.

k is an aggregation axis, not a column to average over. Every planner is summarised
per k as well as overall, and the head-to-head comparison is computed *within* a k:
5 behaviours out of 5 requested and 5 out of 1000 are different results, and pooling
them would let a planner that saturates early look identical to one that keeps finding
behaviours. The "overall" block sums across k for a coverage-at-a-glance figure; the
per-k block is the one to quote.
"""

import csv
import json
from collections import defaultdict

from .generator import Sandbox

STATUSES = ["SOLVED", "UNSOLVABLE", "TIMEOUT", "MEMOUT", "ERROR", "KILLED", "MISSING"]

CSV_COLUMNS = [
    "planner", "k", "track", "domain", "instance", "status",
    "k_requested", "plans_found", "k_satisfied", "behaviour_count",
    "simulator_calls", "simulator_calls_per_behaviour", "plans_per_1k_simulator_calls",
    "nodes_generated", "searches",
    "solve_seconds", "total_seconds", "peak_memory_mb",
    "time_limit", "memory_limit", "task_id",
]


def is_solved(row):
    return row["status"] == "SOLVED"


def load_rows(sandbox):
    """One flat dict per (planner, task, k) run listed in tasks.json."""
    sandbox = Sandbox(sandbox.root if isinstance(sandbox, Sandbox) else sandbox)
    manifest = json.loads(sandbox.tasks_json.read_text())
    rows = []
    for run in manifest["runs"]:
        tag = run["planner"]
        k = run["k"]
        task = run["task"]
        task_id = task["task-id"]
        result_path = sandbox.result_path(tag, task_id, k)
        row = {
            "planner": tag,
            "k": k,
            "track": task["track"],
            "domain": task["domain"],
            "instance": task["instance"],
            "task_id": task_id,
            "status": "MISSING",
            "k_requested": None, "plans_found": 0, "k_satisfied": False, "behaviour_count": 0,
            "simulator_calls": None, "simulator_calls_per_behaviour": None,
            "plans_per_1k_simulator_calls": None, "nodes_generated": None, "searches": None,
            "solve_seconds": None, "total_seconds": None, "peak_memory_mb": None,
            "time_limit": None, "memory_limit": None,
        }
        if result_path.exists():
            data = json.loads(result_path.read_text())
            metrics = data.get("metrics", {})
            timings = data.get("timings", {})
            limits = data.get("limits", {})
            row.update({
                "status": data.get("status", "ERROR"),
                "k_requested": data.get("planner", {}).get("k"),
                "plans_found": metrics.get("plans-found", 0),
                "k_satisfied": metrics.get("k-satisfied", False),
                "behaviour_count": metrics.get("behaviour-count", 0),
                "simulator_calls": metrics.get("simulator-calls"),
                "simulator_calls_per_behaviour": metrics.get("simulator-calls-per-behaviour"),
                "plans_per_1k_simulator_calls": metrics.get("plans-per-1k-simulator-calls"),
                "nodes_generated": metrics.get("nodes-generated"),
                "searches": metrics.get("searches"),
                "solve_seconds": timings.get("solve-seconds"),
                "total_seconds": timings.get("total-seconds"),
                "peak_memory_mb": metrics.get("peak-memory-mb"),
                "time_limit": limits.get("time-seconds"),
                "memory_limit": limits.get("memory-mb"),
            })
        elif sandbox.running_marker(tag, task_id, k).exists():
            row["status"] = "KILLED"
        rows.append(row)
    return rows


def _fmt(value, digits=1):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(headers)]
    def line(cells):
        return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))
    return "\n".join([line(headers), line(["-" * w for w in widths])] + [line(r) for r in rows])


def summarize(rows):
    """summary.json payload: coverage, diversity and effort per planner, per k and per
    track. Head-to-head is computed within a k — see the module docstring."""
    by_planner = defaultdict(list)
    for row in rows:
        by_planner[row["planner"]].append(row)
    k_values = sorted({row["k"] for row in rows})

    def aggregate(subset):
        solved = [r for r in subset if is_solved(r)]
        rates = [r["simulator_calls_per_behaviour"] for r in solved if r["simulator_calls_per_behaviour"]]
        plans_rates = [r["plans_per_1k_simulator_calls"] for r in solved if r["plans_per_1k_simulator_calls"]]
        # Runtime on solved tasks. This is the discriminating number for configurations
        # that make identical pruning decisions by construction (e.g. the trace-based
        # vs the DFA behaviour check): equal simulator calls, different seconds.
        times = sorted(r["solve_seconds"] for r in solved if r["solve_seconds"] is not None)
        return {
            "attempted": len(subset),
            "solved": len(solved),
            "k-satisfied": sum(1 for r in solved if r["k_satisfied"]),
            "behaviours-total": sum(r["behaviour_count"] for r in solved),
            "plans-total": sum(r["plans_found"] for r in solved),
            "mean-simulator-calls-per-behaviour": (sum(rates) / len(rates)) if rates else None,
            "mean-plans-per-1k-simulator-calls": (sum(plans_rates) / len(plans_rates)) if plans_rates else None,
            "mean-solve-seconds": (sum(times) / len(times)) if times else None,
            "median-solve-seconds": times[len(times) // 2] if times else None,
            "statuses": {status: sum(1 for r in subset if r["status"] == status) for status in STATUSES},
        }

    summary = {"k-values": k_values, "planners": {}, "head-to-head": {}}
    for tag, subset in sorted(by_planner.items()):
        entry = {"overall": aggregate(subset), "by-k": {}, "tracks": {}}
        for k in k_values:
            at_k = [r for r in subset if r["k"] == k]
            if at_k:
                entry["by-k"][str(k)] = aggregate(at_k)
        for track in sorted({r["track"] for r in subset}):
            entry["tracks"][track] = aggregate([r for r in subset if r["track"] == track])
        summary["planners"][tag] = entry

    # Head-to-head restricted to tasks every planner attempted, with unique solves —
    # computed separately at each k, since that is the only level at which the
    # behaviour counts are comparable.
    if len(by_planner) > 1:
        for k in k_values:
            at_k = {tag: [r for r in subset if r["k"] == k] for tag, subset in by_planner.items()}
            at_k = {tag: subset for tag, subset in at_k.items() if subset}
            if len(at_k) < 2:
                continue
            common = set.intersection(*(set(r["task_id"] for r in subset) for subset in at_k.values()))
            solved_by = {tag: {r["task_id"] for r in subset if is_solved(r) and r["task_id"] in common}
                         for tag, subset in at_k.items()}
            entry = {}
            for tag in sorted(at_k):
                others = set.union(*(s for other, s in solved_by.items() if other != tag))
                behaviours = sum(r["behaviour_count"] for r in at_k[tag]
                                 if is_solved(r) and r["task_id"] in common)
                entry[tag] = {
                    "common-attempted": len(common),
                    "solved": len(solved_by[tag]),
                    "unique-solved": len(solved_by[tag] - others),
                    "behaviours-on-common": behaviours,
                }
            summary["head-to-head"][str(k)] = entry
    return summary


_COVERAGE_HEADERS = ["planner", "k", "attempted", "solved", "k-sat", "behaviours", "plans",
                     "calls/behaviour", "plans/1k-calls", "mean-s"]


def _coverage_row(tag, k, entry):
    return [
        tag, k, entry["attempted"], entry["solved"], entry["k-satisfied"],
        entry["behaviours-total"], entry["plans-total"],
        _fmt(entry["mean-simulator-calls-per-behaviour"]),
        _fmt(entry["mean-plans-per-1k-simulator-calls"], 2),
        _fmt(entry["mean-solve-seconds"], 3),
    ]


def render_summary_text(summary):
    sections = []
    k_values = summary.get("k-values", [])

    # Per k first: it is the comparable table, and the pooled one below is a summary of
    # summaries that nothing should be quoted from without the k breakdown beside it.
    per_k_rows = []
    for k in k_values:
        for tag, entry in summary["planners"].items():
            at_k = entry.get("by-k", {}).get(str(k))
            if at_k:
                per_k_rows.append(_coverage_row(tag, k, at_k))
    if per_k_rows:
        sections.append("== Coverage & diversity, per k ==\n" + _table(_COVERAGE_HEADERS, per_k_rows))

    coverage_rows = [_coverage_row(tag, "all", entry["overall"])
                     for tag, entry in summary["planners"].items()]
    sections.append("== Coverage & diversity, summed over k ==\n" + _table(_COVERAGE_HEADERS, coverage_rows))

    status_rows = []
    for tag, entry in summary["planners"].items():
        statuses = entry["overall"]["statuses"]
        status_rows.append([tag] + [statuses.get(s, 0) for s in STATUSES])
    sections.append("== Status breakdown (summed over k) ==\n" + _table(["planner"] + STATUSES, status_rows))

    for k, per_planner in summary["head-to-head"].items():
        head_rows = [
            [tag, h["common-attempted"], h["solved"], h["unique-solved"], h["behaviours-on-common"]]
            for tag, h in per_planner.items()
        ]
        sections.append(f"== Head-to-head at k={k} (tasks every planner attempted) ==\n" + _table(
            ["planner", "common", "solved", "unique", "behaviours"], head_rows,
        ))
    return "\n\n".join(sections) + "\n"


def analyze(sandbox_root, per_domain=False):
    sandbox = Sandbox(sandbox_root)
    rows = load_rows(sandbox)
    sandbox.analysis_dir.mkdir(parents=True, exist_ok=True)

    with open(sandbox.analysis_dir / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in CSV_COLUMNS} for row in rows)

    summary = summarize(rows)
    (sandbox.analysis_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = render_summary_text(summary)
    if per_domain:
        by_domain = defaultdict(lambda: defaultdict(list))
        for row in rows:
            by_domain[(row["track"], row["domain"], row["k"])][row["planner"]].append(row)
        domain_rows = []
        for (track, domain, k), planners in sorted(by_domain.items(), key=lambda e: (e[0][2], e[0][0], e[0][1])):
            for tag, subset in sorted(planners.items()):
                solved = [r for r in subset if is_solved(r)]
                domain_rows.append([
                    f"{track}:{domain}", k, tag, len(subset), len(solved),
                    sum(r["behaviour_count"] for r in solved),
                ])
        text += "\n== Per-domain, per k ==\n" + _table(
            ["domain", "k", "planner", "attempted", "solved", "behaviours"], domain_rows) + "\n"
    (sandbox.analysis_dir / "summary.txt").write_text(text)
    return sandbox.analysis_dir
