"""Paper-ready outputs: report/results.txt, booktabs LaTeX tables, report.json.

Imports load_rows/is_solved from the analyzer so both stages agree on the denominator.
The diversity analogue of aspbench's IPC quality score: per task, a planner scores
behaviour_count / best_behaviour_count (0 when unsolved); scores are summed per track.
aspbench's matplotlib figures are not ported — the tables carry the paper's numbers;
plotting can read report.json.
"""

import json
from collections import defaultdict

from .analyzer import is_solved, load_rows, render_summary_text, summarize
from .generator import Sandbox


def _booktabs(headers, rows, caption, label):
    lines = [
        "% " + caption,
        "\\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        "\\toprule",
        " & ".join(str(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(str(c) for c in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"% \\label{{{label}}}"]
    return "\n".join(lines) + "\n"


def diversity_scores(rows):
    """Per planner and track: sum over tasks of behaviour_count / best_behaviour_count."""
    best = defaultdict(int)
    for row in rows:
        if is_solved(row):
            best[row["task_id"]] = max(best[row["task_id"]], row["behaviour_count"])
    scores = defaultdict(lambda: defaultdict(float))
    for row in rows:
        top = best.get(row["task_id"], 0)
        if top and is_solved(row):
            scores[row["planner"]][row["track"]] += row["behaviour_count"] / top
    return {tag: dict(tracks) for tag, tracks in scores.items()}


def report(sandbox_root):
    sandbox = Sandbox(sandbox_root)
    rows = load_rows(sandbox)
    sandbox.report_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    scores = diversity_scores(rows)

    (sandbox.report_dir / "results.txt").write_text(
        render_summary_text(summary)
        + "\n== Diversity score (behaviours / best-known, summed per track) ==\n"
        + json.dumps(scores, indent=2)
        + "\n"
    )

    coverage_rows = []
    for tag, entry in summary["planners"].items():
        overall = entry["overall"]
        coverage_rows.append([
            tag, overall["attempted"], overall["solved"], overall["behaviours-total"],
            overall["plans-total"],
            "-" if overall["mean-simulator-calls-per-behaviour"] is None
            else f"{overall['mean-simulator-calls-per-behaviour']:.1f}",
            "-" if overall["mean-solve-seconds"] is None
            else f"{overall['mean-solve-seconds']:.3f}",
        ])
    (sandbox.report_dir / "coverage.tex").write_text(_booktabs(
        ["Planner", "Attempted", "Solved", "Behaviours", "Plans", "Calls/behaviour", "Mean s"],
        coverage_rows, "Coverage and diversity per planner", "tab:ltlbench-coverage",
    ))

    score_rows = []
    tracks = sorted({track for tracks in scores.values() for track in tracks})
    for tag in sorted(summary["planners"]):
        score_rows.append([tag] + [f"{scores.get(tag, {}).get(t, 0.0):.2f}" for t in tracks])
    (sandbox.report_dir / "diversity-score.tex").write_text(_booktabs(
        ["Planner"] + tracks, score_rows, "Diversity score per track", "tab:ltlbench-diversity",
    ))

    (sandbox.report_dir / "report.json").write_text(json.dumps({
        "summary": summary,
        "diversity-scores": scores,
    }, indent=2) + "\n")
    return sandbox.report_dir
