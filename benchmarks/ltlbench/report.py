"""Paper-ready outputs: report/results.txt, booktabs LaTeX tables, report.json.

Imports load_rows/is_solved from the analyzer so both stages agree on the denominator.
The diversity analogue of aspbench's IPC quality score: per (task, k), a planner scores
behaviour_count / best_behaviour_count (0 when unsolved); scores are summed per track.

Normalising within a (task, k) rather than a task is the whole point: the best
behaviour count on an instance grows with k, so a shared best would score every
planner's k=5 run against what some planner reached at k=1000 and collapse the small-k
comparison to noise.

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


def _best_by_task_and_k(rows):
    best = defaultdict(int)
    for row in rows:
        if is_solved(row):
            key = (row["task_id"], row["k"])
            best[key] = max(best[key], row["behaviour_count"])
    return best


def diversity_scores(rows):
    """Per planner and track: sum over (task, k) of behaviour_count / best at that (task, k)."""
    best = _best_by_task_and_k(rows)
    scores = defaultdict(lambda: defaultdict(float))
    for row in rows:
        top = best.get((row["task_id"], row["k"]), 0)
        if top and is_solved(row):
            scores[row["planner"]][row["track"]] += row["behaviour_count"] / top
    return {tag: dict(tracks) for tag, tracks in scores.items()}


def diversity_scores_by_k(rows):
    """The same score split by k — the comparable form. `diversity_scores` sums these
    over k, which is a coverage figure rather than a per-k comparison."""
    best = _best_by_task_and_k(rows)
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for row in rows:
        top = best.get((row["task_id"], row["k"]), 0)
        if top and is_solved(row):
            scores[row["planner"]][str(row["k"])][row["track"]] += row["behaviour_count"] / top
    return {tag: {k: dict(tracks) for k, tracks in by_k.items()} for tag, by_k in scores.items()}


def report(sandbox_root):
    sandbox = Sandbox(sandbox_root)
    rows = load_rows(sandbox)
    sandbox.report_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    scores = diversity_scores(rows)
    scores_by_k = diversity_scores_by_k(rows)
    k_values = summary.get("k-values", [])

    (sandbox.report_dir / "results.txt").write_text(
        render_summary_text(summary)
        + "\n== Diversity score per k (behaviours / best at that (task, k), summed per track) ==\n"
        + json.dumps(scores_by_k, indent=2)
        + "\n\n== Diversity score summed over k ==\n"
        + json.dumps(scores, indent=2)
        + "\n"
    )

    # The coverage table is per (planner, k): pooling k would average a saturated k=5
    # run with a k=1000 one that spent the whole budget, which no column survives.
    coverage_rows = []
    for k in k_values:
        for tag, entry in summary["planners"].items():
            at_k = entry.get("by-k", {}).get(str(k))
            if not at_k:
                continue
            coverage_rows.append([
                tag, k, at_k["attempted"], at_k["solved"], at_k["behaviours-total"],
                at_k["plans-total"],
                "-" if at_k["mean-simulator-calls-per-behaviour"] is None
                else f"{at_k['mean-simulator-calls-per-behaviour']:.1f}",
                "-" if at_k["mean-solve-seconds"] is None
                else f"{at_k['mean-solve-seconds']:.3f}",
            ])
    (sandbox.report_dir / "coverage.tex").write_text(_booktabs(
        ["Planner", "$k$", "Attempted", "Solved", "Behaviours", "Plans", "Calls/behaviour", "Mean s"],
        coverage_rows, "Coverage and diversity per planner and k", "tab:ltlbench-coverage",
    ))

    tracks = sorted({track for by_k in scores_by_k.values()
                     for at_k in by_k.values() for track in at_k})
    score_rows = []
    for k in k_values:
        for tag in sorted(summary["planners"]):
            at_k = scores_by_k.get(tag, {}).get(str(k), {})
            score_rows.append([tag, k] + [f"{at_k.get(t, 0.0):.2f}" for t in tracks])
    (sandbox.report_dir / "diversity-score.tex").write_text(_booktabs(
        ["Planner", "$k$"] + tracks, score_rows, "Diversity score per track and k",
        "tab:ltlbench-diversity",
    ))

    (sandbox.report_dir / "report.json").write_text(json.dumps({
        "summary": summary,
        "diversity-scores": scores,
        "diversity-scores-by-k": scores_by_k,
    }, indent=2) + "\n")
    return sandbox.report_dir
