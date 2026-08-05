"""Paper-ready tables: text plus booktabs LaTeX, ready to ``\\input``.

Tables only — they run on stdlib. (aspbench's figure stack was not ported;
``results.csv`` holds everything a plotting script needs.)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Sequence

from .analyzer import _summary_dict, is_covered, load_rows


def report(args) -> int:
    sandbox = os.path.abspath(os.path.expanduser(args.sandbox_dir))
    results_dir = args.results_dir or os.path.join(sandbox, 'results')
    out_dir = args.output_dir or os.path.join(sandbox, 'report')
    os.makedirs(out_dir, exist_ok=True)

    rows = load_rows(sandbox, results_dir)
    if not rows:
        print(f'No results under {results_dir}; run the sweep first.')
        return 1

    summary = _summary_dict(rows)
    with open(os.path.join(out_dir, 'report.json'), 'w') as handle:
        json.dump(summary, handle, indent=2)
        handle.write('\n')

    coverage_tex = _coverage_table(summary)
    diversity_tex = _diversity_table(rows, summary)
    for name, text in (('coverage.tex', coverage_tex), ('diversity.tex', diversity_tex)):
        with open(os.path.join(out_dir, name), 'w') as handle:
            handle.write(text)

    print(coverage_tex)
    print(diversity_tex)
    print(f'Wrote report.json, coverage.tex and diversity.tex to {out_dir}')
    return 0


def _escape(text: str) -> str:
    return str(text).replace('_', r'\_')


def _coverage_table(summary: Dict[str, Any]) -> str:
    lines = [
        r'\begin{tabular}{lrrr}',
        r'\toprule',
        r'planner & attempted & covered & coverage \\',
        r'\midrule',
    ]
    for tag, stats in summary.items():
        share = (f"{100.0 * stats['covered'] / stats['attempted']:.1f}\\%"
                 if stats['attempted'] else '-')
        lines.append(f"{_escape(tag)} & {stats['attempted']} & {stats['covered']} & {share} \\\\")
    lines.extend([r'\bottomrule', r'\end{tabular}', ''])
    return '\n'.join(lines)


def _diversity_table(rows: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    lines = [
        r'\begin{tabular}{lrrrr}',
        r'\toprule',
        r'planner & plans & behaviours & beh./task & calls/beh. \\',
        r'\midrule',
    ]
    for tag, stats in summary.items():
        lines.append(
            f"{_escape(tag)} & {stats['plans']} & {stats['behaviours']} & "
            f"{_fmt(stats['mean-behaviours-per-covered-task'])} & "
            f"{_fmt(stats['mean-simulator-calls-per-behaviour'])} \\\\")
    lines.extend([r'\bottomrule', r'\end{tabular}', ''])
    return '\n'.join(lines)


def _fmt(value) -> str:
    return '-' if value is None else f'{value:g}'
