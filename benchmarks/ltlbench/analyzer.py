"""Aggregate result JSONs into results.csv and a coverage-and-diversity report.

Stdlib-only, like every stage but solve. Coverage counts tasks with at least one plan;
MISSING is counted against tasks.json (never a quietly smaller denominator), and a
leftover ``.running`` marker becomes KILLED — the job died before it could report.

Alongside coverage this reports the numbers the search work is measured by:
BehaviourDiversityCount, simulator calls per behaviour found, and plans found per
simulator-call budget (so "more diverse" can be read against "at what cost", and a
planner that steers into behaviourally novel but plan-free regions shows up as fewer
plans per budget, not as a diversity win).
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .runner import BUDGET_FRACTIONS

STATUS_ORDER = ['SOLVED', 'NO_PLANS', 'TIMEOUT', 'MEMOUT', 'ERROR', 'KILLED', 'MISSING']

CSV_COLUMNS = [
    'planner', 'suite', 'env', 'index', 'status',
    'plans-found', 'behaviour-diversity-count', 'behaviours-forbidden',
    'simulator-calls', 'simulator-calls-per-behaviour',
    'solve-seconds', 'total-seconds', 'max-rss-mb',
]


def analyze(args) -> int:
    sandbox = os.path.abspath(args.sandbox_dir)
    results_dir = os.path.abspath(args.results_dir or os.path.join(sandbox, 'results'))
    output_dir = os.path.abspath(args.output_dir or os.path.join(sandbox, 'analysis'))
    os.makedirs(output_dir, exist_ok=True)

    tasks = _load_tasks(sandbox)
    rows, budget_curves = _collect_rows(results_dir, tasks)
    if not rows:
        raise SystemExit(f'no results under {results_dir}')

    csv_path = os.path.join(output_dir, 'results.csv')
    with open(csv_path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = _summarize(rows, budget_curves)
    with open(os.path.join(output_dir, 'summary.json'), 'w') as handle:
        json.dump(summary, handle, indent=2)
        handle.write('\n')

    text = _render(summary, per_env=_per_env(rows) if getattr(args, 'per_env', False) else None)
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as handle:
        handle.write(text)
    print(text, end='')
    print(f'\nwrote {csv_path}, summary.txt, summary.json')
    return 0


def _load_tasks(sandbox: str) -> List[Dict[str, Any]]:
    path = os.path.join(sandbox, 'tasks.json')
    if not os.path.isfile(path):
        return []
    with open(path) as handle:
        return json.load(handle)


def _collect_rows(results_dir: str, tasks: List[Dict[str, Any]]):
    rows: List[Dict[str, Any]] = []
    budget_curves: Dict[str, List[List[int]]] = defaultdict(list)
    expected = {
        (t['suite'], t['env'], int(t['index'])): f"{t['suite']}__{t['env']}__{t['index']}"
        for t in tasks
    }

    for tag in sorted(os.listdir(results_dir)) if os.path.isdir(results_dir) else []:
        planner_dir = os.path.join(results_dir, tag)
        if not os.path.isdir(planner_dir):
            continue
        seen = set()
        for name in sorted(os.listdir(planner_dir)):
            path = os.path.join(planner_dir, name)
            if name.endswith('.running'):
                # The marker outlived the job: the scheduler killed it mid-run.
                slug = name[: -len('.running')]
                if os.path.exists(os.path.join(planner_dir, f'{slug}.json')):
                    continue  # it finished after all; the result file wins
                with open(path) as handle:
                    marker = json.load(handle)
                task = marker.get('task', {})
                rows.append(_row(tag, task, 'KILLED', {}, {}))
                seen.add((task.get('suite'), task.get('env'), task.get('index')))
                continue
            if not name.endswith('.json'):
                continue
            with open(path) as handle:
                result = json.load(handle)
            task = result.get('task', {})
            metrics = result.get('metrics', {}) or {}
            rows.append(_row(tag, task, result.get('status', 'ERROR'), metrics,
                             result.get('timings', {}) or {},
                             result.get('run', {}) or {}))
            seen.add((task.get('suite'), task.get('env'), task.get('index')))
            curve = (metrics.get('plans-per-budget') or {}).get('plans')
            if curve:
                budget_curves[tag].append(curve)

        for key in expected:
            if key not in seen:
                suite, env, index = key
                rows.append(_row(tag, {'suite': suite, 'env': env, 'index': index},
                                 'MISSING', {}, {}))
    return rows, budget_curves


def _row(tag: str, task: Dict[str, Any], status: str,
         metrics: Dict[str, Any], timings: Dict[str, Any],
         run: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        'planner': tag,
        'suite': task.get('suite', ''),
        'env': task.get('env', ''),
        'index': task.get('index', ''),
        'status': status,
        'plans-found': metrics.get('plans-found', 0),
        'behaviour-diversity-count': metrics.get('behaviour-diversity-count', 0),
        'behaviours-forbidden': metrics.get('behaviours-forbidden', 0),
        'simulator-calls': metrics.get('simulator-calls', ''),
        'simulator-calls-per-behaviour': metrics.get('simulator-calls-per-behaviour', ''),
        'solve-seconds': round(timings['solve-seconds'], 3) if 'solve-seconds' in timings else '',
        'total-seconds': round(timings['total-seconds'], 3) if 'total-seconds' in timings else '',
        'max-rss-mb': (run or {}).get('max-rss-mb', ''),
    }


def _summarize(rows: List[Dict[str, Any]], budget_curves) -> Dict[str, Any]:
    planners: Dict[str, Any] = {}
    for tag in sorted({row['planner'] for row in rows}):
        mine = [row for row in rows if row['planner'] == tag]
        statuses = defaultdict(int)
        for row in mine:
            statuses[row['status']] += 1
        solved = [row for row in mine if row['status'] == 'SOLVED']
        calls = [row['simulator-calls-per-behaviour'] for row in solved
                 if isinstance(row['simulator-calls-per-behaviour'], (int, float))]
        curves = budget_curves.get(tag, [])
        mean_curve = (
            [round(sum(values) / len(values), 2) for values in zip(*curves)] if curves else []
        )
        planners[tag] = {
            'attempted': len(mine),
            'statuses': dict(statuses),
            'coverage': len(solved),
            'coverage-ratio': round(len(solved) / len(mine), 4) if mine else 0.0,
            'plans-found': sum(row['plans-found'] for row in mine),
            'behaviour-diversity-total': sum(row['behaviour-diversity-count'] for row in mine),
            'mean-simulator-calls-per-behaviour': (
                round(sum(calls) / len(calls), 2) if calls else None
            ),
            'mean-plans-per-budget': {
                'fractions': list(BUDGET_FRACTIONS),
                'plans': mean_curve,
            },
        }
    return {'planners': planners}


def _per_env(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    table: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row['status'] == 'SOLVED':
            table[f"{row['suite']}/{row['env']}"][row['planner']] += 1
    return {env: dict(counts) for env, counts in sorted(table.items())}


def _render(summary: Dict[str, Any], per_env=None) -> str:
    lines = []
    planners = summary['planners']
    lines.append(f'{"planner":<20}{"attempted":>10}{"solved":>8}{"plans":>7}'
                 f'{"divers.":>9}{"calls/beh":>11}')
    lines.append('-' * 65)
    for tag, stats in planners.items():
        calls = stats['mean-simulator-calls-per-behaviour']
        lines.append(
            f'{tag:<20}{stats["attempted"]:>10}{stats["coverage"]:>8}'
            f'{stats["plans-found"]:>7}{stats["behaviour-diversity-total"]:>9}'
            f'{calls if calls is not None else "-":>11}'
        )
    lines.append('')
    lines.append('status breakdown:')
    for tag, stats in planners.items():
        parts = [f'{status}={stats["statuses"].get(status, 0)}'
                 for status in STATUS_ORDER if stats['statuses'].get(status)]
        lines.append(f'  {tag:<20} {" ".join(parts)}')
    lines.append('')
    lines.append('mean plans per simulator-call budget (fractions of each run\'s calls):')
    for tag, stats in planners.items():
        curve = stats['mean-plans-per-budget']
        if curve['plans']:
            pairs = ', '.join(f'{int(f * 100)}%: {p}'
                              for f, p in zip(curve['fractions'], curve['plans']))
            lines.append(f'  {tag:<20} {pairs}')
    if per_env:
        lines.append('')
        lines.append('solved per environment:')
        for env, counts in per_env.items():
            parts = ' '.join(f'{tag}={n}' for tag, n in sorted(counts.items()))
            lines.append(f'  {env:<40} {parts}')
    lines.append('')
    return '\n'.join(lines)
