"""Aggregate the per-task JSON results into a CSV and a diversity report.

The aspbench principles carry over unchanged:

* a pair whose result file never appeared is MISSING, not solved-or-not —
  it is counted, so coverage is never computed over a quietly smaller
  denominator;
* a leftover .running marker means the scheduler killed the job before it
  could write anything — a different failure from a clean TIMEOUT;
* "solved" means at least one plan came back; NO_PLANS is the honest
  exhausted answer and is reported as its own column, because for this
  planner it is a *claim* (no further behaviour exists), not a failure.

What replaces plan validation as the headline is behaviour diversity: the
report tables show behaviours found per task and the effort metrics
(expansions per behaviour, plans per 1000 expansions) alongside coverage.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

from .runner import KILLED, NO_PLANS, SOLVED

MISSING = 'MISSING'

_CSV_COLUMNS = [
    'planner', 'suite', 'domain', 'instance', 'status', 'k',
    'plans_found', 'behaviour_count', 'plan_lengths',
    'expansions', 'nodes_generated', 'expansions_per_behaviour',
    'plans_per_1000_expansions', 'build_seconds', 'solve_seconds',
    'total_seconds', 'time_limit', 'memory_limit', 'task_id',
]


def analyze(args) -> int:
    sandbox = os.path.abspath(os.path.expanduser(args.sandbox_dir))
    results_dir = args.results_dir or os.path.join(sandbox, 'results')
    if not os.path.isdir(results_dir):
        print(f'No results directory at {results_dir}')
        return 1

    rows = load_rows(sandbox, results_dir)
    if not rows:
        print(f'No results found under {results_dir}')
        return 1

    out_dir = args.output_dir or os.path.join(sandbox, 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'results.csv')
    _write_csv(csv_path, rows)

    report = _report(rows, per_domain=getattr(args, 'per_domain', False))
    summary_path = os.path.join(out_dir, 'summary.txt')
    with open(summary_path, 'w') as handle:
        handle.write(report + '\n')
    with open(os.path.join(out_dir, 'summary.json'), 'w') as handle:
        json.dump(_summary_dict(rows), handle, indent=2)
        handle.write('\n')

    print(report)
    print()
    print(f'CSV     : {csv_path}')
    print(f'Summary : {summary_path}')
    return 0


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def load_rows(sandbox: str, results_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    results_dir = results_dir or os.path.join(sandbox, 'results')
    rows: List[Dict[str, Any]] = []
    seen = set()
    for planner in sorted(os.listdir(results_dir)):
        planner_dir = os.path.join(results_dir, planner)
        if not os.path.isdir(planner_dir):
            continue
        for name in sorted(os.listdir(planner_dir)):
            path = os.path.join(planner_dir, name)
            if name.endswith('.json'):
                with open(path, 'r') as handle:
                    payload = json.load(handle)
                rows.append(_row(planner, payload))
                seen.add((planner, payload.get('task', {}).get('task-id')))
            elif name.endswith('.running'):
                task_id = name[:-len('.running')]
                if (planner, task_id) in seen:
                    continue
                rows.append({'planner': planner, 'task_id': task_id, 'status': KILLED})
                seen.add((planner, task_id))

    tasks_file = os.path.join(sandbox, 'tasks.json')
    if os.path.isfile(tasks_file):
        with open(tasks_file, 'r') as handle:
            expected = json.load(handle)
        # Expected planners come from the generated command files, not the
        # results tree: a configuration that never wrote a single result
        # must still contribute MISSING rows, or its whole column vanishes.
        commands_dir = os.path.join(sandbox, 'cmds')
        if os.path.isdir(commands_dir):
            planners = sorted(os.path.splitext(name)[0]
                              for name in os.listdir(commands_dir) if name.endswith('.txt'))
        else:
            planners = [d for d in sorted(os.listdir(results_dir))
                        if os.path.isdir(os.path.join(results_dir, d))]
        for planner in planners:
            for task in expected:
                if (planner, task['task-id']) not in seen:
                    rows.append({'planner': planner, 'task_id': task['task-id'],
                                 'suite': task['suite'], 'domain': task['domain'],
                                 'instance': task['instance'], 'status': MISSING})
    return rows


def _row(planner: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    task = payload.get('task') or {}
    metrics = payload.get('metrics') or {}
    timings = payload.get('timings') or {}
    limits = payload.get('limits') or {}
    return {
        'planner': planner,
        'suite': task.get('suite'),
        'domain': task.get('domain'),
        'instance': task.get('instance'),
        'status': payload.get('status'),
        'k': (payload.get('planner') or {}).get('k'),
        'plans_found': metrics.get('plans-found'),
        'behaviour_count': metrics.get('behaviour-count'),
        'plan_lengths': ' '.join(map(str, metrics.get('plan-lengths') or [])),
        'expansions': metrics.get('expansions'),
        'nodes_generated': metrics.get('nodes-generated'),
        'expansions_per_behaviour': metrics.get('expansions-per-behaviour'),
        'plans_per_1000_expansions': metrics.get('plans-per-1000-expansions'),
        'build_seconds': timings.get('build-seconds'),
        'solve_seconds': timings.get('solve-seconds'),
        'total_seconds': timings.get('total-seconds'),
        'time_limit': limits.get('time-seconds'),
        'memory_limit': limits.get('memory-mb'),
        'task_id': task.get('task-id'),
    }


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------

def _report(rows: Sequence[Dict[str, Any]], per_domain: bool = False) -> str:
    planners = sorted({r['planner'] for r in rows})
    lines: List[str] = []

    lines.append('== Coverage (tasks with at least one plan) ==')
    lines.append(f'{"planner":<20}{"solved":>8}{"attempted":>11}{"coverage":>10}'
                 f'{"behaviours":>12}{"exp/bhv":>10}{"plans/1k":>10}')
    lines.append('-' * 81)
    for planner in planners:
        planner_rows = [r for r in rows if r['planner'] == planner]
        solved = [r for r in planner_rows if r['status'] == SOLVED]
        behaviours = sum(r.get('behaviour_count') or 0 for r in solved)
        effort = [r['expansions_per_behaviour'] for r in solved
                  if r.get('expansions_per_behaviour')]
        budget = [r['plans_per_1000_expansions'] for r in solved
                  if r.get('plans_per_1000_expansions')]
        lines.append(
            f'{planner:<20}{len(solved):>8}{len(planner_rows):>11}'
            f'{100.0 * len(solved) / len(planner_rows):>9.1f}%'
            f'{behaviours:>12}'
            f'{(sum(effort) / len(effort)) if effort else float("nan"):>10.1f}'
            f'{(sum(budget) / len(budget)) if budget else float("nan"):>10.2f}')

    lines.append('')
    lines.append('== Outcomes ==')
    statuses = sorted({r['status'] for r in rows if r.get('status')})
    lines.append(f'{"planner":<20}' + ''.join(f'{s[:10]:>12}' for s in statuses))
    lines.append('-' * (20 + 12 * len(statuses)))
    for planner in planners:
        counts = Counter(r['status'] for r in rows if r['planner'] == planner)
        lines.append(f'{planner:<20}' + ''.join(f'{counts.get(s, 0):>12}' for s in statuses))

    common = _common_solved(rows, planners)
    if len(planners) > 1 and common:
        lines.append('')
        lines.append(f'== Behaviour diversity on the {len(common)} tasks every planner solved ==')
        lines.append(f'{"planner":<20}{"behaviours":>12}{"plans":>8}{"mean exp":>12}')
        lines.append('-' * 52)
        for planner in planners:
            planner_rows = [r for r in rows
                            if r['planner'] == planner and r.get('task_id') in common]
            behaviours = sum(r.get('behaviour_count') or 0 for r in planner_rows)
            plans = sum(r.get('plans_found') or 0 for r in planner_rows)
            expansions = [r['expansions'] for r in planner_rows if r.get('expansions')]
            lines.append(f'{planner:<20}{behaviours:>12}{plans:>8}'
                         f'{(sum(expansions) / len(expansions)) if expansions else 0:>12.0f}')

    if per_domain:
        lines.append('')
        lines.append('== Behaviours per domain ==')
        domains = sorted({(r.get('suite'), r.get('domain')) for r in rows if r.get('domain')})
        lines.append(f'{"suite/domain":<38}' + ''.join(f'{p[:12]:>14}' for p in planners))
        lines.append('-' * (38 + 14 * len(planners)))
        for suite, domain in domains:
            cells = []
            for planner in planners:
                planner_rows = [r for r in rows if r['planner'] == planner
                                and r.get('suite') == suite and r.get('domain') == domain]
                behaviours = sum(r.get('behaviour_count') or 0 for r in planner_rows)
                solved = sum(1 for r in planner_rows if r['status'] == SOLVED)
                cells.append(f'{behaviours}b/{solved}s')
            lines.append(f'{f"{suite}/{domain}"[:37]:<38}' + ''.join(f'{c:>14}' for c in cells))

    return '\n'.join(lines)


def _common_solved(rows, planners):
    solved_by = defaultdict(set)
    for row in rows:
        if row['status'] == SOLVED and row.get('task_id'):
            solved_by[row['planner']].add(row['task_id'])
    if not planners:
        return set()
    common = solved_by[planners[0]]
    for planner in planners[1:]:
        common = common & solved_by[planner]
    return common


def _summary_dict(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    planners = sorted({r['planner'] for r in rows})
    summary = {}
    for planner in planners:
        planner_rows = [r for r in rows if r['planner'] == planner]
        solved = [r for r in planner_rows if r['status'] == SOLVED]
        summary[planner] = {
            'attempted': len(planner_rows),
            'solved': len(solved),
            'status-counts': dict(Counter(r['status'] for r in planner_rows)),
            'behaviours': sum(r.get('behaviour_count') or 0 for r in solved),
            'plans': sum(r.get('plans_found') or 0 for r in solved),
        }
    return summary


def _write_csv(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
