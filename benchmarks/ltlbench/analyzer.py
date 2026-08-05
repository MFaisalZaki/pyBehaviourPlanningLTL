"""Aggregate result files into ``results.csv`` and a coverage/diversity report.

Some deliberate accounting choices, inherited from aspbench:

* **Coverage counts validated plans only.** A plan that fails simulator replay
  is a bug and is listed separately, never added to a coverage number.
* **MISSING is counted.** ``tasks.json`` says what was attempted, so percentages
  are never computed over a quietly smaller denominator.
* **NOPLANS is not a failure.** An exhausted search that found nothing is the
  honest answer for a problem with no reachable behaviour (docs/05); it is
  reported as its own outcome, distinct from TIMEOUT and ERROR.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional, Sequence

from .runner import KILLED, MISSING, NOPLANS, SOLVED

_CSV_COLUMNS = [
    'planner', 'task-id', 'track', 'envname', 'index', 'status',
    'k', 'plans', 'validated-plans', 'behaviours', 'behaviour-diversity-count',
    'simulator-calls', 'simulator-calls-per-behaviour', 'plans-per-1k-simulator-calls',
    'searches', 'solve-seconds', 'total-seconds', 'peak-memory-mb',
]


def analyze(args) -> int:
    sandbox = os.path.abspath(os.path.expanduser(args.sandbox_dir))
    results_dir = args.results_dir or os.path.join(sandbox, 'results')
    out_dir = args.output_dir or os.path.join(sandbox, 'analysis')
    os.makedirs(out_dir, exist_ok=True)

    rows = load_rows(sandbox, results_dir)
    if not rows:
        print(f'No results under {results_dir}; run the sweep first.')
        return 1

    csv_path = os.path.join(out_dir, 'results.csv')
    _write_csv(csv_path, rows)

    report = _report(rows, per_domain=getattr(args, 'per_domain', False))
    print(report)
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as handle:
        handle.write(report + '\n')
    with open(os.path.join(out_dir, 'summary.json'), 'w') as handle:
        json.dump(_summary_dict(rows), handle, indent=2)
        handle.write('\n')

    _list_problem_rows(rows)
    print(f'\nWrote {csv_path} and summaries to {out_dir}')
    return 0


def load_rows(sandbox: str, results_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    results_dir = results_dir or os.path.join(sandbox, 'results')
    rows = _load_results(results_dir)
    known = {(row['planner'], row['task-id']) for row in rows}
    rows.extend(_killed_rows(results_dir, known))
    known = {(row['planner'], row['task-id']) for row in rows}
    rows.extend(_missing_rows(os.path.join(sandbox, 'tasks.json'), results_dir, known))
    return rows


def _load_results(results_dir: str) -> List[Dict[str, Any]]:
    rows = []
    if not os.path.isdir(results_dir):
        return rows
    for tag in sorted(os.listdir(results_dir)):
        planner_dir = os.path.join(results_dir, tag)
        if not os.path.isdir(planner_dir):
            continue
        for name in sorted(os.listdir(planner_dir)):
            if not name.endswith('.json'):
                continue
            path = os.path.join(planner_dir, name)
            try:
                with open(path, 'r') as handle:
                    payload = json.load(handle)
            except (OSError, json.JSONDecodeError) as error:
                print(f'note: skipping unreadable result {path}: {error}')
                continue
            rows.append(_row(payload))
    return rows


def _row(payload: Dict[str, Any]) -> Dict[str, Any]:
    task = payload.get('task') or {}
    planner = payload.get('planner') or {}
    diversity = payload.get('diversity-scores') or {}
    effort = payload.get('search-effort') or {}
    timings = payload.get('timings') or {}
    plans = payload.get('plans') or []
    return {
        'planner': planner.get('tag'),
        'task-id': task.get('task-id'),
        'track': task.get('track'),
        'envname': task.get('envname'),
        'index': task.get('index'),
        'status': payload.get('status'),
        'k': planner.get('k'),
        'plans': len(plans),
        'validated-plans': sum(1 for p in plans if p.get('validated')),
        'behaviours': diversity.get('behaviour-count'),
        'behaviour-diversity-count': diversity.get('behaviour-diversity-count'),
        'simulator-calls': effort.get('simulator-calls'),
        'simulator-calls-per-behaviour': _round(effort.get('simulator-calls-per-behaviour')),
        'plans-per-1k-simulator-calls': _round(effort.get('plans-per-1k-simulator-calls')),
        'searches': effort.get('searches'),
        'solve-seconds': _round(timings.get('solve-seconds')),
        'total-seconds': _round(timings.get('total-seconds')),
        'peak-memory-mb': payload.get('peak-memory-mb'),
    }


def _killed_rows(results_dir: str, known: set) -> List[Dict[str, Any]]:
    """A ``.running`` marker with no result beside it is a job the scheduler
    killed before it could report."""
    rows = []
    if not os.path.isdir(results_dir):
        return rows
    for tag in sorted(os.listdir(results_dir)):
        planner_dir = os.path.join(results_dir, tag)
        if not os.path.isdir(planner_dir):
            continue
        for name in sorted(os.listdir(planner_dir)):
            if not name.endswith('.running'):
                continue
            try:
                with open(os.path.join(planner_dir, name), 'r') as handle:
                    marker = json.load(handle)
            except (OSError, json.JSONDecodeError):
                continue
            task = marker.get('task') or {}
            key = ((marker.get('planner') or {}).get('tag'), task.get('task-id'))
            if key in known:
                continue
            rows.append({**{column: None for column in _CSV_COLUMNS},
                         'planner': key[0], 'task-id': key[1],
                         'track': task.get('track'), 'envname': task.get('envname'),
                         'index': task.get('index'), 'status': KILLED,
                         'plans': 0, 'validated-plans': 0})
    return rows


def _missing_rows(tasks_file: str, results_dir: str, known: set) -> List[Dict[str, Any]]:
    """Pairs listed in tasks.json that produced nothing at all."""
    rows = []
    if not os.path.isfile(tasks_file) or not os.path.isdir(results_dir):
        return rows
    try:
        with open(tasks_file, 'r') as handle:
            tasks = (json.load(handle).get('tasks')) or []
    except (OSError, json.JSONDecodeError):
        return rows
    planners = [tag for tag in sorted(os.listdir(results_dir))
                if os.path.isdir(os.path.join(results_dir, tag))]
    for tag in planners:
        for task in tasks:
            key = (tag, task.get('task-id'))
            if key in known:
                continue
            rows.append({**{column: None for column in _CSV_COLUMNS},
                         'planner': tag, 'task-id': task.get('task-id'),
                         'track': task.get('track'), 'envname': task.get('envname'),
                         'index': task.get('index'), 'status': MISSING,
                         'plans': 0, 'validated-plans': 0})
    return rows


def is_covered(row: Dict[str, Any]) -> bool:
    """Coverage = at least one plan that replays to the goal on the simulator."""
    return row.get('status') == SOLVED and (row.get('validated-plans') or 0) > 0


# ----------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------

def _report(rows: Sequence[Dict[str, Any]], per_domain: bool = False) -> str:
    planners = sorted({row['planner'] for row in rows if row['planner']})
    lines = []
    lines.append('== Coverage and diversity ==')
    header = (f'{"planner":<22}{"attempted":>10}{"covered":>9}{"coverage":>10}'
              f'{"plans":>7}{"behaviours":>12}{"beh/task":>10}{"calls/beh":>11}{"plans/1k":>10}')
    lines.append(header)
    lines.append('-' * len(header))
    for tag in planners:
        mine = [row for row in rows if row['planner'] == tag]
        covered = [row for row in mine if is_covered(row)]
        behaviours = [row.get('behaviours') or 0 for row in covered]
        calls_per = [row['simulator-calls-per-behaviour'] for row in covered
                     if row.get('simulator-calls-per-behaviour')]
        per_1k = [row['plans-per-1k-simulator-calls'] for row in covered
                  if row.get('plans-per-1k-simulator-calls')]
        lines.append(
            f'{tag:<22}{len(mine):>10}{len(covered):>9}'
            f'{_pct(len(covered), len(mine)):>10}'
            f'{sum(row.get("plans") or 0 for row in covered):>7}'
            f'{sum(behaviours):>12}'
            f'{_fmt(_mean(behaviours)):>10}'
            f'{_fmt(_mean(calls_per)):>11}'
            f'{_fmt(_mean(per_1k)):>10}')

    lines.append('')
    lines.append('== Outcomes ==')
    statuses = sorted({row['status'] for row in rows if row['status']})
    header = f'{"planner":<22}' + ''.join(f'{status:>12}' for status in statuses)
    lines.append(header)
    lines.append('-' * len(header))
    for tag in planners:
        mine = [row for row in rows if row['planner'] == tag]
        counts = {status: sum(1 for row in mine if row['status'] == status)
                  for status in statuses}
        lines.append(f'{tag:<22}' + ''.join(f'{counts[status]:>12}' for status in statuses))

    if len(planners) > 1:
        lines.extend(_head_to_head(rows, planners))
    if per_domain:
        lines.extend(_per_domain_section(rows, planners))
    return '\n'.join(lines)


def _head_to_head(rows: Sequence[Dict[str, Any]], planners: Sequence[str]) -> List[str]:
    """Diversity restricted to the tasks *every* planner covered — the only fair
    comparison, since a task one planner missed contributes no behaviours."""
    by_planner = {tag: {row['task-id']: row for row in rows if row['planner'] == tag}
                  for tag in planners}
    common = set.intersection(*[
        {task_id for task_id, row in tasks.items() if is_covered(row)}
        for tasks in by_planner.values()
    ]) if planners else set()
    lines = ['', f'== Head-to-head on the {len(common)} tasks every planner covered ==']
    header = f'{"planner":<22}{"behaviours":>12}{"beh/task":>10}{"calls/beh":>11}'
    lines.append(header)
    lines.append('-' * len(header))
    for tag in planners:
        mine = [by_planner[tag][task_id] for task_id in sorted(common)]
        behaviours = [row.get('behaviours') or 0 for row in mine]
        calls_per = [row['simulator-calls-per-behaviour'] for row in mine
                     if row.get('simulator-calls-per-behaviour')]
        lines.append(f'{tag:<22}{sum(behaviours):>12}'
                     f'{_fmt(_mean(behaviours)):>10}{_fmt(_mean(calls_per)):>11}')
    return lines


def _per_domain_section(rows: Sequence[Dict[str, Any]], planners: Sequence[str]) -> List[str]:
    lines = ['', '== Per-environment behaviours (covered tasks) ==']
    envs = sorted({row['envname'] for row in rows if row['envname']})
    header = f'{"environment":<28}' + ''.join(f'{tag[:14]:>16}' for tag in planners)
    lines.append(header)
    lines.append('-' * len(header))
    for envname in envs:
        cells = []
        for tag in planners:
            mine = [row for row in rows
                    if row['planner'] == tag and row['envname'] == envname and is_covered(row)]
            cells.append(f'{sum(row.get("behaviours") or 0 for row in mine):>16}')
        lines.append(f'{envname:<28}' + ''.join(cells))
    return lines


def _summary_dict(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    planners = sorted({row['planner'] for row in rows if row['planner']})
    summary = {}
    for tag in planners:
        mine = [row for row in rows if row['planner'] == tag]
        covered = [row for row in mine if is_covered(row)]
        summary[tag] = {
            'attempted': len(mine),
            'covered': len(covered),
            'plans': sum(row.get('plans') or 0 for row in covered),
            'behaviours': sum(row.get('behaviours') or 0 for row in covered),
            'mean-behaviours-per-covered-task': _mean(
                [row.get('behaviours') or 0 for row in covered]),
            'mean-simulator-calls-per-behaviour': _mean(
                [row['simulator-calls-per-behaviour'] for row in covered
                 if row.get('simulator-calls-per-behaviour')]),
            'mean-plans-per-1k-simulator-calls': _mean(
                [row['plans-per-1k-simulator-calls'] for row in covered
                 if row.get('plans-per-1k-simulator-calls')]),
            'outcomes': {status: sum(1 for row in mine if row['status'] == status)
                         for status in sorted({r['status'] for r in mine if r['status']})},
        }
    return summary


def _list_problem_rows(rows: Sequence[Dict[str, Any]]) -> None:
    """Plans that failed validation are bugs, not coverage — say so out loud."""
    suspect = [row for row in rows
               if row.get('status') == SOLVED
               and (row.get('plans') or 0) > (row.get('validated-plans') or 0)]
    if suspect:
        print('\nPlans that failed simulator replay (bugs, excluded from coverage):')
        for row in suspect:
            print(f"  {row['planner']}  {row['task-id']}  "
                  f"{row['validated-plans']}/{row['plans']} validated")


def _write_csv(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (str(r.get('planner')), str(r.get('task-id')))):
            writer.writerow(row)


def _mean(values: Sequence[float]) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def _pct(numerator: int, denominator: int) -> str:
    return f'{100.0 * numerator / denominator:.1f}%' if denominator else '-'


def _round(value, digits: int = 3):
    return round(value, digits) if isinstance(value, (int, float)) else value


def _fmt(value) -> str:
    return '-' if value is None else f'{value:g}'
