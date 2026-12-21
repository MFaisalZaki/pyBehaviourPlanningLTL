"""The behaviour planners as a Unified Planning engine, the form up-lab runs, and the stage
that scores every run's plan set.

`up-lab <https://github.com/MFaisalZaki/uplab>`_ asks an engine for a set of plans through
``PlanSetPlannerMixin`` of its ``up-lab-worker`` distribution, which it installs into the
planner's environment; this module needs it and is therefore not imported by the package.
The problem is a Planiverse environment presented as a UP problem by ``planiverse.up``; the
planners run on the simulator behind it. See ``eval/experiment.yaml``.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import IO, Any

import unified_planning as up
from planiverse.planners.blind import BreadthFirstSearch
from planiverse.planners.width import IW
from planiverse.planners.width.result import Budget
from planiverse.up import SimulatorProblem
from unified_planning.engines.results import LogLevel, LogMessage, PlanGenerationResultStatus
from unified_planning.exceptions import UPUsageError
from unified_planning.model import ProblemKind
from unified_planning.plans import Plan
from up_lab_worker.mixins import PlanSetGenerationResult, PlanSetPlannerMixin
from up_lab_worker.stage import StageResult, StageRun

# The built-in behaviour-spaces stage's own helpers, so the scores have exactly its shape.
from up_lab_worker.stage.behaviour_spaces import _indicators, _scored

from behaviour_planning_ltl import (
    BCoveragePlanner,
    Behaviour,
    BehaviourPlan,
    BehaviourSpace,
    BMaxSumPlanner,
    Indicators,
)
from behaviour_planning_ltl.planners import COMPLETE, EXHAUSTED, TIMED_OUT

NAME = 'behaviour-planning-sim'
# With no features every plan has one behaviour, so B-Coverage's search is the top-k planner.
PLANNERS = {'coverage': BCoveragePlanner, 'maxsum': BMaxSumPlanner, 'topk': BCoveragePlanner}
POOLS = {'pool-coverage': 'bcoverage', 'pool-maxsum': 'bmaxsum'}   # Indicators.extract rules
REFERENCES = {'bfs': BreadthFirstSearch, 'iw': IW}

_UP_STATUS = {
    COMPLETE: PlanGenerationResultStatus.SOLVED_SATISFICING,
    EXHAUSTED: PlanGenerationResultStatus.SOLVED_SATISFICING,
    TIMED_OUT: PlanGenerationResultStatus.TIMEOUT,
}


def replay(space, actions):
    """The plan of these simulator actions in a prepared `space`, with its behaviour there:
    how plans found by another search, or read back from files, are scored."""
    states = space.env.simulate(actions)
    partials = [f.start(space.env, states[0]) for f in space.features]
    for action, state in zip(actions, states[1:]):
        partials = [f.step(p, action, state) for f, p in zip(space.features, partials)]
    behaviour = Behaviour(space.keys, tuple(f.value(p) for f, p in zip(space.features, partials)))
    return BehaviourPlan(list(actions), states, behaviour, space.formula(behaviour))


class BehaviourPlannerSim(up.engines.Engine, PlanSetPlannerMixin):
    """One behaviour planner over a simulator problem's behaviour space.

    :param indicator: ``'coverage'``, ``'maxsum'``, ``'topk'`` (features ignored), or
        ``'pool-coverage'`` / ``'pool-maxsum'``: the top-k planner finds ``pool_factor * k``
        plans and ``Indicators.extract`` selects k of them, the two-phase baseline.
    :param features: feature specs as `BehaviourSpace` takes them; empty is the top-k version.
    :param width: IW-style novelty pruning of the search (incomplete), or None.
    :param reference: ``'bfs'`` (the shortest length) or ``'iw'``: what the cost bound is a
        factor of.

    The cost bound is the request's ``quality_bound`` (1.0 when there is none) times the
    reference plan length.
    """

    def __init__(self, indicator: str = 'coverage', features: Sequence[Any] | None = None,
                 width: int | None = None, reference: str = 'bfs', pool_factor: int = 10) -> None:
        up.engines.Engine.__init__(self)
        if indicator not in PLANNERS and indicator not in POOLS:
            raise UPUsageError(f"Unknown indicator {indicator!r}; known: {sorted(PLANNERS | POOLS)}.")
        if reference not in REFERENCES:
            raise UPUsageError(f"Unknown reference {reference!r}; known: {sorted(REFERENCES)}.")
        self.indicator, self.width, self.reference = indicator, width, reference
        self.features = [] if indicator == 'topk' else list(features or [])
        self.pool_factor = pool_factor

    @property
    def name(self) -> str:
        return NAME

    @staticmethod
    def supported_kind() -> ProblemKind:
        kind = ProblemKind()
        kind.set_problem_class('ACTION_BASED')
        kind.set_simulated_entities('SIMULATED_EFFECTS')
        return kind

    @staticmethod
    def supports(problem_kind: ProblemKind) -> bool:
        return problem_kind <= BehaviourPlannerSim.supported_kind()

    def _space(self, env, features, quality_bound):
        return BehaviourSpace(env, features, quality_bound=quality_bound or 1.0, width=self.width,
                              reference=REFERENCES[self.reference]())

    def _get_plan_set(self, problem, k: int | None, quality_bound: float | None, diversity: Any,
                      timeout: float | None, output_stream: IO[str] | None,
                      on_plan: Callable[[Plan], None] | None) -> PlanSetGenerationResult:
        if not isinstance(problem, SimulatorProblem):
            raise UPUsageError(f"{NAME} plans for planiverse.up problems only.")
        if k is None:
            raise UPUsageError(f"{NAME} needs the number of plans k.")
        if diversity is not None:
            raise UPUsageError(f"{NAME} takes its features from the engine parameters, "
                               "not from the request.")
        report = None if on_plan is None else lambda p: on_plan(problem.plan(p.actions))
        metrics = {}
        if self.indicator in POOLS:
            pool_space = self._space(problem.env, [], quality_bound)
            result = BCoveragePlanner(pool_space).plan(self.pool_factor * k, timeout=timeout)
            space = self._space(problem.env, self.features, quality_bound)
            space.cache = pool_space.cache   # its reference search then needs no simulator call
            pool = []
            if result.optimal_length is not None:   # else the pool's reference search timed out
                space.prepare(Budget().start())
                pool = [replay(space, p.actions) for p in result.plans]
            plans = Indicators(space).extract(pool, k, POOLS[self.indicator])
            if report:
                for plan in plans:
                    report(plan)
            metrics.update(pool=str(len(pool)), pool_outcome=result.status,
                           pool_behaviours=str(len({p.behaviour for p in pool})))
            outcome = COMPLETE if len(plans) == k else result.status
        else:
            space = self._space(problem.env, self.features, quality_bound)
            result = PLANNERS[self.indicator](space).plan(k, timeout=timeout, on_plan=report)
            plans, outcome = result.plans, result.status
        metrics.update(outcome=outcome, features=','.join(space.keys),
                       behaviours=str(len({p.behaviour for p in plans})),
                       expansions=str(result.expansions),
                       simulator_expansions=str(result.simulator_expansions))
        if result.optimal_length is not None:
            metrics.update(optimal_length=str(result.optimal_length), cost_bound=str(result.horizon))
        return PlanSetGenerationResult(
            _UP_STATUS.get(outcome, PlanGenerationResultStatus.UNSOLVABLE_INCOMPLETELY),
            [problem.plan(p.actions) for p in plans], NAME, metrics=metrics,
            log_messages=[LogMessage(LogLevel.INFO, line) for line in result.logs],
            # fewer than k plans from a complete search: the set is every plan within the bound
            complete=True if outcome == EXHAUSTED and not self.width else None)


def score(run: StageRun) -> StageResult:
    """up-lab stage: B-Coverage, B-MaxSum, B-MaxMin and B-Novelty of the run's valid, distinct
    plans under the stage options' ``features`` and ``quality_bound``, with the result shape
    of up-lab's built-in ``behaviour-spaces`` stage. One scorer for every variant."""
    if run.problem is None:
        raise ValueError("the task could not be loaded")
    space = BehaviourSpace(run.problem.env, run.options.get('features') or [],
                           quality_bound=run.options.get('quality_bound') or 1.0)
    # The cost feature's dissimilarity is scaled by the shortest length, which this finds.
    if space.prepare(Budget().start()) is not None:
        raise ValueError("the reference planner found no plan")
    entries = _scored(run.plans)
    plans = [replay(space, run.problem.simulator_actions(e.plan)) for e in entries]
    values = {'dimensions': ';'.join(space.keys), 'plans': len(plans),
              **_indicators(Indicators(space), plans, run.options.get('kappa', 3))}
    return StageResult(run=values,
                       plans={e.index: {'behaviour': p.behaviour_str} for e, p in zip(entries, plans)})
