
import re
from collections import defaultdict
from functools import lru_cache
from itertools import chain
from flloat.parser.ltlf import LTLfParser

from behaviour_planning_ltl.bss import ltl_progression
from behaviour_planning_ltl.bss.behaviour_monitor import BehaviourMonitor
from behaviour_planning_ltl.bss.behaviour_values import BehaviourCellArchive
from behaviour_planning_ltl.bss.ltl_progression import BehaviourAutomaton
from behaviour_planning_ltl.bss.metrics import SearchMetrics
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.tree_search_planners.bfws_planner import BFWSPlanner
from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import IWPlanner


@lru_cache(maxsize=4096)
def _cached_parse(parser_id_and_formula):
    # LTLfParser instances parse deterministically; caching by string is decision-identical.
    parser, formula = parser_id_and_formula
    return parser(formula)


class ConfiguredPruner:
    """Uniform pruning interface for the flag-gated search paths.

    Hides whether behaviour checking runs on the whole prefix ("trace", the published
    semantics evaluated by flloat) or incrementally ("progression", one step per node).
    Under both, ``forbidden()`` reproduces the published decisions exactly; ``doomed()``
    and ``value_pruned()`` are the additional sound prunes behind their own flags.
    """

    is_configured = True

    def __init__(self, config, trace_check, monitor, archive, active_mode):
        self.config = config
        self.trace_check = trace_check
        self.monitor = monitor
        self.archive = archive
        self.uses_monitor = config.monitor == "progression"
        # In "fill" mode (top-k plan generation over known behaviours) the value-level
        # machinery must stay out of the way: those plans are *meant* to repeat
        # behaviours.
        self.value_prune_enabled = config.reachable_prune and active_mode
        self.heuristic_name = config.heuristic if active_mode else "none"
        self.archive_collect = config.collect == "archive" and active_mode

    # -- monitor state ---------------------------------------------------------
    def initial_mstate(self):
        return self.monitor.initial() if self.uses_monitor else ()

    def advance(self, ms, atoms):
        if self.uses_monitor:
            return self.monitor.advance(ms, atoms)
        return ms + (atoms,)  # trace mode: the monitor state is the ltl trace itself

    def forbidden(self, ms, atoms):
        if self.uses_monitor:
            return self.monitor.is_forbidden(ms, atoms)
        return self.trace_check(list(ms))

    def doomed(self, ms):
        return self.config.trap_prune and self.uses_monitor and self.monitor.is_doomed(ms)

    def signature(self, ms, summaries):
        """Closed-list refinement for state_q: the behaviour-prefix state is the monitor
        residuals plus the dimension summaries. The residual alone is not enough — an
        FG-shaped behaviour sits in the same 'not satisfied yet' state for two prefixes
        whose action histories differ (used-resources, cost), and it is exactly those
        prefixes the published key wrongly merges."""
        if self.config.closed_list == "state_q":
            return (self.monitor.signature(ms), summaries)
        return None

    # -- value space -----------------------------------------------------------
    def initial_summaries(self):
        return self.archive.initial_summaries()

    def step_summaries(self, summaries, t, action_trace, state):
        return self.archive.step_summaries(summaries, t, action_trace, state)

    def value_pruned(self, summaries):
        return self.value_prune_enabled and self.archive.all_forbidden(summaries)

    def heuristic(self, summaries):
        return self.archive.heuristic(self.heuristic_name, summaries)

    def partition_cell(self, summaries):
        return self.archive.partition_cell(summaries)

    def values_at_goal(self, summaries):
        """At a goal node every dimension's summary has converged to the plan's value
        (cost = depth, resources = the used-set, ordering = the completed first-seen
        order), so the summaries are the value tuple."""
        return tuple(summaries)

    def record_found(self, values):
        self.archive.forbid(values)


class BehaviorSpaceLTL:
    def __init__(self, env, f, upperbound=1000, config=None, metrics=None):
        self.rename_action = lambda t, action: f"action_{re.sub(r'\W+', '_', str(action))}{str(t)}".lower()
        self.env         = env
        self.features    = f
        self.config      = config or SearchConfig()
        self.metrics     = metrics or SearchMetrics()
        if self.config.horizon is not None:
            for dim in self.features:
                dim.horizon = self.config.horizon
        if self.config.planner == "bfws":
            self.solver = BFWSPlanner(env, self.__abstract_state_sequence_to_ltl__, self.config, self.metrics, self.__goal_counter__())
        else:
            self.solver = IWPlanner(env, upperbound, self.__abstract_state_sequence_to_ltl__, self.config, self.metrics)
        self.assumptions = defaultdict(list)
        self.ltl_parser  = LTLfParser()
        self.archive     = BehaviourCellArchive(self.features)
        self._compiled   = {}  # behaviour formula string -> BehaviourAutomaton, compiled once when the assumption is first added

    def __goal_counter__(self):
        """#g for the BFWS open list: unachieved-goal count from the environment if it
        offers one, else from a goal-ordering dimension, else None (no goal signal
        available — the search falls back to the (novelty, h_B) key)."""
        counter = getattr(self.env, "unachieved_goals", None)
        if callable(counter):
            return counter
        for dim in self.features:
            counter = getattr(dim, "unachieved_goal_count", None)
            if callable(counter):
                return counter
        return None

    def __abstract_state_sequence_to_ltl__(self, state_info):
        merged  = dict(chain.from_iterable(d.items() for d in [d.extract_ltl(state_info['timestep'], state_info['action_trace'], state_info['state_trace']) for d in self.features]))
        merged |= {self.rename_action(i, a): True for i, a in enumerate(state_info['action_trace'])}
        return merged

    def __extract_behaviour_ltl__(self, plan, ltl_trace):
        return ' & '.join([d.extract_behaviour_ltl(plan.actions, ltl_trace) for d in self.features])

    def __check_assumptions__(self, trace):
        # This function should be simple, return True if we want to prune this trace, and to keep we
        # should return False.
        if len(self.assumptions.get('behaviours', [])) == 0: return False

        # With no plans to forbid there is nothing to match against, and joining an empty
        # list would hand the empty string to the LTLf parser.
        _plans = self.assumptions.get('plans', [])
        if len(_plans) > 0:
            _generated_plans = f"{' | '.join(_plans)}"
            _generated_plans = f'({_generated_plans})' if len(_plans) > 1 else _generated_plans
            _generated_plans_ltl = _cached_parse((self.ltl_parser, _generated_plans))
            _already_generated_plan = _generated_plans_ltl.truth([trace[-1]])
            if _already_generated_plan: return True

        for behaviour in (_cached_parse((self.ltl_parser, b)) for b in self.assumptions.get('behaviours', [])):
            if behaviour.truth(trace): return True
        return False

    def __build_pruner__(self, mode):
        behaviours = self.assumptions.get('behaviours', [])
        if len(behaviours) == 0:
            # Reproduces the published short-circuit: with no behaviours to forbid,
            # nothing is pruned — not even already-returned plans.
            monitor = BehaviourMonitor([], [])
        else:
            for formula in behaviours:
                if formula not in self._compiled:
                    self._compiled[formula] = BehaviourAutomaton(formula)
            automata = [self._compiled[formula] for formula in behaviours]
            plan_formulas = [ltl_progression.parse(p) for p in self.assumptions.get('plans', [])]
            monitor = BehaviourMonitor(automata, plan_formulas)
        return ConfiguredPruner(self.config, self.__check_assumptions__, monitor, self.archive, active_mode=(mode == "behaviours"))

    def plan_behaviour(self, plan):
        ltl_trace = []
        if len(plan.state_trace) == 0:
            self.env.reset()
            plan.state_trace = self.env.simulate(plan.actions)
            self.metrics.resets += 1
            self.metrics.simulate_calls += 1
        for t, state in list(enumerate(plan.state_trace))[1:]:
            state_info = {
                'timestep': t,
                'action_trace': plan.actions[:t],
                'state_trace': state
            }
            ltl_trace.append(self.__abstract_state_sequence_to_ltl__(state_info))
        behaviour = self.__extract_behaviour_ltl__(plan, ltl_trace)
        setattr(plan, 'behaviour_values', tuple(d.plan_value(plan.actions, ltl_trace) for d in self.features))
        return "false" if behaviour == "" else behaviour

    def check(self, assumptions, num_behaviours, deadline=None, mode="behaviours"):
        """`deadline` is a time.monotonic() timestamp; the search raises TimeoutError past it.

        `mode` distinguishes the two ways the planner calls this: "behaviours" (find
        plans with new behaviours) and "fill" (top-k plans over known behaviours, where
        the value-level pruning and heuristics must stay inactive).
        """
        self.assumptions = assumptions.copy()
        if self.config.is_legacy:
            plans = self.solver.search(self.__check_assumptions__, num_behaviours, deadline)
        else:
            plans = self.solver.search(self.__build_pruner__(mode), num_behaviours, deadline)
        for idx, plan in enumerate(plans):
            setattr(plans[idx], 'behaviour', self.plan_behaviour(plan))
            setattr(plans[idx], 'actions_sequence_ltl', [self.rename_action(i,a) for i,a in enumerate(plan.actions)])
            if mode == "behaviours":
                self.archive.forbid(plan.behaviour_values)
        return plans
