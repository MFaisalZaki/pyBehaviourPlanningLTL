
import re
from collections import defaultdict
from itertools import chain
from flloat.parser.ltlf import LTLfParser
from behaviour_planning_ltl.bss.forbidden_space import ForbiddenBehaviourIndex
from behaviour_planning_ltl.bss.ltlf_progression import BehaviourMonitor
from behaviour_planning_ltl.bss.search_config import DEFAULT_CONFIG
from behaviour_planning_ltl.bss.tree_search_planners.bfws_planner import BFWSPlanner
from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import IWPlanner


class _SearchContext:
    """Everything a single search needs, built once per check() call: the
    compiled behaviour monitors (dfa mode), the parsed forbidden-plans
    formula, the forbidden-value index, and the dimension callbacks BFWS
    uses for partitioning and the heuristic."""

    def __init__(self, config, dimensions, monitors, plans_formula, forbidden_index, goal_count_fn):
        self.config = config
        self.dimensions = dimensions
        self.monitors = monitors
        self.plans_formula = plans_formula
        self.forbidden_index = forbidden_index
        self.goal_count_fn = goal_count_fn

    def initial_monitor_states(self):
        return tuple(monitor.initial for monitor in self.monitors)

    def step_monitors(self, qvec, symbol):
        return tuple(monitor.step(q, symbol) for monitor, q in zip(self.monitors, qvec))

    def is_forbidden(self, qvec, symbol):
        if any(monitor.is_accepting(q) for monitor, q in zip(self.monitors, qvec)):
            return True
        return self.plans_formula is not None and self.plans_formula.truth([symbol])

    def goal_count(self, state):
        return None if self.goal_count_fn is None else self.goal_count_fn(state)

    def cell_of(self, prefix):
        return tuple(dimension.cell_of(prefix) for dimension in self.dimensions)

    def heuristic(self, prefix):
        if self.forbidden_index is None or self.config.heuristic == 'none':
            return 0
        if self.config.heuristic == 'coverage':
            return self.forbidden_index.h_coverage(prefix)
        return self.forbidden_index.h_attract(prefix)


class BehaviorSpaceLTL:
    def __init__(self, env, f, upperbound=1000, config=None):
        self.rename_action = lambda t, action: f"action_{re.sub(r'\W+', '_', str(action))}{str(t)}".lower()
        self.env         = env
        self.features    = f
        self.config      = config if config is not None else DEFAULT_CONFIG
        solver_cls       = BFWSPlanner if self.config.search == 'bfws' else IWPlanner
        self.solver      = solver_cls(env, upperbound, self.__abstract_state_sequence_to_ltl__, self.config)
        self.assumptions = defaultdict(list)
        self.ltl_parser  = LTLfParser()
        self.stats       = defaultdict(int)
        self._parse_cache = {}
        self._monitor_cache = {}
        self._behaviour_values = {}  # behaviour string (raw and parenthesised) -> per-dimension value tuple

    def __parse__(self, formula_str):
        # Formulae are re-checked at every node; parsing is not, it is pure.
        if formula_str not in self._parse_cache:
            self._parse_cache[formula_str] = self.ltl_parser(formula_str)
        return self._parse_cache[formula_str]

    def __monitor__(self, formula_str):
        # Compile each behaviour once, when its assumption first arrives.
        if formula_str not in self._monitor_cache:
            self._monitor_cache[formula_str] = BehaviourMonitor(
                self.__parse__(formula_str), max_atoms=self.config.max_explicit_dfa_atoms)
        return self._monitor_cache[formula_str]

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
            _generated_plans_ltl = self.__parse__(_generated_plans)
            _already_generated_plan = _generated_plans_ltl.truth([trace[-1]])
            if _already_generated_plan: return True

        for behaviour in map(self.__parse__, self.assumptions.get('behaviours', [])):
            if behaviour.truth(trace): return True
        return False

    def __goal_count_fn__(self):
        for dimension in self.features:
            try:
                if dimension.unachieved_goal_count(dimension.init_state) is not None:
                    return dimension.unachieved_goal_count
            except Exception:
                continue
        return None

    def __build_context__(self):
        cfg = self.config
        monitors = None
        plans_formula = None
        if cfg.monitor == 'dfa':
            monitors = [self.__monitor__(b) for b in self.assumptions.get('behaviours', [])]
            _plans = self.assumptions.get('plans', [])
            if len(_plans) > 0:
                _generated_plans = f"{' | '.join(_plans)}"
                _generated_plans = f'({_generated_plans})' if len(_plans) > 1 else _generated_plans
                plans_formula = self.__parse__(_generated_plans)
        forbidden_index = None
        if self.features and (cfg.early_prune or (cfg.search == 'bfws' and cfg.heuristic != 'none')):
            value_tuples = [self._behaviour_values[b]
                            for b in self.assumptions.get('behaviours', [])
                            if b in self._behaviour_values]
            forbidden_index = ForbiddenBehaviourIndex(self.features, value_tuples)
        return _SearchContext(cfg, self.features, monitors, plans_formula, forbidden_index, self.__goal_count_fn__())

    def plan_behaviour(self, plan):
        ltl_trace = []
        if len(plan.state_trace) == 0:
            self.env.reset()
            plan.state_trace = self.env.simulate(plan.actions)
            self.stats['simulate_calls'] += 1
        for t, state in list(enumerate(plan.state_trace))[1:]:
            state_info = {
                'timestep': t,
                'action_trace': plan.actions[:t],
                'state_trace': state
            }
            ltl_trace.append(self.__abstract_state_sequence_to_ltl__(state_info))
        parts = [d.extract_behaviour_ltl(plan.actions, ltl_trace) for d in self.features]
        behaviour = ' & '.join(parts)
        if behaviour == "": return "false"
        self.__record_behaviour_values__(behaviour, parts, plan, ltl_trace)
        return behaviour

    def __record_behaviour_values__(self, behaviour, parts, plan, ltl_trace):
        """Remember the per-dimension semantic values behind a behaviour
        string, so the forbidden set can later be reasoned about as values
        (R(n) ⊆ F, h_B) instead of formulae. A dimension without a value
        falls back to its own formula part, which keeps joint behaviours
        distinct but opaque to reachability reasoning."""
        values = []
        for dimension, part in zip(self.features, parts):
            try:
                value = dimension.extract_behaviour_value(plan.actions, ltl_trace)
            except Exception:
                value = None
            values.append(part if value is None else value)
        value_tuple = tuple(values)
        self._behaviour_values[behaviour] = value_tuple
        self._behaviour_values[f"({behaviour})"] = value_tuple

    def check(self, assumptions, num_behaviours, deadline=None):
        """`deadline` is a time.monotonic() timestamp; the search raises TimeoutError past it."""
        self.assumptions = assumptions.copy()
        context = self.__build_context__()
        plans = self.solver.search(self.__check_assumptions__, num_behaviours, deadline, context=context)
        for key, value in self.solver.stats.items():
            if isinstance(value, int):
                self.stats[key] += value
        for idx, plan in enumerate(plans):
            setattr(plans[idx], 'behaviour', self.plan_behaviour(plan))
            setattr(plans[idx], 'actions_sequence_ltl', [self.rename_action(i,a) for i,a in enumerate(plan.actions)])
        return plans
