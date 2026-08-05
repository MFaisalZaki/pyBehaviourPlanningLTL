
import re
from collections import defaultdict
from itertools import chain
from flloat.parser.ltlf import LTLfParser
from behaviour_planning_ltl.bss.ltlf_monitor import AssumptionMonitorBank
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.value_space import BehaviourValueEngine
from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import IWPlanner
from behaviour_planning_ltl.bss.tree_search_planners.bfws_planner import BFWSPlanner


class BehaviorSpaceLTL:
    def __init__(self, env, f, upperbound=1000, config=None):
        self.rename_action = lambda t, action: f"action_{re.sub(r'\W+', '_', str(action))}{str(t)}".lower()
        self.env         = env
        self.features    = f
        self.config      = config if config is not None else SearchConfig()
        # Search-side workload counters, shared with the solver. `simulator_calls`
        # counts env.successors()/env.simulate() invocations made by the search
        # and the behaviour extraction (a dimension calling env.simulate() itself,
        # as ResourcesTreeSearch does, is not observable from here).
        self.metrics     = {'simulator_calls': 0, 'resets': 0, 'searches': 0}
        solver_cls       = BFWSPlanner if self.config.search == 'bfws' else IWPlanner
        self.solver      = solver_cls(env, upperbound, self.__abstract_state_sequence_to_ltl__,
                                      config=self.config, metrics=self.metrics)
        self.assumptions = defaultdict(list)
        self.ltl_parser  = LTLfParser()
        # Behaviour formulas are compiled to monitors once, when the assumption is
        # first added; the cache carries them across the outer forbid-loop.
        self._monitor_cache = {}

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
            _generated_plans_ltl = self.ltl_parser(_generated_plans)
            _already_generated_plan = _generated_plans_ltl.truth([trace[-1]])
            if _already_generated_plan: return True

        for behaviour in map(self.ltl_parser, self.assumptions.get('behaviours', [])):
            if behaviour.truth(trace): return True
        return False

    def __configure_solver__(self):
        """Hand the solver whatever the configured modes need for this check()."""
        cfg = self.config
        if cfg.behaviour_monitor == 'dfa':
            self.solver.monitor_bank = AssumptionMonitorBank(
                self.ltl_parser, self.assumptions, self._monitor_cache,
                max_explicit_atoms=cfg.dfa_max_explicit_atoms,
                max_explicit_states=cfg.dfa_max_explicit_states,
                trap_mode=cfg.trap_pruning)
        else:
            self.solver.monitor_bank = None
        wants_values = cfg.value_pruning or cfg.search == 'bfws'
        if wants_values and any(d.supports_values() for d in self.features):
            self.solver.value_engine = BehaviourValueEngine(
                self.features, self.assumptions.get('behaviours', []),
                candidates_per_dimension=cfg.attraction_candidates_per_dimension,
                max_combinations=cfg.attraction_max_combinations)
        else:
            self.solver.value_engine = None

    def plan_behaviour(self, plan):
        ltl_trace = []
        if len(plan.state_trace) == 0:
            self.env.reset()
            plan.state_trace = self.env.simulate(plan.actions)
            self.metrics['simulator_calls'] = self.metrics.get('simulator_calls', 0) + 1
        for t, state in list(enumerate(plan.state_trace))[1:]:
            state_info = {
                'timestep': t,
                'action_trace': plan.actions[:t],
                'state_trace': state
            }
            ltl_trace.append(self.__abstract_state_sequence_to_ltl__(state_info))
        behaviour = self.__extract_behaviour_ltl__(plan, ltl_trace)
        return "false" if behaviour == "" else behaviour

    def check(self, assumptions, num_behaviours, deadline=None):
        """`deadline` is a time.monotonic() timestamp; the search raises TimeoutError past it."""
        self.assumptions = assumptions.copy()
        self.metrics['searches'] = self.metrics.get('searches', 0) + 1
        self.__configure_solver__()
        plans = self.solver.search(self.__check_assumptions__, num_behaviours, deadline)
        for idx, plan in enumerate(plans):
            setattr(plans[idx], 'behaviour', self.plan_behaviour(plan))
            setattr(plans[idx], 'actions_sequence_ltl', [self.rename_action(i,a) for i,a in enumerate(plan.actions)])
        return plans
