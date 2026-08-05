
import re
from collections import defaultdict
from itertools import chain
from flloat.parser.ltlf import LTLfParser
from behaviour_planning_ltl.bss.ltlf_monitor import AssumptionMonitors, CompiledMonitor
from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
from behaviour_planning_ltl.bss.search_context import SearchContext
from behaviour_planning_ltl.bss.search_statistics import SearchStatistics
from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import IWPlanner


class BehaviorSpaceLTL:
    def __init__(self, env, f, upperbound=1000, config=None):
        self.rename_action = lambda t, action: f"action_{re.sub(r'\W+', '_', str(action))}{str(t)}".lower()
        self.env         = env
        self.features    = f
        self.config      = config if config is not None else SearchConfiguration()
        self.statistics  = SearchStatistics()
        self.upperbound  = upperbound
        self.solver      = self.__make_solver__(upperbound)
        self.assumptions = defaultdict(list)
        self.ltl_parser  = LTLfParser()
        self.__monitor_cache__ = {}

    def __make_solver__(self, upperbound):
        if self.config.search == 'bfws':
            from behaviour_planning_ltl.bss.tree_search_planners.bfws_planner import BFWSPlanner
            return BFWSPlanner(self.env, upperbound, self.__abstract_state_sequence_to_ltl__, config=self.config)
        return IWPlanner(self.env, upperbound, self.__abstract_state_sequence_to_ltl__, config=self.config)

    def __abstract_state_sequence_to_ltl__(self, state_info):
        merged  = dict(chain.from_iterable(d.items() for d in [d.extract_ltl(state_info['timestep'], state_info['action_trace'], state_info['state_trace']) for d in self.features]))
        merged |= {self.rename_action(i, a): True for i, a in enumerate(state_info['action_trace'])}
        return merged

    def __extract_behaviour_parts__(self, plan, ltl_trace):
        return [d.extract_behaviour_ltl(plan.actions, ltl_trace) for d in self.features]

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

    def __compile_monitors__(self, behaviours):
        # One compilation per distinct formula for the life of this behaviour space; the
        # outer forbid loop re-checks with a growing assumption list every iteration.
        monitors = []
        for behaviour in behaviours:
            monitor = self.__monitor_cache__.get(behaviour)
            if monitor is None:
                monitor = CompiledMonitor(
                    behaviour,
                    dfa_atom_cap=self.config.dfa_atom_cap,
                    dfa_transition_budget=self.config.dfa_transition_budget,
                )
                self.__monitor_cache__[behaviour] = monitor
            monitors.append(monitor)
        return AssumptionMonitors(monitors)

    def __build_search_context__(self):
        behaviours = self.assumptions.get('behaviours', [])
        monitors = None
        if self.config.uses_monitor and len(behaviours) > 0:
            monitors = self.__compile_monitors__(behaviours)
        return SearchContext(
            config=self.config,
            statistics=self.statistics,
            monitors=monitors,
            plan_formulas=self.assumptions.get('plans', []),
            dimensions=self.features,
            forbidden_values=self.assumptions.get('behaviour_values', []),
            horizon=self.config.horizon if self.config.horizon is not None else self.upperbound,
        )

    def plan_behaviour_parts(self, plan):
        """One emitted formula per dimension, in feature order — the structured form of
        plan_behaviour(), recorded so the planner can hand dimensions their own forbidden
        values back without re-parsing conjunction strings."""
        ltl_trace = []
        if len(plan.state_trace) == 0:
            self.env.reset()
            self.statistics.simulator_resets += 1
            plan.state_trace = self.env.simulate(plan.actions)
            self.statistics.simulator_walks += 1
        for t, state in list(enumerate(plan.state_trace))[1:]:
            state_info = {
                'timestep': t,
                'action_trace': plan.actions[:t],
                'state_trace': state
            }
            ltl_trace.append(self.__abstract_state_sequence_to_ltl__(state_info))
        return self.__extract_behaviour_parts__(plan, ltl_trace)

    def plan_behaviour(self, plan):
        behaviour = ' & '.join(self.plan_behaviour_parts(plan))
        return "false" if behaviour == "" else behaviour

    def check(self, assumptions, num_behaviours, deadline=None):
        """`deadline` is a time.monotonic() timestamp; the search raises TimeoutError past it."""
        self.assumptions = assumptions.copy()
        context = self.__build_search_context__()
        plans = self.solver.search(self.__check_assumptions__, num_behaviours, deadline, context=context)
        for idx, plan in enumerate(plans):
            parts = self.plan_behaviour_parts(plan)
            behaviour = ' & '.join(parts)
            setattr(plans[idx], 'behaviour', "false" if behaviour == "" else behaviour)
            setattr(plans[idx], 'behaviour_values', tuple(parts))
            setattr(plans[idx], 'actions_sequence_ltl', [self.rename_action(i,a) for i,a in enumerate(plan.actions)])
        return plans
