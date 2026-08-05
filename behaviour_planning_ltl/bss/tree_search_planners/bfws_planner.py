"""Best-First Width Search over the behaviour space.

IW uses novelty as a *filter*: states failing the test are discarded, the
survivors sit in a FIFO with no preference among them, and IW(k) is
incomplete for fixed k. BFWS uses novelty as a *sort key* in a best-first
search, so nothing is discarded and completeness holds for any width. The
essential trick is that novelty is computed relative to a partition of the
state space — here the pair (#unachieved goals, behaviour cell) — so each
partition carries its own novelty budget and exploration renews as the
search progresses instead of stalling once globally-novel atoms run out.

Nodes are ordered by ⟨w, #g, h_B⟩:

- w — novelty within the partition (1: the state carries an atom unseen in
  its partition, 2: otherwise). Partitioned on the *cell*, not on binned
  h_B: two nodes heading for different unfilled cells must not share a
  novelty budget merely because they are equidistant from their targets.
- #g — unachieved goal count. It is monotone toward the goal; h_B is
  orthogonal to goal progress and cannot substitute for it. When no
  dimension exposes a goal signal (simulators with only `is_goal`), this
  coordinate is constant and the order degrades to ⟨w_cell, h_B⟩ — a
  missing goal signal, not h_B replacing it.
- h_B — the forbidden-behaviour heuristic, breaking ties among nodes
  equally close to a goal.

BFWS always uses the correct novelty test — an atom unseen within the
partition — never the legacy IW rule. Insertion order breaks remaining
ties, so the search is deterministic.
"""

import heapq
import time
from collections import defaultdict

from behaviour_planning_ltl.bss.search_config import DEFAULT_CONFIG
from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan


class BFWSPlanner:
    def __init__(self, env, upperbound, factor_state, config=None):
        self.env = env
        self.upperbound = upperbound  # kept for signature parity with IWPlanner; BFWS has no width loop
        self.factor_state = factor_state
        self.config = config if config is not None else DEFAULT_CONFIG
        self.stats = {}

    def search(self, assumptions, k, deadline=None, context=None):
        """`assumptions` is the prune callable, as in IWPlanner; with a
        context carrying compiled monitors the prune is a table lookup
        instead."""
        self.stats = {'expansions': 0, 'generated': 0}
        prune_node = assumptions
        use_dfa = context is not None and context.monitors is not None
        early = self.config.early_prune and context is not None and context.forbidden_index is not None

        collected_solutions = []
        closed = set()
        partition_atoms = defaultdict(set)
        heap = []
        counter = 0

        init_state, info = self.env.reset()
        root_q = context.initial_monitor_states() if use_dfa else ()
        root_prefix = {'action_trace': [], 'ltl_trace': [], 'state': init_state}
        root_partition = self.__partition__(context, init_state, root_prefix)
        partition_atoms[root_partition].update(init_state.literals)
        heapq.heappush(heap, (1, root_partition[0], self.__heuristic__(context, root_prefix), counter,
                              ([init_state], [], [], root_q)))

        while heap:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('Search exceeded the time budget (bfws).')
            _, _, _, _, payload = heapq.heappop(heap)
            state_trace, action_trace, ltl_trace, qvec = payload
            state = state_trace[0]
            key = (state.literals, qvec)
            if key in closed: continue
            closed.add(key)

            if self.env.is_goal(state):
                collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
                if len(collected_solutions) >= k: break

            self.stats['expansions'] += 1
            for action, successor_state in self.env.successors(state):
                self.stats['generated'] += 1
                successor_state_trace = [successor_state] + state_trace
                successor_action_trace = action_trace + [action]
                trace_info = {
                    'timestep': len(state_trace),
                    'action_trace': successor_action_trace,
                    'state_trace': successor_state,
                }
                symbol = self.factor_state(trace_info)
                successor_ltl_trace = ltl_trace + [symbol]
                successor_q = context.step_monitors(qvec, symbol) if use_dfa else ()

                prefix = {
                    'action_trace': successor_action_trace,
                    'ltl_trace': successor_ltl_trace,
                    'state': successor_state,
                }
                # Behaviour pruning first (the sound check), so pruned states
                # never consume a partition's novelty budget.
                if use_dfa:
                    if context.is_forbidden(successor_q, symbol): continue
                else:
                    if prune_node(successor_ltl_trace): continue
                if early and context.forbidden_index.should_prune(prefix): continue
                if self.env.is_terminal(successor_state): continue

                partition = self.__partition__(context, successor_state, prefix)
                atoms = partition_atoms[partition]
                novelty = 1 if any(literal not in atoms for literal in successor_state.literals) else 2
                atoms.update(successor_state.literals)

                counter += 1
                heapq.heappush(heap, (novelty, partition[0], self.__heuristic__(context, prefix), counter,
                                      (successor_state_trace, successor_action_trace, successor_ltl_trace, successor_q)))
        return collected_solutions

    def __partition__(self, context, state, prefix):
        """(#unachieved goals, behaviour cell); both fall back to constants
        when no dimension supplies them, coarsening rather than breaking."""
        if context is None:
            return (0, ())
        goals = context.goal_count(state)
        return (0 if goals is None else goals, context.cell_of(prefix))

    def __heuristic__(self, context, prefix):
        if context is None:
            return 0
        return context.heuristic(prefix)
