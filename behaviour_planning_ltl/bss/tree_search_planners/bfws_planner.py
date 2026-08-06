"""Best-First Width Search over the behaviour space.

IW uses novelty as a *filter*: states failing the test are discarded, survivors sit in
a FIFO with no preference among them, and IW(k) is incomplete for fixed k. BFWS uses
novelty as a *sort key* in best-first search, so nothing is discarded and completeness
holds for any width. Novelty here is computed relative to a partition of the state
space — the pair (#unachieved goals, behaviour cell) — so each partition carries its own
novelty budget and exploration is renewed as the search progresses instead of stalling
once globally-novel atoms run out.

Open-list key: <w_(#g,cell), #g, h_B>.
- w first: 1 if the state contains an atom unseen within its partition, else 2 — the
  standard (correct) width-1 test, not the published path-based rule.
- #g second: unachieved goal count. It is monotone toward the goal; h_B is orthogonal to
  goal progress and cannot substitute for it.
- h_B last, breaking ties among nodes equally close to a goal.

When the simulator exposes no goal structure (no ``unachieved_goals`` on the environment
and no goal-ordering dimension), the key degrades to <w_cell, h_B> — no goal signal
available, not h_B replacing #g.

With ``collect='archive'`` one search fills many behaviour cells: solutions are
deduplicated by value tuple and newly found behaviours are forbidden on the fly (at the
value level — the formula monitor compiled at search start is not mutated mid-run), so
the outer forbid loop collapses into the search.
"""

import time
from heapq import heappop, heappush
from itertools import count

from behaviour_planning_ltl.bss.metrics import SearchMetrics
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan


class BFWSPlanner:
    def __init__(self, env, factor_state, config=None, metrics=None, goal_counter=None):
        self.env = env
        self.factor_state = factor_state
        self.config = config or SearchConfig(planner="bfws")
        self.metrics = metrics or SearchMetrics()
        self.goal_counter = goal_counter

    def search(self, pruner, k, deadline=None):
        assert getattr(pruner, "is_configured", False), "BFWSPlanner needs a ConfiguredPruner"
        self.metrics.searches += 1
        heap = []
        tiebreak = count()  # FIFO among equal keys, and keeps nodes out of comparisons
        visited = set()
        partition_atoms = {}  # (goal count, behaviour cell) -> atoms seen in that partition
        collected_solutions = []
        collected_values = set()

        init_state, info = self.env.reset()
        self.metrics.resets += 1
        ms0 = pruner.initial_mstate()
        summaries0 = pruner.initial_summaries()

        def goals_unachieved(state):
            return self.goal_counter(state) if self.goal_counter is not None else None

        def novelty(state, goal_count, cell):
            seen = partition_atoms.setdefault((goal_count, cell), set())
            width = 1 if any(atom not in seen for atom in state.literals) else 2
            seen.update(state.literals)
            return width

        def push(state_trace, action_trace, ms, summaries):
            state = state_trace[0]
            goal_count = goals_unachieved(state)
            cell = pruner.partition_cell(summaries)
            w = novelty(state, goal_count, cell)
            h = pruner.heuristic(summaries)
            key = (w, goal_count, h) if goal_count is not None else (w, h)
            heappush(heap, (key, next(tiebreak), state_trace, action_trace, ms, summaries))

        push([init_state], [], ms0, summaries0)
        while heap:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('Search exceeded the time budget (bfws).')
            _, _, state_trace, action_trace, ms, summaries = heappop(heap)
            state = state_trace[0]
            closed_key = (state.literals, pruner.signature(ms, summaries))
            if closed_key in visited: continue
            visited.add(closed_key)

            if self.env.is_goal(state):
                if pruner.archive_collect:
                    values = pruner.values_at_goal(summaries)
                    if values not in collected_values and values not in pruner.archive.forbidden_tuples:
                        collected_values.add(values)
                        pruner.record_found(values)
                        collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
                else:
                    collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
                if len(collected_solutions) >= k: break

            self.metrics.successor_expansions += 1
            for action, successor_state in self.env.successors(state):
                self.metrics.nodes_generated += 1
                successor_action_trace = action_trace + [action]
                trace_info = {
                    'timestep': len(state_trace),
                    'action_trace': successor_action_trace,
                    'state_trace': successor_state,
                }
                atoms = self.factor_state(trace_info)
                successor_ms = pruner.advance(ms, atoms)
                # Behaviour before novelty: the monitor lookup is the cheap, sound test,
                # and in BFWS novelty is an ordering, never a filter.
                if pruner.forbidden(successor_ms, atoms):
                    self.metrics.nodes_pruned_behaviour += 1
                    continue
                if pruner.doomed(successor_ms):
                    self.metrics.nodes_pruned_trap += 1
                    continue
                successor_summaries = pruner.step_summaries(summaries, len(state_trace), successor_action_trace, successor_state)
                if pruner.value_pruned(successor_summaries):
                    self.metrics.nodes_pruned_value += 1
                    continue
                if self.env.is_terminal(successor_state): continue
                push([successor_state] + state_trace, successor_action_trace, successor_ms, successor_summaries)
        return collected_solutions
