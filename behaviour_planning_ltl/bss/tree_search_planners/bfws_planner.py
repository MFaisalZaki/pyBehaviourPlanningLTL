"""Best-First Width Search over the behaviour space.

Where IW uses novelty as a *filter* (states failing the test are discarded and
the survivors sit in a FIFO), BFWS uses it as a *sort key* in a best-first
search: nothing is discarded, so completeness holds for any width. Novelty is
computed **relative to a partition** of the state space — here the pair
(#unachieved goals, behaviour cell) — so each partition carries its own novelty
budget and exploration is renewed as the search progresses instead of stalling
once globally-novel atoms run out.

The heap orders nodes by ⟨ w_(#g, cell), #g, h_B ⟩:

* ``w``  — 1 if the state contains an atom unseen within its partition, else 2.
  The partition is the *cell* (the attraction target when h_B='attract', the
  committed projection otherwise), never binned h_B: two nodes heading for
  different unfilled cells must not share a novelty budget merely because they
  are equidistant from their targets. Cost stays out of the cell so partitions
  stay coarse (one budget per depth would make everything look novel).
* ``#g`` — unachieved goal count. Monotone toward the goal; h_B is orthogonal
  to goal progress and cannot substitute for it.
* ``h_B``— the §2 heuristic ('coverage' or 'attract'), breaking ties among
  nodes equally close to a goal.

For simulators with no goal structure (only ``is_goal``), #g is unavailable and
the key degrades to ⟨w_cell, h_B⟩ — no goal signal available, not h_B replacing
it.
"""

import heapq
import time

from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.tree_search_planners.iw_planner import TreeNode
from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan


def discover_goal_literals(env):
    """The goal literals of the wrapped problem, or None when the simulator
    exposes no goal structure (then only ``is_goal`` guides the search)."""
    probe = getattr(env, "goal_literals", None)
    if callable(probe):
        try:
            goals = list(probe())
        except Exception:
            return None
        return goals or None
    try:  # the PDDLGymEnv shape used by GoalPredicatesOrderingTreeSearch
        inner = env.envobj.env
        problem = inner.problems[inner._problem_idx]
        return list(problem.goal.literals) or None
    except Exception:
        return None


def unachieved_goal_count(goals, literals):
    count = 0
    for goal in goals:
        if getattr(goal, "is_negative", False):
            satisfied = goal.positive not in literals
        else:
            satisfied = goal in literals
        if not satisfied:
            count += 1
    return count


class BFWSPlanner:
    """Drop-in alternative to IWPlanner: same constructor, same search() contract."""

    def __init__(self, env, upperbound, factor_state, config=None, metrics=None):
        self.env = env
        self.upperbound = upperbound
        self.factor_state = factor_state
        self.config = config if config is not None else SearchConfig()
        self.metrics = metrics if metrics is not None else {}
        self.root_node = None
        self.monitor_bank = None
        self.value_engine = None
        self.last_search_stats = {}
        self.goal_literals = discover_goal_literals(env)

    def _bump(self, key, amount=1):
        self.metrics[key] = self.metrics.get(key, 0) + amount

    def _goal_count(self, state):
        if self.goal_literals is None:
            return 0
        return unachieved_goal_count(self.goal_literals, state.literals)

    def _guidance(self, value_states):
        """(h_B, partition cell) for a node, per the configured heuristic."""
        engine = self.value_engine
        if engine is None or not engine.guiding:
            return 0, ()
        if self.config.heuristic == "attract":
            distance, target = engine.attraction(value_states)
            return distance, engine.partition_cell(value_states, target)
        if self.config.heuristic == "coverage":
            return engine.coverage(value_states), engine.partition_cell(value_states)
        return 0, engine.partition_cell(value_states)

    def search(self, prune_node, k, deadline=None):
        stats = {'expanded': 0, 'generated': 0, 'not_novel': 0,
                 'behaviour_pruned': 0, 'plan_pruned': 0, 'trap_pruned': 0,
                 'value_pruned': 0, 'partitions': 0}
        self.last_search_stats = stats
        try:
            return self.__sweep__(prune_node, k, deadline, stats)
        finally:
            for key, amount in stats.items():
                self._bump(key, amount)

    def __sweep__(self, prune_node, k, deadline, stats):
        cfg = self.config
        monitor = self.monitor_bank if cfg.behaviour_monitor == "dfa" else None
        values = self.value_engine

        init_state, info = self.env.reset()
        self._bump('resets')
        self.root_node = TreeNode(state=init_state.literals)

        q0 = monitor.initial() if monitor is not None else None
        v0 = values.initial_states() if values is not None else None

        partition_atoms = {}

        def novelty(goal_count, cell, literals):
            key = (goal_count, cell)
            seen = partition_atoms.get(key)
            if seen is None:
                seen = partition_atoms[key] = set()
                stats['partitions'] += 1
            fresh = not seen.issuperset(literals)
            seen.update(literals)
            return 1 if fresh else 2

        collected_solutions = []
        collected_cells = set()
        visited = set()
        heap = []
        sequence = 0

        g0 = self._goal_count(init_state)
        h0, cell0 = self._guidance(v0)
        w0 = novelty(g0, cell0, init_state.literals)
        heapq.heappush(heap, ((w0, g0, h0, 0), ([init_state], [], [], q0, v0)))

        while heap:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('Search exceeded the time budget (bfws).')
            _, payload = heapq.heappop(heap)
            state_trace, action_trace, ltl_trace, q_vec, value_states = payload
            state = state_trace[0]
            closed_key = state.literals if cfg.closed_list == 'literals' else (state.literals, q_vec)
            if closed_key in visited:
                continue
            visited.add(closed_key)

            node = self.root_node
            for a in action_trace:
                assert a in node.child_nodes.keys(), 'This should not happen.'
                node = node.child_nodes[a]

            if self.env.is_goal(state) and (
                    monitor is None or not monitor.collect_blocked(ltl_trace[-1] if ltl_trace else {})):
                cell = None
                if values is not None and cfg.fill_cells_per_search:
                    cell = values.exact_cell(value_states)
                if cell is None:
                    collected_solutions.append(
                        TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
                elif cell not in collected_cells and cell not in values.forbidden_cells:
                    collected_cells.add(cell)
                    collected_solutions.append(
                        TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
                if len(collected_solutions) >= k:
                    break

            stats['expanded'] += 1
            self._bump('simulator_calls')
            for action, successor_state in self.env.successors(state):
                stats['generated'] += 1
                node.child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
                successor_state_trace = [successor_state] + state_trace
                successor_action_trace = action_trace + [action]
                trace_info = {
                    'timestep': len(state_trace),
                    'action_trace': successor_action_trace,
                    'state_trace': successor_state,
                }
                entry = self.factor_state(trace_info)
                successor_ltl_trace = ltl_trace + [entry]
                successor_q = monitor.advance(q_vec, entry) if monitor is not None else None
                successor_values = values.advance(value_states, len(state_trace), action, entry) \
                    if values is not None else None

                # Behaviour pruning first: with the monitor it is a table lookup,
                # and it is the sound cut — novelty here only *orders*.
                if monitor is not None:
                    if monitor.plans_prune(entry):
                        stats['plan_pruned'] += 1
                        continue
                    if monitor.behaviours_prune(successor_q):
                        stats['trap_pruned' if monitor.trap_mode else 'behaviour_pruned'] += 1
                        continue
                elif prune_node(successor_ltl_trace):
                    stats['behaviour_pruned'] += 1
                    continue
                if values is not None and cfg.value_pruning and values.prune(successor_values):
                    stats['value_pruned'] += 1
                    continue
                if self.env.is_terminal(successor_state):
                    continue

                goal_count = self._goal_count(successor_state)
                h, cell = self._guidance(successor_values)
                w = novelty(goal_count, cell, successor_state.literals)
                if w > 1:
                    stats['not_novel'] += 1
                sequence += 1
                heapq.heappush(heap, ((w, goal_count, h, sequence),
                                      (successor_state_trace, successor_action_trace,
                                       successor_ltl_trace, successor_q, successor_values)))
        return collected_solutions
