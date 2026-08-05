"""Best-First Width Search over the behaviour space (SearchConfiguration(search='bfws')).

IW uses novelty as a filter: states failing the test are discarded, the survivors sit in
a FIFO with no preference among them, and IW(k) is incomplete for fixed k. BFWS uses
novelty as a sort key in a best-first search — nothing is discarded, so completeness
holds (over the configured closed list) for any width. The essential trick is that
novelty is computed relative to a PARTITION of the state space, here the pair

    (#g unachieved goals, behaviour cell)

so each partition carries its own novelty budget and exploration renews as goals are
achieved and new behaviour cells are entered, instead of stalling once globally-novel
atoms run out. The heap orders by

    < w_(#g, cell),  #g,  h_B >

novelty first; then #g, which is monotone toward the goal and which h_B — orthogonal to
goal progress — cannot substitute for; h_B last, breaking ties among nodes equally close
to a goal. For simulators exposing no goal structure (only is_goal), the order degrades
to < w_cell, h_B >: that is "no goal signal available", not h_B replacing #g.

The novelty test here is the standard one — an atom unseen within the node's partition —
not the published path-based rule; a best-first w needs a correct test. Behaviour
pruning runs through the compiled monitors (BFWS always carries a monitor state), the
returned-plan filter through the atom-set subset test, and prune_early / h_B through the
dimensions' reachable_values() when enabled. Nothing else prunes: novelty only orders.

Partition-count guard: fine cells mean nearly every node looks novel and w stops
discriminating. The built-in dimensions therefore keep cells coarse (cost contributes no
cell at all); refine only if search collapses onto one behaviour.
"""

import heapq
import time

from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan


def make_goal_counter(env):
    """Best-effort #g. Three tiers: a simulator that counts for us, PDDLGym's goal
    literals, or nothing (None -> the no-goal-signal ordering)."""
    counter = getattr(env, 'unachieved_goal_count', None)
    if callable(counter):
        return counter
    try:
        problems = env.envobj.env.problems
        problem_idx = env.envobj.env._problem_idx
        goals = list(problems[problem_idx].goal.literals)
    except (AttributeError, IndexError, TypeError):
        return None

    def count_unachieved(state):
        missing = 0
        for goal in goals:
            if goal.is_negative:
                missing += goal.positive in state.literals
            else:
                missing += goal not in state.literals
        return missing

    return count_unachieved


class BFWSPlanner:
    def __init__(self, env, upperbound, factor_state, config=None):
        self.env = env
        self.upperbound = upperbound
        self.factor_state = factor_state
        self.config = config
        self.goal_counter = make_goal_counter(env)

    def search(self, assumptions, k, deadline=None, context=None):
        assert context is not None, 'BFWS needs the SearchContext (monitors, cells, h_B)'
        return self.__best_first__(assumptions, k, deadline, context)

    def __best_first__(self, prune_node, get_k_solutions, deadline, context):
        config = context.config
        stats = context.statistics
        monitors = context.monitors if context.monitors_active else None
        track_dims = context.tracks_dimensions
        pair_key = config.closed_list == 'literals-and-monitor'
        stats.search_rounds += 1

        # Per-partition seen-atom sets; novelty is w.r.t. the partition, never global.
        partition_atoms = {}

        def priority(state, goal_count, cell, dim_states):
            key = (goal_count, cell)
            seen = partition_atoms.setdefault(key, set())
            atoms = set(state.literals)
            novel = not atoms <= seen
            if novel:
                seen |= atoms
            w = 1 if novel else 2
            h = context.heuristic_value(dim_states)
            if goal_count is None:
                return (w, h)
            return (w, goal_count, h)

        collected_solutions = []
        visited = set()
        counter = 0  # heap tie-break: FIFO among equal priorities, and determinism

        init_state, info = self.env.reset()
        stats.simulator_resets += 1
        mstate = monitors.initial if monitors is not None else None
        dim_states = context.initial_dimension_states() if track_dims else None
        goal_count = self.goal_counter(init_state) if self.goal_counter else None
        cell = context.cell_of(dim_states) if dim_states is not None else ()

        heap = [(priority(init_state, goal_count, cell, dim_states), counter,
                 [init_state], [], mstate, dim_states)]
        while heap:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('Search exceeded the time budget (bfws).')
            _, _, state_trace, action_trace, mstate, dim_states = heapq.heappop(heap)
            state = state_trace[0]
            closed_key = (state.literals, mstate) if pair_key else state.literals
            if closed_key in visited: continue
            visited.add(closed_key)
            stats.nodes_expanded += 1

            if self.env.is_goal(state):
                collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
                stats.record_discovery('plan')
                if len(collected_solutions) >= get_k_solutions: break

            stats.simulator_calls += 1
            for action, successor_state in self.env.successors(state):
                stats.nodes_generated += 1
                successor_action_trace = action_trace + [action]
                trace_info = {
                    'timestep': len(state_trace),
                    'action_trace': successor_action_trace,
                    'state_trace': successor_state,
                }
                obs = self.factor_state(trace_info)
                successor_mstate = monitors.step(mstate, obs) if monitors is not None else None
                successor_dim_states = (
                    context.advance_dimension_states(dim_states, obs)
                    if dim_states is not None else None
                )

                # Behaviour pruning is the sound cut and a table lookup — first.
                if monitors is not None and context.behaviour_prunes(successor_mstate):
                    stats.pruned_by_behaviour += 1
                    continue
                if context.plans_prune(obs):
                    stats.pruned_by_behaviour += 1
                    continue
                if context.early_prunes(successor_mstate, successor_dim_states):
                    stats.pruned_early += 1
                    continue
                if self.env.is_terminal(successor_state): continue

                successor_goal_count = (
                    self.goal_counter(successor_state) if self.goal_counter else None
                )
                successor_cell = (
                    context.cell_of(successor_dim_states)
                    if successor_dim_states is not None else ()
                )
                counter += 1
                heapq.heappush(heap, (
                    priority(successor_state, successor_goal_count, successor_cell, successor_dim_states),
                    counter,
                    [successor_state] + state_trace,
                    successor_action_trace,
                    successor_mstate,
                    successor_dim_states,
                ))
        return collected_solutions
