import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict

from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan

@dataclass()
class TreeNode:
	state: object  = None
	action: object = None
	child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes
	after_novelty_pruning_child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes

class IWPlanner:
	def __init__(self, env, upperbound, factor_state, config=None):
		self.env = env
		self.upperbound = upperbound
		self.i   = None
		self.root_node = None
		self.factor_state = factor_state # this is call beack to the behaviour space to translate the state sequence to LTL formulae.
		self.config = config

	def search(self, assumptions, k, deadline=None, context=None):
		if self.i is None:
			for i in range(1, self.upperbound):
				solutions = self.__bfs__(i, assumptions, k, deadline, context)
				if len(solutions) > 0:
					self.i = i if self.i is None else self.i
					return solutions
			return []
		else:
			return self.__bfs__(self.i, assumptions, k, deadline, context)

	def __is_novel_classic__(self, literals, i, seen_tuples):
		"""The standard IW test: a state is novel iff it contains a tuple of at most i
		atoms never seen before in this iteration — so width widens as i grows, which is
		what search() assumes when it iterates i upward. Kept behind
		SearchConfiguration(novelty_rule='classic'); the default remains the published
		path-based rule below, inverted as it is (docs/05-troubleshooting.md)."""
		atoms = sorted(literals, key=str)
		fresh = []
		for size in range(1, min(i, len(atoms)) + 1):
			for combo in combinations(atoms, size):
				if combo not in seen_tuples:
					fresh.append(combo)
		if not fresh:
			return False
		seen_tuples.update(fresh)
		return True

	def __bfs__(self, i, prune_node, get_k_solutions, deadline=None, context=None):
		# A bfs state will be a tuple of the state and the action that led to that state.
		# print(f"Searching for plans with i = {i}")
		config = context.config if context is not None else None
		stats  = context.statistics if context is not None else None
		# Monitor mode: behaviours ride on the node as one DFA state per formula, advanced
		# per step, and the forbidden-plan test is an atom-subset lookup. Trace mode keeps
		# the published prune_node(prefix) callback. Same nodes pruned either way; the
		# check order differs (see below).
		use_monitor  = config is not None and config.uses_monitor and context.monitors_active
		track_dims   = context is not None and config is not None and context.tracks_dimensions
		classic_rule = config is not None and config.novelty_rule == 'classic'
		pair_key     = config is not None and config.closed_list == 'literals-and-monitor'
		queue = []
		collected_solutions = []
		visited = set()
		seen_tuples = set()
		if stats is not None: stats.search_rounds += 1
		init_state, info = self.env.reset()
		if stats is not None: stats.simulator_resets += 1
		self.root_node = TreeNode(state=init_state.literals)
		mstate     = context.monitors.initial if use_monitor else None
		dim_states = context.initial_dimension_states() if track_dims else None
		queue.append(([init_state], [], [], init_state.literals, mstate, dim_states))
		while (len(queue) > 0):
			# The only effect of the deadline is to stop the search; which states get
			# explored before it fires is unchanged.
			if deadline is not None and time.monotonic() >= deadline:
				raise TimeoutError(f'Search exceeded the time budget ({i=}).')
			state_trace, action_trace, ltl_trace, literals_history, mstate, dim_states = queue.pop(0)
			state = state_trace[0]
			closed_key = (state.literals, mstate) if pair_key else state.literals
			if closed_key in visited: continue
			visited.add(closed_key)
			if stats is not None: stats.nodes_expanded += 1

			# First locate the node in the tree.
			node = self.root_node
			for a in action_trace:
				assert a in node.child_nodes.keys(), 'This should not happen.'
				node = node.child_nodes[a]

			# if check_goal(state, init_state.goal):
			if self.env.is_goal(state):
				collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
				if stats is not None: stats.record_discovery('plan')
				if (len(collected_solutions) >= get_k_solutions): break

			if stats is not None: stats.simulator_calls += 1
			# for action, successor_state in [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]:
			for action, successor_state in self.env.successors(state):
				if stats is not None: stats.nodes_generated += 1
				node.child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				trace_info = {
					'timestep': len(state_trace),
					'action_trace': successor_action_trace,
					'state_trace': successor_state
				}
				obs = self.factor_state(trace_info)
				successor_mstate     = context.monitors.step(mstate, obs) if use_monitor else None
				successor_dim_states = context.advance_dimension_states(dim_states, obs) if track_dims else None
				# Trace mode appends to the running prefix; monitor mode carries no
				# prefix at all — that is the point of compiling.
				successor_ltl_trace  = ltl_trace + [obs] if not use_monitor else None

				if use_monitor:
					# Behaviour pruning first: once it is a table lookup it is cheaper
					# than the novelty set difference, and it is the sound check.
					if context.behaviour_prunes(successor_mstate) or context.plans_prune(obs):
						if stats is not None: stats.pruned_by_behaviour += 1
						continue
					if context.early_prunes(successor_mstate, successor_dim_states):
						if stats is not None: stats.pruned_early += 1
						continue
					if classic_rule:
						if not self.__is_novel_classic__(successor_state.literals, i, seen_tuples):
							if stats is not None: stats.pruned_by_novelty += 1
							node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
							continue
					elif len(frozenset(successor_state.literals) - literals_history) < i:
						if stats is not None: stats.pruned_by_novelty += 1
						node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
						continue
				else:
					# The published order: novelty, then behaviours over the prefix.
					if classic_rule:
						if not self.__is_novel_classic__(successor_state.literals, i, seen_tuples):
							if stats is not None: stats.pruned_by_novelty += 1
							node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
							continue
					elif len(frozenset(successor_state.literals) - literals_history) < i: # I need to check this with the authors.
						if stats is not None: stats.pruned_by_novelty += 1
						node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
						continue
					# Behaviour pruning.
					if prune_node(successor_ltl_trace):
						if stats is not None: stats.pruned_by_behaviour += 1
						continue
					if context is not None and context.early_prunes(successor_mstate, successor_dim_states):
						if stats is not None: stats.pruned_early += 1
						continue
				if self.env.is_terminal(successor_state): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history), successor_mstate, successor_dim_states))
		return collected_solutions
