import time
from dataclasses import dataclass, field
from itertools import chain, combinations
from typing import Dict

from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan


def _literal_tuples(literals, width):
	"""All literal tuples of size 1..width, canonically ordered. The standard
	novelty of a state is the size of its smallest unseen tuple, so width-i
	admits a state on a new singleton as well as on a new pair."""
	ordered = sorted(literals, key=str)
	return chain.from_iterable(combinations(ordered, size) for size in range(1, width + 1))

@dataclass()
class TreeNode:
	state: object  = None
	action: object = None
	child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes
	after_novelty_pruning_child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes

class IWPlanner:
	def __init__(self, env, upperbound, factor_state, config=None, metrics=None):
		self.env = env
		self.upperbound = upperbound
		self.i   = None
		self.root_node = None
		self.factor_state = factor_state # this is call beack to the behaviour space to translate the state sequence to LTL formulae.
		self.config = config if config is not None else SearchConfig()
		self.metrics = metrics if metrics is not None else {}
		# Set by the behaviour space before search() when the matching modes are on.
		self.monitor_bank = None   # behaviour_monitor='dfa'
		self.value_engine = None   # value_pruning=True
		self.last_search_stats = {}

	def _bump(self, key, amount=1):
		self.metrics[key] = self.metrics.get(key, 0) + amount

	def search(self, assumptions, k, deadline=None):
		if self.config.novelty_rule == 'standard':
			# The standard rule enumerates literal i-tuples, so the iteration is
			# capped: combinations beyond pairs are combinatorial, and width 2 is
			# where the classical domains resolve. The width is also re-iterated on
			# every call instead of cached: each forbidden behaviour narrows the
			# search, so the width a later iteration needs can grow.
			for i in range(1, min(self.upperbound, self.config.standard_max_width + 1)):
				solutions = self.__bfs__(i, assumptions, k, deadline)
				if len(solutions) > 0:
					self.i = i
					return solutions
			return []
		if self.i is None:
			for i in range(1, self.upperbound):
				solutions = self.__bfs__(i, assumptions, k, deadline)
				if len(solutions) > 0:
					self.i = i if self.i is None else self.i
					return solutions
			return []
		else:
			return self.__bfs__(self.i, assumptions, k, deadline)

	def __bfs__(self, i, prune_node, get_k_solutions, deadline=None):
		# A bfs state will be a tuple of the state and the action that led to that state.
		# print(f"Searching for plans with i = {i}")
		cfg = self.config
		monitor = self.monitor_bank if cfg.behaviour_monitor == 'dfa' else None
		values = self.value_engine
		stats = {'width': i, 'expanded': 0, 'generated': 0, 'novelty_pruned': 0,
				 'behaviour_pruned': 0, 'plan_pruned': 0, 'trap_pruned': 0, 'value_pruned': 0}
		self.last_search_stats = stats
		queue = []
		visited = set()
		# Tuples of literal combinations already seen this search (standard rule).
		seen_tuples = set()
		init_state, info = self.env.reset()
		self._bump('resets')
		self.root_node = TreeNode(state=init_state.literals)
		q0 = monitor.initial() if monitor is not None else None
		v0 = values.initial_states() if values is not None else None
		if cfg.novelty_rule == 'standard':
			seen_tuples.update(_literal_tuples(init_state.literals, i))
		queue.append(([init_state], [], [], init_state.literals, q0, v0))
		try:
			return self.__expand__(i, queue, visited, seen_tuples, prune_node,
								   get_k_solutions, deadline, monitor, values, stats)
		finally:
			for key, amount in stats.items():
				if key != 'width':
					self._bump(key, amount)

	def __expand__(self, i, queue, visited, seen_tuples, prune_node, get_k_solutions,
				   deadline, monitor, values, stats):
		cfg = self.config
		collected_solutions = []
		while (len(queue) > 0):
			# The only effect of the deadline is to stop the search; which states get
			# explored before it fires is unchanged.
			if deadline is not None and time.monotonic() >= deadline:
				raise TimeoutError(f'Search exceeded the time budget ({i=}).')
			state_trace, action_trace, ltl_trace, literals_history, q_vec, value_states = queue.pop(0)
			state = state_trace[0]
			closed_key = state.literals if cfg.closed_list == 'literals' else (state.literals, q_vec)
			if closed_key in visited: continue
			visited.add(closed_key)

			# First locate the node in the tree.
			node = self.root_node
			for a in action_trace:
				assert a in node.child_nodes.keys(), 'This should not happen.'
				node = node.child_nodes[a]

			# if check_goal(state, init_state.goal):
			if self.env.is_goal(state):
				if monitor is None or not monitor.collect_blocked(ltl_trace[-1] if ltl_trace else {}):
					collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
					if (len(collected_solutions) >= get_k_solutions): break

			stats['expanded'] += 1
			# for action, successor_state in [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]:
			self._bump('simulator_calls')
			for action, successor_state in self.env.successors(state):
				stats['generated'] += 1
				node.child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				trace_info = {
					'timestep': len(state_trace),
					'action_trace': successor_action_trace,
					'state_trace': successor_state
				}
				entry = self.factor_state(trace_info)
				successor_ltl_trace    = ltl_trace + [entry] #[self.bspace.extract_trace(len(state_trace), successor_action_trace, successor_state)]
				successor_q = monitor.advance(q_vec, entry) if monitor is not None else None
				successor_values = values.advance(value_states, len(state_trace), action, entry) if values is not None else None

				# With the DFA monitor, behaviour pruning is a state-table lookup:
				# cheaper than the novelty test and the sound one, so it runs first.
				if monitor is not None:
					if monitor.plans_prune(entry):
						stats['plan_pruned'] += 1
						continue
					if monitor.behaviours_prune(successor_q):
						stats['trap_pruned' if monitor.trap_mode else 'behaviour_pruned'] += 1
						continue
					if values is not None and cfg.value_pruning and values.prune(successor_values):
						stats['value_pruned'] += 1
						continue
				# Novelty pruning.
				if cfg.novelty_rule == 'standard':
					new_tuples = set(_literal_tuples(successor_state.literals, i)) - seen_tuples
					if not new_tuples:
						stats['novelty_pruned'] += 1
						node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
						continue
					seen_tuples.update(new_tuples)
				elif len(frozenset(successor_state.literals) - literals_history) < i: # I need to check this with the authors.
					stats['novelty_pruned'] += 1
					node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
					continue
				# Behaviour pruning.
				if monitor is None:
					if prune_node(successor_ltl_trace):
						stats['behaviour_pruned'] += 1
						continue
					if values is not None and cfg.value_pruning and values.prune(successor_values):
						stats['value_pruned'] += 1
						continue
				if self.env.is_terminal(successor_state): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace,
							  frozenset.union(frozenset(successor_state.literals), literals_history),
							  successor_q, successor_values))
		return collected_solutions
