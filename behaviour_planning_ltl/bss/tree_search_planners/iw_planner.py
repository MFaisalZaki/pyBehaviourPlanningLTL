import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict

from behaviour_planning_ltl.bss.metrics import SearchMetrics
from behaviour_planning_ltl.bss.search_config import SearchConfig
from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan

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
		self.config  = config or SearchConfig()
		self.metrics = metrics or SearchMetrics()

	def search(self, pruner, k, deadline=None):
		# `pruner` is either the published trace callback (legacy path, taken whenever
		# the configuration is all-defaults) or a ConfiguredPruner (any flag set).
		configured = getattr(pruner, "is_configured", False)
		bfs = self.__bfs_configured__ if configured else self.__bfs__
		if self.i is None:
			for i in range(1, self.upperbound):
				solutions = bfs(i, pruner, k, deadline)
				if len(solutions) > 0:
					self.i = i if self.i is None else self.i
					return solutions
				if configured and self.config.novelty_rule == "standard" and not self._last_round_pruned_novelty:
					# Nothing was novelty-pruned at this width, so widening admits no
					# new state: the space is exhausted.
					break
			return []
		else:
			return bfs(self.i, pruner, k, deadline)

	def __bfs__(self, i, prune_node, get_k_solutions, deadline=None):
		# The published search, byte-for-byte (metrics counters aside): FIFO BFS, closed
		# list on state.literals alone, path-based novelty, novelty before behaviour.
		self.metrics.searches += 1
		queue = []
		collected_solutions = []
		visited = set()
		init_state, info = self.env.reset()
		self.metrics.resets += 1
		self.root_node = TreeNode(state=init_state.literals)
		queue.append(([init_state], [], [], init_state.literals))
		while (len(queue) > 0):
			# The only effect of the deadline is to stop the search; which states get
			# explored before it fires is unchanged.
			if deadline is not None and time.monotonic() >= deadline:
				raise TimeoutError(f'Search exceeded the time budget ({i=}).')
			state_trace, action_trace, ltl_trace, literals_history = queue.pop(0)
			state = state_trace[0]
			if state.literals in visited: continue
			visited.add(state.literals)

			# First locate the node in the tree.
			node = self.root_node
			for a in action_trace:
				assert a in node.child_nodes.keys(), 'This should not happen.'
				node = node.child_nodes[a]

			# if check_goal(state, init_state.goal):
			if self.env.is_goal(state):
				collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
				if (len(collected_solutions) >= get_k_solutions): break

			# for action, successor_state in [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]:
			self.metrics.successor_expansions += 1
			for action, successor_state in self.env.successors(state):
				self.metrics.nodes_generated += 1
				node.child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				trace_info = {
					'timestep': len(state_trace),
					'action_trace': successor_action_trace,
					'state_trace': successor_state
				}
				successor_ltl_trace    = ltl_trace + [self.factor_state(trace_info)] #[self.bspace.extract_trace(len(state_trace), successor_action_trace, successor_state)]
				# Novelty pruning.
				if len(frozenset(successor_state.literals) - literals_history) < i: # I need to check this with the authors.
					node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
					self.metrics.nodes_pruned_novelty += 1
					continue
				# Behaviour pruning.
				if prune_node(successor_ltl_trace):
					self.metrics.nodes_pruned_behaviour += 1
					continue
				if self.env.is_terminal(successor_state): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history)))
		return collected_solutions

	def __bfs_configured__(self, i, pruner, get_k_solutions, deadline=None):
		"""The flag-gated variant. Structure mirrors the published search; every
		difference is switched by a SearchConfig field (see search_config.py)."""
		cfg = self.config
		self.metrics.searches += 1
		self._last_round_pruned_novelty = False
		queue = []
		collected_solutions = []
		visited = set()
		seen_tuples = set()  # standard novelty: atom tuples seen anywhere this search

		def standard_novel(literals):
			atoms = sorted(literals)
			novel = False
			for size in range(1, min(i, len(atoms)) + 1):
				for combo in combinations(atoms, size):
					if combo not in seen_tuples:
						novel = True
						break
				if novel:
					break
			if novel:
				for size in range(1, min(i, len(atoms)) + 1):
					seen_tuples.update(combinations(atoms, size))
			return novel

		init_state, info = self.env.reset()
		self.metrics.resets += 1
		self.root_node = TreeNode(state=init_state.literals)
		if cfg.novelty_rule == "standard":
			standard_novel(init_state.literals)
		ms0 = pruner.initial_mstate()
		summaries0 = pruner.initial_summaries()
		queue.append(([init_state], [], ms0, summaries0, init_state.literals))
		while (len(queue) > 0):
			if deadline is not None and time.monotonic() >= deadline:
				raise TimeoutError(f'Search exceeded the time budget ({i=}).')
			state_trace, action_trace, ms, summaries, literals_history = queue.pop(0)
			state = state_trace[0]
			closed_key = (state.literals, pruner.signature(ms, summaries))
			if closed_key in visited: continue
			visited.add(closed_key)

			node = self.root_node
			for a in action_trace:
				assert a in node.child_nodes.keys(), 'This should not happen.'
				node = node.child_nodes[a]

			if self.env.is_goal(state):
				collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
				if (len(collected_solutions) >= get_k_solutions): break

			self.metrics.successor_expansions += 1
			for action, successor_state in self.env.successors(state):
				self.metrics.nodes_generated += 1
				node.child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				trace_info = {
					'timestep': len(state_trace),
					'action_trace': successor_action_trace,
					'state_trace': successor_state
				}
				atoms = self.factor_state(trace_info)
				successor_ms = pruner.advance(ms, atoms)
				successor_summaries = pruner.step_summaries(summaries, len(state_trace), successor_action_trace, successor_state)

				checks = ["novelty", "behaviour"] if cfg.check_order == "novelty_first" else ["behaviour", "novelty"]
				pruned = False
				for check in checks:
					if check == "novelty":
						if cfg.novelty_rule == "legacy":
							keep = len(frozenset(successor_state.literals) - literals_history) >= i
						else:
							keep = standard_novel(successor_state.literals)
						if not keep:
							node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
							self.metrics.nodes_pruned_novelty += 1
							self._last_round_pruned_novelty = True
							pruned = True
							break
					else:
						if pruner.forbidden(successor_ms, atoms):
							self.metrics.nodes_pruned_behaviour += 1
							pruned = True
							break
						if pruner.doomed(successor_ms):
							self.metrics.nodes_pruned_trap += 1
							pruned = True
							break
						if pruner.value_pruned(successor_summaries):
							self.metrics.nodes_pruned_value += 1
							pruned = True
							break
				if pruned: continue
				if self.env.is_terminal(successor_state): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ms, successor_summaries, frozenset.union(frozenset(successor_state.literals), literals_history)))
		return collected_solutions
