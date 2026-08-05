import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict

from behaviour_planning_ltl.bss.search_config import DEFAULT_CONFIG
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
		self.config = config if config is not None else DEFAULT_CONFIG
		self.stats = {}

	def search(self, assumptions, k, deadline=None, context=None):
		self.stats = {'expansions': 0, 'generated': 0, 'expansions_by_i': {}}
		if self.config.novelty_rule == 'standard':
			# The corrected test iterates 1, 2, then an unfiltered BFS round:
			# each step admits strictly more states, and the last one is
			# complete, so nothing beyond it can help. The width found for
			# one assumption set is not cached for the next — a later,
			# more-forbidden search may need a wider pass than the first
			# one did, and re-running a cheap i=1 round costs little.
			for i in range(1, min(self.upperbound, 3) + 1):
				solutions = self.__bfs__(i, assumptions, k, deadline, context)
				if len(solutions) > 0:
					return solutions
			return []
		if self.i is None:
			for i in range(1, self.upperbound):
				solutions = self.__bfs__(i, assumptions, k, deadline, context)
				if len(solutions) > 0:
					self.i = i if self.i is None else self.i
					return solutions
			return []
		else:
			return self.__bfs__(self.i, assumptions, k, deadline, context)

	def __bfs__(self, i, prune_node, get_k_solutions, deadline=None, context=None):
		# A bfs state will be a tuple of the state and the action that led to that state.
		# print(f"Searching for plans with i = {i}")
		use_dfa  = context is not None and context.monitors is not None
		early    = self.config.early_prune and context is not None and context.forbidden_index is not None
		standard = self.config.novelty_rule == 'standard'
		queue = []
		collected_solutions = []
		visited = set()
		seen_tuples = set()  # the corrected novelty test's table; unused under the legacy rule
		expanded_here = 0
		init_state, info = self.env.reset()
		self.root_node = TreeNode(state=init_state.literals)
		root_q = context.initial_monitor_states() if use_dfa else ()
		queue.append(([init_state], [], [], init_state.literals, root_q))
		if standard:
			self.__record_tuples__(seen_tuples, i, init_state.literals)
		while (len(queue) > 0):
			# The only effect of the deadline is to stop the search; which states get
			# explored before it fires is unchanged.
			if deadline is not None and time.monotonic() >= deadline:
				raise TimeoutError(f'Search exceeded the time budget ({i=}).')
			state_trace, action_trace, ltl_trace, literals_history, qvec = queue.pop(0)
			state = state_trace[0]
			# The search space is S × Q: the same physical state reached via a
			# different behaviour prefix is a different node, and merging them
			# loses reachable behaviours. Without monitors, Q is degenerate
			# and the key reduces to the literals alone, as before.
			key = (state.literals, qvec) if use_dfa else state.literals
			if key in visited: continue
			visited.add(key)

			# First locate the node in the tree.
			node = self.root_node
			for a in action_trace:
				assert a in node.child_nodes.keys(), 'This should not happen.'
				node = node.child_nodes[a]

			# if check_goal(state, init_state.goal):
			if self.env.is_goal(state):
				collected_solutions.append(TreeSearchSequentialPlan(self.env, action_trace, state_trace[::-1]))
				if (len(collected_solutions) >= get_k_solutions): break

			expanded_here += 1
			# for action, successor_state in [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]:
			for action, successor_state in self.env.successors(state):
				node.child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
				self.stats['generated'] += 1
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				trace_info = {
					'timestep': len(state_trace),
					'action_trace': successor_action_trace,
					'state_trace': successor_state
				}
				symbol = self.factor_state(trace_info)
				successor_ltl_trace    = ltl_trace + [symbol] #[self.bspace.extract_trace(len(state_trace), successor_action_trace, successor_state)]
				successor_q = context.step_monitors(qvec, symbol) if use_dfa else ()

				if use_dfa or standard:
					# Behaviour pruning first: with monitors it is a table
					# lookup, and either way it is the sound check — a state
					# it prunes must not consume the novelty table, or a
					# later branch to the same atoms via an unforbidden
					# behaviour is wrongly judged stale.
					if context.is_forbidden(successor_q, symbol) if use_dfa else prune_node(successor_ltl_trace): continue
					if early and context.forbidden_index.should_prune({
						'action_trace': successor_action_trace,
						'ltl_trace': successor_ltl_trace,
						'state': successor_state,
					}): continue
					if not self.__novel__(i, standard, successor_state.literals, literals_history, seen_tuples):
						node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
						continue
					if self.env.is_terminal(successor_state): continue
				else:
					# Novelty pruning.
					if not self.__novel__(i, standard, successor_state.literals, literals_history, seen_tuples):
						node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
						continue
					# Behaviour pruning.
					if prune_node(successor_ltl_trace): continue
					if early and context.forbidden_index.should_prune({
						'action_trace': successor_action_trace,
						'ltl_trace': successor_ltl_trace,
						'state': successor_state,
					}): continue
					if self.env.is_terminal(successor_state): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history), successor_q))
		self.stats['expansions'] += expanded_here
		self.stats['expansions_by_i'][i] = expanded_here
		return collected_solutions

	def __novel__(self, i, standard, successor_literals, literals_history, seen_tuples):
		if not standard:
			# The legacy rule: keep a successor only if it adds at least i
			# literals unseen along its own path. Larger i prunes more —
			# see docs/05-troubleshooting.md — but it is what the published
			# numbers used, so it stays the default.
			return len(frozenset(successor_literals) - literals_history) >= i
		if i >= 3:
			return True  # the unfiltered, complete round
		novel = self.__has_new_tuple__(seen_tuples, i, successor_literals)
		self.__record_tuples__(seen_tuples, i, successor_literals)
		return novel

	def __tuples__(self, i, literals):
		atoms = sorted(literals, key=str)
		yield from atoms
		if i >= 2:
			yield from combinations(atoms, 2)

	def __has_new_tuple__(self, seen_tuples, i, literals):
		return any(entry not in seen_tuples for entry in self.__tuples__(i, literals))

	def __record_tuples__(self, seen_tuples, i, literals):
		seen_tuples.update(self.__tuples__(i, literals))
