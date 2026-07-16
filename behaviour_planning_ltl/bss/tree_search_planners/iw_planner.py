import time
from dataclasses import dataclass, field
from typing import Dict

from behaviour_planning_ltl.bss.tree_search_planners.sequential_plan import TreeSearchSequentialPlan

@dataclass()
class TreeNode:
	state: object  = None
	action: object = None
	child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes
	after_novelty_pruning_child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes

class IWPlanner:
	def __init__(self, env, upperbound, factor_state):
		self.env = env
		self.upperbound = upperbound
		self.i   = None
		self.root_node = None
		self.factor_state = factor_state # this is call beack to the behaviour space to translate the state sequence to LTL formulae.

	def search(self, assumptions, k, deadline=None):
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
		queue = []
		collected_solutions = []
		visited = set()
		init_state, info = self.env.reset()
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
			for action, successor_state in self.env.successors(state):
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
					continue
				# Behaviour pruning.
				if prune_node(successor_ltl_trace): continue
				if self.env.is_terminal(successor_state): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history)))
		return collected_solutions