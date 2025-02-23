from heapq import heappop, heappush

from pddlgym.core import get_successor_states
from pddlgym.structs import Literal, LiteralConjunction
from pddlgym.prolog_interface import PrologInterface
from flloat.parser.ltlf import LTLfParser

def check_goal(state, goal):
	if isinstance(goal, Literal):
		if goal.is_negative and goal.positive in state.literals:
			return False
		if not goal.is_negative and goal not in state.literals:
			return False
		return True
	if isinstance(goal, LiteralConjunction):
		return all(check_goal(state, lit) for lit in goal.literals)
	prolog_interface = PrologInterface(state.literals, goal,
		max_assignment_count=2,
		allow_redundant_variables=True)
	assignments = prolog_interface.run()
	return len(assignments) > 0

def apply_action(state, action, env):
	next_state = get_successor_states(state, action, env.env.domain)
	if isinstance(next_state, list): return next_state.pop()
	elif isinstance(next_state, frozenset): return list(next_state).pop()
	else: return next_state


class Heuristic:
	def __init__(self, env) -> None:
		pass
	def __call__(self, state) -> float:
		pass
	def is_dead_state(self, state) -> bool:
		return False

class GoalCountHeuristic(Heuristic):
	def __init__(self, env) -> None:
		self.env = env
	def __call__(self, state) -> float:
		return len(state.goal.literals) - [p in state.literals for p in state.goal.literals].count(True)

class PriorityQueue:
	def __init__(self):
		self._elements = []
	
	def __len__(self):
		return len(self._elements)

	def enqueue_with_priority(self, priority, value):
		heappush(self._elements, (priority, value))

	def dequeue(self):
		return heappop(self._elements)

class TreeSearchPlanner:
	def __init__(self, env, bspace, hfn, add_cost=False):
		self.env = env
		self.bspace = bspace
		self.hfn = hfn
		self.add_cost = add_cost
	
	def search(self, behaviour, plans):
		assert False, "This needs to be reimplemented."
		queue = PriorityQueue()
		visited = set()
		init_state, info = self.env.reset()
		queue.enqueue_with_priority(0, ([init_state], [], []))
		while len(queue) > 0:
			_, (state_trace, action_trace, ltl_trace) = queue.dequeue()
			state = state_trace[0]
			ltl_trace = ltl_trace + [self.bspace.extract_trace(len(state_trace)-1, state)]
			if behaviour is not None and not behaviour.truth(ltl_trace): continue
			if plans is not None and not plans.truth(ltl_trace): continue
			if check_goal(state, init_state.goal): 
				return action_trace, self.bspace.extract_behaviour(ltl_trace)
			if state.literals in visited: continue
			visited.add(state.literals)
			successor_states = list(map(lambda a: (a, apply_action(state, a, self.env)), self.env.env.action_space.all_ground_literals(state)))
			for action, successor_state in successor_states:
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				key =  self.hfn(successor_state) + len(action_trace) if self.add_cost else self.hfn(successor_state)
				queue.enqueue_with_priority(key, (successor_state_trace, successor_action_trace, ltl_trace))
		return None, None

class AStarPlanner(TreeSearchPlanner):
	def __init__(self, env, bspace):
		super().__init__(env, bspace, GoalCountHeuristic(env), True)

class GreedyPlanner(TreeSearchPlanner):
	def __init__(self, env, bspace):
		super().__init__(env, bspace, GoalCountHeuristic(env), False)

class IWKPlanner:
	def __init__(self, env, bspace, max_explored_nodes=10000):
		self.env = env
		self.bspace = bspace
		self.i = None
		self.max_explored_nodes = max_explored_nodes

	# def search(self, behaviour, plans, get_k_solutions=None):
	def search(self, prune_node=lambda ltl: False, get_k_solutions=None):
		if self.i is None:
			# for i in range(1 if self.i is None else self.i, 1000):
			for i in range(1, 1000):
				solutions = self.__search_k__(i, prune_node, get_k_solutions)
				if len(solutions) > 0: 
					self.i = i if self.i is None else self.i
					return solutions
		return self.__search_k__(self.i, prune_node, get_k_solutions)

	# def __search_k__(self, i, behaviour, plans, get_k_solutions=None):
	def __search_k__(self, i, prune_node, get_k_solutions=None):
		# A bfs state will be a tuple of the state and the action that led to that state.
		# print(f"Searching for {i} literals.")
		queue = []
		collected_solutions = []
		visited = set()
		init_state, info = self.env.reset()
		queue.append(([init_state], [], [], init_state.literals))
		explored_nodes = 0
		while len(queue) > 0 and (get_k_solutions is None or len(collected_solutions) < get_k_solutions):
			state_trace, action_trace, ltl_trace, literals_history = queue.pop(0)
			state = state_trace[0]
			ltl_trace = ltl_trace + [self.bspace.extract_trace(len(state_trace), action_trace, state)]
			if prune_node(ltl_trace): continue
			if check_goal(state, init_state.goal):
				# I think bspace needs to be aware of the plans that are generated since it need to add it into the ltl_trace.
				# to avoid triggering unsat trace for empty plans.
				prune_node(ltl_trace) # this is for debugging.
				collected_solutions.append(action_trace)
				if get_k_solutions is None: break
			if state.literals in visited: continue
			visited.add(state.literals)
			successor_states = list(map(lambda a: (a, apply_action(state, a, self.env)), self.env.env.action_space.all_ground_literals(state)))
			for action, successor_state in successor_states:
				if len(frozenset(successor_state.literals) - literals_history) == i: continue
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				queue.append((successor_state_trace, successor_action_trace, ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history)))
			explored_nodes += 1
			# if explored_nodes > self.max_explored_nodes: break
		return collected_solutions