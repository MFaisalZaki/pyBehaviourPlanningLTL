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

def simulate_plan(env, plan):
	state, info = env.reset()
	ret_states = [state]
	for action in plan:
		state = apply_action(state, action, env)
		ret_states.append(state)
	return ret_states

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
	def __init__(self, env, bspace, incremental_mode=False):
		self.env = env
		self.bspace = bspace
		self.i = None
		self.incremental_mode = incremental_mode

	# def search(self, behaviour, plans, get_k_solutions=None):
	def search(self, prune_node=lambda ltl: False, get_k_solutions=1):
		_serach_mode = self.__k_loop_incremental__ if self.incremental_mode else self.__k_loop_once__
		return _serach_mode(prune_node, get_k_solutions)

	def __k_loop_once__(self, prune_node=lambda ltl: False, get_k_solutions=1):
		if self.i is None:
			# for i in range(1 if self.i is None else self.i, 1000):
			for i in range(1, 1000):
				solutions = self.__search_k__(i, prune_node, get_k_solutions)
				if len(solutions) > 0: 
					self.i = i if self.i is None else self.i
					return solutions
		return self.__search_k__(self.i, prune_node, get_k_solutions)

	def __k_loop_incremental__(self, prune_node=lambda ltl: False, get_k_solutions=1):
		for i in range(1 if self.i is None else self.i, 1000):
			solutions = self.__search_k__(i, prune_node, get_k_solutions)
			if len(solutions) > 0: 
				self.i = i if self.i is None else self.i
				return solutions
		return []

	def __search_k__(self, i, prune_node, get_k_solutions):
		# A bfs state will be a tuple of the state and the action that led to that state.
		queue = []
		collected_solutions = []
		visited = set()
		init_state, info = self.env.reset()
		queue.append(([init_state], [], [], init_state.literals))
		while (len(queue) > 0):
			state_trace, action_trace, ltl_trace, literals_history = queue.pop(0)
			state = state_trace[0]
			if state.literals in visited: continue
			visited.add(state.literals)
			if check_goal(state, init_state.goal): 
				collected_solutions.append(action_trace)
				if (len(collected_solutions) >= get_k_solutions): break
			# successor_states = list(map(lambda a: (a, apply_action(state, a, self.env)), self.env.env.action_space.all_ground_literals(state)))
			# [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]
			# for action, successor_state in successor_states:
			for action, successor_state in [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]:
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				successor_ltl_trace    = ltl_trace + [self.bspace.extract_trace(len(state_trace), successor_action_trace, successor_state)]
				# Novelty pruning.
				if len(frozenset(successor_state.literals) - literals_history) == i: continue
				# Behaviour pruning.
				if prune_node(successor_ltl_trace): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history)))
		return collected_solutions