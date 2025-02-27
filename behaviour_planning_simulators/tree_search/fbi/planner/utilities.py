import random
import math
import heapq
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
from heapq import heappop, heappush
from tqdm import tqdm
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

@dataclass()
class TreeNode:
	state: object  = None
	action: object = None
	all_child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes
	after_novelty_pruning_child_nodes:Dict = field(default_factory=dict)  # mapping from action sets to visited nodes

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
	def __init__(self, env, hfn, add_cost=False):
		self.env = env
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
	def __init__(self, env):
		super().__init__(env, GoalCountHeuristic(env), True)

class GreedyPlanner(TreeSearchPlanner):
	def __init__(self, env, bspace):
		super().__init__(env, GoalCountHeuristic(env), False)

class IWKPlanner:
	def __init__(self, env):
		self.env = env
		self.i   = None
		self.root_node = None

	# def search(self, behaviour, plans, get_k_solutions=None):
	def plan(self, prune_node=lambda ltl: False, factor_state=lambda t, state_trace, actions_list: {}, get_k_solutions=1, incremental_mode=False):
		_serach_mode = self.__k_loop_incremental__ if incremental_mode else self.__k_loop_once__
		return _serach_mode(prune_node, factor_state, get_k_solutions)

	def __k_loop_once__(self, prune_node, factor_state, get_k_solutions):
		if self.i is None:
			# for i in range(1 if self.i is None else self.i, 1000):
			for i in range(1, 1000):
				solutions = self.__search_k__(i, prune_node, factor_state, get_k_solutions)
				if len(solutions) > 0: 
					self.i = i if self.i is None else self.i
					return solutions
		return self.__search_k__(self.i, prune_node, factor_state, get_k_solutions)

	def __k_loop_incremental__(self, prune_node, factor_state, get_k_solutions):
		for i in range(1 if self.i is None else self.i, 1000):
			solutions = self.__search_k__(i, prune_node, factor_state, get_k_solutions)
			if len(solutions) > 0: 
				self.i = i if self.i is None else self.i
				return solutions
		return []

	def __search_k__(self, i, prune_node, factor_state, get_k_solutions):
		# A bfs state will be a tuple of the state and the action that led to that state.
		queue = []
		collected_solutions = []
		visited = set()
		init_state, info = self.env.reset()
		self.root_node = TreeNode(state=init_state.literals)
		queue.append(([init_state], [], [], init_state.literals))
		while (len(queue) > 0):
			state_trace, action_trace, ltl_trace, literals_history = queue.pop(0)
			state = state_trace[0]
			if state.literals in visited: continue
			visited.add(state.literals)
			
			# First locate the node in the tree.
			node = self.root_node
			for a in action_trace:
				assert a in node.all_child_nodes.keys(), 'This should not happen.'
				node = node.all_child_nodes[a]
			
			if check_goal(state, init_state.goal): 
				collected_solutions.append(action_trace)
				if (len(collected_solutions) >= get_k_solutions): break
			
			for action, successor_state in [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]:
				node.all_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				successor_ltl_trace    = ltl_trace + [factor_state(len(state_trace), successor_action_trace, successor_state)] #[self.bspace.extract_trace(len(state_trace), successor_action_trace, successor_state)]
				# Novelty pruning.
				if len(frozenset(successor_state.literals) - literals_history) == i: 
					node.after_novelty_pruning_child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
					continue
				# Behaviour pruning.
				if prune_node(successor_ltl_trace): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history)))
		return collected_solutions
	

class PQueue:
	"""
	A queue that provides access to items in priority order.
	
	The queue is implemented using a heap structure, where the item at the top of the heap has the 
	highest priority. Item ordering is stable: when multiple items have the same priority, 
	insertion order is used to break ties.
	"""

	def __init__(self):
		self._items = []
		self._entry_count = 0

	def push(self, item, priority):
		heapq.heappush(self._items, (-priority, self._entry_count, item))
		self._entry_count += 1
	
	def pop(self, with_priority=False):
		"""Return the highest-priority item or (item, priority) if `with_priority` is True."""
		priority, _, item = heapq.heappop(self._items)
		return (item, -priority) if with_priority else item
	
	def __len__(self):
		return len(self._items)


@dataclass()
class MCTSNode:
	"""Class representing a node in an MCTS game tree."""
	state: object = None  # environment state represented by the node
	num_players: int = 0  # total number of players at this node
	actions: Tuple = None  # action for each player that led to this state
	parent: object = None  # parent node (parent is None for the tree root)
	untried_moves: List = field(default_factory=list)  # list of untried moves for each player
	child_nodes: Dict = field(default_factory=dict)  # mapping from action sets to visited nodes
	stats: List[Dict] = None  # wins and visits per action for each player
	wins: List = None  # list of wins for each player from this node
	visits: int = 0  # total number of visits to this node    
	cumulative_rewards: List = None  # cumulative reward for each player at this node

	def __post_init__(self):
		if self.num_players > 0:
			if self.stats is None:
				self.stats = [{} for _ in range(self.num_players)]
			if self.wins is None:
				self.wins = [0] * self.num_players
	
# We need to have a custom MCTS implementation for planning problems.
class MonteCarlo:

	def __init__(self, env):
		self.env = env
		init_state, _ = self.env.reset()
		# Wrap the self.root_node in a MCTSNode object.
		self.root_node = MCTSNode(state=init_state, num_players=1,  untried_moves=list(env.env.action_space.all_ground_literals(init_state)))
		self.goal = self.root_node.state.goal
		# Make those parameterised later.
		self.use_heuristic = False
		self.rollout_depth_limit = 5

	def __check_goal__(self, state):
		if isinstance(self.goal, Literal):
			if self.goal.is_negative and self.goal.positive in state.literals:
				return False
			if not self.goal.is_negative and self.goal not in state.literals:
				return False
			return True
		if isinstance(self.goal, LiteralConjunction):
			return all(check_goal(state, lit) for lit in self.goal.literals)
		prolog_interface = PrologInterface(state.literals, self.goal,
			max_assignment_count=2,
			allow_redundant_variables=True)
		assignments = prolog_interface.run()
		return len(assignments) > 0
		
	def simulate(self, expansion_count = 1):
		for _ in tqdm(range(expansion_count), disable=False, leave=False):
			
			# Select
			node = self.root_node
			while node.child_nodes and not node.untried_moves and not self.__check_goal__(node.state):
				node = self.select_child(node, self.__selector__ucb1_value__)
			
			# Expand
			if not self.__check_goal__(node.state):
				node = self.expand_node(node)

			# Simulate
			results = self.simulate_rollout(node, self.rollout_depth_limit, self.use_heuristic)

			# Backpropagate
			self.backpropagate(node, results)
	
	def select_child(self, node, key):
		action_set = []

		# Select an action with maximum key value for each player
		for player in range(node.num_players):
			stats = node.stats[player]
			action_values = {action: key(action, stats) for action in stats}
			max_value = max(action_values.values())
			best_actions = [a for a, v in action_values.items() if v == max_value]
			action_set.append(random.choice(best_actions))            
		
		# This is hacky but we know that we have only one player.
		if action_set[0] not in node.child_nodes:
			raise ValueError("Cannot select child of node that is not fully expanded")
		
		# Return the child node corresponding to the selected action set
		return node.child_nodes[action_set[0]]
		pass

	def expand_node(self, node):
		if not node.untried_moves or self.__check_goal__(node.state):
			raise ValueError("Cannot expand fully-expanded or terminal node " + f"(node.untried_moves = {node.untried_moves})")
		action = self.__pop_random__(node.untried_moves)
		# child_state = list(get_successor_states(node.state, action, self.env.env.domain)).pop()
		child_state = apply_action(node.state, action, self.env)
		parent_rewards = node.cumulative_rewards or 0
		rewards = parent_rewards + self.__reward__(child_state)
		untried_actions = list(self.env.env.action_space.all_ground_literals(child_state))
		child_node = MCTSNode(child_state, actions=action, parent=node, 
			untried_moves=untried_actions, num_players=1, 
			cumulative_rewards=rewards)
		node.child_nodes[action] = child_node
		return child_node

	def simulate_rollout(self, node, depth_limit, use_heuristic):
		state = node.state   
		cumulative_rewards = node.cumulative_rewards
		depth = 0
		while not self.__check_goal__(state) and depth < depth_limit:
			action = self.rollout_policy(state)
			# state = list(get_successor_states(state, action, self.env.env.domain)).pop()
			state = apply_action(state, action, self.env)
			cumulative_rewards = cumulative_rewards + self.__reward__(state)
			depth += 1
		
		if self.__check_goal__(state):
			return self.__implicit_results__(cumulative_rewards)
		elif use_heuristic:
			try:
				return self.__heuristics__(state)
			except AttributeError:
				return self.__implicit_results__(cumulative_rewards)
		else:
			return 0

	def rollout_policy(self, state):
		# get all possible actions from the state and then select one randomly.
		return self.__pop_random__(list(self.env.env.action_space.all_ground_literals(state)))

	def backpropagate(self, node, player_results):
		while node:
			node.wins = [wins + result for wins, result in zip(node.wins, [player_results])]
			node.visits += 1

			if node.parent:
				# Update action statistics in parent node
				for player, stats in enumerate(node.parent.stats):
					action = node.actions
					wins, visits = stats[action] if action in stats else [0, 0]
					stats[action] = wins + player_results, visits + 1

			node = node.parent

	def __selector__ucb1_value__(self, action, stats, exploration_weight=2.0):
		wins, visits = stats[action]
		total_visits = sum(visits for _, visits in stats.values())
		return wins / visits + exploration_weight * math.sqrt(2 * math.log(total_visits) / visits)
	
	def __default_policy__(node):
		pass

	def __heuristics__(self, node):
		# The simplest heuristic is to return how many goal predicates are acheived in this state.
		h = len(self.goal.literals) - [p in node.literals for p in self.goal.literals].count(True)
		return h

	def __pop_random__(self, x):
		"""Pop a random element from a list, swapping with the last element to ensure O(1) behaviour."""
		i = random.randrange(len(x))
		x[i], x[-1] = x[-1], x[i]
		return x.pop()
	
	def __reward__(self, state):
		if self.__check_goal__(state):
			pass
		return 100 if self.__check_goal__(state) else -1
	
	def __implicit_results__(self, cumulative_rewards, award_draws=False):
		max_reward = max(cumulative_rewards)
		max_reward_count = cumulative_rewards.count(max_reward)
		max_reward_score = 1 if max_reward_count == 1 else 0.5 if award_draws else 0
		return [max_reward_score if r == max_reward else 0 for r in cumulative_rewards]
	

	def extract_plans(self, quality=0.7, k=None, diversity=0.0, player=0, as_nodes=False):
		
		def action_value(action, stats):
			"""Return the value for an action given the specified statistics."""
			wins, visits = stats[action]
			assert visits > 0, f"Cannot calculate action value for action with zero visits: '{action}'."
			return wins / visits
		
		def plan_quality(plan, player):
			if len(plan) < 1:
				raise ValueError("Quality is undefined, plan length must be greater than zero")
			quality = 1.0
			for node in plan:        
				stats = node.parent.stats[player]
				selected_action = node.actions
				max_value = max(action_value(action, stats) for action in stats)
				if max_value:
					quality *= action_value(selected_action, stats) / max_value
				else:
					return 0.0
			return quality
		
		def state_set_distance(x, y):
			"""
			Calculate the state set distance between two plans.
			
			Returns a float in the range [0, 1] indicating the distance between the specified plans in 
			terms of the states appearing in either plan. The distance is calculated as the fraction of 
			unique states in x that do not appear in y. A distance of 1.0 indicates that no states from x 
			are shared with y, while a distance of 0.0 indicates that all states from x appear in y.
			"""
			x = set(node.state.literals for node in x)
			y = set(node.state.literals for node in y)
			return abs(len(x - y)) / len(x)
		
		def plan_diversity(plan, plan_set, player):
			return min(state_set_distance(plan, x) for x in plan_set) if plan_set else 1.0

		"""
		Return the top k plans in an MCTS tree according to the specified minimum quality.
		
		Starting at the root node, a partial plan is generated for each child action for which the 
		corresponding plan meets the required quality relative to the optimal plan. Each of these plans 
		is added to the open list, and the process is repeated in best-first order, expanding the 
		highest-quality plan stem by adding a new partial plan for each child that meets the minimum 
		quality and diversity requirements. Complete plans that end in a leaf node (terminal or not 
		fully-expanded) are added to the final list of top plans. The process terminates when k plans 
		have been found, or when all plans in the open list have been fully expanded. This process is 
		guaranteed to return the top k plans in order of quality, such that no plan of higher quality 
		exists outside of the returned set that meets the specified diversity constraint.
		
		Args:
			root_node (MCTSNode): root node of the MCTS tree from which to collect the set of top plans
			quality (float): minimum plan quality relative to the optimal plan, in the interval [0, 1]
			k (int): the top k plans to return, or `None` for no limit (default)
			diversity (float): minimum diversity relative to other top plans, in the interval [0, 1]
			player (int): index of the player to use when calculating value
			as_nodes (bool): whether plans are returned as lists of tree nodes instead of actions
		
		Returns:
			[[Any]]: list of plans in order of quality, where each plan is a list of actions if 
			`as_nodes` is False (default), or MCTSNodes if `as_nodes` is True
		"""
		top_plans = []
		open_list = PQueue()
		open_list.push([self.root_node], 0)

		while open_list and (k is None or len(top_plans) < k):
			plan = open_list.pop()
			node = plan[-1]
			if node is self.root_node:
				plan = []
			expanded = False

			for child in node.child_nodes.values():
				new_plan = plan + [child]
				new_plan_quality = plan_quality(new_plan, player)
				if new_plan_quality >= quality:                
					open_list.push(new_plan, new_plan_quality)
					expanded = True

			if not expanded and plan and plan_diversity(plan, top_plans, player) >= diversity:
				top_plans.append(plan)

		if as_nodes:
			return top_plans
		else:
			return [[node.actions for node in plan] for plan in top_plans]


