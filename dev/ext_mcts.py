"""
Utilities for agents that choose moves using Monte Carlo tree search (MCTS).

MCTS for games with simultaneous moves is conducted similarly to MCTS for games with 
sequential/alternating moves (selection, expansion, simulation and backpropagation), except that 
during the selection phase, actions for all players are selected simultaneously according to the 
bandit values for each individual player.

Game results are determined based on the cumulative reward for each player: if a player has the 
uniquely highest cumulative reward then they record a win (1), otherwise they record a loss (0). 
This approach allows the algorithm to be used both with environments that provide players with an 
explicit outcome (such as in classical planning), and with environments that provide players with a 
reward after each state transition (such as in Markov decision processes).

The default behaviour is based on "plain UCT" (Browne et al. 2012); that is, MCTS with UCB1 and 
random rollouts as proposed by Kocsis and Szepesvari. Custom policies for selection and rollout may 
be specified to modify the behaviour of the algorithm during tree traversal and expansion.
"""

import functools
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import gym
import numpy as np

from tqdm import tqdm


def generate_action_combinations(action_space_n):
    # I know in this env there is only one player.
    return [[a] for a in action_space_n]


    """Generate the list of all possible combinations of player actions."""
    action_combinations = []        
    n_players = len(action_space_n)
    action_space_product = np.prod([x.n for x in action_space_n])

    for n in range(action_space_product):
        # Map the count to a set of player actions
        actions = [0] * n_players
        q = n
        for player in range(n_players):
            num_actions = action_space_n[player].n
            q, r = divmod(q, num_actions)
            actions[player] = r
        action_combinations.append(actions)

    return action_combinations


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

random_action = lambda env, player: random.choice(env.action_space_n) #env.action_space_n[player].sample()

def action_value(action, stats):
    """Return the value for an action given the specified statistics."""
    wins, visits = stats[action]
    assert visits > 0, f"Cannot calculate action value for action with zero visits: '{action}'."
    return wins / visits

def action_visits(action, stats):
    """Return the visit count for an action given the specified statistics."""
    _, visits = stats[action]
    return visits

def ucb1_value(action, stats, exploration_weight=2.0):
    """Return the UCB1 value for an action given the specified statistics."""
    wins, visits = stats[action]
    total_visits = sum(visits for _, visits in stats.values())
    return wins / visits + exploration_weight * math.sqrt(2 * math.log(total_visits) / visits)

@functools.lru_cache
def action_combinations(model):
    return generate_action_combinations(model.action_space_n)

def mcts(model, initial_state=None, player=0, iterations=10000, selection_key=ucb1_value,
       rollout_policy=random_action, rollout_depth_limit=5, use_heuristic=True, 
       show_progress_bar=False):
    """
    Execute simultaneous-move Monte Carlo tree search (MCTS) and return the search tree.

    Args:
        model (GridworldEnv): environment model used to simulate playouts
        initial_state (GameState): initial environment state or None to use model state
        player (int): player for which the MCTS tree is generated
        iterations (int): number of MCTS iterations to execute before returning
        selection_key (Callable[[Any, Dict], float]): function that returns a comparison value for 
          selection, given an action and a dictionary of wins and visits for each possible action
        rollout_policy (Callable[GridworldEnv, int], Any]): function that returns a rollout action 
          given an environment and player
        rollout_depth_limit (int): maximum number of moves to look ahead during rollouts
        use_heuristic (bool): whether to evaluate non-terminal states, using a heuristic if 
          provided by the environment, or cumulative rewards otherwise
        show_progress_bar (bool): whether to display a progress bar while iterating

    Returns:
        MCTSNode: the root node of the generated search tree
    """
    # for p in range(model.num_players):
    #     assert isinstance(model.action_space_n[p], gym.spaces.Discrete), \
    #             f"Environment must specify Discrete action space for player {p}"

    if iterations < 1:
        raise ValueError("Number of iterations must be greater than 0")

    if not initial_state:
        initial_state = model.state

    if model.done(player, initial_state):
        raise ValueError("Initial state is terminal")

    use_explicit_results = hasattr(model, "results")
        
    root_node = MCTSNode(state=initial_state, num_players=model.num_players, 
            untried_moves=list(action_combinations(model)))

    for _ in tqdm(range(iterations), disable=(not show_progress_bar), leave=False):
        # Select
        node = root_node
        while node.child_nodes and not node.untried_moves and not model.done(player, node.state):
            node = select_child(node, selection_key)

        # Expand
        if not model.done(player, node.state):
            node = expand_node(node, model, player)
        
        # Simulate
        results = simulate_rollout(node, model, player, rollout_policy, rollout_depth_limit, 
            use_heuristic)

        # Backpropagate
        backpropagate_results(node, results)

    return root_node

def select_child(node, key):
    """
    Select a child of the specified node according to the provided key.

    A move is selected separately for each player according to its win/visit statistics for each 
    action at the specified node. The action with the highest 'key' value is determined for each 
    player, and the combined action set is used to select the corresponding child node.

    Args:
        node (MCTSNode): node from which to select a child
        key (Callable[[Any, Dict], float]): function that returns a comparison value, 
          given an action and a dictionary of wins and visits for each possible action

    Returns:
        MCTSNode: the selected child node
    """    
    action_set = []

    # Select an action with maximum key value for each player
    for player in range(node.num_players):
        stats = node.stats[player]
        action_values = {action: key(action, stats) for action in stats}
        max_value = max(action_values.values())
        best_actions = [a for a, v in action_values.items() if v == max_value]
        action_set.append(random.choice(best_actions))            
    
    if tuple(action_set) not in node.child_nodes:
        raise ValueError("Cannot select child of node that is not fully expanded")
    
    # Return the child node corresponding to the selected action set
    return node.child_nodes[tuple(action_set)]

def expand_node(node, model, player=0):
    """
    Expand a node by adding a child, selected at random from the list of untried moves.

    Args:
        node (MCTSNode): node to expand
        model (GridworldEnv): environment model used to simulate moves
        player (int): index of the player
    
    Returns:
        MCTSNode: new child node added to the tree
    """
    if not node.untried_moves or model.done(player, node.state):
        raise ValueError("Cannot expand fully-expanded or terminal node " +
                f"(node.untried_moves = {node.untried_moves})")

    # Create a new child node from a random action set and add it to the parent
    action_set = tuple(pop_random(node.untried_moves))
    child_state = model.generate_successor(action_set, node.state)
    parent_rewards = node.cumulative_rewards or [0] * model.num_players
    rewards = [parent_rewards[p] + model.reward(p, child_state) for p in model.player_ids]
    child_node = MCTSNode(child_state, actions=action_set, parent=node, 
            untried_moves=list(action_combinations(model)), num_players=model.num_players, 
            cumulative_rewards=rewards)
    node.child_nodes[action_set] = child_node
    
    return child_node

def simulate_rollout(node, model, player, rollout_policy, depth_limit, use_heuristic):
    """
    Execute a rollout from the specified node until the specified player is done.

    If the environment provides explicit results or heuristic functions then these are used to 
    determine the player results at the termination of the rollout, otherwise implicit results are 
    calculated based on the cumulative reward for each player.

    Args:
        node (MCTSNode): node to expand
        model (GridworldEnv): environment model used to simulate moves
        player (int): index of the player
        rollout_policy (Callable[GridworldEnv, int], Any]): function that returns a rollout action 
          given an environment and player
        depth_limit (int): maximum number of moves to look ahead during rollouts
        use_heuristic (bool): whether to evaluate non-terminal states, using a heuristic if 
          provided by the environment, or cumulative rewards otherwise

    Returns:
        [int|float]: game result for each player
    """
    state = node.state   
    cumulative_rewards = node.cumulative_rewards
    depth = 0
    while not model.done(player, state) and depth < depth_limit:
        action_set = [rollout_policy(model, player) for player in range(model.num_players)]
        state = model.generate_successor(action_set, state)
        cumulative_rewards = [cumulative_rewards[p] + model.reward(p, state) 
                for p in range(model.num_players)]
        depth += 1

    if model.done(player, state):
        try:
            return model.results(state)
        except AttributeError:
            return implicit_results(cumulative_rewards)            
    elif use_heuristic:
        try:
            return model.heuristics(state)
        except AttributeError:
            return implicit_results(cumulative_rewards)
    else:
        return [0] * model.num_players

def backpropagate_results(node, player_results):
    """
    Update the counts of wins and visits for each player, at every node in the tree.

    Args:
        node (MCTSNode): leaf node from which to backpropagate
        player_results [int]: the game result for each player, 1 for a win or 0 for a loss
    """
    while node:
        node.wins = [wins + result for wins, result in zip(node.wins, player_results)]
        node.visits += 1

        if node.parent:
            # Update action statistics in parent node
            for player, stats in enumerate(node.parent.stats):
                action = node.actions[player]
                wins, visits = stats[action] if action in stats else [0, 0]
                stats[action] = wins + player_results[player], visits + 1

        node = node.parent

def implicit_results(cumulative_rewards, award_draws=False):
    """
    Return the implicit result for each player based on rewards accumulated in the environment.
    
    Results are determined by comparing the cumulative reward obtained by each player. If a single 
    player has the highest reward, then that player receives a result of 1 (a win) and all other 
    players receive 0 (a loss). If there are multiple players with the highest reward, then every 
    player receives 0 (a loss), unless award_draws is set to True, in which case 0.5 (a draw) is 
    awarded to each player with the highest reward.

    Args:
        cumulative_rewards ([int]): list of cumulative rewards for each player
        award_draws (bool): whether a result of 0.5 is awarded for a draw instead of 0
    
    Returns:
        [float]: the game result for each player, 1 for a win, 0.5 for a draw, or 0 for a loss
    """
    max_reward = max(cumulative_rewards)
    max_reward_count = cumulative_rewards.count(max_reward)
    max_reward_score = 1 if max_reward_count == 1 else 0.5 if award_draws else 0
    return [max_reward_score if r == max_reward else 0 for r in cumulative_rewards]

def pop_random(x):
    """Pop a random element from a list, swapping with the last element to ensure O(1) behaviour."""
    i = random.randrange(len(x))
    x[i], x[-1] = x[-1], x[i]
    return x.pop()

def plan_quality(plan, player=0):
    """
    Calculate the quality of the specified plan relative to the optimal plan.
    
    Plan quality is defined as the product of the ratio of the value of each action in the plan to 
    the value of the best available action. The optimal plan therefore has a quality of 1.0, and 
    each suboptimal move in an alternative plan reduces the quality of that plan proportionally.

    Args:
        plan ([MCTSNode]): sequence of MCTS tree nodes defining the plan
    
    Returns:
        float: quality of the plan relative to the optimal plan for the tree, in the range [0, 1]
    """
    if len(plan) < 1:
        raise ValueError("Quality is undefined, plan length must be greater than zero")
    
    quality = 1.0
    for node in plan:        
        stats = node.parent.stats[player]
        selected_action = node.actions[player]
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
    x_states_literals = set()
    for node in x:
        x_states_literals.add(node.state.literals)
    y_states_literals = set()
    for node in y:
        y_states_literals.add(node.state.literals)
    return len(x_states_literals - y_states_literals) / len(x_states_literals)
    x = set(node.state for node in x)
    y = set(node.state for node in y)
    return len(x - y) / len(x)

def plan_diversity(plan, plan_set, player=0, distance_metric=state_set_distance):
    """
    Calculate the diversity of the specified plan relative to a set of plans.

    Returns a float in the range [0, 1] indicating the distance from the plan to the closest plan 
    in the set, where 1.0 is maximally diverse and 0.0 is minimally diverse.
    """
    return min(distance_metric(plan, x) for x in plan_set) if plan_set else 1.0

def extract_plans(root_node, quality=0.7, k=None, diversity=0.0, player=0, as_nodes=False):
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
    open_list = PriorityQueue()
    open_list.push([root_node], priority=0)

    while open_list and (k is None or len(top_plans) < k):
        plan = open_list.pop()
        node = plan[-1]
        if node is root_node:
            plan = []
        expanded = False

        for child in node.child_nodes.values():
        # for child, child_node in node.child_nodes.items():
            new_plan = plan + [child]
            new_plan_quality = plan_quality(new_plan, player)
            if new_plan_quality >= quality:                
                open_list.push(new_plan, priority=new_plan_quality)
                expanded = True

        if not expanded and plan and plan_diversity(plan, top_plans, player) >= diversity:
            top_plans.append(plan)

    if as_nodes:
        return top_plans
    else:
        return [[node.actions[player] for node in plan] for plan in top_plans]


class PriorityQueue:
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


def generate_mcts_graph(root_node, env=None, player=0, path=None, selected_nodes=(),
        sort_key=action_value, orientation='TB', edge_labels=True, colour_nodes=False,
        colour_edges=False, colour_terminals=False, colour_wins=False, monochrome=False,
        rounded=False, weight_edges=False, layout='dot'):
    """
    Generate a styled `pygraphviz.AGraph` corresponding to an MCTS tree.
    
    Args:
        root_node (MCTSNode): the MCTS tree node from which to generate the AGraph
        env (gym.Env): environment used to render states or None for empty nodes
        path (str): path to optional output file; the format will be guessed from the extension
        edge_labels (bool): whether edges are labelled with the corresponding action set
        selected_nodes (list): list of nodes that are highlighted in the graph
        sort_key (function(MCTSNode, int)): function that returns a value for a node and player 
          that is used when sorting child nodes, default is child visits
        orientation (str): graph orientation, either top-to-bottom (`TB`) or left-to-right (`LR`)
        colour_nodes (bool): whether nodes are filled according to the outcome for the player
        colour_edges (bool): whether edges are coloured according to the outcome for the player
        colour_terminals (bool): whether terminal node underlines are coloured by player outcome
        colour_wins (bool): whether player wins are coloured according to ratio
        monochrome (bool): whether colours are suppressed in the graph (overrides other arguments)
        rounded (bool): whether node borders are rounded
        player (int): index of the player to use when sorting and colouring nodes/edges by outcome
        weight_edges (bool): whether edge width is weighted according to node visits
        layout (string): node layout, one of dot, twopi, circo, neato, or sfdp.
    
    Returns:
        AGraph: the populated graphviz AGraph, which may be drawn using AGraph.draw()
    """
    import pygraphviz as pgv

    # Create the graph and set attributes
    ranksep = '3.0:4.0:8.0:16.0' if layout == 'twopi' else 1
    graph = pgv.AGraph(directed=True, outputorder='edgesfirst', nodesep=0.3, ranksep=ranksep,
            rankdir=orientation)
    graph.node_attr.update({'shape': 'square', 'style': 'filled', 'color': 'invis', 'margin':0.12,
            'fillcolor': 'invis', 'fontname': 'Helvetica', 'fontsize': 12})
    graph.edge_attr.update({'fontname': 'Helvetica', 'fontsize': 13, 'color': 'dimgrey'})

    # Populate the graph
    nodes = [root_node]
    while nodes:
        # Choose the next node and add its children sorted using the specified key
        node = nodes.pop()
        child_nodes = sorted(node.child_nodes.values(), key=lambda child: sort_key(
                child.actions[player], node.stats[player]), reverse=True)
        nodes.extend(child_nodes)

        # Generate an HTML label for the current node including a text rendering of the node state
        render_string = env.render(state=node.state, mode='ansi').replace('\n', '<br/>')
        hue = lambda score: (score / node.visits) / 3  # map scores to hues red-green

        if colour_wins and not monochrome:
            wins_list = [f'<font color="{hue(int(w))} 1.0 0.75">{w}</font>' for w in node.wins]
        else:
            wins_list = node.wins
        wins_str = ','.join(str(w) for w in wins_list)
        stats_str = f'<br/><b>Wins:</b> {wins_str}<br/><b>Visits:</b> {node.visits}'
        node_label = (f'<<font face="Courier New" point-size="14" color="dimgrey">'
                f'<b>{render_string}</b></font>{stats_str}>')

        # Add the node and set style attributes
        graph.add_node(id(node), label=node_label)
        graph_node = graph.get_node(id(node))
        player_hue = hue(node.wins[player])
        node_is_terminal = env.done(player, node.state)
        if colour_nodes:
            # Colour node based on the outcome for the specified player
            graph_node.attr['style'] = 'rounded,filled' if rounded else 'filled'
            if monochrome:
                graph_node.attr['color'] = f'grey'
                graph_node.attr['fillcolor'] = f'white'
            else:
                graph_node.attr['color'] = f'{player_hue} 1.0 1.0'
                graph_node.attr['fillcolor'] = f'{player_hue} 0.25 1.0'
            if node_is_terminal:
                # Add a double-outline to highlight the terminal node
                graph_node.attr['peripheries'] = 2
        elif node_is_terminal:
            # Add a coloured underline to highlight the terminal node
            graph_node.attr['shape'] = 'underline'
            graph_node.attr['color'] = (f'{player_hue} 1.0 1.0' if colour_terminals and not
                    monochrome else 'dimgrey')

        # Add an edge from this node to its parent
        if (node.parent):
            # Set edge label to the list of player actions corresponding to the child node
            edge_label = ','.join(str(a) for a in node.actions) if edge_labels else ''

            # Add the edge to the graph
            edge = graph.add_edge(id(node.parent), id(node), label=edge_label)
            graph_edge = graph.get_edge(id(node.parent), id(node))

            # Set edge width based on visits
            if weight_edges:
                graph_edge.attr['penwidth'] = (node.visits / root_node.visits) * 2 + 0.75

            # Set edge colour based on visits or selected nodes
            if colour_edges and not monochrome:
                graph_edge.attr['color'] = f'{hue(node.wins[player])} 1.0 1.0'

            # Highlight selected node edges in red or by setting other edges to dashed
            if selected_nodes:
                if node in selected_nodes:
                    if not (colour_nodes or colour_edges or monochrome):
                        graph_edge.attr['color'] = 'red'
                        if not weight_edges:
                            graph_edge.attr['penwidth'] = 2
                elif colour_nodes or colour_edges or monochrome:
                    graph_edge.attr['style'] = 'dashed'

    if path:
        graph.draw(path, prog=layout)

    return graph


from behaviour_planning_simulators.tree_search.fbi.planner.utilities import TreeNode

def BFS(env, depth):
    # A bfs state will be a tuple of the state and the action that led to that state.
    queue = []
    collected_solutions = []
    visited = set()
    init_state, info = env.reset()
    root_node = TreeNode(state=init_state.literals)
    queue.append(([init_state], []))
    
    while (len(queue) > 0):
        state_trace, action_trace = queue.pop(0)

        if len(action_trace) >= depth: continue

        state = state_trace[0]
        if state.literals in visited: continue
        visited.add(state.literals)
        
        # First locate the node in the tree.
        node = root_node
        for a in action_trace:
            assert a in node.child_nodes.keys(), 'This should not happen.'
            node = node.child_nodes[a]
        
        # if check_goal(state, init_state.goal): 
        if env.is_goal(state):
            collected_solutions.append(action_trace)
            # if (len(collected_solutions) >= get_k_solutions): break
        
        # for action, successor_state in [(a, apply_action(state, a, self.env)) for a in sorted(self.env.env.action_space.all_ground_literals(state), key=str)]:
        for action, successor_state in env.successors(state):
            node.child_nodes[action] = TreeNode(state=successor_state.literals, action=action)
            successor_state_trace  = [successor_state] + state_trace
            successor_action_trace = action_trace + [action]
            if env.is_terminal(successor_state): continue
            queue.append((successor_state_trace, successor_action_trace))
    return root_node


