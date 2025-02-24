	def __search_k__(self, i, prune_node, get_k_solutions):
		# A bfs state will be a tuple of the state and the action that led to that state.
		debug_log = defaultdict(dict)
		t = 0
		queue = []
		collected_solutions = []
		visited = set()
		init_state, info = self.env.reset()
		queue.append(([init_state], [], [], init_state.literals))
		while (len(queue) > 0):
			t += 1
			debug_log[t] = defaultdict(dict)
			

			state_trace, action_trace, ltl_trace, literals_history = queue.pop(0)
			state = state_trace[0]
			
			debug_log[t]['i'] = i
			debug_log[t]['get_k_solutions'] = get_k_solutions
			debug_log[t]['state'] = ' ^ '.join((map(str, state.literals)))
			debug_log[t]['visited-before'] = state.literals in visited
			debug_log[t]['successor-states'] = []
			
			if state.literals in visited: continue
			visited.add(state.literals)
			if check_goal(state, init_state.goal): 
				collected_solutions.append(action_trace)
				if (len(collected_solutions) >= get_k_solutions): break
			successor_states = list(map(lambda a: (a, apply_action(state, a, self.env)), sorted(self.env.env.action_space.all_ground_literals(state), key=str)))
			
			for action, successor_state in successor_states:
				successor_state_trace  = [successor_state] + state_trace
				successor_action_trace = action_trace + [action]
				successor_ltl_trace    = ltl_trace + [self.bspace.extract_trace(len(state_trace), successor_action_trace, successor_state)]
				
				successor_details = {
					'state': ' ^ '.join((map(str, successor_state.literals))),
					'action': str(action),
					'ltl-trace': list(map(lambda o: [(k,v) for k,v in o.items()], successor_ltl_trace)),
					'novelty-prune': len(frozenset(successor_state.literals) - literals_history) == i,
					'behaviour-prune': prune_node(successor_ltl_trace)
				}

				debug_log[t]['successor-states'].append(successor_details)
				
				# Novelty pruning.
				if len(frozenset(successor_state.literals) - literals_history) == i: continue
				# Behaviour pruning.
				if prune_node(successor_ltl_trace): continue
				queue.append((successor_state_trace, successor_action_trace, successor_ltl_trace, frozenset.union(frozenset(successor_state.literals), literals_history)))
		
		if len(collected_solutions) > 0:
			import json
			import os
			import datetime
			dumpdir = '/Users/mustafafaisal/Developer/pyBehaviourPlanningLTL/sandbox-runs'
			# get time and date
			current_time = datetime.datetime.now()
			# Format the time and date as a string
			formatted_time = current_time.strftime("%Y-%m-%d_%H-%M-%S")
			dumpfile = os.path.join(dumpdir, f'{formatted_time}.json')
			with open(dumpfile, 'w') as f:
				json.dump(debug_log, f, indent=4)
			pass
		
		
		return collected_solutions