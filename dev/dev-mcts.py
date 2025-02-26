import pddlgym
from behaviour_planning_simulators.tree_search.fbi.planner.utilities import MonteCarlo

envname = "PDDLEnvDepot-v0"

env = pddlgym.make(envname)
env.env.fix_problem_index(0)
env.env.seed(0)

initstate, _ = env.reset()

mcts_planner = MonteCarlo(env)

mcts_planner.simulate(1000)

p = mcts_planner.extract_plans(k=10, quality=0.0, diversity=0.3)


pass