"""PDDLGym's environments (https://github.com/tomsilver/pddlgym) behind the simulator interface
the planners search: `reset`, `successors`, `is_goal`, `is_terminal`, `simulate`.

`problem` is the factory up-lab calls for the tasks of tasks.yaml. PDDLGym is the simulator:
its action space gives the actions of a state and its transition function the next state.
Nothing here reads the PDDL for a planner.
"""
import warnings
from dataclasses import dataclass, field

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    import pddlgym  # noqa: F401  (registers the environments)
    from gym.envs.registration import registry
    from pddlgym.core import PDDLEnv


@dataclass(frozen=True)
class PDDLGymState:
    literals: frozenset                                  # as strings, what a state is told apart by
    raw: object = field(compare=False, repr=False)       # PDDLGym's own state


class PDDLGymSimulator:
    """Problem `index` of a registered environment such as ``PDDLEnvFerry-v0``."""

    def __init__(self, env, index=0):
        # Built from the registered arguments, without gym's wrappers: they count steps and
        # check types, and a search steps from arbitrary states.
        self.env = PDDLEnv(**{**registry[env].kwargs, 'render': None})
        self.env.fix_problem_index(index)
        self.name = f'{env}_{index}'

    @property
    def deterministic(self):
        return not self.env.domain.is_probabilistic

    @property
    def goals(self):
        """The goal's positive facts, as they appear in `literals`; none unless the goal is
        a conjunction of facts."""
        goal = self.env.problems[self.env._problem_idx].goal
        facts = getattr(goal, 'literals', [goal])
        if not all(hasattr(f, 'predicate') and not f.is_negative for f in facts):
            return []
        return sorted(map(str, facts))

    @property
    def operators(self):
        return sorted(p.name for p in self.env.action_predicates)

    @staticmethod
    def _state(raw):
        return PDDLGymState(frozenset(map(str, raw.literals)), raw)

    def reset(self):
        raw, info = self.env.reset()
        return self._state(raw), info

    def successors(self, state):
        self.env.set_state(state.raw)
        pairs = []
        # Sorted, as PDDLGym's sets come in another order in every process.
        for action in sorted(self.env.action_space.all_ground_literals(state.raw), key=str):
            child = self._state(self.env.sample_transition(action)[0])
            if child != state:       # inapplicable actions leave the state as it is
                pairs.append((str(action), child))
        return pairs

    def is_goal(self, state):
        return bool(self.env._is_goal_reached(state.raw))

    def is_terminal(self, state):
        return False                 # PDDLGym does not say when a goal is out of reach

    def simulate(self, plan):
        trace = [self.reset()[0]]
        for action in plan:
            trace.append(dict(self.successors(trace[-1]))[action])
        return trace


def problem(env, index=0):
    """The UP problem of an environment's problem, as `planiverse.up.problem` makes them."""
    from planiverse.up import SimulatorProblem
    simulator = PDDLGymSimulator(env, index)
    return SimulatorProblem(simulator, simulator.name)
