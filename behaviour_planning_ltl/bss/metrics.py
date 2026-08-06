"""Search-effort counters, shared by every search path (counting changes no behaviour).

"Simulator calls" is the currency the paper's environments charge in: successor
expansions, resets, and plan replays all hit the black-box simulator. The planner
aggregates these into the two headline rates — simulator calls per behaviour found and
plans found per call budget — reported alongside BehaviourDiversityCount.
"""


class SearchMetrics:
    def __init__(self):
        self.successor_expansions = 0   # env.successors() calls
        self.resets = 0                 # env.reset() calls made by searches
        self.simulate_calls = 0         # env.simulate() replays for behaviour extraction
        self.nodes_generated = 0
        self.nodes_pruned_novelty = 0
        self.nodes_pruned_behaviour = 0
        self.nodes_pruned_trap = 0
        self.nodes_pruned_value = 0
        self.searches = 0

    @property
    def simulator_calls(self):
        return self.successor_expansions + self.resets + self.simulate_calls

    def as_dict(self):
        return {
            "simulator_calls": self.simulator_calls,
            "successor_expansions": self.successor_expansions,
            "resets": self.resets,
            "simulate_calls": self.simulate_calls,
            "nodes_generated": self.nodes_generated,
            "nodes_pruned_novelty": self.nodes_pruned_novelty,
            "nodes_pruned_behaviour": self.nodes_pruned_behaviour,
            "nodes_pruned_trap": self.nodes_pruned_trap,
            "nodes_pruned_value": self.nodes_pruned_value,
            "searches": self.searches,
        }
