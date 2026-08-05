"""Counters around the simulator. Observation only — nothing here steers the search.

The paper reports BehaviourDiversityCount; these counters add the two numbers the brief
asks to report alongside it: simulator calls per behaviour found, and plans found within
a simulator-call budget. A "simulator call" is one env.successors() expansion — the unit
of black-box work the planner performs — with resets and simulate() replays counted
separately so nothing is hidden.
"""


class SearchStatistics:
    def __init__(self):
        self.simulator_calls = 0        # env.successors() expansions
        self.simulator_resets = 0       # env.reset() calls
        self.simulator_walks = 0        # env.simulate() replays (behaviour extraction)
        self.nodes_generated = 0
        self.nodes_expanded = 0
        self.pruned_by_novelty = 0
        self.pruned_by_behaviour = 0
        self.pruned_early = 0
        self.search_rounds = 0          # one per __bfs__/best-first run
        # (cumulative simulator_calls, "behaviour" | "plan") — behaviours are stamped by
        # the outer forbid loop, plans by the search the moment a goal is collected.
        self.discovery_log = []

    def record_discovery(self, kind):
        self.discovery_log.append((self.simulator_calls, kind))

    def behaviours_found(self):
        return sum(1 for _, kind in self.discovery_log if kind == "behaviour")

    def plans_found(self):
        return sum(1 for _, kind in self.discovery_log if kind == "plan")

    def simulator_calls_per_behaviour(self):
        """None when no behaviour was found — an honest 'undefined', not infinity."""
        behaviours = self.behaviours_found()
        return self.simulator_calls / behaviours if behaviours else None

    def plans_within_budget(self, simulator_call_budget):
        """How many plans had been collected by the time the budget was spent."""
        return sum(
            1
            for calls, kind in self.discovery_log
            if kind == "plan" and calls <= simulator_call_budget
        )

    def as_dict(self):
        return {
            "simulator-calls": self.simulator_calls,
            "simulator-resets": self.simulator_resets,
            "simulator-walks": self.simulator_walks,
            "nodes-generated": self.nodes_generated,
            "nodes-expanded": self.nodes_expanded,
            "pruned-by-novelty": self.pruned_by_novelty,
            "pruned-by-behaviour": self.pruned_by_behaviour,
            "pruned-early": self.pruned_early,
            "search-rounds": self.search_rounds,
            "behaviours-found": self.behaviours_found(),
            "plans-found": self.plans_found(),
            "simulator-calls-per-behaviour": self.simulator_calls_per_behaviour(),
            "discovery-log": list(self.discovery_log),
        }
