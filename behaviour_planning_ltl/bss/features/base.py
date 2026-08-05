
from behaviour_planning_ltl.bss.features.reachable import TOP


class DimensionConstructorTreeSearch:
    def __init__(self, name, additional_information):
        self.name = name
        self.additional_information = additional_information
        self.var_domain_generator = None
        self.var_domain_values = set()
        self.logs = []
        self.plan_found_str = f"plan_found_{''.join(filter(lambda c: c.isupper(), name))}".lower()
        self.init_state, _ = self.additional_information['env'].reset()
        self.env = self.additional_information['env']

    def __len__(self):
        return len(self.var_domain_values)

    def get_domain(self):
        return list(self.var_domain_values)

    def extract_ltl(self, t, action_trace, states_trace):
        raise NotImplementedError

    def extract_behaviour_ltl(self, ltl_trace):
        raise NotImplementedError

    # --- prefix tracking and reachable values (all optional) --------------------------
    # A dimension may summarise what a search prefix has committed to (prefix_state_*),
    # name the behaviour cell that commitment lands in (cell_of), and over-approximate
    # which of its values remain reachable by any completion (reachable_values). The
    # defaults — no state, no cell, TOP — are sound for every dimension and leave every
    # pruning decision exactly as it was, so existing dimensions migrate untouched.

    def prefix_state_initial(self):
        """State of this dimension at the search root (no trace entries consumed)."""
        return None

    def prefix_state_advance(self, prefix_state, obs):
        """Fold one merged trace entry (atom -> bool) into the prefix state. Must be
        cheap and return something hashable; it rides on every search node."""
        return prefix_state

    def cell_of(self, prefix_state):
        """The partition-key contribution for BFWS novelty, or None to opt out
        (a dimension whose prefix state changes every step — cost — would otherwise
        make each depth its own partition and novelty would stop discriminating)."""
        return None

    def reachable_values(self, prefix_state, horizon=None):
        """Over-approximation of behaviour values reachable by any completion of the
        prefix. Default: TOP (all values). Any over-approximation is sound; tighter
        prunes earlier. `horizon` bounds plan length for dimensions that need one."""
        return TOP
