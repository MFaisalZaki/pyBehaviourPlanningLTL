
from behaviour_planning_ltl.bss.behaviour_values import TOP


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
        # Optional plan-length bound; gives bounded dimensions (cost) a finite reachable
        # set. SearchConfig.horizon overrides it via the behaviour space.
        self.horizon = self.additional_information.get('horizon') if isinstance(self.additional_information, dict) else None

    def __len__(self):
        return len(self.var_domain_values)

    def get_domain(self):
        return list(self.var_domain_values)

    def extract_ltl(self, t, action_trace, states_trace):
        raise NotImplementedError

    def extract_behaviour_ltl(self, ltl_trace):
        raise NotImplementedError

    # ------------------------------------------------------------------ value space --
    # Everything below is optional. The defaults describe a dimension with no value
    # model: reachable_values() answers TOP (all values), which is sound — any
    # over-approximation is; TOP just never prunes — so existing custom dimensions keep
    # working with pruning decisions unchanged.

    def init_summary(self):
        """Per-search-node summary of the prefix, threaded through update_summary()."""
        return None

    def update_summary(self, summary, t, action_trace, state):
        """Fold one more step into the summary. Called once per generated successor."""
        return None

    def plan_value(self, action_trace, ltl_trace):
        """The behaviour value a completed plan pins for this dimension (hashable), or
        None when the dimension has no value model. Must be pure — unlike
        extract_behaviour_ltl() it records nothing."""
        return None

    def forbid_value(self, value):
        """Register a found plan's value in this dimension's forbidden structure."""

    def reachable_values(self, prefix):
        """Over-approximation of behaviour values reachable by any completion of `prefix`.
        Default: TOP (all values). Any over-approximation is sound; tighter prunes earlier."""
        return TOP

    def partition_key(self, summary):
        """Coarse key for the BFWS novelty partition; None contributes nothing."""
        return None
