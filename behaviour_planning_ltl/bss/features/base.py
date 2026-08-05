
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

    # ------------------------------------------------------------------
    # Behaviour-value protocol. Everything below is optional: the defaults
    # make a dimension opaque (TOP / unknown), which keeps every pruning
    # decision and heuristic sound while a dimension is being migrated.
    # `prefix` is a dict with the keys 'action_trace', 'ltl_trace' and
    # 'state' (the last state reached); dimensions read what they need.
    # ------------------------------------------------------------------

    def extract_behaviour_value(self, action_trace, ltl_trace):
        """The dimension's value for a COMPLETE plan, as a hashable —
        the semantic counterpart of extract_behaviour_ltl's formula (an int
        cost, a tuple ordering, a frozenset of resources). None (default)
        identifies the behaviour by its formula string instead, which keeps
        joint behaviours distinct but makes the value opaque to
        reachability reasoning."""
        return None

    def reachable_values(self, prefix, limit):
        """Over-approximation of the behaviour values reachable by ANY
        completion of `prefix`: an iterable of at most `limit` values, or
        None for TOP (more than `limit`, or unknown). Any over-approximation
        is sound; tighter prunes earlier. Default: TOP."""
        return None

    def distance_to_value(self, prefix, value):
        """Estimate of the steps a completion of `prefix` needs before its
        behaviour value can be `value` (used for search guidance, so it need
        not be admissible). math.inf when no completion can reach it,
        None (default) when the dimension cannot tell."""
        return None

    def cell_of(self, prefix):
        """This dimension's contribution to the behaviour-cell partition
        key used by BFWS novelty. None (default) excludes the dimension
        from the partition — the coarse, safe choice."""
        return None

    def unachieved_goal_count(self, state):
        """Number of goal predicates not yet holding in `state`, for
        dimensions that know the goal structure. None (default) when the
        dimension has no goal signal."""
        return None
