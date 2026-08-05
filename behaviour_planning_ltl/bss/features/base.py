
class ValueSet:
    """An over-approximation of the behaviour values a dimension can still reach.

    `size()` is the measure μ used by the coverage heuristic; None means
    unbounded (TOP-like), in which case coverage is 0 and the subset prune can
    never fire — any over-approximation is sound, tighter ones prune earlier.
    """

    def contains(self, value):
        raise NotImplementedError

    def size(self):
        """Number of values, or None when unbounded."""
        raise NotImplementedError


class TopValueSet(ValueSet):
    """Everything is reachable: the sound default for dimensions that have not
    implemented value tracking."""

    def contains(self, value):
        return True

    def size(self):
        return None


TOP = TopValueSet()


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
    # Value hooks (optional). A dimension that leaves these untouched stays
    # sound: TOP reachable values mean the value-based prune and the h_B
    # heuristic simply never act on this dimension.
    # ------------------------------------------------------------------

    def supports_values(self):
        """True when this dimension implements the value hooks below."""
        return False

    def initial_value_state(self):
        """Compact per-prefix summary this dimension advances step by step."""
        return None

    def advance_value_state(self, value_state, timestep, action, ltl_entry):
        """Fold one trace entry into the value state. `ltl_entry` is the merged
        {atom: bool} dict the search already produces for this step."""
        return value_state

    def reachable_values(self, value_state):
        """Over-approximation of behaviour values reachable by any completion of
        the prefix summarised by `value_state`.

        Default: TOP (all values). Any over-approximation is sound; tighter
        prunes earlier.
        """
        return TOP

    def forbidden_value_from_behaviour(self, behaviour):
        """This dimension's value inside a recorded behaviour string, or None
        when the string does not determine one (then the whole behaviour is
        excluded from value-based pruning, which is the sound direction)."""
        return None

    def exact_value(self, value_state):
        """The single value a plan ending right here would record, or None when
        the prefix does not determine one yet."""
        return None

    def candidate_targets(self, value_state, limit):
        """Up to `limit` (distance, value) pairs, cheapest first: the values this
        prefix could still realise and how many more steps each needs at least.
        Used by the attraction heuristic; empty means no guidance."""
        return []

    def partition_component(self, value_state, target_value):
        """This dimension's contribution to the novelty-partition cell, or None
        to stay out of the partition (the coarse choice)."""
        return None
