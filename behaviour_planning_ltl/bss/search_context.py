"""What one check() call hands the tree search, besides the trace-mode callback.

BehaviorSpaceLTL builds a fresh SearchContext per assumption set: compiled behaviour
monitors (when the configuration wants them), the returned-plan filters, the dimension
prefix trackers behind reachable_values(), and the statistics sink. The planners consume
it without knowing how formulas are parsed, so trace mode and monitor mode stay two
implementations of one contract.
"""

import re

from behaviour_planning_ltl.bss.heuristics import make_heuristic
from behaviour_planning_ltl.bss.ltlf_monitor import parse_ltlf

_PLAN_CONJUNCTION = re.compile(r"^\(?\s*[a-z0-9_]+(?:\s*&\s*[a-z0-9_]+)*\s*\)?$")


def _plan_atom_set(formula):
    """A returned plan is forbidden as a plain conjunction of action atoms; recover the
    atom set so the per-node check is a subset test instead of an LTLf evaluation.
    Returns None when the string is not the shape the planner emits."""
    if _PLAN_CONJUNCTION.match(formula) is None:
        return None
    return frozenset(atom.strip() for atom in formula.strip().strip("()").split("&"))


class SearchContext:
    def __init__(self, config, statistics, monitors=None, plan_formulas=(),
                 dimensions=(), forbidden_values=(), horizon=None):
        self.config = config
        self.statistics = statistics
        self.monitors = monitors
        self.plan_formulas = list(plan_formulas)
        self.plan_atom_sets = [_plan_atom_set(f) for f in self.plan_formulas]
        self._plan_fallbacks = {}
        self.dimensions = list(dimensions)
        self.forbidden_values = [tuple(v) for v in forbidden_values]
        self.horizon = horizon
        self.heuristic = make_heuristic(
            config.heuristic, self.dimensions, self.forbidden_values, horizon
        )

    # -- behaviour pruning ---------------------------------------------------------

    @property
    def monitors_active(self):
        return self.monitors is not None and len(self.monitors) > 0

    def behaviour_prunes(self, mstate):
        """Same nodes as the trace-mode behaviours loop, as a table lookup."""
        return self.monitors.prunes(mstate)

    def plans_prune(self, obs):
        """__check_assumptions__ evaluates the forbidden-plan disjunction on the last
        trace entry only; the atom-set subset test is that check without the parser."""
        if not self.plan_formulas:
            return False
        true_atoms = {atom for atom, value in obs.items() if value}
        for formula, atoms in zip(self.plan_formulas, self.plan_atom_sets):
            if atoms is not None:
                if atoms <= true_atoms:
                    return True
            else:
                # Not the planner's shape — fall back to the real semantics.
                parsed = self._plan_fallbacks.get(formula)
                if parsed is None:
                    parsed = self._plan_fallbacks[formula] = parse_ltlf(formula)
                if parsed.truth([obs]):
                    return True
        return False

    # -- early pruning (LTL3 bad prefix) ---------------------------------------------

    def early_prunes(self, mstate, dimension_states):
        """Sound cut: fire only when no completion can produce an unseen behaviour.

        Two sources, both optional: a monitor state that is universal (every completion
        satisfies some forbidden formula — rare, the DFA alphabet is free), and the
        dimensions' reachable_values() saying every reachable joint value is already
        forbidden (R(n) subset of F — this is where the monotonicity facts live).
        """
        if not self.config.prune_early:
            return False
        if self.monitors_active and self.monitors.prunes_early(mstate):
            return True
        return self.reachable_values_prune(dimension_states)

    def reachable_values_prune(self, dimension_states):
        """R(n) subset of F, computed exactly: the joint reachable set can only be a
        subset of the forbidden set when it is no larger, and the forbidden set is a
        handful of points, so enumerate and check."""
        if not self.forbidden_values or not self.dimensions or dimension_states is None:
            return False
        reachable = [
            dimension.reachable_values(state, horizon=self.horizon)
            for dimension, state in zip(self.dimensions, dimension_states)
        ]
        total = 1
        for values in reachable:
            size = values.size()
            if size is None:  # unbounded or unknown: some completion always escapes
                return False
            total *= size
            if total > len(self.forbidden_values):
                return False
        forbidden = set(self.forbidden_values)
        joint = [()]
        for values in reachable:
            joint = [cell + (v,) for cell in joint for v in values.iter_values()]
        return all(cell in forbidden for cell in joint)

    # -- dimension prefix tracking -----------------------------------------------------

    @property
    def tracks_dimensions(self):
        """Prefix states cost a tuple per node; only pay when something consumes them
        (the early prune, the h_B heuristic, or the BFWS cell partitioning)."""
        return bool(self.dimensions) and (
            self.config.prune_early
            or self.config.heuristic != "none"
            or self.config.search == "bfws"
        )

    def initial_dimension_states(self):
        return tuple(d.prefix_state_initial() for d in self.dimensions)

    def advance_dimension_states(self, states, obs):
        return tuple(
            d.prefix_state_advance(state, obs)
            for d, state in zip(self.dimensions, states)
        )

    def heuristic_value(self, dimension_states):
        """h_B for a node, 0.0 when no heuristic is configured or nothing is forbidden
        yet — the brief's 'flat at k=1' is by design, not an accident."""
        if self.heuristic is None:
            return 0.0
        return self.heuristic.value(dimension_states)

    def cell_of(self, dimension_states):
        """The behaviour-space cell a node is committed to so far — the BFWS partition
        key contribution. Dimensions that cannot commit mid-prefix return None and are
        left out (cost: every depth is not its own partition)."""
        return tuple(
            cell
            for d, state in zip(self.dimensions, dimension_states)
            for cell in [d.cell_of(state)]
            if cell is not None
        )
