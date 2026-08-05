"""Feature flags for the behaviour-space search.

Every behavioural change added on top of the published planner sits behind a flag here,
and every default reproduces the published behaviour bit-for-bit — a default-constructed
SearchConfiguration IS the paper's planner. Flip flags individually to adopt changes.

    from behaviour_planning_ltl.bss.search_configuration import SearchConfiguration
    config = SearchConfiguration(monitor="dfa", closed_list="literals-and-monitor")
    ForbiddenBehaviorLTLPlanner(env, dims, config=config)

The flags, and what flipping each one changes:

  monitor="trace" | "dfa"
      How forbidden behaviours are checked. "trace" re-evaluates every formula over the
      whole prefix at every node (the published planner). "dfa" compiles each formula
      once (bss/ltlf_monitor.py) and advances one table lookup per node. Same nodes get
      pruned either way — acceptance equals prefix truth — so this flag alone changes
      cost, not output. It is required by the flags below that need a monitor state.

  closed_list="literals" | "literals-and-monitor"        (needs monitor="dfa")
      "literals" reproduces the published closed list, which discards a state reached
      via a different behaviour prefix — a completeness leak in the thing the paper
      measures. "literals-and-monitor" keys visited on (state.literals, q), the real
      S x Q search space.

  prune_early=False | True
      The sound LTL3-style cut. With monitor="dfa", prunes nodes whose monitor state is
      universal (every completion satisfies a forbidden behaviour). Combined with
      dimensions that implement reachable_values(), also prunes when every reachable
      behaviour value is already forbidden (R(n) subset of F) — the check that carries
      the monotonicity facts the DFA alphabet lacks. Changes which nodes are expanded,
      never which behaviours exist.

  novelty_rule="legacy" | "classic"
      "legacy" keeps the published IW rule (iw_planner.py): prune successors adding
      fewer than i new literals along their own path — inverted, so larger i searches
      less, and goals needing a state revisit (Gripper) are unreachable. "classic" is
      the standard test: keep a state iff it contains a size-<=i tuple of literals never
      seen before in this iteration, so width widens as i grows.

  search="iw" | "bfws"
      "iw" is the published breadth-first loop. "bfws" replaces the FIFO with a best-
      first heap over <w, #g, h_B>: novelty computed relative to the (#g, behaviour
      cell) partition, unachieved goal count, then the forbidden-behaviour heuristic.
      BFWS always uses compiled monitors and the classic per-partition novelty test.

  heuristic="none" | "hb-overlap" | "hb-attract"          (used by search="bfws")
      The h_B tie-breaker. "hb-overlap" scores how much of the reachable behaviour set
      is already forbidden (repulsion); "hb-attract" scores distance to the nearest
      unfilled behaviour cell (attraction — the preferred variant: it names a target
      instead of pushing into any unexplored region).

  horizon=None | int
      Upper bound on plan cost used by the cost dimension's reachable_values(). None
      falls back to the behaviour space's search upperbound. Only consulted by
      prune_early and h_B; the published search never reads it.

  dfa_atom_cap, dfa_transition_budget
      When a formula's alphabet exceeds the cap (or the table the budget), the monitor
      falls back from an explicit DFA to memoised progression — same acceptance, weaker
      trap/universal detection, no distances.
"""

from dataclasses import dataclass

_MONITORS = ("trace", "dfa")
_CLOSED_LISTS = ("literals", "literals-and-monitor")
_NOVELTY_RULES = ("legacy", "classic")
_SEARCHES = ("iw", "bfws")
_HEURISTICS = ("none", "hb-overlap", "hb-attract")


@dataclass(frozen=True)
class SearchConfiguration:
    monitor: str = "trace"
    closed_list: str = "literals"
    prune_early: bool = False
    novelty_rule: str = "legacy"
    search: str = "iw"
    heuristic: str = "none"
    horizon: int | None = None
    dfa_atom_cap: int = 12
    dfa_transition_budget: int = 200_000

    def __post_init__(self):
        def expect(value, allowed, name):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")

        expect(self.monitor, _MONITORS, "monitor")
        expect(self.closed_list, _CLOSED_LISTS, "closed_list")
        expect(self.novelty_rule, _NOVELTY_RULES, "novelty_rule")
        expect(self.search, _SEARCHES, "search")
        expect(self.heuristic, _HEURISTICS, "heuristic")
        if self.closed_list == "literals-and-monitor" and not self.uses_monitor:
            raise ValueError(
                "closed_list='literals-and-monitor' keys visited on (literals, q) and "
                "therefore needs monitor='dfa' (or search='bfws', which implies it)"
            )
        if self.heuristic != "none" and self.search != "bfws":
            raise ValueError(
                "heuristic is a bfws ordering term; search='iw' is a FIFO and cannot "
                "consume it — set search='bfws' or heuristic='none'"
            )
        if self.horizon is not None and self.horizon < 1:
            raise ValueError("horizon must be a positive number of actions")

    @property
    def uses_monitor(self):
        """BFWS carries the monitor state on every node regardless of the flag; plain
        IW compiles monitors only when asked."""
        return self.monitor == "dfa" or self.search == "bfws"

    def is_legacy_default(self):
        """True when this configuration reproduces the published planner exactly."""
        return self == SearchConfiguration()
