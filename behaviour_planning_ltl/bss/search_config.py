"""Search configuration flags.

Every flag defaults to the behaviour the paper's experiments ran with, so a
default-constructed ``SearchConfig()`` reproduces today's output bit for bit.
Each non-default value is an opt-in documented in docs/06-search-configuration.md.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SearchConfig:
    # Which search runs inside the behaviour space.
    #   'iw'   — the published FIFO width-search (default)
    #   'bfws' — best-first width search over <w_(#g,cell), #g, h_B>
    search: str = "iw"

    # How the forbidden-behaviour assumptions are checked per node.
    #   'formula' — re-evaluate each LTLf formula over the whole prefix (default)
    #   'dfa'     — compile each behaviour once, carry the DFA state q on the node,
    #               advance one transition per step; behaviour pruning becomes a
    #               table lookup and runs *before* the novelty test
    behaviour_monitor: str = "formula"

    # Closed-list key.
    #   'literals'   — physical state only (default; loses behaviours reached only
    #                  via a second behaviour prefix through the same state)
    #   'literals_q' — (state.literals, q): the true S × Q search space.
    #                  Requires behaviour_monitor='dfa'.
    closed_list: str = "literals"

    # Replace the "prefix satisfies a forbidden behaviour" cut with the sound one:
    # prune only DFA *trap* states, where every completion (the empty one included)
    # satisfies some forbidden behaviour. The legacy cut discards the whole subtree
    # of a matching prefix, losing plans that pass through a forbidden goal and
    # continue; the trap cut never removes a node with an escaping completion.
    # Two consequences, handled automatically: the forbidden-plans check becomes an
    # exact action-sequence match (the legacy subset test would cut extensions of
    # found plans), and the outer loop may see already-recorded behaviours again
    # (it forbids the duplicate plan and keeps searching). Under the free alphabet
    # traps fire late — for FG(... & plan_found_*)-guarded behaviours, never —
    # so combine with value_pruning for the early sound cut. Requires 'dfa'.
    trap_pruning: bool = False

    # IW novelty rule.
    #   'legacy'   — prune successors adding fewer than i new literals along the
    #                path (default; the published rule — larger i searches *less*,
    #                see docs/05-troubleshooting.md)
    #   'standard' — a state is novel iff it contains an i-tuple of literals unseen
    #                in any state generated so far this search; larger i admits more
    novelty_rule: str = "legacy"
    # The standard rule enumerates literal i-tuples, so width iteration is capped.
    # Width 2 resolves the revisit obstacle (a step back adds a new literal pair);
    # conjunctive goals can exceed any practical width — 'bfws' carries the same
    # corrected test as a sort key instead of a filter for those.
    standard_max_width: int = 2

    # §2 value machinery: prune a node when the over-approximated reachable
    # behaviour values R(n) are entirely forbidden (R(n) ⊆ F). No-op unless every
    # dimension implements the value hooks (the built-ins do).
    value_pruning: bool = False

    # Node ordering signal for 'bfws' (ignored by 'iw').
    #   None       — no h_B term (default)
    #   'coverage' — h_B = μ(R(n) ∩ F) / μ(R(n)); h_B = 1 recovers the hard prune
    #   'attract'  — h_B = min over unfilled cells c of d(R(n), c)
    heuristic: str | None = None

    # Collect several distinct-behaviour plans in one search sweep instead of one
    # per outer forbid-iteration ('bfws' + value-capable dimensions).
    fill_cells_per_search: bool = False

    # Explicit-DFA construction bounds; formulas beyond either bound are monitored
    # by progression (no trap states / accepting distance, same acceptance).
    dfa_max_explicit_atoms: int = 10
    dfa_max_explicit_states: int = 2000

    # Attraction search bounds (per-dimension candidate targets, product pops).
    attraction_candidates_per_dimension: int = 6
    attraction_max_combinations: int = 64

    def __post_init__(self):
        if self.search not in ("iw", "bfws"):
            raise ValueError(f"search must be 'iw' or 'bfws', got {self.search!r}")
        if self.behaviour_monitor not in ("formula", "dfa"):
            raise ValueError(
                f"behaviour_monitor must be 'formula' or 'dfa', got {self.behaviour_monitor!r}"
            )
        if self.closed_list not in ("literals", "literals_q"):
            raise ValueError(
                f"closed_list must be 'literals' or 'literals_q', got {self.closed_list!r}"
            )
        if self.novelty_rule not in ("legacy", "standard"):
            raise ValueError(
                f"novelty_rule must be 'legacy' or 'standard', got {self.novelty_rule!r}"
            )
        if self.heuristic not in (None, "coverage", "attract"):
            raise ValueError(
                f"heuristic must be None, 'coverage' or 'attract', got {self.heuristic!r}"
            )
        if self.closed_list == "literals_q" and self.behaviour_monitor != "dfa":
            raise ValueError("closed_list='literals_q' needs behaviour_monitor='dfa'")
        if self.trap_pruning and self.behaviour_monitor != "dfa":
            raise ValueError("trap_pruning needs behaviour_monitor='dfa'")
        if self.standard_max_width < 1:
            raise ValueError("standard_max_width must be >= 1")
