"""Search configuration flags.

Every behavioural change added on top of the published planner sits behind a flag here,
and every default reproduces the published behaviour exactly — running with
``SearchConfig()`` (or no config at all) must give the same plans, in the same order,
as the code the paper's experiments ran on. Tests in ``test_config_compat.py`` hold
that line.

Flag summary:

``monitor``
    "trace" (default): re-evaluate every forbidden formula over the whole prefix at each
    node, exactly as published. "progression": compile each behaviour once and carry a
    residual-formula state per node — same pruning decisions, O(1) per step.
``closed_list``
    "state" (default): key visited on ``state.literals`` alone. "state_q": key on
    ``(state.literals, monitor state)``. The search space is S x Q — the same physical
    state reached via a different behaviour prefix is a different node, and the default
    key silently drops the second one, losing reachable behaviours.
``check_order``
    "novelty_first" (default) or "behaviour_first". Once behaviour pruning is a table
    lookup it is cheaper than the set-difference novelty test, and it is the sound one.
``trap_prune``
    Prune nodes whose monitor state can no longer avoid some forbidden behaviour (no
    rejecting DFA state reachable). Sound; fires early for ordering behaviours and, by
    construction, never for FG-shaped ones (the automaton's alphabet is free — it does
    not know cost cannot decrease; that early prune comes from ``reachable_prune``).
``reachable_prune``
    The LTL3-style bad-prefix condition R(n) subseteq F over dimension value space:
    prune when every completion's behaviour-value tuple is already forbidden. Uses
    ``reachable_values()`` over-approximations; dimensions without a value model
    contribute TOP and disable the product check.
``heuristic``
    h_B for ordering the BFWS open list: "coverage" (share of reachable completions
    already forbidden) or "attract" (steps to the nearest unfilled behaviour cell —
    prefer naming a target over repelling from filled cells). "none" keeps ties FIFO.
``planner``
    "iw" (default): the published iterated-width loop. "bfws": best-first width search —
    novelty as a sort key partitioned on (#unachieved goals, behaviour cell), nothing
    discarded, complete for any width.
``novelty_rule``
    "legacy" (default): the published rule — prunes successors adding fewer than i new
    literals along their own path, so larger i searches less (see
    docs/05-troubleshooting.md). "standard": a state is novel if it contains an atom
    tuple of size <= i unseen so far in this search; i then genuinely widens.
``collect``
    "single" (default): one plan per outer forbid-iteration, as published. "archive"
    (BFWS only): one search fills many behaviour cells — solutions are deduplicated by
    value tuple and newly found behaviours are forbidden on the fly, collapsing the
    outer loop into the search.
``horizon``
    Optional upper bound on plan length. Gives the cost dimension a finite reachable
    interval [cost(n), horizon] so coverage/saturation can actually fire; without it
    cost prunes late by its nature (documented, not engineered around).
"""

from dataclasses import dataclass, fields


_CHOICES = {
    "monitor": ("trace", "progression"),
    "closed_list": ("state", "state_q"),
    "check_order": ("novelty_first", "behaviour_first"),
    "heuristic": ("none", "coverage", "attract"),
    "planner": ("iw", "bfws"),
    "novelty_rule": ("legacy", "standard"),
    "collect": ("single", "archive"),
}


@dataclass(frozen=True)
class SearchConfig:
    monitor: str = "trace"
    closed_list: str = "state"
    check_order: str = "novelty_first"
    trap_prune: bool = False
    reachable_prune: bool = False
    heuristic: str = "none"
    planner: str = "iw"
    novelty_rule: str = "legacy"
    collect: str = "single"
    horizon: int | None = None

    def __post_init__(self):
        for name, allowed in _CHOICES.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"{name}={value!r}; expected one of {allowed}")
        if self.planner == "bfws":
            # BFWS carries a monitor state on every node by construction.
            object.__setattr__(self, "monitor", "progression")
            object.__setattr__(self, "closed_list", "state_q")
        if self.closed_list == "state_q" and self.monitor != "progression":
            raise ValueError("closed_list='state_q' needs monitor='progression' (there is no q to key on otherwise)")
        if self.trap_prune and self.monitor != "progression":
            raise ValueError("trap_prune needs monitor='progression'")
        if self.heuristic != "none" and self.planner != "bfws":
            raise ValueError("heuristic is an open-list ordering; it needs planner='bfws'")
        if self.collect == "archive" and self.planner != "bfws":
            raise ValueError("collect='archive' needs planner='bfws'")
        if self.horizon is not None and self.horizon <= 0:
            raise ValueError("horizon must be a positive plan-length bound")

    @property
    def is_legacy(self):
        """True when every flag sits at its published default (fast-path guard)."""
        return self == SearchConfig()

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown SearchConfig fields: {sorted(unknown)}")
        return cls(**data)
