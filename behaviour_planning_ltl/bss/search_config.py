"""Search configuration flags.

Every flag defaults to the behaviour the paper experiments ran with, so a
`ForbiddenBehaviorLTLPlanner(env, dims)` built without a config reproduces the
published output exactly. Each non-default value is an opt-in.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchConfig:
    """Knobs for the tree search and behaviour monitoring.

    search:
        'iw'   — the original iterated-width BFS (default).
        'bfws' — best-first width search: novelty is a sort key partitioned on
                 (#unachieved-goals, behaviour cell), nothing is discarded.
    monitor:
        'formula' — re-evaluate each forbidden LTLf formula over the whole
                    prefix at every node (default; the original behaviour).
        'dfa'     — compile each forbidden behaviour once into an automaton
                    (via LTLf progression), carry its state on each search
                    node, and prune by table lookup. Also keys the closed
                    list on (literals, automaton states) instead of literals
                    alone, and runs the behaviour check before novelty.
    novelty_rule (IW only; BFWS always uses the partitioned standard test):
        'legacy'   — prune successors adding fewer than i new literals
                     (default; the rule the published numbers used, even
                     though larger i searches less — see
                     docs/05-troubleshooting.md).
        'standard' — a state is novel at width i iff it contains an i-tuple
                     of literals unseen so far; i iterates 1, 2, then an
                     unfiltered BFS round, so widening actually widens.
    early_prune:
        False — off (default).
        True  — prune a node when every completion's behaviour is already
                forbidden: R(n) ⊆ F, decided through the dimensions'
                reachable_values() over-approximations. Dimensions that do
                not implement reachable_values() report TOP, which keeps
                the check sound and inert.
    heuristic (BFWS tie-break only):
        'attract'  — distance to the nearest unfilled behaviour cell
                     (default for BFWS; names a target instead of repelling
                     from filled cells).
        'coverage' — forbidden fraction of the reachable behaviour values,
                     h_B = |R(n) ∩ F| / |R(n)|.
        'none'     — no behaviour heuristic.
    max_explicit_dfa_atoms:
        Behaviour formulae over at most this many atoms get an explicit DFA
        (all states enumerated at compile time), which enables the
        trap-state table and distance-to-accepting. Larger formulae fall
        back to lazy progression with memoised transitions.
    """

    search: str = 'iw'
    monitor: str = 'formula'
    novelty_rule: str = 'legacy'
    early_prune: bool = False
    heuristic: str = 'attract'
    max_explicit_dfa_atoms: int = 10

    def __post_init__(self):
        allowed = {
            'search': ('iw', 'bfws'),
            'monitor': ('formula', 'dfa'),
            'novelty_rule': ('legacy', 'standard'),
            'heuristic': ('attract', 'coverage', 'none'),
        }
        for field, values in allowed.items():
            if getattr(self, field) not in values:
                raise ValueError(f"SearchConfig.{field} must be one of {values}, got {getattr(self, field)!r}")
        if self.max_explicit_dfa_atoms < 0:
            raise ValueError("SearchConfig.max_explicit_dfa_atoms must be >= 0")


DEFAULT_CONFIG = SearchConfig()
