"""Joint behaviour-value machinery: the §2 prune and the h_B heuristic.

A behaviour cell is a tuple of per-dimension values (cost, ordering, used-set,
...). The forbidden set F is the set of cells whose behaviours the outer loop
has already recorded. Per node the engine answers, over the dimensions'
`reachable_values()` over-approximations R(n):

* ``prune``     — R(n) ⊆ F: no completion can record a new behaviour. Sound,
  because R(n) over-approximates and unparseable behaviours are simply left out
  of F (under-pruning, never over-pruning).
* ``coverage``  — h_B = μ(R(n) ∩ F) / μ(R(n)). Computed by iterating F (small)
  against per-dimension membership tests, so no product enumeration is needed;
  coverage == 1 with a finite μ(R) *is* the hard prune — one construction with
  a threshold, not two mechanisms.
* ``attraction``— h_B = min over unfilled cells c of d(R(n), c), with d the sum
  over dimensions of steps still needed to realise c. Names a target instead of
  repelling from filled cells; the argmin cell doubles as the BFWS novelty
  partition.

The engine only prunes when *every* dimension implements the value hooks (a
joint cell with a wildcard would over-prune); guidance (coverage / attraction /
partition) runs on the subset of dimensions that do.
"""

import heapq


class BehaviourValueEngine:
    def __init__(self, dimensions, forbidden_behaviours, candidates_per_dimension=6,
                 max_combinations=64):
        self.dimensions = list(dimensions)
        self.candidates_per_dimension = candidates_per_dimension
        self.max_combinations = max_combinations
        self.value_positions = [
            i for i, d in enumerate(self.dimensions) if d.supports_values()
        ]
        self.all_support = len(self.value_positions) == len(self.dimensions) > 0

        # F: one cell per forbidden behaviour, projected onto the value-capable
        # dimensions; behaviours any of those dimensions cannot parse are dropped.
        self.forbidden_cells = set()
        for behaviour in forbidden_behaviours:
            cell = []
            for i in self.value_positions:
                value = self.dimensions[i].forbidden_value_from_behaviour(behaviour)
                if value is None:
                    cell = None
                    break
                cell.append(value)
            if cell is not None:
                self.forbidden_cells.add(tuple(cell))

    @property
    def guiding(self):
        return len(self.value_positions) > 0

    # -- per-node value states ---------------------------------------------

    def initial_states(self):
        return tuple(d.initial_value_state() for d in self.dimensions)

    def advance(self, states, timestep, action, ltl_entry):
        return tuple(
            d.advance_value_state(s, timestep, action, ltl_entry)
            for d, s in zip(self.dimensions, states)
        )

    # -- coverage and the hard prune ---------------------------------------

    def coverage(self, states):
        """μ(R(n) ∩ F) / μ(R(n)) over the value-capable dimensions; 0.0 when any
        measure is unbounded or nothing is forbidden."""
        if not self.guiding or not self.forbidden_cells:
            return 0.0
        reachable = [self.dimensions[i].reachable_values(states[i])
                     for i in self.value_positions]
        total = 1
        for r in reachable:
            size = r.size()
            if size is None:
                return 0.0
            total *= size
        if total == 0:
            return 0.0
        overlap = sum(
            1 for cell in self.forbidden_cells
            if all(r.contains(v) for r, v in zip(reachable, cell))
        )
        return overlap / total

    def prune(self, states):
        """R(n) ⊆ F — every completion lands on an already-recorded behaviour.
        Requires every dimension to be value-capable; otherwise never prunes."""
        return self.all_support and bool(self.forbidden_cells) \
            and self.coverage(states) >= 1.0

    # -- attraction ---------------------------------------------------------

    def attraction(self, states):
        """(distance, cell) of the nearest unfilled behaviour cell, distance being
        the summed per-dimension steps still needed. (0, None) without guidance."""
        if not self.guiding:
            return 0, None
        per_dim = []
        for i in self.value_positions:
            candidates = list(self.dimensions[i].candidate_targets(
                states[i], self.candidates_per_dimension))
            if not candidates:
                return 0, None  # a dimension offers no guidance: stay neutral
            per_dim.append(candidates)

        # Best-first over the candidate product: pop index vectors by summed
        # distance until one names a cell outside F.
        start = tuple(0 for _ in per_dim)
        seen = {start}
        heap = [(sum(c[0][0] for c in per_dim), start)]
        pops = 0
        while heap and pops < self.max_combinations:
            distance, index = heapq.heappop(heap)
            pops += 1
            cell = tuple(c[i][1] for c, i in zip(per_dim, index))
            if cell not in self.forbidden_cells:
                return distance, cell
            for pos in range(len(index)):
                if index[pos] + 1 < len(per_dim[pos]):
                    nxt = index[:pos] + (index[pos] + 1,) + index[pos + 1:]
                    if nxt not in seen:
                        seen.add(nxt)
                        gain = per_dim[pos][index[pos] + 1][0] - per_dim[pos][index[pos]][0]
                        heapq.heappush(heap, (distance + gain, nxt))
        # Everything nearby is filled: report just beyond the nearest filled cell.
        return sum(c[0][0] for c in per_dim) + 1, None

    # -- cells ---------------------------------------------------------------

    def partition_cell(self, states, target_cell=None):
        """The novelty-partition cell for a node: per-dimension components, the
        attraction target's when one is known, the committed projection otherwise."""
        components = []
        for slot, i in enumerate(self.value_positions):
            target = target_cell[slot] if target_cell is not None else None
            components.append(
                self.dimensions[i].partition_component(states[i], target))
        return tuple(components)

    def exact_cell(self, states):
        """The cell a plan ending right here would record, or None if any
        value-capable dimension cannot pin its value down yet."""
        if not self.guiding:
            return None
        cell = []
        for i in self.value_positions:
            value = self.dimensions[i].exact_value(states[i])
            if value is None:
                return None
            cell.append(value)
        return tuple(cell)
