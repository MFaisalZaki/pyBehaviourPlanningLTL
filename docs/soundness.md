# Soundness of the pruning

This note proves that the pruning in `behaviour_planning_ltl` never removes a prefix that
could still lead to a behaviour the planner does not hold, and derives from it that
B-Coverage is complete and that each B-MaxSum step is optimal. Every definition is tied to
the code that implements it.

## 1. Setting

**Simulator.** A simulator gives an initial state $s_0$, a successor function
$\mathit{succ}(s)$ returning pairs $(a, s')$, a goal test and a dead-end test.

**Plan.** A *prefix* is a sequence $a_1 \dots a_i$ applicable from $s_0$; it visits
$s_0, s_1, \dots, s_i$. A *plan* is a prefix whose last state is a goal and none of whose
earlier states is a goal or a dead end. $c$ is the cost bound; only plans of at most $c$
actions are considered. A *completion* of a prefix $p$ is a plan that has $p$ as a proper
or improper prefix.

**Trace.** A dimension $D$ has LTLf properties $\varphi_1, \dots, \varphi_n$ over a set of
atoms and an extractor $\alpha$. The trace of a prefix is the word
$w(p) = \alpha(\bot, s_0)\,\alpha(a_1, s_1) \dots \alpha(a_i, s_i)$, one set of true atoms
per visited state. It is never empty.

**Value and behaviour.** The value of a plan $\pi$ on $D$ is the truth vector
$v_D(\pi) = (w(\pi) \models \varphi_1, \dots, w(\pi) \models \varphi_n)$. Its behaviour
$\beta(\pi)$ is the tuple of its values over the dimensions, and the behaviour formula is
the conjunction, over every property, of the property or its negation
(`BehaviourSpace.formula`).

**Assumptions.**

- **A1 (simulator).** $\mathit{succ}$, the goal test and the dead-end test are functions
  of the state as identified by `state.literals`. No goal is reachable from a dead end.
- **A2 (extractor).** $\alpha(a, s)$ is a function of the action and the state reached.
- **A3 (automata).** For each property $\varphi$, `to_automaton` returns a complete
  deterministic automaton $A_\varphi = (Q, q_0, \delta, F)$ over sets of atoms such that
  for every non-empty word $w$: $w \models \varphi$ iff $\delta^*(q_0, w) \in F$. This is
  the LTLf-to-DFA construction of De Giacomo and Vardi (IJCAI 2013) as flloat implements
  it; the automaton has a transition for every state and every valuation.

A1 is Planiverse's environment contract. A3 is a property of the library, not proved
here; `tests/test_features.py` checks it against flloat's direct evaluation of the
formulas on every plan of the test environment.

## 2. What the search keeps

**Monitor state.** For a prefix $p$ and a property $\varphi$, let
$q_\varphi(p) = \delta^*(q_0, w(p))$. A search node is the pair
$(s, \mathbf q)$ of the state reached and the monitor states of all properties of all
dimensions (`Node.key`). `LTLDimension.start` and `step` compute $\mathbf q$ one letter at
a time.

**Lemma 1 (monitors).** For a plan $\pi$ and property $\varphi$:
$w(\pi) \models \varphi$ iff $q_\varphi(\pi) \in F$. Hence the behaviour of a plan is a
function of its goal node (`LTLDimension.value`).

*Proof.* By A3, as $w(\pi)$ is non-empty. $\square$

**Lemma 2 (merging).** Let prefixes $p$ and $p'$ reach the same node $(s, \mathbf q)$.
For every action sequence $u$: $pu$ is applicable iff $p'u$ is, they visit the same states
after $s$, and if both are plans then $\beta(pu) = \beta(p'u)$.

*Proof.* By A1 the states visited after $s$ depend only on $s$ and $u$, so applicability,
goals and dead ends agree. By A2 the letters appended to the trace are the same word $x$
for both. Then $q_\varphi(pu) = \delta^*(q_\varphi(p), x) = \delta^*(q_\varphi(p'), x) =
q_\varphi(p'u)$ for every property, and Lemma 1 gives equal behaviours. $\square$

So the behaviours a node can complete to are well defined, whichever prefix reached it.
Completions differ between $p$ and $p'$ only through the cost bound, which the search
handles by keeping the smallest depth of each node and expanding it again when a shorter
prefix reaches it (`BehaviourSpace._reach`).

## 3. Verdicts and reach

For an automaton state $q$ let $\mathit{later}(q)$ be the states reachable from $q$ by
one or more transitions. The *verdict* of $q$ (`Monitor.verdict`) is

- **true** if $\mathit{later}(q) \subseteq F$,
- **false** if $\mathit{later}(q) \cap F = \emptyset$,
- **open** otherwise.

The code computes $\mathit{later}$ on the graph of transitions whose guard is not the
constant false. This graph contains every transition some valuation takes, so the computed
set contains the true $\mathit{later}(q)$; a superset can only turn a true or false
verdict into open.

**Lemma 3 (verdicts).** Let $p$ be a prefix whose last state is not a goal, and $\pi$ a
completion of $p$. If the verdict of $q_\varphi(p)$ is true then $w(\pi) \models \varphi$;
if it is false then $w(\pi) \not\models \varphi$.

*Proof.* $p$ is not a plan, so $\pi = pu$ with $u$ non-empty and $w(\pi) = w(p)\,x$ with
$x$ non-empty. Then $q_\varphi(\pi) = \delta^*(q_\varphi(p), x) \in
\mathit{later}(q_\varphi(p))$, and Lemma 1 concludes. $\square$

**Admitted pairs.** For two properties $\varphi, \psi$ of one dimension,
$\mathit{adm}(\varphi, \psi) \subseteq \{0,1\}^2$ is the set of pairs
$(q \in F_\varphi,\ q' \in F_\psi)$ over the states $(q, q')$ reachable from
$(q_0, q'_0)$ by one or more letters in the product of the two automata, the letters
ranging over every valuation of their atoms (`admitted`). When the two properties have
more than `MAX_PAIR_ATOMS` atoms, all four pairs are admitted.

**Lemma 4 (pairs).** For every plan $\pi$:
$(w(\pi) \models \varphi,\ w(\pi) \models \psi) \in \mathit{adm}(\varphi, \psi)$.

*Proof.* Restricted to the atoms of the two properties, $w(\pi)$ is a non-empty word of
valuations, so the product reaches $(q_\varphi(\pi), q_\psi(\pi))$ in one or more letters;
by Lemma 1 the pair of memberships is the pair of truths. $\square$

**Reach.** For a node with monitor states $\mathbf q$ on dimension $D$,
$R_D(\mathbf q)$ is the set of vectors $t \in \{0,1\}^n$ such that $t_j$ equals the
verdict of $q_j$ wherever that verdict is not open, and $(t_i, t_j) \in
\mathit{adm}(\varphi_i, \varphi_j)$ for all $i < j$ (`LTLDimension._vectors`). When more
than `MAX_UNKNOWN` verdicts are open the reach is *unlisted* (`None`).

**Lemma 5 (reach).** Let $p$ be a prefix whose last state is not a goal, with monitor
states $\mathbf q$ on $D$ and a listed reach. Every completion $\pi$ of $p$ has
$v_D(\pi) \in R_D(\mathbf q)$.

*Proof.* $v_D(\pi)$ agrees with every non-open verdict by Lemma 3, and satisfies every
pairwise condition by Lemma 4. Those are the two conditions defining the reach. $\square$

## 4. The pruning rule is sound

Let $H$ be a set of behaviours (the held ones). A node $N$ is *covered* by $H$
(`BehaviourSpace.covered`) when

- $N$ is a goal node and its behaviour is in $H$; or
- $N$ is not a goal node, every dimension's reach is listed, and the number of behaviours
  of $H$ lying in $R = \prod_D R_D$ equals $|R|$.

The planners prune exactly the covered nodes (B-MaxSum also prunes on its bound, treated
in Section 6).

**Theorem 1 (soundness).** If $N$ is covered by $H$, then every completion of every
prefix that reaches $N$ has its behaviour in $H$. Equivalently: a prefix that has a
completion with a behaviour outside $H$ is never pruned.

*Proof.* If $N$ is a goal node, a prefix reaching it is a plan, its only completion is
itself, and its behaviour is that of $N$ by Lemma 1, which is in $H$.

Otherwise let $\pi$ be a completion of a prefix $p$ reaching $N$. By Lemma 5, applied to
each dimension, $\beta(\pi) \in R$. The behaviours of $H$ are distinct, so if $|R|$ of
them lie in the finite set $R$ then $R \subseteq H$, and $\beta(\pi) \in H$.

If $R$ is empty the condition holds with zero behaviours inside; Lemma 5 then shows $p$
has no completion at all, and the statement is vacuous. $\square$

**Corollary 1 (monotonicity).** If $N$ is covered by $H$ and $H \subseteq H'$, then every
completion through $N$ has its behaviour in $H'$. The held set only grows during a call,
so a node pruned once never needs to be reconsidered, and pruning a node also soundly
discards all its descendants, whose completions are completions through $N$.

**What is approximated.** The reach is a superset of the values completions actually
take: pairs of properties are checked but not triples, dimensions are treated as
independent, the automata do not know which valuations the simulator can produce, and an
unlisted reach counts as "anything". Each of these makes fewer nodes covered. None can
make a node covered that should not be, since Theorem 1 only uses that the reach contains
every completion's value.

## 5. B-Coverage is complete

Consider `BCoveragePlanner` with no novelty width and no timeout. Let $B$ be the set of
behaviours of the plans of at most $c$ actions.

**Theorem 2 (completeness).** The planner returns plans with $\min(k, |B|)$ distinct
behaviours. In particular, with $k \ge |B|$ it returns one plan for every behaviour of
$B$.

*Proof.* Returned behaviours are distinct because a goal node whose behaviour is held is
covered and skipped. Suppose the search ends with fewer than $k$ behaviours and some
$b \in B$ not in the final held set $H$. Take a plan $\pi = a_1 \dots a_m$, $m \le c$,
with $\beta(\pi) = b$, and let $N_i$ be the node its prefix of length $i$ reaches.

*Claim: every $N_i$ is created, and popped unpruned with recorded depth at most $i$.* By
induction on $i$. $N_0$ is the root; it is not covered by any subset of $H$, by Theorem 1
and $b \notin H$, so it is pushed and popped. Assume the claim for $i < m$. $N_i$ is not
a goal node, as $\pi$ is a plan, so popping it expands it and generates the successor
$(a_{i+1}, s_{i+1})$, whose node is $N_{i+1}$, at depth at most $i + 1$.

- It is not dropped: if it is not a goal node then $i + 1 < m \le c$, and it is not a dead
  end since a goal is reachable from it (A1).
- If it was not seen before, it is created and offered to the queue; it is not covered
  (Theorem 1), so it is pushed, and popped before the search ends since the search ends
  only when the queue is empty or $k$ behaviours are held.
- If it was seen before with a larger recorded depth, it is pushed again with the smaller
  one; if with a smaller or equal depth, it was already pushed unpruned by the same
  argument, with that depth.

Each time it is popped it is again not covered, by Corollary 1. This proves the claim.

So $N_m$, a goal node with behaviour $b$, is popped. Either it is covered, which means
$b$ is held, or it is yielded and $b$ becomes held. Both contradict $b \notin H$.
$\square$

**Corollary 2 (cheapest plans).** The plan returned for each behaviour is a shortest plan
with that behaviour.

*Proof.* The priority is constant, so nodes are popped in order of depth, and a node is
generated at depth $d + 1$ only by popping one of depth $d$: the search is breadth-first
and the depth recorded for a node is the length of a shortest prefix reaching it through
unpruned nodes. Let $b$ be taken at a goal node of depth $d$ and suppose a plan $\pi$
with behaviour $b$ has fewer than $d$ actions. Up to that moment $b$ was not held, so by
Theorem 1 no prefix of $\pi$ was covered; by the argument of Theorem 2 its goal node is
then popped at depth below $d$, before the one taken. Contradiction. $\square$

## 6. Each B-MaxSum step is optimal

Dissimilarity on a dimension is the normalised Hamming distance between truth vectors,
and $\psi_M$ is its mean over the dimensions. For a held set $H$ the gain of a behaviour
$b$ is $g(b) = \sum_{h \in H} \psi_M(b, h)$.

**Bound.** For a non-goal node with monitor states $\mathbf q$ on $D$ and a held value
$v$ (`LTLDimension.bound`):

- if the reach is listed, $\mathit{ub}_D(\mathbf q, v) = \max_{t \in R_D(\mathbf q)}
  \psi_D(t, v)$, and $0$ for an empty reach;
- otherwise it is the number of positions whose verdict is open or differs from $v$,
  over $n$.

The bound of a node for a held behaviour $h$ is the mean of $\mathit{ub}_D$ over the
dimensions, and its priority $G(N)$ is the sum over $H$. For a goal node the priority is
its exact gain (`BehaviourSpace.upper`).

**Lemma 6 (admissibility).** For every completion $\pi$ of a prefix reaching a non-goal
node $N$: $g(\beta(\pi)) \le G(N)$.

*Proof.* Fix $h \in H$ and a dimension $D$ with $v = h_D$. If the reach is listed,
$v_D(\pi)$ belongs to it (Lemma 5), so $\psi_D(v_D(\pi), v)$ is at most the maximum. If
not, by Lemma 3 $v_D(\pi)$ agrees with every non-open verdict, so it can differ from $v$
only at positions that are open or where the verdict differs from $v$. Averaging over
dimensions and summing over $H$ gives the claim. $\square$

**Theorem 3 (optimal step).** Consider one step of `BMaxSumPlanner` with held set $H$,
no novelty width and no timeout. If some plan of at most $c$ actions has a behaviour
outside $H$, the step returns a plan whose behaviour is outside $H$ and maximises $g$
over all such behaviours. Otherwise it returns nothing.

*Proof.* A step prunes a node when it is covered by $H$, or when its priority is strictly
below the exact gain of a goal node already generated in this step (the incumbent). Let
$\pi$ be a plan with $\beta(\pi) \notin H$ and maximal gain $g^*$, and $N_0, \dots, N_m$
the nodes of its prefixes.

No $N_i$ is covered (Theorem 1). No $N_i$ is pruned by the incumbent: its priority is at
least $g^*$ (Lemma 6 for $i < m$, equality for $i = m$), and the incumbent is a goal node
not covered by $H$ when recorded, so its gain is at most $g^*$. Hence, as in Theorem 2,
as long as the step has not returned, some $N_i$ is in the queue with priority at least
$g^*$.

The step returns the first goal node $N$ popped that is not covered. Nodes are popped by
decreasing priority, so $g(\beta(N)) = G(N) \ge g^*$ at that moment, and
$g(\beta(N)) \le g^*$ as $\beta(N) \notin H$. If no such plan exists, every goal node is
covered and nothing is returned. $\square$

Gains are rounded to nine decimals before they are compared, so that sums of the same
terms in a different order tie; "maximal" above is up to that rounding.

The greedy sequence of optimal steps is the selection rule extract_B-MaxSum, started from
a shortest plan. Theorem 3 says each step is exact; it does not say the final set
maximises B-MaxSum over all sets of $k$ behaviours, which greedy selection does not
guarantee.

## 7. What these results do not cover

- **Novelty width.** With `width` set, nodes are also discarded by IW-style novelty.
  Theorems 2 and 3 then do not hold; Theorem 1 still does. The planner says so in its
  logs.
- **Timeouts.** A call stopped by its deadline returns what it holds.
- **The fill.** When fewer than $k$ behaviours exist, further plans of held behaviours
  are added. This does not affect which behaviours are returned.
- **The library.** A3 is assumed. The tests compare the monitors with flloat's own
  evaluation of the formulas, and compare both planners with brute-force enumeration, on
  a small environment.
