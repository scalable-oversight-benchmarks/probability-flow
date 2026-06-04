# Homework: BN fundamentals

Three short pen-and-paper sets to build intuition for the things that came up
while planning `probability_flow`:

1. Observation = conditioning (what "observing a node" actually does).
2. Colliders and explaining-away (built up to the exact undercut result).
3. Why log-odds contributions do not add.

Conventions: all variables binary (0/1). An arrow `A -> B` means A is a parent
of B, so B's CPT is `P(B | A)`. "Observe X = x" means condition on that fact.
Do the exercises first; the answer key is at the bottom.

---

## Part 1 — Observation = conditioning

Network: `A -> B`. Prior `P(A=1) = 0.5`. CPT:
`P(B=1 | A=1) = 0.9`, `P(B=1 | A=0) = 0.2`.

- **1a.** Compute the marginal `P(B=1)` (no observations).
- **1b.** Observe `B = 1`. Compute `P(A=1 | B=1)` with Bayes' rule.
  Did observing the *child* change your belief about the *parent*?
- **1c.** Separately, observe `A = 1`. What is `P(B=1 | A=1)`? Compare how
  "observing a source node" differs from "observing a downstream node."

Takeaway to confirm: observing a leaf/source is essentially pinning its value
to certainty; observing a non-source node is genuine conditioning that flows
*backward* to its parents. There is no "prior" on B to set, yet observing B
still updates A.

---

## Part 2 — Colliders and explaining-away (the undercut, by hand)

Network: `A -> C <- B`. Priors `P(A=1) = P(B=1) = 0.5`, and A, B independent.
C is a noisy indicator of `A OR B`:
`P(C=1 | A,B) = 0.9` if `A=1` or `B=1`, else `0.1`.

(This is exactly the undercut model: C = evidence E, A = hypothesis H,
B = undercut U.)

- **2a.** With nothing observed, are A and B independent? What is `P(A=1)`?
- **2b.** Observe `C = 1`. Compute `P(A=1 | C=1)`.
- **2c.** Now additionally learn `B = 1`. Compute `P(A=1 | C=1, B=1)`.
  Compare to 2b: this drop is *explaining-away*.
- **2d.** Conceptual: in 2a, A and B were independent; in 2b/2c they are
  coupled. What single thing made them dependent? What would happen to the
  coupling if C were never observed?

Takeaway to confirm: the collider only couples its parents once the common
effect is observed. That is the entire reason the undercut-as-collider needs
observation to do anything.

---

## Part 3 — Why log-odds contributions do not add

Network: two premises into a target, `A -> T <- B`, with A, B independent,
priors `P(A=1) = P(B=1) = 0.5`. The target uses the log-odds (Jeffrey) rule
with `logit(prior_T) = 0` (so prior 0.5) and equal weights
`w = log L` for each premise, with `L = 9`:

`P(T=1 | A=a, B=b) = sigmoid(0 + a*w + b*w)`,  `a,b in {0,1}`.

Useful values: `sigmoid(0) = 0.5`, `sigmoid(w) = 0.9`, `sigmoid(2w) = 0.9878`,
`logit(p) = ln(p/(1-p))`.

- **3a.** Compute the true marginal `P(T=1)` by averaging the CPT over the four
  `(a,b)` states. Then compute `logit(P(T=1))`.
- **3b.** Compute each premise's *isolated* contribution the way v32 does: run
  the target with only A present and prior 0.5, get `P_A = E_a[sigmoid(a*w)]`,
  then `delta_A = logit(P_A)`. Same for B. Add: `delta_A + delta_B`.
- **3c.** Compare `logit(P(T=1))` from 3a with `delta_A + delta_B` from 3b.
  They disagree. Which is larger, and why does that direction make sense?
- **3d.** Redo 3a/3b with the premises *certain* (`P(A=1) = P(B=1) = 1`).
  Now do the contributions add? What does that tell you about the *source* of
  the non-additivity (hint: it is not loops, and not the inference algorithm)?
- **3e.** Optional: repeat with `L = 99` (`sigmoid(w)=0.99`, `sigmoid(2w)=0.9999`).
  Does the additivity gap grow or shrink as the arguments get stronger?

Takeaway to confirm: the rule is additive in log-odds only when the parents are
*observed/certain*. Averaging a saturating sigmoid over *uncertain* parents is
what breaks additivity, and it happens under exact inference on a plain tree.

---

## Answer key

### Part 1
- **1a.** `P(B=1) = 0.5*0.9 + 0.5*0.2 = 0.55`.
- **1b.** `P(A=1|B=1) = P(B=1|A=1)P(A=1) / P(B=1) = (0.9*0.5)/0.55 = 0.818`.
  Yes: observing the child moved the parent from 0.50 to 0.818. This is
  backward (diagnostic) inference, and there was no prior on anything to "set."
- **1c.** `P(B=1|A=1) = 0.9` directly. Observing the source A just pins it;
  the work is all forward. Observing B (1b) instead had to propagate backward.

### Part 2
- **2a.** Yes, independent (no common effect observed). `P(A=1) = 0.5`.
- **2b.** `P(C=1) = 0.25*(0.9+0.9+0.9+0.1) = 0.7`.
  `P(A=1, C=1) = 0.5 * [0.5*0.9 + 0.5*0.9] = 0.45`.
  `P(A=1 | C=1) = 0.45 / 0.7 = 0.643`.  (The same 0.643 as the undercut note.)
- **2c.** Given `B=1`, `P(C=1 | A, B=1) = 0.9` regardless of A, so C carries no
  information about A: `P(A=1 | C=1, B=1) = 0.5` (back to the prior).
- **2d.** Observing the common effect C is what coupled A and B. With C
  unobserved they stay independent, and the undercut B has no effect on A.

### Part 3
- **3a.** `P(T=1) = 0.25*(0.5 + 0.9 + 0.9 + 0.9878) = 0.82195`.
  `logit(0.82195) = ln(0.82195/0.17805) = 1.530`.
- **3b.** `P_A = 0.5*0.5 + 0.5*0.9 = 0.70`, `delta_A = logit(0.7) = 0.847`.
  Same for B. `delta_A + delta_B = 1.695`.
- **3c.** The sum (1.695) overshoots the truth (1.530). It makes sense because
  the sigmoid *saturates*: once one premise has pushed you toward 0.99, the
  second premise adds less than its standalone delta. The naive sum ignores
  this diminishing return, and averaging also drags in the both-absent state.
- **3d.** With certain premises, `P(T=1) = sigmoid(w + w) = sigmoid(2w) =
  0.9878`, `logit = 2w = 4.394`; and `delta_A = delta_B = logit(sigmoid(w)) =
  w = 2.197`, summing to `4.394`. They match exactly. So the non-additivity
  comes entirely from *uncertainty in the parents* (the marginalization), not
  from loops and not from any approximation in the solver.
- **3e.** The gap grows with stronger arguments (more saturation), so for large
  LRs the "sum of deltas" is an increasingly loose proxy for the real verdict.
