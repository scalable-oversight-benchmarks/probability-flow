# Noisy-AND: two definitions, and which we use

Noisy-AND is the conjunctive sibling of noisy-OR. Unlike noisy-OR, **the
literature does not agree on a single definition.** This note records the two
one-parameter forms and why `probability_flow` uses the native conjunction.

Setup: a binary effect `Y` with binary condition inputs `Xᵢ`. Each link has a
per-input parameter (we call it `activation`, written `cᵢ` below), plus a `leak`.

## Noisy-OR (for contrast)

```
P(Y=0 | x) = (1 - leak) * prod_{i: xᵢ=1} (1 - cᵢ)
```

The effect fires if **any** present cause fires. `leak = P(Y=1 | no cause present)`
— a spurious *producer*.

## The two noisy-ANDs

**(A) Native conjunction — what we use.** (Galán & Díez; Lucas; "what most
authors call noisy-AND.") The effect needs **all** conditions present; each
present condition independently succeeds with probability `cᵢ`; any absent
condition turns the effect off.

```
P(Y=1 | x) = (1 - leak) * prod_i cᵢ      if every xᵢ = 1
           = 0                            if any xᵢ = 0
```

**(B) De Morgan dual of noisy-OR.** Complement the inputs and the output and
reuse the noisy-OR kernel. Graded rather than strict:

```
P(Y=1 | x) = (1 - leak) * prod_{j: xⱼ=0} (1 - cⱼ)
```

All present ⇒ `1 - leak`; each *absent* condition multiplicatively reduces the
effect without forcing it to 0. This is what SMILE / GeNIe implement.

## Why they differ

There is **no perfect duality** between a one-parameter noisy-OR and noisy-AND
(Díez): noisy-OR carries one parameter per link, whereas the fully general
noisy-AND carries two (an inhibitor `cᵢ` and a *substitute* `sᵢ` for missing
conditions). So the De Morgan dual of a one-parameter noisy-OR is **not** the
native one-parameter noisy-AND — compare the formulas: a product over *present*
inputs (A) versus over *absent* inputs (B). They are genuinely different CPDs.

## Our choice: (A), the native conjunction

- It is the faithful conjunction (all inputs required), which is what a
  "conjunctive CPD" should mean.
- It is **identifiable**. (The non-identifiability Díez warns about applies to
  the *two-parameter* native form, which we do not implement.)
- It is what most authors mean by "noisy-AND."

(B) is a reasonable choice for a *graded / soft* AND; we may add it later as a
separate combiner if a use appears.

## Note on `leak` (an asymmetry worth flagging)

For noisy-OR, `leak` is a spurious **producer**: the effect can occur with no
cause (`P(Y=1 | none) = leak`). For noisy-AND, `leak` is a global **inhibitor**:
the effect can fail despite all conditions (`P(Y=1 | all present) = 1 - leak`).
Same name, dual meaning — documented so it is not surprising.

## References

- Díez & Druzdzel (2007), *Canonical Probabilistic Models for Knowledge
  Engineering*, CISIAD-06-01.
- Pearl (1988), *Probabilistic Reasoning in Intelligent Systems* (noisy-OR);
  Henrion (1989) (leak); Galán & Díez, and Lucas (noisy-AND).
- Koller & Friedman (2009), *PGM*, §5.4.2 (Independence of Causal Influence).
