"""Compile-once, mask-batched posterior queries.

`MaskedQuery` answers the question "P(target) for the sub-network induced by a
subset S of the nodes" for many subsets at once, without rebuilding or
recompiling anything per subset:

    q  = bn.masked_query(target)          # once
    p  = q.posterior(present_nodes)       # one subset
    ps = q.batch(masks)                   # (B, n_nodes) bool -> (B,) floats

Masking contract
----------------
A node absent from the mask contributes nothing: every CPD term it feeds is
dropped, exactly as if the sub-network had been rebuilt over the subset.
Concretely, per consuming CPD:

- `IndependentEvidenceCPD` / `CorrelatedEvidenceCPD`: the absent input's
  `s_i log(lr_i)` term (and any coupling touching it) is dropped — identical
  to clamping the input to state 0, since `s_i = 0` zeroes every term it
  appears in.
- `NoisyOrCPD`: the absent cause's factor becomes 1 (clamp to 0 == dropped).
- `NoisyAndCPD`: the absent condition is REMOVED from the conjunction (the
  product runs over present conditions only). Clamping to 0 would instead
  force the effect off — that is NOT subset semantics.
- `TabularCPD`: the absent input is clamped to state 0. This is the defined
  contract (the aspic undercut splice `X = E AND NOT U` relies on it: with
  every undercutter absent the splice reduces exactly to `X = E`); for
  arbitrary hand-built tables it is a documented convention, not a theorem.

An absent node's own factor is inert — it sends uniform messages — so no
information leaks through an absent node to inputs it shares with the present
subgraph. Mask VALIDITY (e.g. connectivity of the present set, hidden helper
nodes such as splices kept present) is the caller's responsibility; the one
hard check is that the target itself is present in every row.

Engine
------
One engine for all topologies: the sum-product schedule of `LoopySolver` with
a leading batch axis on every message. On polytrees it converges to the exact
answer; on loopy graphs it returns the same approximate fixed point as the
scalar solver, B rows at a time. `damping`, `max_iters` and `tol` mirror
`LoopySolver`; convergence is per-row (the sweep loop runs until every row's
largest belief change is below `tol`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

import numpy as np

from .._logmath import logsumexp
from ..cpd.independent_evidence import IndependentEvidenceCPD
from ..cpd.noisy_and import NoisyAndCPD
from ..cpd.noisy_or import NoisyOrCPD
from ..network import require_network

if TYPE_CHECKING:
    from ..network import BayesianNetwork
    from ..node import Node

_LOG_HALF = -np.log(2.0)


def _norm(a: np.ndarray) -> np.ndarray:
    """Normalize log-vectors along the last axis (batched message form)."""
    return a - logsumexp(a, axis=-1)[..., None]


def _plog(p: np.ndarray) -> np.ndarray:
    """log(p) that treats 0 as a legitimate value (-inf, no warning)."""
    with np.errstate(divide="ignore"):
        return np.log(p)


class MaskedQuery:
    """Precomputed query plan for one (network, target) pair. Build once via
    `bn.masked_query(target)`; call `batch` / `posterior` many times."""

    def __init__(
        self,
        network: "BayesianNetwork",
        target: "Node",
        *,
        max_iters: int = 200,
        tol: float = 1e-10,
        damping: float = 0.0,
    ):
        if not 0.0 <= damping < 1.0:
            raise ValueError("damping must be in [0, 1)")
        network = require_network(network)
        network.require_complete("build a masked query")
        if target not in network.index:
            raise ValueError(f"{target!r} is not a node of this network")
        self.network = network
        self.target = target
        self.max_iters = max_iters
        self.tol = tol
        self.damping = damping

        self._nodes = network.nodes
        self._index = network.index
        self._cards = {n: n.cardinality for n in self._nodes}
        self._factor = {}
        self._inputs = {}
        for n in self._nodes:
            c = network.compiled_cpd(n)
            self._factor[n] = c.cpd
            self._inputs[n] = tuple(c.inputs)
        self._factors_of: dict["Node", list["Node"]] = {n: [n] for n in self._nodes}
        for n in self._nodes:
            for i in self._inputs[n]:
                self._factors_of[i].append(n)
        # per-factor precomputation (e.g. dense sigmoid tables) happens lazily
        # inside the kernels and is cached here, keyed by the factor node.
        self._prep: dict["Node", tuple] = {}
        self.last_iters = 0
        self.last_converged = False

    # -- mask construction helpers ------------------------------------------

    def mask_from(
        self,
        present: Iterable["Node"],
        maskable: Optional[Iterable["Node"]] = None,
    ) -> np.ndarray:
        """One (n_nodes,) bool row: every node present except `maskable`
        nodes not listed in `present`. Pass `maskable` = the claim nodes the
        caller reasons about; hidden helper nodes (splices, OR-combiners,
        parent-divorcing hosts) then stay present automatically."""
        row = np.ones(len(self._nodes), dtype=bool)
        maskable = self._nodes if maskable is None else tuple(maskable)
        keep = set(present)
        for n in maskable:
            if n not in keep:
                row[self._index[n]] = False
        return row

    # -- public query surface -----------------------------------------------

    def posterior(self, present: Iterable["Node"],
                  maskable: Optional[Iterable["Node"]] = None,
                  state: int = 1) -> float:
        """P(target = state) for one subset (see `mask_from` for semantics)."""
        return float(self.batch(self.mask_from(present, maskable)[None, :],
                                state=state)[0])

    def batch(self, masks: np.ndarray, state: int = 1) -> np.ndarray:
        """(B, n_nodes) bool -> (B,) floats: P(target = state | row's subset).
        Every row must keep the target present."""
        masks = np.asarray(masks, dtype=bool)
        if masks.ndim != 2 or masks.shape[1] != len(self._nodes):
            raise ValueError(
                f"masks must be (B, {len(self._nodes)}) bool, got {masks.shape}")
        t_idx = self._index[self.target]
        if not masks[:, t_idx].all():
            bad = int(np.flatnonzero(~masks[:, t_idx])[0])
            raise ValueError(f"target absent from mask row {bad}")
        with np.errstate(divide="ignore", invalid="ignore"):
            beliefs = self._sweeps(masks)
        return beliefs[self.target][:, state].copy()

    # -- the batched propagation --------------------------------------------

    def _sweeps(self, masks: np.ndarray) -> dict["Node", np.ndarray]:
        B = masks.shape[0]
        nodes = self._nodes
        present = {n: masks[:, self._index[n]] for n in nodes}

        m_fv: dict[tuple, np.ndarray] = {}
        m_vf: dict[tuple, np.ndarray] = {}
        for v in nodes:
            u = np.full((B, self._cards[v]), -np.log(self._cards[v]))
            for f in self._factors_of[v]:
                m_fv[(f, v)] = u.copy()
                m_vf[(v, f)] = u.copy()

        beliefs = {v: np.full((B, self._cards[v]), 1.0 / self._cards[v])
                   for v in nodes}

        for sweep in range(1, self.max_iters + 1):
            # 1. variable -> factor
            for v in nodes:
                fs = self._factors_of[v]
                for f in fs:
                    acc = np.zeros((B, self._cards[v]))
                    for g in fs:
                        if g is f:
                            continue
                        acc = acc + m_fv[(g, v)]
                    m_vf[(v, f)] = _norm(acc)

            # 2. factor -> variable, via the batched kernels. Rows where the
            # factor's own node is absent emit uniform (inert) messages.
            new_fv: dict[tuple, np.ndarray] = {}
            for f in nodes:
                out, per_input = self._factor_messages(f, m_vf, present, B)
                inert = ~present[f]
                if inert.any():
                    u = np.full(self._cards[f], -np.log(self._cards[f]))
                    out = np.where(inert[:, None], u, out)
                new_fv[(f, f)] = out
                for a, msg in per_input.items():
                    if inert.any():
                        u = np.full(self._cards[a], -np.log(self._cards[a]))
                        msg = np.where(inert[:, None], u, msg)
                    new_fv[(f, a)] = msg

            if self.damping > 0.0:
                d = self.damping
                for k, v in new_fv.items():
                    new_fv[k] = _norm((1.0 - d) * v + d * m_fv[k])
            m_fv = new_fv

            # 3. beliefs + per-row convergence over PRESENT nodes.
            delta = np.zeros(B)
            new_beliefs = {}
            for v in nodes:
                acc = np.zeros((B, self._cards[v]))
                for f in self._factors_of[v]:
                    acc = acc + m_fv[(f, v)]
                b = np.exp(_norm(acc))
                pv = present[v]
                if not np.isfinite(b[pv]).all():
                    raise ValueError(
                        "a present node's belief is degenerate (all states "
                        "ruled out) — the mask is inconsistent")
                new_beliefs[v] = b
                dv = np.max(np.abs(b - beliefs[v]), axis=1)
                delta = np.maximum(delta, np.where(pv, dv, 0.0))
            beliefs = new_beliefs

            if (delta < self.tol).all():
                self.last_converged = True
                self.last_iters = sweep
                return beliefs

        self.last_converged = False
        self.last_iters = self.max_iters
        return beliefs

    # -- batched factor kernels ---------------------------------------------

    def _factor_messages(self, f: "Node", m_vf, present, B):
        """(out_msg (B, card_f), {input: msg (B, card_in)}) for factor `f`,
        honoring the per-row present flags of f's inputs."""
        cpd = self._factor[f]
        ins = self._inputs[f]
        if not ins:                                   # premise: just the prior
            tab = self._premise_table(f)
            return np.broadcast_to(tab, (B, tab.shape[0])).copy(), {}
        if isinstance(cpd, NoisyOrCPD):
            return self._noisy_or(f, cpd, ins, m_vf, present, B)
        if isinstance(cpd, NoisyAndCPD):
            return self._noisy_and(f, cpd, ins, m_vf, present, B)
        if isinstance(cpd, IndependentEvidenceCPD):   # incl. Correlated
            if len(ins) <= cpd.MSG_EXACT_MAX:
                return self._dense_scores(f, cpd, ins, m_vf, present, B)
            return self._per_row_fallback(f, cpd, ins, m_vf, present, B)
        return self._dense_table(f, cpd, ins, m_vf, present, B)  # Tabular etc.

    def _premise_table(self, f):
        if f not in self._prep:
            tab = self.network.compiled_cpd(f).log_table
            self._prep[f] = (_norm(np.asarray(tab, dtype=float)),)
        return self._prep[f][0]

    @staticmethod
    def _in_probs(ins, m_vf, f, present):
        """Per-input (B, 2) probabilities with absent rows clamped to state 0
        (the term-drop equivalence for clamp-semantics CPDs)."""
        out = {}
        for a in ins:
            p = np.exp(m_vf[(a, f)])
            pa = present[a][:, None]
            out[a] = np.where(pa, p, np.array([1.0, 0.0]))
        return out

    def _noisy_or(self, f, cpd, ins, m_vf, present, B):
        acts = dict(zip(ins, cpd.activations))
        P = self._in_probs(ins, m_vf, f, present)
        # factor_i = p_i(0) + (1 - a_i) p_i(1); absent -> 1 (clamp == drop)
        fac = {a: P[a][:, 0] + (1.0 - acts[a]) * P[a][:, 1] for a in ins}
        prod = np.full(B, 1.0 - cpd.leak)
        for a in ins:
            prod = prod * fac[a]
        out = _norm(_plog(np.stack([prod, 1.0 - prod], axis=1)))
        node_msg = np.exp(m_vf[(f, f)])
        per_input = {}
        for t in ins:
            base = np.full(B, 1.0 - cpd.leak)
            for a in ins:
                if a is not t:
                    base = base * fac[a]
            o0, o1 = node_msg[:, 0], node_msg[:, 1]
            nu0 = o1 + (o0 - o1) * base
            nu1 = o1 + (o0 - o1) * base * (1.0 - acts[t])
            per_input[t] = _norm(_plog(np.stack([nu0, nu1], axis=1)))
        return out, per_input

    def _noisy_and(self, f, cpd, ins, m_vf, present, B):
        acts = dict(zip(ins, cpd.activations))
        P = {a: np.exp(m_vf[(a, f)]) for a in ins}
        # ABSENT CONDITIONS ARE DROPPED from the conjunction (subset
        # semantics), so their factor is 1 — not the clamp-to-0 of the
        # other CPDs, which would force the effect off. With EVERY condition
        # absent the whole conjunction vanishes from the subset, so the gate
        # is off (not certain, as the empty product would make it): its
        # consumers then drop their term exactly like any other absent input.
        fac = {a: np.where(present[a], acts[a] * P[a][:, 1], 1.0) for a in ins}
        prod = np.full(B, 1.0 - cpd.leak)
        for a in ins:
            prod = prod * fac[a]
        any_present = np.zeros(B, dtype=bool)
        for a in ins:
            any_present |= present[a]
        prod = np.where(any_present, prod, 0.0)
        out = _norm(_plog(np.stack([1.0 - prod, prod], axis=1)))
        node_msg = np.exp(m_vf[(f, f)])
        per_input = {}
        for t in ins:
            gain = np.full(B, (1.0 - cpd.leak) * acts[t])
            for a in ins:
                if a is not t:
                    gain = gain * fac[a]
            o0, o1 = node_msg[:, 0], node_msg[:, 1]
            nu0 = o0
            nu1 = o0 + (o1 - o0) * gain
            per_input[t] = _norm(_plog(np.stack([nu0, nu1], axis=1)))
        return out, per_input

    def _dense_scores(self, f, cpd, ins, m_vf, present, B):
        """IndependentEvidence / Correlated, fan-in <= MSG_EXACT_MAX: exact
        marginalization against the precomputed sigmoid corner table."""
        k = len(ins)
        if f not in self._prep:
            from .._logmath import log_sigmoid
            score = cpd._score_tensor().reshape(-1)      # C-order corners
            self._prep[f] = (np.exp(log_sigmoid(score)),)
        sig = self._prep[f][0]                           # (2**k,), P(node=1)
        P = self._in_probs(ins, m_vf, f, present)
        # corner weights: iterated product, input k-1 least significant —
        # matches C-order flattening of the (2,)*k score tensor.
        W = np.ones((B, 1))
        for a in ins:
            W = (W[:, :, None] * P[a][:, None, :]).reshape(B, -1)
        p1 = W @ sig
        out = _norm(_plog(np.stack([1.0 - p1, p1], axis=1)))
        node_msg = np.exp(m_vf[(f, f)])
        o0, o1 = node_msg[:, 0], node_msg[:, 1]
        per_input = {}
        shape = (2,) * k
        for t_axis, t in enumerate(ins):
            sig_t = sig.reshape(shape)
            sig0 = np.take(sig_t, 0, axis=t_axis).reshape(-1)
            sig1 = np.take(sig_t, 1, axis=t_axis).reshape(-1)
            Wt = np.ones((B, 1))
            for a in ins:
                if a is not t:
                    Wt = (Wt[:, :, None] * P[a][:, None, :]).reshape(B, -1)
            g0 = Wt @ sig0
            g1 = Wt @ sig1
            nu0 = o0 + (o1 - o0) * g0
            nu1 = o0 + (o1 - o0) * g1
            per_input[t] = _norm(_plog(np.stack([nu0, nu1], axis=1)))
        return out, per_input

    def _dense_table(self, f, cpd, ins, m_vf, present, B):
        """Generic dense kernel (TabularCPD, e.g. the undercut splice):
        broadcast the log-table over the batch, add masked input messages
        (absent input = delta at state 0 — the documented Tabular contract),
        and marginalize. O(B * prod(cards)); fine for the small tables aspic
        produces."""
        if f not in self._prep:
            self._prep[f] = (
                np.asarray(self.network.compiled_cpd(f).log_table, float),)
        table = self._prep[f][0]                 # (*in_cards, card_f)
        k = len(ins)
        logmsgs = []
        for a in ins:
            m = m_vf[(a, f)]
            clamp = np.full(self._cards[a], -np.inf)
            clamp[0] = 0.0
            logmsgs.append(np.where(present[a][:, None], m, clamp))
        acc = np.broadcast_to(table, (B,) + table.shape).copy()
        for axis, a in enumerate(ins):
            shape = [B] + [1] * (table.ndim)
            shape[1 + axis] = self._cards[a]
            acc = acc + logmsgs[axis].reshape(shape)
        out = _norm(logsumexp(acc, axis=tuple(range(1, 1 + k))))
        node_msg = m_vf[(f, f)]
        node_shaped = node_msg.reshape([B] + [1] * k + [self._cards[f]])
        per_input = {}
        for axis, t in enumerate(ins):
            # factor -> input t EXCLUDES t's own incoming message (else the
            # message double-counts t — invisible on polytrees, where
            # upward messages never cycle back, but wrong on loopy graphs)
            acc_t = np.broadcast_to(table, (B,) + table.shape) + node_shaped
            for ax2, a in enumerate(ins):
                if ax2 == axis:
                    continue
                shape = [B] + [1] * (table.ndim)
                shape[1 + ax2] = self._cards[a]
                acc_t = acc_t + logmsgs[ax2].reshape(shape)
            reduce_axes = tuple(i for i in range(1, acc_t.ndim)
                                if i != 1 + axis)
            per_input[t] = _norm(logsumexp(acc_t, axis=reduce_axes))
        return out, per_input

    def _per_row_fallback(self, f, cpd, ins, m_vf, present, B):
        """Fan-in above MSG_EXACT_MAX: row by row, rebuild the CPD over the
        PRESENT inputs and use its own scalar messages. Dropping (rather than
        clamping) matters here: the bucketed score histogram is not invariant
        under zero-weight branches, and only the rebuilt-CPD messages match a
        genuinely rebuilt sub-network bit-for-bit. Rare path (wide fan-ins
        are the package's own approximation regime), so per-row cost is
        acceptable; sub-CPDs are cached per present-pattern."""
        uniform = np.full(2, _LOG_HALF)
        outs = np.empty((B, 2))
        per_input = {t: np.empty((B, 2)) for t in ins}
        cache = self._prep.setdefault(f, ({},))[0]
        for b in range(B):
            keep = tuple(bool(present[a][b]) for a in ins)
            sub = cache.get(keep)
            if sub is None:
                sub = self._sub_cpd(cpd, ins, keep)
                cache[keep] = sub
            msgs = {a: m_vf[(a, f)][b]
                    for a, k in zip(ins, keep) if k}
            outs[b] = sub.message_to_output(msgs)
            node_msg = m_vf[(f, f)][b]
            for t, k in zip(ins, keep):
                if not k:
                    per_input[t][b] = uniform
                    continue
                others = {a: msgs[a] for a in msgs if a is not t}
                per_input[t][b] = sub.message_to_input(t, others, node_msg)
        return outs, per_input

    @staticmethod
    def _sub_cpd(cpd, ins, keep):
        """The CPD restricted to the kept inputs (independent-evidence terms
        and, for the correlated subclass, couplings among kept inputs)."""
        from ..cpd.correlated_evidence import CorrelatedEvidenceCPD

        lrs = dict(zip(ins, cpd.lrs))
        base = IndependentEvidenceCPD(cpd.node)
        for a, k in zip(ins, keep):
            if k:
                base.add_term(a, lr=lrs[a])
        if not isinstance(cpd, CorrelatedEvidenceCPD):
            return base
        sub = CorrelatedEvidenceCPD.from_independent(base)
        kept = {a for a, k in zip(ins, keep) if k}
        for (x, y), j in cpd.couplings.items():
            if x in kept and y in kept:
                sub.add_coupling(x, y, j)
        return sub
