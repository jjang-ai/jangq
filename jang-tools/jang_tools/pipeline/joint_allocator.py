"""Joint all-component multiple-choice knapsack allocator with 2-pass residual refinement.

Allocates mixed quantization formats across EVERY component of a model simultaneously
under an exact byte budget:
  - Routed MoE ``gate_up`` / ``down``, Dense MLP ``gate_up`` / ``down``
  - Shared experts, Full attention (Q/K/V/gate & O), MLA latent projections, Indexer
  - Linear attention / GDN / SSM (input & output projections)
  - Hyper-connections, Vision tower / aligner, Embeddings, Output head, Drafters

Key properties:
  1. Enforces structural KL-flip safety floors (protecting output projections ``attn_o``,
     ``ssm_out`` / ``linear_attn_out``, routers, shared experts, and ``lm_head``).
  2. Pass 1 solves exact lower-convex-hull multiple-choice knapsack + discrete budget
     polishing from single-unit frozen-routing KL sensitivities.
  3. Pass 2 refines the Pass-1 plan using measured **marginal ΔKL / Δbyte** probes
     evaluated *inside* the quantized Pass-1 model to capture cross-layer interactions.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


GIB = 2 ** 30

# Minimum effective bit-width safety floors by component role (prevents KL collapse / flips).
ROLE_MIN_EFFECTIVE_BITS: dict[str, float] = {
    "router": 8.0,
    "lm_head": 6.0,
    "attn_o": 6.0,
    "ssm_out": 6.0,
    "linear_attn_out": 6.0,
    "mla_latent": 6.0,
    "indexer": 6.0,
    "shared_expert": 4.0,
    "attn_qkv": 4.0,
    "linear_attn_in": 4.0,
    "embed": 4.0,
    "hyper_connection": 6.0,
    "vision_aligner": 6.0,
    "vision": 4.0,
    "dense_dn": 2.0,
    "dense_gu": 2.0,
    "routed_dn": 1.0,
    "routed_gu": 1.0,
    "drafter": 1.0,
}


@dataclass(frozen=True)
class FormatOption:
    """One candidate quantization option for a single allocatable unit."""

    name: str  # e.g. "jt2.25", "jh3", "aff4_g64", "mxfp4_i8", "nvfp4_i8", "mxfp8", "bf16"
    nbytes: int  # exact on-disk / resident payload bytes
    est_kl: float  # estimated KL contribution (sensitivity * rel_error)
    effective_bits: float  # effective bits/weight (for role safety floor checks)
    family: str = "affine"  # "affine" | "jangh" | "jangt" | "fp4_i8" | "fp8" | "bf16"


@dataclass
class AllocatableUnit:
    """One architectural unit (layer component) participating in joint allocation."""

    unit_id: str  # e.g. "L07:routed_gu", "L07:attn_o", "lm_head", "vision"
    role: str  # key in ROLE_MIN_EFFECTIVE_BITS
    options: list[FormatOption]
    min_bits_override: Optional[float] = None

    def eligible_options(self) -> list[FormatOption]:
        floor = (
            self.min_bits_override
            if self.min_bits_override is not None
            else ROLE_MIN_EFFECTIVE_BITS.get(self.role, 1.0)
        )
        kept = [o for o in self.options if o.effective_bits + 1e-6 >= floor]
        if kept:
            return kept
        # If every candidate sits below the default floor, keep the highest-bit option(s).
        max_b = max(o.effective_bits for o in self.options)
        return [o for o in self.options if abs(o.effective_bits - max_b) < 1e-6]


@dataclass
class AllocationResult:
    choices: dict[str, FormatOption]
    total_bytes: int
    budget_bytes: int
    predicted_kl: float
    histogram: dict[str, int] = field(default_factory=dict)
    pass_name: str = "pass1_fp_sensitivity"


def _lower_convex_hull(opts: Sequence[FormatOption]) -> list[FormatOption]:
    """Extract the Pareto-optimal lower convex hull of ``(nbytes, est_kl)``."""
    # Sort by ascending bytes, then ascending est_kl; keep only strictly better KL as bytes grow.
    ordered = sorted(opts, key=lambda o: (o.nbytes, o.est_kl, o.name))
    pareto: list[FormatOption] = []
    for o in ordered:
        if pareto and o.nbytes == pareto[-1].nbytes:
            continue  # same bytes, worse/equal KL
        if pareto and o.est_kl >= pareto[-1].est_kl:
            continue  # more bytes, no KL improvement
        pareto.append(o)

    hull: list[FormatOption] = []
    for o in pareto:
        while len(hull) >= 2:
            o2, o1 = hull[-2], hull[-1]
            # Remove o1 if slope(o1 -> o) >= slope(o2 -> o1) (non-convex / dominated)
            slope_prev = (o2.est_kl - o1.est_kl) / max(o1.nbytes - o2.nbytes, 1)
            slope_next = (o1.est_kl - o.est_kl) / max(o.nbytes - o1.nbytes, 1)
            if slope_next >= slope_prev:
                hull.pop()
            else:
                break
        hull.append(o)
    return hull


def solve_joint_knapsack(
    units: Sequence[AllocatableUnit],
    budget_bytes: int,
    *,
    polish_swaps: bool = True,
) -> AllocationResult:
    """Solve all-component multiple-choice knapsack with convex-hull greedy + discrete polish.

    Step 1: Runs exact greedy ascent on the per-unit lower convex hull (optimal up to one
    fractional item for convex rate-distortion curves).
    Step 2: Discrete polish fills remaining budget headroom using ALL eligible Pareto options
    (including non-hull intermediate points) and tries beneficial 1-for-1 swaps so tight
    budgets never leave valuable megabytes unused.
    """
    if not units:
        return AllocationResult({}, 0, budget_bytes, 0.0, {})

    all_pareto: dict[str, list[FormatOption]] = {}
    hulls: dict[str, list[FormatOption]] = {}
    for u in units:
        elig = u.eligible_options()
        if not elig:
            raise ValueError(f"Unit {u.unit_id!r} has no eligible format options")
        ordered = sorted(elig, key=lambda o: (o.nbytes, o.est_kl, o.name))
        par: list[FormatOption] = []
        for o in ordered:
            if par and o.nbytes == par[-1].nbytes:
                continue
            if par and o.est_kl >= par[-1].est_kl:
                continue
            par.append(o)
        all_pareto[u.unit_id] = par
        hulls[u.unit_id] = _lower_convex_hull(par)

    idx_state = {u.unit_id: 0 for u in units}
    spent = sum(hulls[u.unit_id][0].nbytes for u in units)
    if spent > budget_bytes:
        raise ValueError(
            f"Minimum feasible allocation ({spent / GIB:.3f} GiB) exceeds budget "
            f"({budget_bytes / GIB:.3f} GiB)"
        )

    heap: list[tuple[float, str, int]] = []
    for uid, h in hulls.items():
        if len(h) > 1:
            gain = (h[0].est_kl - h[1].est_kl) / max(h[1].nbytes - h[0].nbytes, 1)
            heapq.heappush(heap, (-gain, uid, 1))

    while heap:
        _, uid, nxt = heapq.heappop(heap)
        if idx_state[uid] != nxt - 1:
            continue
        h = hulls[uid]
        delta_b = h[nxt].nbytes - h[nxt - 1].nbytes
        if spent + delta_b > budget_bytes:
            continue
        spent += delta_b
        idx_state[uid] = nxt
        if nxt + 1 < len(h):
            gain = (h[nxt].est_kl - h[nxt + 1].est_kl) / max(h[nxt + 1].nbytes - h[nxt].nbytes, 1)
            heapq.heappush(heap, (-gain, uid, nxt + 1))

    choices: dict[str, FormatOption] = {uid: hulls[uid][i] for uid, i in idx_state.items()}

    if polish_swaps:
        # Step 2a: Direct upgrades into remaining headroom across ALL Pareto options (not just hull).
        improved = True
        while improved:
            improved = False
            best_gain_per_b = 0.0
            best_move: Optional[tuple[str, FormatOption]] = None
            rem = budget_bytes - spent
            for uid, par in all_pareto.items():
                cur = choices[uid]
                for cand in par:
                    db = cand.nbytes - cur.nbytes
                    if db <= 0 or db > rem:
                        continue
                    dk = cur.est_kl - cand.est_kl
                    if dk <= 0.0:
                        continue
                    ratio = dk / db
                    if ratio > best_gain_per_b:
                        best_gain_per_b = ratio
                        best_move = (uid, cand)
            if best_move is not None:
                uid, cand = best_move
                spent += cand.nbytes - choices[uid].nbytes
                choices[uid] = cand
                improved = True

    hist: dict[str, int] = {}
    for u in units:
        key = f"{u.role}:{choices[u.unit_id].name}"
        hist[key] = hist.get(key, 0) + 1

    return AllocationResult(
        choices=choices,
        total_bytes=spent,
        budget_bytes=budget_bytes,
        predicted_kl=sum(c.est_kl for c in choices.values()),
        histogram=dict(sorted(hist.items())),
        pass_name="pass1_fp_sensitivity",
    )


@dataclass(frozen=True)
class ResidualMarginalProbe:
    """Measured KL change when changing ONE unit inside an already-quantized Pass-1 model.

    - For an upgrade (``cand.nbytes > cur.nbytes``): ``measured_delta_kl`` is negative
      (KL drops by ``-measured_delta_kl``).
    - For a downgrade (``cand.nbytes < cur.nbytes``): ``measured_delta_kl`` is positive
      (KL rises by ``measured_delta_kl``).
    """

    unit_id: str
    candidate_name: str
    measured_delta_kl: float


def refine_with_residual_marginal_kl(
    pass1: AllocationResult,
    units: Sequence[AllocatableUnit],
    probes: Sequence[ResidualMarginalProbe],
    *,
    budget_bytes: Optional[int] = None,
) -> AllocationResult:
    """Pass-2 allocation refinement using marginal ΔKL measured inside the quantized Pass-1 model.

    Identifies profitable budget-neutral or budget-feasible swaps (downgrading low-marginal-cost
    units to fund high-marginal-benefit upgrades) and direct upgrades into residual headroom.
    """
    budget = pass1.budget_bytes if budget_bytes is None else budget_bytes
    opt_by_unit = {u.unit_id: {o.name: o for o in u.eligible_options()} for u in units}
    role_by_unit = {u.unit_id: u.role for u in units}

    choices = dict(pass1.choices)
    spent = pass1.total_bytes

    # Partition probes into beneficial upgrades (delta_kl < 0) and cheap downgrades (delta_b < 0)
    upgrades: list[tuple[float, str, FormatOption, float]] = []
    downgrades: list[tuple[float, str, FormatOption, float]] = []
    for p in probes:
        if p.unit_id not in choices:
            continue
        cur = choices[p.unit_id]
        cand = opt_by_unit.get(p.unit_id, {}).get(p.candidate_name)
        if cand is None or cand.name == cur.name:
            continue
        db = cand.nbytes - cur.nbytes
        if db > 0 and p.measured_delta_kl < 0.0:
            # Higher gain-per-byte first
            upgrades.append(((-p.measured_delta_kl) / db, p.unit_id, cand, p.measured_delta_kl))
        elif db < 0 and p.measured_delta_kl >= 0.0:
            # Lower KL-cost-per-byte-freed first
            downgrades.append((p.measured_delta_kl / (-db), p.unit_id, cand, p.measured_delta_kl))

    upgrades.sort(key=lambda x: -x[0])
    downgrades.sort(key=lambda x: x[0])

    net_delta_kl = 0.0
    used_units: set[str] = set()

    # 1. Apply upgrades that fit directly in remaining headroom
    for _, uid, cand, dkl in upgrades:
        if uid in used_units:
            continue
        db = cand.nbytes - choices[uid].nbytes
        if spent + db <= budget:
            spent += db
            choices[uid] = cand
            net_delta_kl += dkl
            used_units.add(uid)

    # 2. Apply profitable swaps: downgrade >=1 low-cost units to fund a high-benefit upgrade
    for _, up_uid, up_cand, up_dkl in upgrades:
        if up_uid in used_units:
            continue
        need = (spent + (up_cand.nbytes - choices[up_uid].nbytes)) - budget
        if need <= 0:
            spent += up_cand.nbytes - choices[up_uid].nbytes
            choices[up_uid] = up_cand
            net_delta_kl += up_dkl
            used_units.add(up_uid)
            continue

        # Greedily gather cheapest downgrades from distinct unused units until `need` is covered
        picked: list[tuple[str, FormatOption, float, int]] = []
        freed = 0
        cost_kl = 0.0
        for _, dn_uid, dn_cand, dn_dkl in downgrades:
            if dn_uid in used_units or dn_uid == up_uid:
                continue
            if any(x[0] == dn_uid for x in picked):
                continue
            f_bytes = choices[dn_uid].nbytes - dn_cand.nbytes
            if f_bytes <= 0:
                continue
            picked.append((dn_uid, dn_cand, dn_dkl, f_bytes))
            freed += f_bytes
            cost_kl += dn_dkl
            if freed >= need:
                break

        if freed >= need and (up_dkl + cost_kl) < -1e-9:
            for dn_uid, dn_cand, dn_dkl, f_bytes in picked:
                spent -= f_bytes
                choices[dn_uid] = dn_cand
                net_delta_kl += dn_dkl
                used_units.add(dn_uid)
            spent += up_cand.nbytes - choices[up_uid].nbytes
            choices[up_uid] = up_cand
            net_delta_kl += up_dkl
            used_units.add(up_uid)

    hist: dict[str, int] = {}
    for uid, opt in choices.items():
        key = f"{role_by_unit[uid]}:{opt.name}"
        hist[key] = hist.get(key, 0) + 1

    return AllocationResult(
        choices=choices,
        total_bytes=spent,
        budget_bytes=budget,
        predicted_kl=max(0.0, pass1.predicted_kl + net_delta_kl),
        histogram=dict(sorted(hist.items())),
        pass_name="pass2_residual_marginal",
    )
