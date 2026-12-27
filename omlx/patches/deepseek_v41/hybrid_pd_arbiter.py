# SPDX-License-Identifier: MIT
"""UP4-P3 Gated High-Batch Asymmetric Hybrid P+D Arbiter (`[M_dec | M_pf]`).

Pure-CPU, zero-GPU-dependency production arbiter implementing every binding
`UP4-P3` gate from `PILLARS_LOCKED_..._up4-mixed-prefill-decode-concurrency_v3.md`
and `RT2-D2` (`rt2-domain-2/REPORT.md`):

- Canonical `[M_dec | M_pf]` layout (`row_off = 0` for decode on `a_20 == 0`).
- Strict admission gates:
    * `M_dec >= 192` (rejects `M_dec <= 48` and low-batch decode).
    * `M_pf in {1024, 1536}` (`ctx in [64K, 1M]`; strictly rejects `M_pf = 512`).
    * `B_pf == 1` strict cap.
    * `p6_direct_paged_mode1 == True` mandatory prerequisite.
    * `handoff_layer == 0` for Mode A exact (`0.000` nats); Mode B permits
      `L = k -> 20` ascending causal `1024`-row micro-slices.
    * Online EWMA `E_add <= 180.0` fallback (with `E_tot`-immunity note past
      `M_tot > 1414`, gated on live `tf_mid` measurement).
    * `T_hyb20 + draft_q4_ms + commit_ms <= min_i(tau_i_ewma) * tpot_slo_ms`
      and `TokenFlow` drip buffer check `b_i >= ceil(T_hyb20 / dt_drip_i)`.
    * Proactive `275.0 W` power guard (hard droop `290.0 W`).
    * `12T SME2p1 split-E` enabled ONLY for `1728 <= M_tot <= 2240` (NEVER `<= 1216`).
    * Default `pod_overlap_eta = 0.0`, `p5_overlap = 0.0` strictly gated behind
      `w0_up4_d2_v3_verified = True`.
    * Explicit Mode A (`ced_exact_invariance=True`, Zero-TGMem Two-Class Routing)
      vs Mode B (`ced_exact_invariance=False`, Gate 2 KLD required).
- Conservation-safe DRR credit split:
    `d_eff = min(T_gpu, T_dec_hat)`, `p_eff = max(0.0, T_gpu - d_eff)`.
- Bit-for-bit mirror of `p3_moe_count_and_bucket_build` Zero-TGMem Two-Class Routing.
- Exact 5-arm `W0-UP4-D2 v3` `MTL4CounterHeapTypeTimestamp` 3-metric decomposition.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Binding UP4-P3 v3 constants (matched to v41_metal41_abi.h & moe_c4_b2_pack.h)
HYBRID_MIN_M_DEC = 192
HYBRID_ALLOWED_M_PF: tuple[int, ...] = (1024, 1536)
HYBRID_CTX_MIN = 65536
HYBRID_CTX_MAX = 1048576
HYBRID_MAX_B_PF = 1
HYBRID_E_ADD_EWMA_MAX = 180.0
HYBRID_E_TOT_IMMUNE_M_TOT = 1414
HYBRID_POWER_PROACTIVE_W = 275.0
HYBRID_POWER_HARD_W = 290.0
HYBRID_SPLIT_E_MIN_M_TOT = 1728
HYBRID_SPLIT_E_MAX_M_TOT = 2240

# P3MoeDispatchArgs::flags bit positions (matched to moe_c4_b2_pack.h)
K_P3_FLAG_FORCE_NAX_NO_MR4 = 1 << 3
K_P3_MDEC_SPLIT_SHIFT = 4
K_P3_MDEC_SPLIT_MASK = 0x1FFF
K_P3_FLAG_TWO_CLASS_PF_TOUCHED = 1 << 17
K_P3_EXPERT_COUNT_FORCE_NAX_BIT = 0x80000000

HYBRID_MODE_A_EXACT = "mode_a_exact"
HYBRID_MODE_B_KLD = "mode_b_kld"

# Unbiased RT2-D2 v3_cal baseline cycle anchors (ms) for (M_pf, ctx) @ B=32 R=6, eta=0, p5_ov=0
# Keys: (m_pf, ctx_bucket) -> (t_hyb20_cyc_ms, gain_vs_8k_sym_splite, gain_vs_8k_wave1)
_V3_CAL_ANCHORS: dict[tuple[int, str], tuple[float, float, float]] = {
    (1024, "64k"): (431.3, 1.0495, 1.0651),
    (1536, "64k"): (516.0, 1.0662, 1.0784),
    (1024, "256k"): (495.4, 1.0363, 1.0523),
    (1536, "256k"): (597.5, 1.0518, 1.0655),
    (1024, "1m"): (724.2, 1.0156, 1.0328),
    (1536, "1m"): (893.2, 1.0255, 1.0424),
}


def pack_p3_twoclass_flags(m_dec_split: int, *, enable_two_class: bool = True) -> int:
    """Bit-exact Python mirror of `v41_p3_pack_twoclass_flags()` in `moe_c4_b2_pack.h`."""
    if not enable_two_class:
        return 0
    if m_dec_split < 0 or m_dec_split > K_P3_MDEC_SPLIT_MASK:
        raise ValueError(f"m_dec_split out of 13-bit range [0, {K_P3_MDEC_SPLIT_MASK}]: {m_dec_split}")
    return K_P3_FLAG_TWO_CLASS_PF_TOUCHED | ((int(m_dec_split) & K_P3_MDEC_SPLIT_MASK) << K_P3_MDEC_SPLIT_SHIFT)


def unpack_p3_m_dec_split(flags: int) -> int:
    """Bit-exact Python mirror of `v41_p3_unpack_m_dec_split()` in `moe_c4_b2_pack.h`."""
    return (int(flags) >> K_P3_MDEC_SPLIT_SHIFT) & K_P3_MDEC_SPLIT_MASK


def split_hybrid_drr_credits(t_gpu_ms: float, t_dec_hat_ms: float) -> tuple[float, float]:
    """Conservation-safe DRR credit split (RT2-D2-13).

    Fixes phantom credit bug when `T_gpu < T_dec_hat`:
        d_eff = min(T_gpu, T_dec_hat)
        p_eff = max(0.0, T_gpu - d_eff)
    Guarantees `d_eff >= 0`, `p_eff >= 0`, and `d_eff + p_eff == max(0.0, T_gpu)`.
    """
    t_gpu = max(0.0, float(t_gpu_ms))
    t_dec = max(0.0, float(t_dec_hat_ms))
    d_eff = min(t_gpu, t_dec)
    p_eff = max(0.0, t_gpu - d_eff)
    return d_eff, p_eff


def is_12t_split_e_allowed(m_tot: int, package_power_w: float = 0.0) -> bool:
    """Strict `(H3)` `12T SME2p1 split-E` gate (RT2-D2-17 OVERTURNED).

    Allowed ONLY in compute-bound Hybrid regime `1728 <= M_tot <= 2240`
    (`+1.528..+3.900 ms/L` DRAM slack) and strictly under `290 W` hard droop.
    NEVER allowed at `M_tot <= 1216`!
    """
    m = int(m_tot)
    if m < HYBRID_SPLIT_E_MIN_M_TOT or m > HYBRID_SPLIT_E_MAX_M_TOT:
        return False
    return float(package_power_w) < HYBRID_POWER_HARD_W


def fused_head_wave_bounds(m_out: int) -> list[tuple[int, int]]:
    """Compute BW-1 2-Wave Fused-Head row partitions for `M_out in [1, 512]`."""
    m = int(m_out)
    if m <= 0 or m > 512:
        raise ValueError(f"m_out must be in [1, 512], got {m_out}")
    if m <= 256:
        return [(0, m)]
    return [(0, 256), (256, m - 256)]


@dataclass(frozen=True)
class TwoClassPartitionResult:
    """Output of Zero-TGMem Two-Class Mode A expert partitioning."""

    num_experts: int
    m_dec_split: int
    active_experts: int
    mr4_dec_only_experts: int
    nax_pf_touched_small_experts: int
    nax_large_experts: int
    exempted_small_fraction: float
    c_tot: tuple[int, ...]
    c_pf: tuple[int, ...]
    routes_mr4: tuple[bool, ...]
    expert_counts_encoded: tuple[int, ...]


def classify_two_class_experts(
    topk_ids_by_row: Sequence[Sequence[int]],
    m_dec_split: int,
    *,
    num_experts: int = 384,
    force_nax_no_mr4: bool = False,
) -> TwoClassPartitionResult:
    """Exact CPU mirror of `p3_moe_count_and_bucket_build` Zero-TGMem Two-Class Routing.

    Under canonical `[M_dec | M_pf]`, rows `t < m_dec_split` are decode rows and
    rows `t >= m_dec_split` are prefill rows. Each active expert accumulates
    `raw = c_tot | (c_pf << 16)` in a single `uint32_t` slot (zero extra TGMem!).
    An expert routes to `MR4` iff `c_tot <= 4 && !force_nax_no_mr4 && c_pf == 0`.
    """
    n_exp = int(num_experts)
    if n_exp <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    packed = [0] * n_exp
    for t, row in enumerate(topk_ids_by_row):
        inc = 0x00010001 if (t >= m_dec_split) else 1
        for e in row:
            ei = int(e)
            if 0 <= ei < n_exp:
                packed[ei] += inc

    c_tot_list: list[int] = []
    c_pf_list: list[int] = []
    mr4_list: list[bool] = []
    enc_list: list[int] = []

    active = 0
    mr4_dec_only = 0
    nax_pf_small = 0
    nax_large = 0

    for raw in packed:
        c = raw & 0xFFFF
        c_pf = (raw >> 16) & 0xFFFF
        if c > 0:
            active += 1
        force_nax_e = bool(force_nax_no_mr4) or (c_pf > 0)
        route_mr4 = (c <= 4) and (not force_nax_e)
        if c > 0:
            if c <= 4:
                if route_mr4:
                    mr4_dec_only += 1
                else:
                    nax_pf_small += 1
            else:
                nax_large += 1
        mark_bit = K_P3_EXPERT_COUNT_FORCE_NAX_BIT if (c > 0 and c <= 4 and c_pf > 0 and not force_nax_no_mr4) else 0
        c_tot_list.append(c)
        c_pf_list.append(c_pf)
        mr4_list.append(route_mr4)
        enc_list.append(c | mark_bit)

    small_total = mr4_dec_only + nax_pf_small
    exempt_frac = (float(mr4_dec_only) / float(small_total)) if small_total > 0 else 0.0
    return TwoClassPartitionResult(
        num_experts=n_exp,
        m_dec_split=int(m_dec_split),
        active_experts=active,
        mr4_dec_only_experts=mr4_dec_only,
        nax_pf_touched_small_experts=nax_pf_small,
        nax_large_experts=nax_large,
        exempted_small_fraction=exempt_frac,
        c_tot=tuple(c_tot_list),
        c_pf=tuple(c_pf_list),
        routes_mr4=tuple(mr4_list),
        expert_counts_encoded=tuple(enc_list),
    )


@dataclass(frozen=True)
class W0Up4D2V3Metrics:
    """Decomposed 5-arm `MTL4CounterHeapTypeTimestamp` metrics (RT2-D2-15)."""

    eta_barrier_elim: float
    eta_true_overlap: float
    eta_vs_serial_net: float
    gate_passed: bool


def decompose_w0_up4_d2_v3_metrics(
    t_d_us: float,
    t_p_us: float,
    t_ser_us: float,
    t_dp_us: float,
    t_pd_us: float,
    b_bar_us: float,
    b_ovh_null_us: float,
    *,
    bit_diffs: int = 0,
    pageouts_delta: int = 0,
) -> W0Up4D2V3Metrics:
    """Exact 3-metric decomposition from 5-arm single-CB timestamp probe."""
    denom = min(float(t_d_us), float(t_p_us))
    if denom <= 0.0:
        raise ValueError("t_d_us and t_p_us must be > 0")
    t_conc = min(float(t_dp_us), float(t_pd_us))
    eta_bar = float(b_bar_us) / denom
    eta_true = ((float(t_d_us) + float(t_p_us)) - t_conc - float(b_ovh_null_us)) / denom
    eta_net = (float(t_ser_us) - t_conc) / denom
    passed = (eta_true >= 0.25) and (eta_net > 0.0) and (int(bit_diffs) == 0) and (int(pageouts_delta) == 0)
    return W0Up4D2V3Metrics(
        eta_barrier_elim=eta_bar,
        eta_true_overlap=eta_true,
        eta_vs_serial_net=eta_net,
        gate_passed=passed,
    )


class OnlineEaddEwma:
    """Online EWMA tracker for `E_add` (additional routed experts from Hybrid prefill tail)."""

    def __init__(self, alpha: float = 0.25, init_value: float = 0.0, threshold: float = HYBRID_E_ADD_EWMA_MAX) -> None:
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.value = float(init_value)
        self.threshold = float(threshold)
        self.samples = 0

    def update(self, e_add: float) -> float:
        x = max(0.0, float(e_add))
        if self.samples == 0:
            self.value = x
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        self.samples += 1
        return self.value

    def within_budget(self) -> bool:
        return self.value <= self.threshold


@dataclass(frozen=True)
class HybridPdRequest:
    """Candidate Asymmetric Hybrid P+D scheduling state."""

    m_dec: int
    b_dec: int
    m_pf: int
    b_pf: int
    ctx_tokens: int
    handoff_layer: int
    t_hyb20_ms: float
    draft_q4_ms: float
    commit_ms: float
    min_tau_ewma: float
    tpot_slo_ms: float
    p6_direct_paged_mode1: bool = True
    mode: str = HYBRID_MODE_A_EXACT
    package_power_w: float = 180.0
    min_tokenflow_b_i: int | None = None
    dt_drip_ms: float | None = None
    w0_up4_d2_v3_verified: bool = False
    measured_pod_overlap_eta: float = 0.0
    measured_p5_overlap: float = 0.0
    mode_b_kld_verified: bool = False
    tf_mid_verified: bool = False
    image_mask_decode_nonzero: bool = False


@dataclass(frozen=True)
class HybridPdDecision:
    """Explicit pass/reject decision from `HybridPdArbiter`."""

    allowed: bool
    reason: str
    mode: str
    m_dec: int
    m_pf: int
    m_tot: int
    use_12t_split_e: bool
    pod_overlap_eta: float
    p5_overlap: float
    two_class_p3_flags: int
    t_cycle_est_ms: float
    t_budget_ms: float
    expected_gain_vs_8k: float
    e_add_ewma: float
    e_tot_immune: bool


def _ctx_bucket(ctx_tokens: int) -> str:
    if ctx_tokens <= 131072:
        return "64k"
    if ctx_tokens <= 524288:
        return "256k"
    return "1m"


class HybridPdArbiter:
    """Production Gated High-Batch Hybrid P+D Arbiter (`UP4-P3 v3`)."""

    def __init__(
        self,
        *,
        e_add_alpha: float = 0.25,
        e_add_threshold: float = HYBRID_E_ADD_EWMA_MAX,
        power_proactive_w: float = HYBRID_POWER_PROACTIVE_W,
        w0_up4_d2_v3_verified: bool = False,
        mode_b_kld_verified: bool = False,
    ) -> None:
        self.e_add = OnlineEaddEwma(alpha=e_add_alpha, init_value=0.0, threshold=e_add_threshold)
        self.power_proactive_w = float(power_proactive_w)
        self.w0_up4_d2_v3_verified = bool(w0_up4_d2_v3_verified)
        self.mode_b_kld_verified = bool(mode_b_kld_verified)

    def observe_e_add(self, e_add: float) -> float:
        return self.e_add.update(e_add)

    def evaluate(self, req: HybridPdRequest) -> HybridPdDecision:
        m_dec = int(req.m_dec)
        m_pf = int(req.m_pf)
        m_tot = m_dec + m_pf
        b_pf = int(req.b_pf)
        ctx = int(req.ctx_tokens)
        e_ewma = self.e_add.value
        e_tot_immune = (m_tot > HYBRID_E_TOT_IMMUNE_M_TOT) and bool(req.tf_mid_verified)

        # Strict W0-UP4-D2 v3 overlap gate: ALWAYS 0.0 unless live 5-arm probe verified!
        w0_ok = self.w0_up4_d2_v3_verified or bool(req.w0_up4_d2_v3_verified)
        eta_eff = float(req.measured_pod_overlap_eta) if w0_ok else 0.0
        p5_ov_eff = float(req.measured_p5_overlap) if w0_ok else 0.0

        t_cycle = float(req.t_hyb20_ms) + float(req.draft_q4_ms) + float(req.commit_ms)
        t_budget = float(req.min_tau_ewma) * float(req.tpot_slo_ms)
        split_e = is_12t_split_e_allowed(m_tot, req.package_power_w)
        two_class_flags = (
            pack_p3_twoclass_flags(m_dec, enable_two_class=True)
            if (req.mode == HYBRID_MODE_A_EXACT and m_dec <= K_P3_MDEC_SPLIT_MASK)
            else 0
        )

        anchor = _V3_CAL_ANCHORS.get((m_pf, _ctx_bucket(ctx)))
        expected_gain = (anchor[1] if split_e else anchor[2]) if anchor is not None else 1.0

        def _reject(reason: str) -> HybridPdDecision:
            return HybridPdDecision(
                allowed=False,
                reason=reason,
                mode=req.mode,
                m_dec=m_dec,
                m_pf=m_pf,
                m_tot=m_tot,
                use_12t_split_e=False,
                pod_overlap_eta=0.0,
                p5_overlap=0.0,
                two_class_p3_flags=0,
                t_cycle_est_ms=t_cycle,
                t_budget_ms=t_budget,
                expected_gain_vs_8k=expected_gain,
                e_add_ewma=e_ewma,
                e_tot_immune=e_tot_immune,
            )

        # 1. Mode validation
        if req.mode not in (HYBRID_MODE_A_EXACT, HYBRID_MODE_B_KLD):
            return _reject(f"unknown_mode:{req.mode}")
        if req.mode == HYBRID_MODE_B_KLD and not (self.mode_b_kld_verified or req.mode_b_kld_verified):
            return _reject("mode_b_kld_unverified")

        # 2. Permanent prunes: M_dec <= 48 / < 192, M_pf == 512 / not in {1024, 1536}
        if m_dec < HYBRID_MIN_M_DEC:
            return _reject(f"m_dec_below_min:{m_dec}<{HYBRID_MIN_M_DEC}")
        if m_pf not in HYBRID_ALLOWED_M_PF:
            return _reject(f"m_pf_disallowed:{m_pf}")
        if ctx < HYBRID_CTX_MIN or ctx > HYBRID_CTX_MAX:
            return _reject(f"ctx_out_of_range:{ctx}")
        if b_pf != HYBRID_MAX_B_PF:
            return _reject(f"b_pf_must_equal_1:{b_pf}")

        # 3. Direct-Paged P6 MODE1 prerequisite
        if not req.p6_direct_paged_mode1:
            return _reject("p6_direct_paged_mode1_required")

        # 4. VLM+Text verify guard
        if req.image_mask_decode_nonzero:
            return _reject("decode_image_mask_nonzero")

        # 5. Handoff layer gate (L=0 strict for Mode A; Mode B permits L=k->20 ascending causal slices)
        if req.mode == HYBRID_MODE_A_EXACT and int(req.handoff_layer) != 0:
            return _reject(f"mode_a_requires_l0_handoff:{req.handoff_layer}")
        if req.mode == HYBRID_MODE_B_KLD and not (0 <= int(req.handoff_layer) < 20):
            return _reject(f"invalid_handoff_layer:{req.handoff_layer}")

        # 6. Online EWMA E_add <= 180 fallback (E_tot-immune past M_tot > 1414 only if tf_mid verified)
        if (not e_tot_immune) and (not self.e_add.within_budget()):
            return _reject(f"e_add_ewma_exceeded:{e_ewma:.2f}>{self.e_add.threshold:.2f}")

        # 7. Proactive 275 W power guard
        if float(req.package_power_w) >= self.power_proactive_w:
            return _reject(f"power_guard_tripped:{req.package_power_w:.1f}W>={self.power_proactive_w:.1f}W")

        # 8. TPOT SLO gate: T_hyb20 + draft + commit <= min_i(tau_i) * TPOT_SLO
        if not (math.isfinite(t_cycle) and math.isfinite(t_budget) and t_cycle <= t_budget):
            return _reject(f"tpot_slo_exceeded:{t_cycle:.2f}>{t_budget:.2f}")

        # 9. TokenFlow drip buffer gate (if caller supplies b_i & dt_drip_ms)
        if req.min_tokenflow_b_i is not None and req.dt_drip_ms is not None and float(req.dt_drip_ms) > 0.0:
            need_b = int(math.ceil(float(req.t_hyb20_ms) / float(req.dt_drip_ms)))
            if int(req.min_tokenflow_b_i) < need_b:
                return _reject(f"tokenflow_buffer_insufficient:{req.min_tokenflow_b_i}<{need_b}")

        return HybridPdDecision(
            allowed=True,
            reason="approved",
            mode=req.mode,
            m_dec=m_dec,
            m_pf=m_pf,
            m_tot=m_tot,
            use_12t_split_e=split_e,
            pod_overlap_eta=eta_eff,
            p5_overlap=p5_ov_eff,
            two_class_p3_flags=two_class_flags,
            t_cycle_est_ms=t_cycle,
            t_budget_ms=t_budget,
            expected_gain_vs_8k=expected_gain,
            e_add_ewma=e_ewma,
            e_tot_immune=e_tot_immune,
        )
