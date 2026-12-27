# SPDX-License-Identifier: MIT
"""UP1-P05 Track O (URP + KSD-H): pure-CPU contract tests. Standard library only, no Metal, MLX or native extension.

* ABI: O56UrpArgs is 256 B with no padding, O56UrpStatus is 80 B, KsdhLayerKey compares all 8 fields.
* Decode: the URP kernel uses the table, scale LUT and expression of the live p6_unpack_kv_rows_bf16.
* Pipeline: a model of mark -> rank -> remap -> decode selects the same row bits as the live compact gather + unpack.
* Gating: URP allocates nothing unless opted in, and KSD-H persistence is off under MODE1.
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import struct
import subprocess
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

K = 512
PAGE_ROWS = 128
ROW_BYTES = 288
HEAD_DIM = 512
BLOCK = 16
RANK_THREADS = 256
DECODE_WORDS_PER_TG = 4
CAP_ROWS = 262144
INVALID = 0xFFFFFFFF

KEY_FIELDS = [
    "kv_src_idx",
    "idx_src_idx",
    "slot_id",
    "num_pooled",
    "pool_row_offset",
    "start_pos",
    "len",
    "compact_flag",
]


def _source(rel: str) -> str:
    return (NATIVE_ROOT / rel).read_text(encoding="utf-8")


def _strip_comments(src: str) -> str:
    return re.sub(r"//[^\n]*", "", src)


def _squash(src: str) -> str:
    return re.sub(r"\s+", "", _strip_comments(src))


def _braced(src: str, start: str) -> str:
    """Text between the first ``{`` after ``start`` and its matching ``}``."""
    begin = src.index("{", src.index(start)) + 1
    depth = 1
    for pos in range(begin, len(src)):
        depth += {"{": 1, "}": -1}.get(src[pos], 0)
        if depth == 0:
            return src[begin:pos]
    raise AssertionError(f"unbalanced braces after {start!r}")


URP_METAL = _source("shaders/o56_urp_union_rank_pool.metal")
P6_METAL = _source("shaders/p6_csa2_w0p2v3.metal")
P1_METAL = _source("shaders/p1_barriers_common.metal")
MX_HEADER = _source("include/v41_ocp_mx_common.h")
URP_ABI = _source("include/o56_urp_abi.h")
URP_H = _source("csa2/o56_urp_dispatch.h")
URP_MM = _source("csa2/o56_urp_dispatch.mm")
EXEC_MM = _source("runtime/v41_integrated_model_exec.mm")


# ---------------------------------------------------------------------------
# ABI
# ---------------------------------------------------------------------------
def _struct_layout(name: str) -> dict[str, tuple[int, int]]:
    """Field name -> (offset, size) under natural alignment."""
    layout: dict[str, tuple[int, int]] = {}
    offset = 0
    body = _strip_comments(_braced(URP_ABI, f"struct V41_ALIGNAS(16) {name}"))
    for bits, member, count in re.findall(r"uint(32|64)_t\s+(\w+)(?:\[(\d+)\])?;", body):
        width = int(bits) // 8
        offset = (offset + width - 1) // width * width
        size = width * int(count or 1)
        layout[member] = (offset, size)
        offset += size
    return layout


def test_args_are_256_bytes_without_padding() -> None:
    layout = _struct_layout("O56UrpArgs")
    assert sum(size for _, size in layout.values()) == 256
    assert max(offset + size for offset, size in layout.values()) == 256
    assert layout["kv_slabs"] == (56, 16 * 8)
    assert layout["M"][0] == 184
    assert layout["kv_src_idx"][0] == 204
    assert layout["attn_packed_tgs"] == (244, 12)


def test_status_is_80_bytes_with_indirect_grids() -> None:
    layout = _struct_layout("O56UrpStatus")
    assert sum(size for _, size in layout.values()) == 80
    offsets = {name: layout[name] for name in ("decode_tgs", "attn_short_tgs", "attn_packed_tgs", "remap_tgs")}
    assert offsets == {
        "decode_tgs": (16, 12),
        "attn_short_tgs": (32, 12),
        "attn_packed_tgs": (48, 12),
        "remap_tgs": (64, 12),
    }


def test_layer_to_source_mapping() -> None:
    body = _squash(_braced(URP_ABI, "idx_src_idx_for_layer(uint32_t layer)"))
    assert body == "if(layer<2u){return0u;}returnlayer<20u?(layer-2u)/6u:3u+(layer-20u)/4u;"
    index_sources = [2, 8, 14, 20, 24, 28, 32, 36]
    for layer in range(2, 40):
        ordinal = (layer - 2) // 6 if layer < 20 else 3 + (layer - 20) // 4
        assert ordinal == bisect_right(index_sources, layer) - 1
    kv = _squash(_braced(URP_ABI, "kv_src_idx_for_idx_src(uint32_t idx_src_idx)"))
    assert kv == "returnidx_src_idx<kNumKvSrcLayers?idx_src_idx:kNumKvSrcLayers-1u;"


def test_gates_and_union_bound() -> None:
    flag = _braced(URP_H, "inline bool env_flag(")
    assert re.findall(r'v == "(\w+)"', flag) == ["1", "true", "on", "yes", "0", "false", "off", "no"]
    assert _squash(flag).endswith("returnfalse;}returnfallback;")
    expected = {
        "inline bool urp_enabled()": 'returnenv_flag("OMLX_V41_P5_URP_ENABLE",false);',
        "inline bool ksdh_enabled()": 'returnenv_flag("OMLX_V41_KSDH_FALLBACK_ENABLE",true);',
        "inline bool ksdh_active(bool mode1_active)": "return!mode1_active&&ksdh_enabled();",
        "constexpr uint64_t worst_case_union_rows(": (
            "constuint64_tselected=uint64_t(M)*kIdxTopK;returnselected<num_pooled?selected:num_pooled;"
        ),
    }
    for signature, body in expected.items():
        assert _squash(_braced(URP_H, signature)) == body, signature


def test_key_has_exactly_the_contract_fields() -> None:
    body = _braced(URP_ABI, "struct KsdhLayerKey")
    assert re.findall(r"uint32_t (\w+);", body) == KEY_FIELDS
    assert "operator==(const KsdhLayerKey&, const KsdhLayerKey&) noexcept = default;" in body


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------
def _float_table(src: str, name: str) -> list[float]:
    return [float(v) for v in re.findall(r"-?\d+\.\d+(?=f)", _braced(src, f"constant float {name}["))]


def _bits(value: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", value))[0])


FP4 = _float_table(URP_METAL, "kO56Fp4E2M1")
E4M3_BITS = [int(v, 16) for v in re.findall(r"0x[0-9A-F]{8}", _braced(MX_HEADER, "constant uint32_t kV41E4m3fnBits["))]


def _bf16(value: float) -> int:
    """float -> bfloat. Every finite FP4 x E4M3 product is exact, so no rounding rule is involved."""
    if math.isnan(value):
        return 0x7FC0
    bits = _bits(value)
    assert bits & 0xFFFF == 0
    return bits >> 16


def _block_table(scale_code: int) -> list[bytes]:
    """Packed FP4 byte -> two little-endian BF16 values, low nibble first."""
    scale = float(struct.unpack("<f", struct.pack("<I", E4M3_BITS[scale_code]))[0])
    values = [_bf16(v * scale) for v in FP4]
    return [struct.pack("<HH", values[b & 15], values[b >> 4]) for b in range(256)]


BLOCK_TABLES = [_block_table(code) for code in range(256)]


def _decode_row(row: bytes) -> bytes:
    half = HEAD_DIM // 2
    step = BLOCK // 2
    return b"".join(
        BLOCK_TABLES[row[half + blk]][b] for blk in range(HEAD_DIM // BLOCK) for b in row[blk * step : (blk + 1) * step]
    )


def test_decode_tables_match_the_live_unpack() -> None:
    live = _float_table(P6_METAL, "c_fp4_tbl")
    assert len(FP4) == 16
    assert [_bits(v) for v in FP4] == [_bits(v) for v in live]
    assert _bits(FP4[8]) == 0x80000000
    assert len(E4M3_BITS) == 256
    for code, bits in enumerate(E4M3_BITS):
        exponent, mantissa = (code >> 3) & 15, code & 7
        if code & 0x7F == 0x7F:
            magnitude = 0x7FC00000
        elif exponent == 0:
            magnitude = _bits(mantissa * 2.0**-9)
        else:
            magnitude = _bits((1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7))
        assert bits == magnitude | ((code >> 7) << 31)


def test_decode_expression_matches_the_live_unpack() -> None:
    def canonical(body: str, names: dict[str, str]) -> str:
        for old, new in names.items():
            body = re.sub(rf"\b{old}\b", new, body)
        return _squash(body)

    live = canonical(
        _braced(P6_METAL, "c_fp4x4_bf(ushort p2, float sc)").replace("vec<bfloat16_t, 4>", "bfloat4"),
        {"bfloat16_t": "bfloat", "c_fp4_tbl": "TABLE", "p2": "packed", "sc": "scale"},
    )
    urp = canonical(_braced(URP_METAL, "o56_fp4x4(ushort packed, float scale)"), {"kO56Fp4E2M1": "TABLE"})
    assert live == urp

    live_unpack = _squash(_braced(P6_METAL, "kernel void p6_unpack_kv_rows_bf16("))
    urp_decode = _squash(_braced(URP_METAL, "kernel void o56_urp_decode_union_bf16("))
    # Both read the 32 E4M3 scales after the 256 B of FP4, one per 16-element block of 8 packed bytes.
    assert "c_fp8(pooled[base+256ul+ulong(blk)])" in live_unpack
    assert "(pooled+base+ulong(blk<<3))" in live_unpack
    assert "v41_e4m3fn_to_f32(row[kHeadDim/2u+lane])" in urp_decode
    assert "reinterpret_cast<deviceconstushort4*>(row)[lane]" in urp_decode
    assert "returnv41_e4m3fn_to_f32(code);" in _squash(_braced(P6_METAL, "float c_fp8(uchar code)"))


# ---------------------------------------------------------------------------
# Pipeline model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Group:
    """One URP group. ``pages`` maps (kv source, logical page) to a physical page; absent means unmapped."""

    m: int
    q_off: int
    idx_src: int
    num_pooled: int
    start_pos: int
    topk: list[int]
    pages: dict[tuple[int, int], int]
    cap_rows: int = CAP_ROWS

    @property
    def kv_src(self) -> int:
        return min(self.idx_src, 3)

    @property
    def ratio(self) -> int:
        return 2 if self.kv_src < 3 else 1

    def visible(self, query: int) -> int:
        return min((self.start_pos + query + 1) // self.ratio, self.num_pooled)

    def selected(self, query: int, k: int) -> int:
        return self.topk[(self.q_off + query) * K + k] & INVALID


@dataclass
class Urp:
    n_unique: int = 0
    overflow: int = 0
    bad_pages: int = 0
    decode_tgs: tuple[int, int, int] = (0, 0, 0)
    remap_tgs: tuple[int, int, int] = (0, 0, 0)
    remap: list[int] = field(default_factory=list)
    pool: dict[int, bytes] = field(default_factory=dict)


@cache
def _kv_row(physical_page: int, row: int) -> bytes:
    """Decoded contents of one physical KV row (every FP4 and scale code occurs, including the NaN scales)."""
    return _decode_row(hashlib.shake_256(f"kv:{physical_page}:{row}".encode()).digest(ROW_BYTES))


def _live(g: Group) -> list[bytes | None]:
    """v41_p1_prefill_gather_topk_compact followed by p6_unpack_kv_rows_bf16; None where out_topk is 0xFFFFFFFF."""
    out: list[bytes | None] = []
    for query in range(g.m):
        limit = g.visible(query)
        for k in range(K):
            row = g.selected(query, k)
            page = g.pages.get((g.kv_src, row // PAGE_ROWS), -1) if row < limit else -1
            out.append(_kv_row(page, row % PAGE_ROWS) if page >= 0 else None)
    return out


def _urp(g: Group) -> Urp:
    """The four URP kernels, step for step."""
    n_pages = (g.num_pooled + PAGE_ROWS - 1) // PAGE_ROWS
    bitmap = [[0, 0, 0, 0] for _ in range(n_pages)]
    for query in range(g.m):
        limit = min(g.visible(query), n_pages * PAGE_ROWS)
        for k in range(K):
            row = g.selected(query, k)
            if row < limit:
                bitmap[row >> 7][(row >> 5) & 3] |= 1 << (row & 31)

    out = Urp()
    rank = [0] * (n_pages + 1)
    work_words: list[int] = []
    rows = 0
    for tile in range(0, n_pages, RANK_THREADS):
        before = 0
        for page in range(tile, min(tile + RANK_THREADS, n_pages)):
            if any(bitmap[page]) and g.pages.get((g.kv_src, page), -1) < 0:
                bitmap[page] = [0, 0, 0, 0]
                out.bad_pages += 1
            rank[page] = rows + before
            work_words += [(page << 2) | w for w in range(4) if bitmap[page][w]]
            before += sum(w.bit_count() for w in bitmap[page])
        assert before <= 0xFFFF
        rows += before
    rank[n_pages] = rows

    out.n_unique = rows
    out.overflow = int(rows > g.cap_rows)
    if out.overflow:
        return out
    out.decode_tgs = ((len(work_words) + DECODE_WORDS_PER_TG - 1) // DECODE_WORDS_PER_TG, 1, 1)
    out.remap_tgs = (g.m, 1, 1)

    for query in range(g.m):
        limit = min(g.visible(query), n_pages * PAGE_ROWS)
        for k in range(K):
            row = g.selected(query, k)
            word, bit = (row >> 5) & 3, 1 << (row & 31)
            compact = INVALID
            if row < limit and bitmap[row >> 7][word] & bit:
                bits = bitmap[row >> 7]
                compact = rank[row >> 7] + sum(w.bit_count() for w in bits[:word]) + (bits[word] & (bit - 1)).bit_count()
            out.remap.append(compact)

    for item in work_words:
        page, word = item >> 2, item & 3
        dst = rank[page] + sum(w.bit_count() for w in bitmap[page][:word])
        for bit_index in range(32):
            if bitmap[page][word] >> bit_index & 1:
                assert dst not in out.pool
                out.pool[dst] = _kv_row(g.pages[(g.kv_src, page)], word * 32 + bit_index)
                dst += 1
    return out


def _selected_rows(result: Urp) -> list[bytes | None]:
    return [None if row == INVALID else result.pool[row] for row in result.remap]


def _group(idx_src: int, m: int, q_off: int, *, fresh: int = 64, unmapped: tuple[int, ...] = ()) -> Group:
    """Overlapping ascending top-K sets, with an empty (-1) entry and a not-yet-visible row mixed in."""
    ratio = 2 if min(idx_src, 3) < 3 else 1
    base_rows = 40000  # more than 256 pages, so rank spans several tiles
    start_pos = base_rows * ratio
    num_pooled = (start_pos + m) // ratio
    n_hot = K + (q_off + m) * fresh
    stride = base_rows // n_hot
    hot = [j * stride + (j * 7919) % stride for j in range(n_hot)]
    topk: list[int] = []
    for query in range(q_off + m):
        chosen = hot[query * fresh : query * fresh + K]
        if query % 3 == 0:
            chosen[-1] = -1
        elif query % 3 == 1:
            chosen[-1] = num_pooled - 1
        topk += chosen
    n_pages = (num_pooled + PAGE_ROWS - 1) // PAGE_ROWS
    # Each KV source has its own mapping, so indexing the page table with the wrong ordinal changes the rows.
    pages = {(kv, p): (p * 5 + 3 + kv) % 1024 for kv in range(4) for p in range(n_pages) if p not in unmapped}
    return Group(m, q_off, idx_src, num_pooled, start_pos, topk, pages)


@pytest.mark.parametrize(
    ("idx_src", "m", "q_off"),
    [(0, 3, 0), (2, 3, 2), (3, 4, 0), (4, 4, 5), (5, 3, 1), (6, 3, 7), (7, 4, 3)],
    ids=["L2", "L14_qoff", "L20", "L24_qoff", "L28_qoff", "L32_qoff", "L36_qoff"],
)
def test_urp_selects_the_same_bits_as_the_live_path(idx_src: int, m: int, q_off: int) -> None:
    group = _group(idx_src, m, q_off)
    live = _live(group)
    result = _urp(group)
    assert _selected_rows(result) == live
    assert None in live
    assert result.overflow == 0
    assert result.bad_pages == 0
    assert result.n_unique == len(result.pool) < m * K
    assert sorted(result.pool) == list(range(result.n_unique))
    assert result.remap_tgs == (m, 1, 1)
    if q_off:
        # The case can detect a dropped q_off.
        assert _selected_rows(_urp(replace(group, q_off=0))) != live


def test_index_sources_after_l20_read_l20_kv() -> None:
    group = _group(5, 3, 1)
    wrong_layer = replace(group, pages={(kv, p): page for (kv, p), page in group.pages.items() if kv != 3})
    assert _urp(group).bad_pages == 0
    assert _urp(wrong_layer).n_unique == 0
    assert all(row is None for row in _live(wrong_layer))


def test_unmapped_pages_drop_out_like_the_live_gather() -> None:
    unmapped = (0, 5, 17, 256, 300)
    group = _group(4, 4, 2, unmapped=unmapped)
    result = _urp(group)
    touched = {
        group.selected(q, k) // PAGE_ROWS
        for q in range(group.m)
        for k in range(K)
        if group.selected(q, k) < group.visible(q)
    }
    assert result.bad_pages == len(touched & set(unmapped)) > 0
    assert _selected_rows(result) == _live(group)


def test_overflow_skips_remap_and_decode() -> None:
    group = _group(4, 4, 2)
    n_unique = _urp(group).n_unique
    assert _urp(replace(group, cap_rows=n_unique)).overflow == 0

    over = _urp(replace(group, cap_rows=n_unique - 1))
    assert (over.overflow, over.n_unique) == (1, n_unique)
    assert over.remap_tgs == over.decode_tgs == (0, 0, 0)
    assert not over.remap
    assert not over.pool

    rank = _squash(_braced(URP_METAL, "kernel void o56_urp_rank_256p("))
    assert "constuintok=rows<=min(a.cap_rows,kO56CapRows)?1u:0u;" in rank
    for grid in ("decode_tgs", "remap_tgs"):
        assert re.search(rf"st->{grid}\[0\]=ok\*", rank)
        assert f"st->{grid}[1]=ok;" in rank
        assert f"st->{grid}[2]=ok;" in rank
    for name in ("o56_urp_remap_topk", "o56_urp_decode_union_bf16"):
        assert "if(st->overflow!=0u||" in _squash(_braced(URP_METAL, f"kernel void {name}("))


def test_shader_visibility_and_q_off_match_the_live_gather() -> None:
    limit = r"min\(\(a\.start_pos\+(?:qi|row)\+1u\)/a\.ratio,a\.num_pooled\):0u;"
    live = _squash(_braced(P1_METAL, "kernel void v41_p1_prefill_gather_topk_compact("))
    assert re.search(limit, live)
    assert "uint64_t(a.seq_offset+qi)*kIdxTopK+k" in live
    assert re.search(limit, _squash(_braced(URP_METAL, "uint o56_visible_limit(")))
    for name in ("o56_urp_mark_union", "o56_urp_remap_topk"):
        body = _squash(_braced(URP_METAL, f"kernel void {name}("))
        assert "constuintrow_limit=o56_visible_limit(a,row);" in body
        assert "if(r>=row_limit){continue;}" in body
    encode = _squash(_braced(URP_MM, "bool O56UrpDispatcher::encode_urp_mtl4("))
    assert "args.topk_ptr=group.topk_gpu_addr+group.q_off*kTopkRowBytes;" in encode
    assert "args.start_pos=group.start_pos;" in encode
    assert "args.kv_src_idx=kv_src_idx_for_idx_src(group.idx_src_idx);" in encode


# ---------------------------------------------------------------------------
# Engine wiring
# ---------------------------------------------------------------------------
def test_urp_is_created_only_when_enabled() -> None:
    forward = _source("runtime/v41_integrated_forward.mm")
    assert forward.count("O56UrpDispatcher::create(") == 1
    assert "O56UrpDispatcher::create(" in _braced(forward, "if (omlx::v41::urp::urp_enabled())")
    assert "impl_->o56_urp.reset();" in forward
    assert "O56UrpDispatcher::create(" not in EXEC_MM
    register = _braced(EXEC_MM, "if (impl.o56_urp != nullptr)")
    assert "impl.o56_urp->shared_residency_buffers()" in register
    assert "impl.o56_urp->private_residency_buffers()" in register
    assert "reserve_external_set_slot(rs," in register
    assert forward.index("impl_->o56_urp_private_set, impl_") < forward.index("impl_->o56_urp.reset();")
    assert 'NATIVE_ROOT / "csa2" / "o56_urp_dispatch.mm"' in _source("runtime/build_ext.py")


def test_ksdh_buffers_persist_only_without_mode1() -> None:
    plan = _braced(_source("runtime/step_dispatcher.mm"), "Set24ScratchPlan compute_set24_graph_colored_plan(")
    squashed = _squash(plan)
    assert "constboolksdh=omlx::v41::urp::ksdh_active(mode1_active);" in squashed
    assert "constuint64_tpooled_phases=ksdh?all_phases:phase_bit(22u);" in squashed
    for name in ("idx_topk_compact", "p6_seq_pool", "p6_unpack_pool"):
        assert re.findall(rf'add\("{name}",[^;]*,(\w+),(\w+)\);', squashed) == [("pooled_phases", "ksdh")]


def test_ksdh_reuse_needs_the_full_key_and_no_mode1() -> None:
    squashed = _squash(EXEC_MM)
    assert "constboolksdh=omlx::v41::urp::ksdh_active(omlx::v41::urp::mode1_requested(req));" in squashed
    for name in KEY_FIELDS:
        assert len(re.findall(rf"\bpool_key\.{name} = ", EXEC_MM)) == 1, name
    assert "constboolksdh_hit=ksdh&&!job.uses_urp&&eff_pooled>0u&&pooled_keys[s]==pool_key;" in squashed
    assert "job.skip_pool=job.uses_urp||ksdh_hit;" in squashed
    assert "constuint32_tpool_rows_todo=job.skip_pool?0u:eff_pooled;" in squashed
    # The skip has to reach both gathers and both halves of the unpack.
    assert squashed.count("MTLSizeMake(win_rows+pool_rows_todo,1,1)") == 2
    assert "P6UnpackParamsp6u{win_rows,pool_rows_todo,0u,0u};" in squashed
    assert "encode_unpack_only_mtl4(enc4,at,jb.p6p,jb.p6a,jb.skip_pool)" in squashed


def test_only_the_first_group_waits_for_earlier_command_buffers() -> None:
    encode = _squash(_braced(URP_MM, "bool O56UrpDispatcher::encode_urp_mtl4("))
    assert encode.count("barrierAfterQueueStages") == 1
    assert "if(!s.bitmaps_clean){[encoderbarrierAfterQueueStages:MTLStageDispatch" in encode
    assert _squash(EXEC_MM).count("if(urp_disp!=nullptr)urp_disp->invalidate_bitmaps();") == 1


def test_urp_falls_back_before_encoding_and_rejects_overflow() -> None:
    squashed = _squash(EXEC_MM)
    assert "if(urp_disp!=nullptr&&use_compact_topk){" in squashed
    assert "if(urp_disp->accepts(kUrpCbSlot,urp_groups,ug)){" in squashed
    assert "ug.q_off=ced_active_l?(cur_global_row_off-idx_topk_row_base):off;" in squashed
    assert "if(!ust.has_value()||ust->overflow!=0u){" in squashed
    accepts = _squash(_braced(URP_MM, "bool O56UrpDispatcher::accepts("))
    assert "worst_case_union_rows(group.M,group.num_pooled)<=impl_->cap_rows" in accepts


def test_build_pipelines_owned_bytes_and_clear_bitmap_contracts() -> None:
    build_body = _braced(URP_MM, "bool O56UrpDispatcher::Impl::build_pipelines(")
    assert "MTLLanguageVersion4_1" in build_body
    assert "MTLMathModeSafe" in build_body
    for kernel_name in (
        "o56_urp_clear_bitmap",
        "o56_urp_mark_union",
        "o56_urp_rank_256p",
        "o56_urp_remap_topk",
        "o56_urp_decode_union_bf16",
    ):
        assert f'@"{kernel_name}"' in build_body

    owned_body = _squash(_braced(URP_MM, "uint64_t O56UrpDispatcher::owned_bytes() const"))
    assert "owned_residency_buffers()" in owned_body
    assert "total+=buffer.length;" in owned_body

    clear_body = _squash(_braced(URP_METAL, "kernel void o56_urp_clear_bitmap("))
    assert "if(page<kO56MaxPages){bitmap[page]=uint4(0u);}" in clear_body


def test_audit_real_code_up1_p05_invariants(tmp_path: Path) -> None:
    from formal import audit_real_code

    assert audit_real_code.check_up1_p05_o56_urp_invariants(REPO_ROOT) == []

    # Missing all 3 audited files -> 3 fail-closed findings
    missing = audit_real_code.check_up1_p05_o56_urp_invariants(tmp_path)
    assert len(missing) == 3

    abi_fp = tmp_path / "omlx/native/deepseek_v41_metal41/include/o56_urp_abi.h"
    hdr_fp = tmp_path / "omlx/native/deepseek_v41_metal41/csa2/o56_urp_dispatch.h"
    mtl_fp = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/o56_urp_union_rank_pool.metal"
    for fp in (abi_fp, hdr_fp, mtl_fp):
        fp.parent.mkdir(parents=True, exist_ok=True)
    abi_fp.write_text("struct O56UrpArgs {};\n", encoding="utf-8")
    hdr_fp.write_text("inline bool ksdh_active(bool mode1_active) { return ksdh_enabled(); }\n", encoding="utf-8")
    mtl_fp.write_text("static void bad(bfloat a, bfloat b) { a += b; }\n", encoding="utf-8")

    bad = audit_real_code.check_up1_p05_o56_urp_invariants(tmp_path)
    msgs = [f.message for f in bad]
    assert len(bad) == 5
    assert any("O56UrpArgs" in m for m in msgs)
    assert any("O56UrpStatus" in m for m in msgs)
    assert any("ksdh_active" in m for m in msgs)
    assert any("o56_urp_clear_bitmap" in m for m in msgs)
    assert any("bfloat +=" in m for m in msgs)


def test_mode1_planner_and_urp_indirect_outputs_wired() -> None:
    sd_h = _source("runtime/step_dispatcher.h")
    sd_mm = _source("runtime/step_dispatcher.mm")
    assert "bool mode1_active = false) const;" in sd_h
    assert "StepDispatcher::active_set24_plan(uint32_t cap_m, uint32_t cap_emit, bool mode1_active) const" in sd_mm
    assert "kDefaultVerifyStageRowsM, mode1_active);" in sd_mm

    p6_h = _source("csa2/csa2_w0p2v3_dispatch.h")
    p6_mm = _source("csa2/csa2_w0p2v3_dispatch.mm")
    assert "encode_attn_only_indirect_mtl4(" in p6_h
    assert "encode_attn_only_indirect_mtl4(" in p6_mm
    assert "dispatchThreadgroupsWithIndirectBuffer:indirect_tgs_gpu_addr" in p6_mm

    exec_sq = _squash(EXEC_MM)
    assert "ug.attn_short_tgs[0]=static_cast<uint32_t>(kNumHeads/kP6ShortHeadsPerTG);" in exec_sq
    assert "ug.attn_packed_tgs[0]=len;" in exec_sq
    assert "urp_out.status_gpu_addr==0ULL" in exec_sq
    assert "urp_out.attn_short_indirect_gpu_addr==urp_out.attn_packed_indirect_gpu_addr" in exec_sq
    assert "encode_attn_only_indirect_mtl4(enc4,at,jb.p6p,jb.p6a,urp_ind_addr)" in exec_sq


def test_o56_urp_abi_helpers_and_visible_limit_cpp20(tmp_path: Path) -> None:
    m_vis = re.search(
        r"static inline uint o56_page_limit\(constant O56UrpArgs& a\) \{.*?\n\}.*?static inline uint o56_visible_limit\(constant O56UrpArgs& a, uint row\) \{.*?\n\}",
        URP_METAL,
        flags=re.S,
    )
    assert m_vis is not None
    vis_cpp = (
        m_vis.group(0)
        .replace("constant O56UrpArgs&", "const O56UrpArgs&")
        .replace("uint ", "uint32_t ")
        .replace("min(", "std::min(")
    )

    src = f"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "omlx/native/deepseek_v41_metal41/include/o56_urp_abi.h"
#include "omlx/native/deepseek_v41_metal41/csa2/o56_urp_dispatch.h"
using namespace omlx::v41::urp;
{vis_cpp}
int main() {{
    // All 40 layers -> idx_src_idx -> kv_src_idx
    if (idx_src_idx_for_layer(0u) != 0u || idx_src_idx_for_layer(1u) != 0u) return 1;
    if (idx_src_idx_for_layer(8u) != 1u || idx_src_idx_for_layer(19u) != 2u) return 2;
    if (idx_src_idx_for_layer(20u) != 3u || idx_src_idx_for_layer(39u) != 7u) return 3;
    if (kv_src_idx_for_idx_src(0u) != 0u || kv_src_idx_for_idx_src(2u) != 2u || kv_src_idx_for_idx_src(7u) != 3u) return 4;

    // worst_case_union_rows saturation/overflow safety
    if (worst_case_union_rows(4u, 1000u) != 1000u) return 5;
    if (worst_case_union_rows(4u, 3000u) != 2048u) return 6;
    if (worst_case_union_rows(UINT32_MAX, 100u) != 100u) return 7;

    // env-flag parsing + strict MODE1 exclusion
    setenv("OMLX_V41_KSDH_FALLBACK_ENABLE", "1", 1);
    if (!ksdh_enabled()) return 8;
    if (ksdh_active(true)) return 9;
    if (!ksdh_active(false)) return 10;
    setenv("OMLX_V41_KSDH_FALLBACK_ENABLE", "0", 1);
    if (ksdh_enabled() || ksdh_active(false)) return 11;
    unsetenv("OMLX_V41_KSDH_FALLBACK_ENABLE");

    // mode1_requested template behavior (with and without ced_exact_invariance)
    struct ReqNoMode1 {{}};
    struct ReqMode1 {{ bool ced_exact_invariance; }};
    if (mode1_requested(ReqNoMode1{{}})) return 18;
    if (mode1_requested(ReqMode1{{false}})) return 19;
    if (!mode1_requested(ReqMode1{{true}})) return 20;

    setenv("OMLX_V41_P5_URP_ENABLE", "1", 1);
    if (!urp_enabled()) return 12;
    setenv("OMLX_V41_P5_URP_ENABLE", "0", 1);
    if (urp_enabled()) return 13;
    unsetenv("OMLX_V41_P5_URP_ENABLE");

    // Extracted Metal o56_visible_limit behavior
    O56UrpArgs a{{}};
    a.start_pos = 10u;
    a.ratio = 2u;
    a.num_pooled = 100u;
    a.n_pages = 16u;
    if (o56_visible_limit(a, 0u) != 5u) return 14;
    if (o56_visible_limit(a, 5u) != 8u) return 15;
    a.num_pooled = 6u;
    if (o56_visible_limit(a, 5u) != 6u) return 16;
    a.ratio = 0u;
    if (o56_visible_limit(a, 0u) != 0u) return 17;

    std::printf("UP1_P05_CPP20_BEHAVIOR_OK\\n");
    return 0;
}}
"""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    cpp = tmp_path / "up1_p05_abi.cpp"
    exe = tmp_path / "up1_p05_abi"
    cpp.write_text(src, encoding="utf-8")
    subprocess.run(
        [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT}", str(cpp), "-o", str(exe)],
        check=True,
    )
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "UP1_P05_CPP20_BEHAVIOR_OK" in out.stdout
