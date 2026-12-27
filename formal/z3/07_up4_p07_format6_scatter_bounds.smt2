; SPDX-License-Identifier: MIT
; UP4-P7 Formal Z3 QF_BV Verification:
;   1. Format "6" range-separated 16 KiB-aligned layout ([header | KV | Idx | win_ring+meta])
;      and b_last-only read floor savings (< full read, zero overflow, disjoint sections).
;   2. Custom compute scatter kernel `v41_ssd_ring_scatter_pages` max_slabs=8u bounds,
;      uint4 16 B alignment, and Slot 28 (256 MiB) ring bounds.
;   3. HOST_VM_INFO64_REV6_COUNT = 104 (416 B) struct field offsets (off_pageable=344,
;      off_wired=352, off_max_mem=392) and 0-page queue conservation laws.
;
; Proof style: negated safety property; every (check-sat) MUST return `unsat`.

(set-logic QF_BV)

; ----------------------------------------------------------------------------
; 1. Format "6" 16 KiB-aligned range-separated layout
; ----------------------------------------------------------------------------
(define-const kAlign        (_ BitVec 64) #x0000000000004000) ; 16384
(define-const kAlignMask    (_ BitVec 64) #x0000000000003fff) ; 16383
(define-const kHeaderBytes  (_ BitVec 64) #x0000000000004000) ; 1 * 16 KiB
(define-const kPageRows     (_ BitVec 64) #x0000000000000080) ; 128
(define-const kCompRowBytes (_ BitVec 64) #x0000000000000120) ; 288
(define-const kIdxRowBytes  (_ BitVec 64) #x0000000000000044) ; 68
(define-const kKvPageBytes  (_ BitVec 64) (bvmul kPageRows kCompRowBytes)) ; 36864
(define-const kIdxPageBytes (_ BitVec 64) (bvmul kPageRows kIdxRowBytes))  ; 8704
(define-const kKvBytes      (_ BitVec 64) (bvmul (_ bv160 64) kKvPageBytes))  ; 360 * 16 KiB = 5,898,240
(define-const kIdxBytes     (_ BitVec 64) (bvmul (_ bv160 64) kIdxPageBytes)) ;  85 * 16 KiB = 1,392,640

(declare-const win_pages (_ BitVec 64))
(define-const win_bytes (_ BitVec 64) (bvmul win_pages kAlign))
(define-const kv_off    (_ BitVec 64) kHeaderBytes)
(define-const idx_off   (_ BitVec 64) (bvadd kv_off kKvBytes))
(define-const win_off   (_ BitVec 64) (bvadd idx_off kIdxBytes))
(define-const total_b   (_ BitVec 64) (bvadd win_off win_bytes))

(push)
(assert (or (= win_pages (_ bv166 64)) (= win_pages (_ bv167 64))))
(assert (or
    (not (= (bvand kv_off kAlignMask) (_ bv0 64)))
    (not (= (bvand kKvBytes kAlignMask) (_ bv0 64)))
    (not (= (bvand idx_off kAlignMask) (_ bv0 64)))
    (not (= (bvand kIdxBytes kAlignMask) (_ bv0 64)))
    (not (= (bvand win_off kAlignMask) (_ bv0 64)))
    (not (= (bvand win_bytes kAlignMask) (_ bv0 64)))
    (not (= (bvand total_b kAlignMask) (_ bv0 64)))
    ; Exact page counts: 360 KV pages, 85 Idx pages
    (not (= kKvBytes (bvmul (_ bv360 64) kAlign)))
    (not (= kIdxBytes (bvmul (_ bv85 64) kAlign)))
    ; uint4 (16 B) alignment of both page sizes
    (not (= (bvand kKvPageBytes (_ bv15 64)) (_ bv0 64)))
    (not (= (bvand kIdxPageBytes (_ bv15 64)) (_ bv0 64)))
    ; Disjoint non-overflowing sections
    (not (bvult kv_off idx_off))
    (not (bvult idx_off win_off))
    (not (bvult win_off total_b))
    ; b_last-only read saves 127 * win_bytes over 1M (128 * 8192) chain!
    (not (bvult
        (bvadd (bvmul (_ bv128 64) (bvadd kKvBytes kIdxBytes)) win_bytes)
        (bvmul (_ bv128 64) (bvadd kKvBytes (bvadd kIdxBytes win_bytes)))))))
(check-sat) ; EXPECT: unsat
(pop)

; ----------------------------------------------------------------------------
; 2. Custom scatter kernel max_slabs=8u & Slot 28 (256 MiB) ring bounds
; ----------------------------------------------------------------------------
(define-const kMaxSlabs     (_ BitVec 32) (_ bv8 32))
(define-const kSlabShift    (_ BitVec 32) (_ bv17 32))
(define-const kSlabMask     (_ BitVec 32) #x0001ffff)
(define-const kMaxPages5    (_ BitVec 32) (_ bv655360 32)) ; 5 * 131072
(define-const kRingBytes    (_ BitVec 64) #x0000000010000000) ; 256 MiB

(declare-const phys_page (_ BitVec 32))
(declare-const ring_off  (_ BitVec 64))
(declare-const is_idx    Bool)

(define-const page_bytes_var (_ BitVec 64) (ite is_idx kIdxPageBytes kKvPageBytes))
(define-const slab_id (_ BitVec 32) (bvlshr phys_page kSlabShift))
(define-const in_slab (_ BitVec 32) (bvand phys_page kSlabMask))

(push)
(assert (bvult phys_page kMaxPages5))
(assert (= (bvand ring_off (_ bv15 64)) (_ bv0 64)))
(assert (bvule ring_off kRingBytes))
(assert (bvule page_bytes_var (bvsub kRingBytes ring_off)))
; Prove: valid 5-slab page NEVER exceeds max_slabs=8u and ring read NEVER overflows!
(assert (or
    (bvuge slab_id kMaxSlabs)
    (bvuge in_slab (_ bv131072 32))
    (not (= (bvadd (bvmul slab_id (_ bv131072 32)) in_slab) phys_page))
    (bvugt (bvadd ring_off page_bytes_var) kRingBytes)
    (not (= (bvand (bvadd ring_off page_bytes_var) (_ bv15 64)) (_ bv0 64)))))
(check-sat) ; EXPECT: unsat
(pop)

; ----------------------------------------------------------------------------
; 3. VmStatistics64Rev6 exact 104-word (416 B) offsets & 0-page conservation
; ----------------------------------------------------------------------------
(define-const kRev6Count (_ BitVec 64) (_ bv104 64))
(define-const kRev6Bytes (_ BitVec 64) (_ bv416 64))
; Field offset chain from tail start (rev5 begins at byte 272):
;   empty_tag(272), exec(280), shared(288), boot_stolen(296), secluded(304),
;   active_int(312), inactive_int(320), active_ext(328), inactive_ext(336),
;   purgeable_pageable(344), purgeable_wired(352), bg_int(360), bg_ext(368),
;   donated(376), realtime(384), max_mem(392), ghost_found(400), ghost_added(408)
(define-const off_secluded   (_ BitVec 64) (bvadd (_ bv272 64) (bvmul (_ bv4 64) (_ bv8 64))))
(define-const off_pageable   (_ BitVec 64) (bvadd (_ bv272 64) (bvmul (_ bv9 64) (_ bv8 64))))
(define-const off_wired      (_ BitVec 64) (bvadd (_ bv272 64) (bvmul (_ bv10 64) (_ bv8 64))))
(define-const off_max_mem    (_ BitVec 64) (bvadd (_ bv272 64) (bvmul (_ bv15 64) (_ bv8 64))))
(define-const struct_end     (_ BitVec 64) (bvadd (_ bv272 64) (bvmul (_ bv18 64) (_ bv8 64))))

(push)
(assert (or
    (not (= (bvmul kRev6Count (_ bv4 64)) kRev6Bytes))
    (not (= off_secluded (_ bv304 64)))
    (not (= off_pageable (_ bv344 64)))
    (not (= off_wired (_ bv352 64)))
    (not (= off_max_mem (_ bv392 64)))
    (not (= struct_end kRev6Bytes))))
(check-sat) ; EXPECT: unsat
(pop)

; Prove no speculative double-count: when spec <= free, (free - spec) + ext <= free + ext
; and strictly equals free + act_ext + inact_ext (spec counted exactly once!).
(declare-const free_p     (_ BitVec 64))
(declare-const spec_p     (_ BitVec 64))
(declare-const act_ext_p  (_ BitVec 64))
(declare-const inact_ext_p (_ BitVec 64))
(declare-const secl_p     (_ BitVec 64))
(declare-const ppage_p    (_ BitVec 64))

(define-const ext_p (_ BitVec 64) (bvadd (bvadd act_ext_p inact_ext_p) spec_p))

(push)
(assert (bvule spec_p free_p))
(assert (bvule secl_p ext_p))
; Guard against 64-bit wraparound in test domain (realistic 512 GiB pages << 2^32)
(assert (bvult free_p #x0000000100000000))
(assert (bvult act_ext_p #x0000000100000000))
(assert (bvult inact_ext_p #x0000000100000000))
(assert (bvult spec_p #x0000000100000000))
(assert (bvult ppage_p #x0000000100000000))
(assert (not (=
    (bvadd (bvadd (bvsub free_p spec_p) (bvsub ext_p secl_p)) ppage_p)
    (bvadd (bvsub (bvadd (bvadd free_p act_ext_p) inact_ext_p) secl_p) ppage_p))))
(check-sat) ; EXPECT: unsat
(pop)
