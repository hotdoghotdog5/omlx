; UP1-P05 Track O (URP + KSD-H) Formal Z3 QF_BV Verification
; Proves:
;   [0] O56UrpArgs (256 B) and O56UrpStatus (80 B) indirect triple offsets are 16B-aligned & disjoint
;   [1] o56_urp_rank_256p 16-bit packed (rows | words << 16) NEVER carries across bit 16 in a 256-page tile
;   [2] ksdh_active(mode1) => !mode1 (MODE1 strictly disables KSD-H pool persistence)
;   [3] On overflow (rows > min(cap_rows, kO56CapRows)), decode/remap/attn_short indirect grids are ALL 0
;   [4] On non-overflow (rows <= min(cap_rows, kO56CapRows)), attn_packed indirect grid is strictly 0

(set-logic QF_BV)

; [0] O56UrpStatus indirect triple layout: 16, 32, 48, 64 (each 12 B inside 80 B struct)
(push)
(define-fun off_dec () (_ BitVec 32) (_ bv16 32))
(define-fun off_sho () (_ BitVec 32) (_ bv32 32))
(define-fun off_pac () (_ BitVec 32) (_ bv48 32))
(define-fun off_rem () (_ BitVec 32) (_ bv64 32))
(define-fun st_bytes () (_ BitVec 32) (_ bv80 32))
(define-fun args_bytes () (_ BitVec 32) (_ bv256 32))
(assert (not (and
  (= (bvsmod st_bytes (_ bv16 32)) (_ bv0 32))
  (= (bvsmod args_bytes (_ bv16 32)) (_ bv0 32))
  (bvule (bvadd off_dec (_ bv12 32)) off_sho)
  (bvule (bvadd off_sho (_ bv12 32)) off_pac)
  (bvule (bvadd off_pac (_ bv12 32)) off_rem)
  (bvule (bvadd off_rem (_ bv12 32)) st_bytes))))
(check-sat)
(pop)

; [1] Packed 256-page tile sum: rows <= 256*128 = 32768 < 65536, words <= 256*4 = 1024 < 65536
(push)
(declare-const n_rows (_ BitVec 32))
(declare-const n_words (_ BitVec 32))
(assert (bvule n_rows (_ bv32768 32)))
(assert (bvule n_words (_ bv1024 32)))
(define-fun packed () (_ BitVec 32) (bvor n_rows (bvshl n_words (_ bv16 32))))
(assert (not (and
  (= (bvand packed (_ bv65535 32)) n_rows)
  (= (bvlshr packed (_ bv16 32)) n_words))))
(check-sat)
(pop)

; [2] ksdh_active(mode1) = (!mode1 && ksdh_enabled) strictly implies !mode1
(push)
(declare-const mode1 Bool)
(declare-const ksdh_en Bool)
(define-fun ksdh_active () Bool (and (not mode1) ksdh_en))
(assert (and ksdh_active mode1))
(check-sat)
(pop)

; [3] Overflow forces ok=0 -> decode_tgs=0, remap_tgs=0, attn_short_tgs=0, attn_packed_tgs=req_packed
(push)
(declare-const rows (_ BitVec 32))
(declare-const cap_rows (_ BitVec 32))
(declare-const words (_ BitVec 32))
(declare-const m (_ BitVec 32))
(declare-const req_short (_ BitVec 32))
(declare-const req_packed (_ BitVec 32))
(define-fun eff_cap () (_ BitVec 32) (ite (bvule cap_rows (_ bv262144 32)) cap_rows (_ bv262144 32)))
(define-fun ok () (_ BitVec 32) (ite (bvule rows eff_cap) (_ bv1 32) (_ bv0 32)))
(assert (bvugt rows eff_cap))
(define-fun dec_x () (_ BitVec 32) (bvmul ok (bvudiv (bvadd words (_ bv3 32)) (_ bv4 32))))
(define-fun rem_x () (_ BitVec 32) (bvmul ok m))
(define-fun sho_x () (_ BitVec 32) (bvmul ok req_short))
(define-fun pac_x () (_ BitVec 32) (bvmul (bvsub (_ bv1 32) ok) req_packed))
(assert (not (and
  (= dec_x (_ bv0 32))
  (= rem_x (_ bv0 32))
  (= sho_x (_ bv0 32))
  (= pac_x req_packed))))
(check-sat)
(pop)

; [4] Non-overflow forces ok=1 -> attn_packed_tgs=0, attn_short_tgs=req_short
(push)
(declare-const rows (_ BitVec 32))
(declare-const cap_rows (_ BitVec 32))
(declare-const req_short (_ BitVec 32))
(declare-const req_packed (_ BitVec 32))
(define-fun eff_cap () (_ BitVec 32) (ite (bvule cap_rows (_ bv262144 32)) cap_rows (_ bv262144 32)))
(define-fun ok () (_ BitVec 32) (ite (bvule rows eff_cap) (_ bv1 32) (_ bv0 32)))
(assert (bvule rows eff_cap))
(define-fun sho_x () (_ BitVec 32) (bvmul ok req_short))
(define-fun pac_x () (_ BitVec 32) (bvmul (bvsub (_ bv1 32) ok) req_packed))
(assert (not (and
  (= sho_x req_short)
  (= pac_x (_ bv0 32)))))
(check-sat)
(pop)
