# AGX3 (Apple M5 Ultra / Metal 4.1 NAX) Machine-Code Register & Stack-Spill Report

- **Target:** Real M5 Ultra AGX3 (`MTLBinaryArchive` + `metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror`)
- **Shaders Verified:** `39/39` (0 warnings, 0 errors)
- **Total Kernels Lowered:** `2630/2748`
- **Kernels With Stack/Spill (`stack_bytes > 0`):** `0`
- **Kernels Exceeding 16 KiB TGMem (MTL_SHADER_VALIDATION=1 limit):** `0`
- **Kernels Exceeding 32 KiB TGMem:** `0`

| Shader | Kernel | GPR | uReg | Stack/Spill (B) | TGMem (B) | Text (B) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `o56_urp_union_rank_pool.metal` | `o56_urp_clear_bitmap` | 9 | 4 | 0 | 0 | 132 |  |
| `o56_urp_union_rank_pool.metal` | `o56_urp_decode_union_bf16` | 31 | 28 | 0 | 0 | 1622 |  |
| `o56_urp_union_rank_pool.metal` | `o56_urp_mark_union` | 12 | 16 | 0 | 0 | 1228 |  |
| `o56_urp_union_rank_pool.metal` | `o56_urp_rank_256p` | 27 | 32 | 0 | 64 | 2282 |  |
| `o56_urp_union_rank_pool.metal` | `o56_urp_remap_topk` | 18 | 24 | 0 | 0 | 1878 |  |
| `p1_barriers_common.metal` | `o56_epoch_barrier_verify_v3` | 17 | 24 | 0 | 1024 | 2070 |  |
| `p1_barriers_common.metal` | `v41_cow_fork_prologue` | 16 | 48 | 0 | 0 | 4476 |  |
| `p1_barriers_common.metal` | `v41_p1_act_quant_mxfp8` | 9 | 28 | 0 | 0 | 1090 |  |
| `p1_barriers_common.metal` | `v41_p1_add_bf16` | 2 | 12 | 0 | 0 | 132 |  |
| `p1_barriers_common.metal` | `v41_p1_advance_decode_slot_pos` | 3 | 12 | 0 | 0 | 310 |  |
| `p1_barriers_common.metal` | `v41_p1_append_soa128_pages` | 14 | 28 | 0 | 0 | 1180 |  |
| `p1_barriers_common.metal` | `v41_p1_attn_mid_kv_only` | 36 | 60 | 0 | 2080 | 5342 |  |
| `p1_barriers_common.metal` | `v41_p1_attn_mid_norm_rope_pack` | 36 | 68 | 0 | 2112 | 6516 |  |
| `p1_barriers_common.metal` | `v41_p1_attn_mid_q_only` | 20 | 32 | 0 | 32 | 1212 |  |
| `p1_barriers_common.metal` | `v41_p1_bf16_linear` | 20 | 16 | 0 | 0 | 786 |  |
| `p1_barriers_common.metal` | `v41_p1_bf16_linear_nax` | 40 | 20 | 0 | 8192 | 1956 |  |
| `p1_barriers_common.metal` | `v41_p1_bf16_linear_nax_sk` | 36 | 24 | 0 | 8192 | 2688 |  |
| `p1_barriers_common.metal` | `v41_p1_bf16_linear_sk_reduce` | 8 | 12 | 0 | 0 | 440 |  |
| `p1_barriers_common.metal` | `v41_p1_build_compact_topk_ids` | 11 | 20 | 0 | 0 | 634 |  |
| `p1_barriers_common.metal` | `v41_p1_capture_h4_mean_bf16` | 14 | 16 | 0 | 0 | 494 |  |
| `p1_barriers_common.metal` | `v41_p1_capture_h4_mean_ms_bf16` | 12 | 24 | 0 | 0 | 982 |  |
| `p1_barriers_common.metal` | `v41_p1_comp_norm_rope_pack_288` | 21 | 52 | 0 | 2080 | 4630 |  |
| `p1_barriers_common.metal` | `v41_p1_comp_norm_rope_pack_turbo` | 34 | 60 | 0 | 2064 | 22132 |  |
| `p1_barriers_common.metal` | `v41_p1_copy_verify_kv_gate` | 6 | 12 | 0 | 0 | 336 |  |
| `p1_barriers_common.metal` | `v41_p1_delta_rollback_restore` | 32 | 68 | 0 | 0 | 7022 |  |
| `p1_barriers_common.metal` | `v41_p1_delta_rollback_snapshot` | 32 | 68 | 0 | 0 | 7288 |  |
| `p1_barriers_common.metal` | `v41_p1_dspark_gather_3taps` | 9 | 20 | 0 | 0 | 1010 |  |
| `p1_barriers_common.metal` | `v41_p1_dspark_prep_meta` | 12 | 52 | 0 | 0 | 1582 |  |
| `p1_barriers_common.metal` | `v41_p1_dvfs_fma_kick` | 14 | 20 | 0 | 0 | 688 |  |
| `p1_barriers_common.metal` | `v41_p1_engram_compact_row_ids` | 9 | 16 | 0 | 0 | 636 |  |
| `p1_barriers_common.metal` | `v41_p1_eval_inline_rope` | 15 | 16 | 0 | 0 | 514 |  |
| `p1_barriers_common.metal` | `v41_p1_fill_identity_blocks_2048` | 11 | 16 | 0 | 0 | 604 |  |
| `p1_barriers_common.metal` | `v41_p1_fill_identity_topk` | 11 | 20 | 0 | 0 | 900 |  |
| `p1_barriers_common.metal` | `v41_p1_fill_prng_u4` | 12 | 24 | 0 | 0 | 642 |  |
| `p1_barriers_common.metal` | `v41_p1_final_hc_post_pre_rmsnorm` | 88 | 52 | 0 | 32 | 9664 |  |
| `p1_barriers_common.metal` | `v41_p1_final_hc_pre_rmsnorm` | 20 | 28 | 0 | 32 | 1438 |  |
| `p1_barriers_common.metal` | `v41_p1_idx_k_norm_rope_pack_68` | 12 | 36 | 0 | 528 | 1586 |  |
| `p1_barriers_common.metal` | `v41_p1_idx_k_norm_rope_pack_turbo2` | 16 | 40 | 0 | 528 | 3516 |  |
| `p1_barriers_common.metal` | `v41_p1_idx_q_rope_fp4_aq` | 14 | 36 | 0 | 512 | 1714 |  |
| `p1_barriers_common.metal` | `v41_p1_idx_q_sk_rope_fp4_aq` | 14 | 36 | 0 | 512 | 1818 |  |
| `p1_barriers_common.metal` | `v41_p1_init_h4_from_embed` | 20 | 20 | 0 | 0 | 1082 |  |
| `p1_barriers_common.metal` | `v41_p1_logits_row_argmax_lse_fp32` | 15 | 24 | 0 | 96 | 1312 |  |
| `p1_barriers_common.metal` | `v41_p1_persist_barrier_verify` | 16 | 16 | 0 | 0 | 994 |  |
| `p1_barriers_common.metal` | `v41_p1_prefill_append_pages` | 9 | 24 | 0 | 0 | 946 |  |
| `p1_barriers_common.metal` | `v41_p1_prefill_gather_kv_batched` | 17 | 44 | 0 | 0 | 3046 |  |
| `p1_barriers_common.metal` | `v41_p1_prefill_gather_seq_kv` | 9 | 36 | 0 | 0 | 1398 |  |
| `p1_barriers_common.metal` | `v41_p1_prefill_gather_topk_compact` | 13 | 48 | 0 | 0 | 2274 |  |
| `p1_barriers_common.metal` | `v41_p1_quant_q_buf_mxfp8_causal` | 14 | 24 | 0 | 0 | 856 |  |
| `p1_barriers_common.metal` | `v41_p1_read_u32_at_offset` | 1 | 8 | 0 | 0 | 166 |  |
| `p1_barriers_common.metal` | `v41_p1_rht512_bf16` | 61 | 36 | 0 | 0 | 6074 |  |
| `p1_barriers_common.metal` | `v41_p1_rmsnorm_bf16` | 16 | 24 | 0 | 32 | 1178 |  |
| `p1_barriers_common.metal` | `v41_p1_splitk_reduce_wqa_wkv_attn_mid` | 22 | 68 | 0 | 32 | 6940 |  |
| `p1_barriers_common.metal` | `v41_p1_stage_turbo_verify_rows` | 9 | 20 | 0 | 0 | 506 |  |
| `p1_barriers_common.metal` | `v41_p1_stage_verify_rows` | 16 | 20 | 0 | 0 | 872 |  |
| `p1_barriers_common.metal` | `v41_p1_step_dispatch_verify` | 9 | 24 | 0 | 0 | 746 |  |
| `p1_barriers_common.metal` | `v41_p1_stream_u4x4` | 44 | 20 | 0 | 0 | 2214 |  |
| `p1_barriers_common.metal` | `v41_p1_touch_pages` | 9 | 20 | 0 | 0 | 612 |  |
| `p1_barriers_common.metal` | `v41_p1_tree_compress_r2` | 22 | 36 | 0 | 0 | 1444 |  |
| `p1_barriers_common.metal` | `v41_p1_turbo_b2_rope_aq` | 30 | 48 | 0 | 0 | 10986 |  |
| `p1_barriers_common.metal` | `v41_p1_up5_snapshot_topk` | 18 | 44 | 0 | 2052 | 3364 |  |
| `p1_barriers_common.metal` | `v41_p1_verify_merge_staged_idx` | 57 | 76 | 0 | 5444 | 21538 |  |
| `p1_barriers_common.metal` | `v41_p1_wo_a_bf16_act_quant` | 27 | 24 | 0 | 128 | 1540 |  |
| `p1_barriers_common.metal` | `v41_p1_wo_a_bf16_nax_aq` | 44 | 28 | 0 | 8192 | 2244 |  |
| `p1_barriers_common.metal` | `v41_p1_wqa_wkv_sk_attn_mid` | 21 | 72 | 0 | 4672 | 4910 |  |
| `p1_barriers_common.metal` | `v41_p1_zero_freed_pages` | 16 | 24 | 0 | 0 | 1146 |  |
| `p1_barriers_common.metal` | `v41_ssd_ring_scatter_pages` | 14 | 24 | 0 | 0 | 1064 |  |
| `p2_decode_attn_bk64.metal` | `rt1_union_pairwise_merge_tree` | 56 | 52 | 0 | 5424 | 8100 |  |
| `p2_decode_attn_bk64.metal` | `rt2_batched_v3_short_verify` | 123 | 92 | 0 | 10564 | 12342 |  |
| `p2_decode_attn_bk64.metal` | `rt2_batched_v3_short_verify_1x8` | 89 | 88 | 0 | 6208 | 29348 |  |
| `p2_decode_attn_bk64.metal` | `rt2_batched_v3_short_verify_1x8_raw` | 88 | 64 | 0 | 6208 | 9756 |  |
| `p2_decode_attn_bk64.metal` | `rt2_batched_v3_short_verify_qmxfp8` | 126 | 92 | 0 | 10564 | 12680 |  |
| `p2_decode_attn_bk64.metal` | `rt2_batched_v3_short_verify_raw` | 121 | 68 | 0 | 10564 | 10484 |  |
| `p2_decode_attn_bk64.metal` | `rt2_compute_union_base` | 20 | 16 | 0 | 0 | 1460 |  |
| `p2_decode_attn_bk64.metal` | `rt2_fused_paged_dedup_unpack_bf16` | 25 | 80 | 0 | 0 | 7572 |  |
| `p2_decode_attn_bk64.metal` | `rt2_remap_topk_to_union` | 21 | 48 | 0 | 0 | 3472 |  |
| `p2_decode_attn_bk64.metal` | `rt2_v3s_bf16_sk_sd2` | 96 | 68 | 0 | 2904 | 8040 |  |
| `p2_decode_attn_bk64.metal` | `rt2_v3s_bf16_sk_sd2_qmxfp8` | 100 | 72 | 0 | 2904 | 8654 |  |
| `p2_decode_attn_bk64.metal` | `rt2_v3s_splitk_merge_epi` | 22 | 68 | 0 | 0 | 4782 |  |
| `p2_decode_attn_bk64.metal` | `rt3_global_dedup_insert_phys_ttas` | 21 | 60 | 0 | 16384 | 2836 |  |
| `p2_decode_attn_bk64.metal` | `rt3_remap_global` | 23 | 56 | 0 | 0 | 3366 |  |
| `p2_decode_attn_bk64.metal` | `rt3_unpack_global_persistent` | 36 | 28 | 0 | 0 | 2658 |  |
| `p2_decode_attn_bk64.metal` | `rt3_zero_u32` | 2 | 8 | 0 | 0 | 98 | DEAD_STUB_TEXT=98B |
| `p2_decode_attn_bk64.metal` | `up5_p2_verify_pool_unpack_flat1d` | 25 | 48 | 0 | 0 | 4440 |  |
| `p2_decode_attn_bk64.metal` | `up5_p2_verify_ragged_plan` | 15 | 24 | 0 | 0 | 1096 |  |
| `p2_decode_attn_bk64.metal` | `up5_p2_verify_ragged_scatter` | 14 | 20 | 0 | 0 | 496 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_a1_bk64_8sg_sk1` | 126 | 88 | 0 | 13236 | 55004 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_append_page_row` | 11 | 28 | 0 | 0 | 1322 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_b1_htg4_sk_fused` | 71 | 84 | 0 | 4 | 20520 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_b1_short_t2_scalar` | 73 | 84 | 0 | 8240 | 38264 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_bk128_vec_sk1` | 124 | 76 | 0 | 13748 | 49492 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_bk16_hg4_swa` | 124 | 92 | 0 | 9584 | 18616 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_bk16_hg4_swa_tb3` | 124 | 92 | 0 | 11632 | 20104 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_commit_verify_accepted` | 43 | 32 | 0 | 0 | 9700 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_compressor_ratio2_fp32` | 13 | 28 | 0 | 0 | 970 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_decode_write_win_ring` | 7 | 16 | 0 | 0 | 498 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_mode1_64h_option_c_bk16_d256` | 124 | 92 | 0 | 12608 | 18722 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_mode1_64h_option_d_bk64` | 116 | 92 | 0 | 13000 | 16784 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_mode1_bqr2_pair_union` | 17 | 28 | 0 | 0 | 4058 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_nax_h64_bk16_16sg` | 116 | 88 | 0 | 13240 | 88714 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_nax_h64_bk64` | 126 | 88 | 0 | 13232 | 55104 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_nax_h64_bk64_tb3` | 125 | 88 | 0 | 13232 | 56146 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_nax_variant_b` | 124 | 88 | 0 | 8888 | 49832 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_prefill_write_win_ring_guarded` | 8 | 16 | 0 | 0 | 628 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_reg_alu_b1_sk1_8sg` | 71 | 76 | 0 | 8256 | 22786 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_reg_alu_b1_sk1_8sg_tb3` | 78 | 76 | 0 | 8256 | 23374 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_reg_alu_b1_sk4_fused` | 74 | 84 | 0 | 8240 | 23322 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_reg_alu_b1_sk4_fused_tb3` | 80 | 84 | 0 | 8240 | 24494 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_reg_alu_sk` | 72 | 84 | 0 | 8224 | 22002 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_reg_alu_sk_tb3` | 80 | 84 | 0 | 8224 | 23224 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_splitk_merge_fast` | 33 | 52 | 0 | 0 | 7140 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_splitk_merge_fast_tb3` | 30 | 52 | 0 | 0 | 7188 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_turbo_rotated_decode_attn` | 98 | 80 | 0 | 0 | 44330 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_turbo_rotated_verify_attn` | 102 | 92 | 0 | 0 | 45988 |  |
| `p2_decode_attn_bk64.metal` | `v41_p2_update_engram_hist_l0` | 8 | 12 | 0 | 0 | 342 |  |
| `p3_csort_32tg_v2.metal` | `p3_csort_hist_32tg_u16_v2` | 6 | 16 | 0 | 1536 | 506 |  |
| `p3_csort_32tg_v2.metal` | `p3_csort_scan_bucket_scatter_32tg_u16_v2_peel48_16` | 47 | 40 | 0 | 1652 | 4718 |  |
| `p3_csort_32tg_v2.metal` | `p3_csort_scan_bucket_scatter_32tg_u16_v2_peel64` | 47 | 40 | 0 | 1652 | 4678 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_final_add` | 4 | 8 | 0 | 0 | 174 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_shared_w13_fullk_288tg` | 54 | 28 | 0 | 0 | 3796 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_shared_w13_khalf` | 54 | 20 | 0 | 0 | 3384 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_shared_w2_fullk_160tg` | 106 | 28 | 0 | 4608 | 15734 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_shared_w2_khalf_fused` | 38 | 40 | 0 | 2304 | 2970 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_b1m2` | 67 | 48 | 0 | 2048 | 6314 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_b2` | 98 | 56 | 0 | 2048 | 18590 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_b2_basent` | 99 | 56 | 0 | 2048 | 18862 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_b2_baser` | 101 | 56 | 0 | 2048 | 18856 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_b2m2` | 67 | 48 | 0 | 2048 | 6318 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_c4` | 94 | 48 | 0 | 2048 | 13728 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_c4_ext` | 95 | 48 | 0 | 2048 | 14108 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_tb2_p11_h2lut` | 41 | 44 | 0 | 2048 | 7446 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_tb2_p11_shuffle` | 95 | 48 | 0 | 2048 | 12164 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w13_tb2_p12_60cl` | 49 | 52 | 0 | 2048 | 7830 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b1m2_12sg` | 117 | 28 | 0 | 2304 | 9348 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b1m2_6sg_160tg` | 116 | 28 | 0 | 768 | 9286 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_12sg` | 98 | 36 | 0 | 2304 | 10396 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_12sg_basent` | 96 | 36 | 0 | 2304 | 10618 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_12sg_baser` | 96 | 36 | 0 | 2304 | 10656 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_320tg` | 66 | 32 | 0 | 384 | 6806 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_640tg` | 51 | 32 | 0 | 192 | 5280 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_6sg_160tg` | 95 | 36 | 0 | 768 | 9628 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_6sg_160tg_basent` | 98 | 36 | 0 | 768 | 9730 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2_6sg_160tg_baser` | 98 | 36 | 0 | 768 | 9742 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2m2_12sg` | 117 | 32 | 0 | 2304 | 9350 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_b2m2_6sg_160tg` | 116 | 32 | 0 | 768 | 9288 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_12sg` | 96 | 28 | 0 | 2304 | 7092 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_12sg_ext` | 93 | 28 | 0 | 2304 | 7260 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_320tg` | 68 | 28 | 0 | 384 | 4084 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_320tg_ext` | 65 | 28 | 0 | 384 | 4172 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_640tg` | 48 | 28 | 0 | 192 | 2596 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_640tg_ext` | 45 | 28 | 0 | 192 | 2640 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_6sg_160tg` | 92 | 28 | 0 | 768 | 7020 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_c4_6sg_160tg_ext` | 92 | 28 | 0 | 768 | 7190 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_kouter_160tg_6sg_fused` | 32 | 40 | 0 | 768 | 7572 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_kouter_160tg_6sg_fused_optin` | 36 | 44 | 0 | 768 | 11972 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_kouter_20_1cl_120tg` | 31 | 36 | 0 | 0 | 7308 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_kouter_20_1cl_120tg_optin` | 36 | 40 | 0 | 0 | 11798 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_kouter_reduce_bf16` | 8 | 20 | 0 | 0 | 556 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_tb2_p11_h2lut_6sg_160tg` | 39 | 32 | 0 | 768 | 3956 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_tb2_p11_shuffle_6sg_160tg` | 94 | 32 | 0 | 768 | 6348 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_b1_w2_tb2_p12_60cl_6sg_160tg` | 49 | 36 | 0 | 768 | 6854 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_bench_slc_thrash_dirty` | 9 | 12 | 0 | 0 | 164 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_bench_slc_thrash_ro` | 11 | 16 | 0 | 0 | 256 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_d43_verify_lane_map` | 2 | 4 | 0 | 0 | 112 | DEAD_STUB_TEXT=112B |
| `p3_moe_c4_b2_nax.metal` | `p3_int8_stage_a_g128_bf16` | 12 | 16 | 0 | 0 | 702 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_int8_stage_a_g64_bf16` | 9 | 16 | 0 | 0 | 536 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_atomic_cast_band` | 13 | 16 | 0 | 0 | 958 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_atomic_zero_band` | 9 | 8 | 0 | 0 | 184 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_combine_top6_fp32` | 9 | 16 | 0 | 0 | 428 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_combine_top6_mhc_norm_only_batched` | 54 | 56 | 0 | 10272 | 5700 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_combine_top6_mhc_post_only` | 49 | 32 | 0 | 0 | 4428 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_combine_top6_vec` | 17 | 20 | 0 | 0 | 1006 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_count_and_bucket_build` | 34 | 28 | 0 | 1656 | 4236 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_count_and_bucket_build_coop` | 21 | 28 | 0 | 1652 | 2700 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_count_and_bucket_build_p4` | 20 | 28 | 0 | 1652 | 2556 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_direct_m16_build` | 18 | 44 | 0 | 3944 | 2706 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_gather_x` | 9 | 12 | 0 | 0 | 324 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_hist_32tg_counts32` | 7 | 16 | 0 | 1536 | 314 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_poison_inv` | 2 | 8 | 0 | 0 | 110 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_ring_doorbell` | 1 | 8 | 0 | 0 | 108 | DEAD_STUB_TEXT=108B |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_scan_scatter_gather_x_32tg` | 42 | 60 | 0 | 3196 | 6612 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_scatter_and_gather_x` | 12 | 32 | 0 | 4 | 1160 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_scatter_hq` | 9 | 12 | 0 | 0 | 324 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_scatter_indices` | 9 | 24 | 0 | 0 | 512 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_moe_unsort_w13_fp32` | 9 | 12 | 0 | 0 | 346 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_tb3_q3_g64_build_m16_tiles` | 10 | 16 | 0 | 0 | 464 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_tb3_q3_g64_nax_w13` | 56 | 40 | 0 | 16384 | 5070 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_tb3_q3_g64_nax_w2` | 56 | 24 | 0 | 16384 | 4650 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_tb3_q3_g64_scatter_all_x` | 12 | 32 | 0 | 4 | 1086 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_tb3_q3_g64_unpack_tile_bf16` | 38 | 20 | 0 | 0 | 3138 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_tb3_q3_g64_w13_grouped` | 56 | 36 | 0 | 16384 | 4942 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_tb3_q3_g64_w2_grouped` | 56 | 24 | 0 | 16384 | 4576 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_b2_bf16_i8_32` | 64 | 56 | 0 | 8192 | 11456 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_b2_bf16_i8_48` | 91 | 56 | 0 | 12288 | 11996 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_b2_bf16_i8_64` | 88 | 56 | 0 | 16384 | 11822 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_b2_16` | 56 | 56 | 0 | 8192 | 9820 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_b2_32` | 66 | 56 | 0 | 16384 | 11780 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_b2_48` | 92 | 56 | 0 | 16384 | 12238 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_b2_64` | 90 | 56 | 0 | 16384 | 12172 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_16` | 52 | 52 | 0 | 8192 | 4578 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_32` | 64 | 52 | 0 | 16384 | 6588 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_48` | 88 | 52 | 0 | 16384 | 7030 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_64` | 86 | 52 | 0 | 16384 | 6954 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_ext_16` | 52 | 52 | 0 | 8192 | 4880 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_ext_32` | 64 | 52 | 0 | 16384 | 6980 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_ext_48` | 88 | 52 | 0 | 16384 | 7456 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_bulk_c4_ext_64` | 86 | 52 | 0 | 16384 | 7380 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_res_b2` | 98 | 72 | 0 | 16384 | 45400 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_res_c4` | 94 | 64 | 0 | 16384 | 24806 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_hytis_res_c4_ext` | 94 | 64 | 0 | 16384 | 26282 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g128bf16_bk64_nsg8` | 94 | 64 | 0 | 16384 | 11342 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g128bf16_bk64_nsg8_b1` | 94 | 64 | 0 | 16384 | 11342 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g128bf16_bk64_nsg8_b2` | 94 | 64 | 0 | 16384 | 11342 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g128bf16_bk64_nsg8_b3` | 94 | 64 | 0 | 16384 | 11342 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk32_tga_nsg8` | 94 | 64 | 0 | 16384 | 11424 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk32_tga_nsg8_b1` | 94 | 64 | 0 | 16384 | 11424 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk32_tga_nsg8_b2` | 94 | 64 | 0 | 16384 | 11424 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk32_tga_nsg8_b3` | 94 | 64 | 0 | 16384 | 11424 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk64_nsg8` | 88 | 64 | 0 | 16384 | 10750 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk64_nsg8_b1` | 88 | 64 | 0 | 16384 | 10750 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk64_nsg8_b2` | 88 | 64 | 0 | 16384 | 10750 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_bk64_nsg8_b3` | 88 | 64 | 0 | 16384 | 10750 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_int8_b2_g64bf16_mreuse2_bm128_nsg8` | 122 | 64 | 0 | 16384 | 19550 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_b1m2` | 107 | 52 | 0 | 4096 | 13178 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_b1m2_fp32` | 107 | 24 | 0 | 4096 | 12078 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_b2` | 98 | 56 | 0 | 4096 | 16714 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_b2_fp32` | 98 | 32 | 0 | 4096 | 15660 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_b2m2` | 107 | 52 | 0 | 4096 | 13184 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_b2m2_fp32` | 107 | 24 | 0 | 4096 | 12084 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_c4` | 98 | 52 | 0 | 4096 | 11706 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_c4_ext` | 98 | 52 | 0 | 4096 | 11938 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_c4_ext_fp32` | 98 | 24 | 0 | 4096 | 10898 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr1_c4_fp32` | 98 | 24 | 0 | 4096 | 10602 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr2_b2` | 52 | 56 | 0 | 2048 | 7586 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr2_b2_fp32` | 52 | 32 | 0 | 2048 | 6714 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr2_c4` | 47 | 48 | 0 | 2048 | 2602 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr2_c4_ext` | 50 | 48 | 0 | 2048 | 2650 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr2_c4_ext_fp32` | 50 | 24 | 0 | 2048 | 1794 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr2_c4_fp32` | 47 | 24 | 0 | 2048 | 1746 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b1m2` | 107 | 52 | 0 | 4096 | 13102 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b1m2_fp32` | 107 | 24 | 0 | 4096 | 12066 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2` | 98 | 56 | 0 | 4096 | 16702 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2_basent` | 98 | 56 | 0 | 4096 | 17092 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2_basent_fp32` | 98 | 32 | 0 | 4096 | 15974 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2_baser` | 98 | 56 | 0 | 4096 | 17140 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2_baser_fp32` | 98 | 32 | 0 | 4096 | 16022 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2_fp32` | 98 | 32 | 0 | 4096 | 15584 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2m2` | 107 | 52 | 0 | 4096 | 13172 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_b2m2_fp32` | 107 | 24 | 0 | 4096 | 12072 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_c4` | 98 | 48 | 0 | 4096 | 11694 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_c4_ext` | 98 | 48 | 0 | 4096 | 11926 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_c4_ext_fp32` | 98 | 24 | 0 | 4096 | 10822 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_c4_fp32` | 98 | 24 | 0 | 4096 | 10590 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_int8_b2_g64bf16` | 71 | 64 | 0 | 4096 | 11328 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_tb2_p11_h2lut` | 48 | 48 | 0 | 4096 | 6676 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_tb2_p11_shuffle` | 100 | 52 | 0 | 4096 | 9552 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_mr4_tb2_p12_60cl` | 56 | 56 | 0 | 4096 | 6780 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_16` | 64 | 52 | 0 | 8192 | 5932 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_16_fast` | 68 | 52 | 0 | 16384 | 6246 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_16_fast_fp32` | 68 | 28 | 0 | 16384 | 5212 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_16_fp32` | 64 | 28 | 0 | 8192 | 4826 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_32` | 80 | 52 | 0 | 16384 | 7968 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_32_fp32` | 80 | 32 | 0 | 16384 | 6910 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_48` | 104 | 52 | 0 | 16384 | 8446 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_48_fp32` | 104 | 32 | 0 | 16384 | 7380 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_64` | 104 | 52 | 0 | 16384 | 8370 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b1m2_64_fp32` | 104 | 32 | 0 | 16384 | 7304 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_16` | 56 | 56 | 0 | 8192 | 9794 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_16_dx` | 53 | 56 | 0 | 10304 | 25672 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_16_fast` | 56 | 56 | 0 | 16384 | 10214 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_16_fast_fp32` | 56 | 36 | 0 | 16384 | 9084 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_16_fp32` | 56 | 36 | 0 | 8192 | 8658 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32` | 66 | 56 | 0 | 16384 | 11750 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_2bn64` | 96 | 56 | 0 | 16384 | 17872 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_bf4` | 61 | 56 | 0 | 16384 | 13820 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_bk32` | 59 | 56 | 0 | 8192 | 17708 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_dx` | 62 | 56 | 0 | 12416 | 26076 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_fp32` | 66 | 40 | 0 | 16384 | 10590 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_pad66` | 65 | 56 | 0 | 16384 | 9576 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_pad68` | 65 | 56 | 0 | 16384 | 9584 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_32_pad72` | 65 | 56 | 0 | 16384 | 9582 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_48` | 92 | 56 | 0 | 16384 | 12206 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_48_2bn64` | 104 | 56 | 0 | 16384 | 17836 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_48_bf4` | 81 | 56 | 0 | 16384 | 14350 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_48_fp32` | 92 | 44 | 0 | 16384 | 11032 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_48_pad66` | 86 | 56 | 0 | 16384 | 9922 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_48_pad68` | 86 | 56 | 0 | 16384 | 9930 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_48_pad72` | 86 | 56 | 0 | 16384 | 9922 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64` | 90 | 56 | 0 | 16384 | 12140 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_2bn64` | 104 | 56 | 0 | 16384 | 17792 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_bf4` | 81 | 56 | 0 | 16384 | 14188 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_d43` | 88 | 56 | 0 | 16384 | 34476 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_d43_soa` | 88 | 60 | 0 | 16384 | 40906 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_fp32` | 90 | 44 | 0 | 16384 | 10966 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_pad66` | 86 | 56 | 0 | 16384 | 9848 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_pad68` | 86 | 56 | 0 | 16384 | 9856 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_pad72` | 86 | 56 | 0 | 16384 | 9848 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_rf2x` | 98 | 56 | 0 | 16384 | 16350 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_tail` | 76 | 56 | 0 | 16384 | 10370 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_tail64_nsg8` | 84 | 60 | 0 | 16384 | 21166 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_64_tail_fp32` | 76 | 36 | 0 | 16384 | 9238 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_8` | 56 | 56 | 0 | 8192 | 9806 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_8_bk32` | 51 | 56 | 0 | 8192 | 17356 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_8_bk64` | 61 | 56 | 0 | 16384 | 13526 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_8_fp32` | 56 | 36 | 0 | 8192 | 8670 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_16` | 56 | 56 | 0 | 8192 | 10312 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_16_fp32` | 56 | 36 | 0 | 8192 | 9176 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_32` | 68 | 56 | 0 | 16384 | 12278 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_32_fp32` | 68 | 40 | 0 | 16384 | 11118 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_32_pad66` | 69 | 56 | 0 | 16384 | 9886 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_32_pad68` | 69 | 56 | 0 | 16384 | 9894 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_32_pad72` | 69 | 56 | 0 | 16384 | 9892 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_48` | 92 | 56 | 0 | 16384 | 12734 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_48_fp32` | 92 | 44 | 0 | 16384 | 11560 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_48_pad66` | 88 | 56 | 0 | 16384 | 10240 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_48_pad68` | 88 | 56 | 0 | 16384 | 10248 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_48_pad72` | 88 | 56 | 0 | 16384 | 10240 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_64` | 92 | 56 | 0 | 16384 | 12668 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_64_fp32` | 92 | 44 | 0 | 16384 | 11494 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_64_pad66` | 88 | 56 | 0 | 16384 | 10162 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_64_pad68` | 88 | 56 | 0 | 16384 | 10170 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_basent_64_pad72` | 88 | 56 | 0 | 16384 | 10162 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_16` | 56 | 56 | 0 | 8192 | 10408 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_16_fp32` | 56 | 36 | 0 | 8192 | 9272 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_32` | 66 | 56 | 0 | 16384 | 12374 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_32_fp32` | 66 | 40 | 0 | 16384 | 11214 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_32_pad66` | 68 | 56 | 0 | 16384 | 10000 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_32_pad68` | 68 | 56 | 0 | 16384 | 10008 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_32_pad72` | 68 | 56 | 0 | 16384 | 10006 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_48` | 92 | 56 | 0 | 16384 | 12830 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_48_fp32` | 92 | 44 | 0 | 16384 | 11656 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_48_pad66` | 88 | 56 | 0 | 16384 | 10350 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_48_pad68` | 88 | 56 | 0 | 16384 | 10358 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_48_pad72` | 88 | 56 | 0 | 16384 | 10350 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_64` | 90 | 56 | 0 | 16384 | 12764 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_64_fp32` | 90 | 44 | 0 | 16384 | 11590 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_64_pad66` | 88 | 56 | 0 | 16384 | 10272 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_64_pad68` | 88 | 56 | 0 | 16384 | 10280 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_baser_64_pad72` | 88 | 56 | 0 | 16384 | 10272 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_i8_16` | 53 | 56 | 0 | 4096 | 10812 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_i8_32` | 65 | 56 | 0 | 8192 | 13908 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_i8_48` | 92 | 56 | 0 | 12288 | 14366 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2_i8_64` | 89 | 56 | 0 | 16384 | 14274 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_16` | 68 | 52 | 0 | 8192 | 6038 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_16_fast` | 68 | 52 | 0 | 16384 | 6428 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_16_fast_fp32` | 68 | 28 | 0 | 16384 | 5326 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_16_fp32` | 68 | 28 | 0 | 8192 | 4992 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_32` | 80 | 52 | 0 | 16384 | 8148 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_32_fp32` | 80 | 32 | 0 | 16384 | 7020 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_48` | 104 | 52 | 0 | 16384 | 8636 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_48_fp32` | 104 | 36 | 0 | 16384 | 7494 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_64` | 104 | 52 | 0 | 16384 | 8560 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_b2m2_64_fp32` | 104 | 36 | 0 | 16384 | 7418 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_16` | 52 | 52 | 0 | 8192 | 4508 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_16_dx` | 52 | 52 | 0 | 10304 | 20444 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_16_fast` | 52 | 52 | 0 | 16384 | 4980 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_16_fast_fp32` | 52 | 28 | 0 | 16384 | 3864 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_16_fp32` | 52 | 28 | 0 | 8192 | 3456 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_32` | 64 | 52 | 0 | 16384 | 6516 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_32_2bn64` | 96 | 52 | 0 | 16384 | 7316 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_32_bf4` | 69 | 52 | 0 | 16384 | 8526 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_32_bk32` | 56 | 52 | 0 | 8192 | 12356 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_32_dx` | 60 | 52 | 0 | 12416 | 20846 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_32_fp32` | 64 | 32 | 0 | 16384 | 5376 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_48` | 88 | 52 | 0 | 16384 | 6960 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_48_2bn64` | 104 | 52 | 0 | 16384 | 7302 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_48_bf4` | 81 | 52 | 0 | 16384 | 9052 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_48_fp32` | 88 | 36 | 0 | 16384 | 5812 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64` | 86 | 52 | 0 | 16384 | 6884 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_2bn64` | 104 | 52 | 0 | 16384 | 7258 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_bf4` | 81 | 52 | 0 | 16384 | 8890 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_d43` | 84 | 52 | 0 | 16384 | 25918 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_d43_soa` | 84 | 52 | 0 | 16384 | 31502 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_fp32` | 86 | 36 | 0 | 16384 | 5736 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_tail` | 72 | 52 | 0 | 16384 | 5122 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_tail64_nsg8` | 84 | 52 | 0 | 16384 | 10730 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_64_tail_fp32` | 72 | 28 | 0 | 16384 | 4006 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_8` | 52 | 52 | 0 | 8192 | 4584 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_8_bk32` | 45 | 52 | 0 | 8192 | 11994 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_8_bk64` | 67 | 52 | 0 | 16384 | 8224 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_8_fp32` | 52 | 28 | 0 | 8192 | 3468 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_16` | 52 | 52 | 0 | 8192 | 4808 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_16_dx` | 48 | 52 | 0 | 10304 | 5060 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_16_fast` | 52 | 52 | 0 | 16384 | 5206 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_16_fast_fp32` | 52 | 28 | 0 | 16384 | 4098 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_16_fp32` | 52 | 28 | 0 | 8192 | 3700 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_32` | 64 | 52 | 0 | 16384 | 6908 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_32_2bn64` | 104 | 56 | 0 | 16384 | 7452 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_32_bf4` | 63 | 52 | 0 | 16384 | 8854 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_32_bk32` | 54 | 52 | 0 | 8192 | 12826 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_32_dx` | 58 | 52 | 0 | 12416 | 5394 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_32_fp32` | 64 | 32 | 0 | 16384 | 5776 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_48` | 88 | 52 | 0 | 16384 | 7384 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_48_2bn64` | 104 | 52 | 0 | 16384 | 7494 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_48_bf4` | 81 | 52 | 0 | 16384 | 9386 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_48_fp32` | 88 | 32 | 0 | 16384 | 6244 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64` | 86 | 52 | 0 | 16384 | 7308 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_2bn64` | 104 | 52 | 0 | 16384 | 7450 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_bf4` | 79 | 52 | 0 | 16384 | 9224 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_d43` | 84 | 52 | 0 | 16384 | 26362 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_d43_soa` | 84 | 52 | 0 | 16384 | 31980 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_fp32` | 86 | 32 | 0 | 16384 | 6168 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_tail` | 72 | 52 | 0 | 16384 | 5348 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_tail64_nsg8` | 88 | 52 | 0 | 16384 | 11064 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_64_tail_fp32` | 72 | 28 | 0 | 16384 | 4240 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_8` | 52 | 52 | 0 | 8192 | 4820 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_8_bk32` | 50 | 52 | 0 | 8192 | 12462 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_8_bk64` | 57 | 52 | 0 | 16384 | 8574 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_nax_c4_ext_8_fp32` | 52 | 28 | 0 | 8192 | 3712 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_split_nax_b2_16` | 51 | 68 | 0 | 8192 | 10298 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_split_nax_b2_32` | 60 | 64 | 0 | 16384 | 12366 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_split_nax_b2_48` | 84 | 64 | 0 | 16384 | 12798 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w13_split_nax_b2_64` | 84 | 64 | 0 | 16384 | 12732 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_32` | 64 | 44 | 0 | 8192 | 10458 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_32_bfstage` | 64 | 44 | 0 | 8192 | 11182 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_32_fp32` | 61 | 32 | 0 | 8192 | 5208 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_48` | 91 | 44 | 0 | 12288 | 10988 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_48_bfstage` | 91 | 44 | 0 | 12288 | 11712 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_48_fp32` | 86 | 32 | 0 | 12288 | 5722 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_64` | 88 | 44 | 0 | 16384 | 10814 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_64_bfstage` | 88 | 44 | 0 | 16384 | 11538 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_b2_bf16_i8_64_fp32` | 85 | 32 | 0 | 16384 | 5564 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g128bf16_bk64_nsg8` | 98 | 40 | 0 | 16384 | 10228 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g128bf16_bk64_nsg8_b1` | 98 | 40 | 0 | 16384 | 10228 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g128bf16_bk64_nsg8_b2` | 98 | 40 | 0 | 16384 | 10228 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g128bf16_bk64_nsg8_b3` | 98 | 40 | 0 | 16384 | 10228 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk32_tga_nsg8` | 96 | 44 | 0 | 16384 | 10152 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk32_tga_nsg8_b1` | 96 | 44 | 0 | 16384 | 10152 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk32_tga_nsg8_b2` | 96 | 44 | 0 | 16384 | 10152 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk32_tga_nsg8_b3` | 96 | 44 | 0 | 16384 | 10152 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk64_nsg8` | 83 | 40 | 0 | 16384 | 9652 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk64_nsg8_b1` | 83 | 40 | 0 | 16384 | 9652 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk64_nsg8_b2` | 83 | 40 | 0 | 16384 | 9652 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_int8_b2_g64bf16_bk64_nsg8_b3` | 83 | 40 | 0 | 16384 | 9652 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_14k2_m2_b2` | 40 | 40 | 0 | 0 | 10140 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_14k2_m2_b2_optin` | 43 | 48 | 0 | 0 | 6988 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_active_k_po_d2_4` | 17 | 36 | 0 | 32 | 1126 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_16` | 72 | 40 | 0 | 16384 | 6424 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_16_fp32` | 72 | 40 | 0 | 16384 | 6412 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_32` | 76 | 40 | 0 | 16384 | 6090 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_32_fp32` | 76 | 40 | 0 | 16384 | 6078 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_48` | 84 | 44 | 0 | 16384 | 6680 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_48_fp32` | 84 | 44 | 0 | 16384 | 6668 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_64` | 84 | 44 | 0 | 16384 | 6612 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_kouter_nax_64_fp32` | 84 | 44 | 0 | 16384 | 6600 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b1m2` | 102 | 24 | 0 | 3072 | 11838 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b1m2_atomic` | 104 | 28 | 0 | 3072 | 12072 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b1m2_fp32` | 102 | 24 | 0 | 3072 | 11834 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b2` | 95 | 28 | 0 | 768 | 9478 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b2_atomic` | 100 | 36 | 0 | 3072 | 13548 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b2_fp32` | 95 | 28 | 0 | 768 | 9468 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b2m2` | 102 | 24 | 0 | 3072 | 11930 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b2m2_atomic` | 104 | 28 | 0 | 3072 | 12100 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_b2m2_fp32` | 102 | 24 | 0 | 3072 | 11926 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_c4` | 96 | 20 | 0 | 768 | 6794 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_c4_atomic` | 96 | 28 | 0 | 3072 | 10700 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_c4_ext` | 93 | 20 | 0 | 768 | 6974 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_c4_ext_atomic` | 96 | 24 | 0 | 3072 | 10922 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_c4_ext_fp32` | 93 | 20 | 0 | 768 | 6970 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr1_c4_fp32` | 96 | 20 | 0 | 768 | 6790 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr2_b2` | 47 | 28 | 0 | 1536 | 4446 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr2_b2_fp32` | 47 | 28 | 0 | 1536 | 4436 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr2_c4` | 46 | 24 | 0 | 1536 | 1718 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr2_c4_ext` | 46 | 20 | 0 | 1536 | 1766 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr2_c4_ext_fp32` | 46 | 20 | 0 | 1536 | 1762 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr2_c4_fp32` | 46 | 24 | 0 | 1536 | 1714 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b1m2` | 102 | 24 | 0 | 3072 | 11826 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b1m2_atomic` | 104 | 28 | 0 | 3072 | 11990 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b1m2_fp32` | 102 | 24 | 0 | 3072 | 11822 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2` | 99 | 28 | 0 | 3072 | 13366 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2_atomic` | 100 | 36 | 0 | 3072 | 13536 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2_basent` | 101 | 28 | 0 | 3072 | 13472 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2_basent_fp32` | 101 | 28 | 0 | 3072 | 13462 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2_baser` | 102 | 28 | 0 | 3072 | 13484 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2_baser_fp32` | 102 | 28 | 0 | 3072 | 13474 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2_fp32` | 99 | 28 | 0 | 3072 | 13356 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2_mxfp8` | 99 | 40 | 0 | 3072 | 13908 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2m2` | 102 | 24 | 0 | 3072 | 11918 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2m2_atomic` | 104 | 28 | 0 | 3072 | 12082 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_b2m2_fp32` | 102 | 24 | 0 | 3072 | 11914 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4` | 98 | 20 | 0 | 3072 | 10538 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4_atomic` | 96 | 28 | 0 | 3072 | 10688 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4_ext` | 96 | 20 | 0 | 3072 | 10756 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4_ext_atomic` | 96 | 24 | 0 | 3072 | 10910 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4_ext_fp32` | 96 | 20 | 0 | 3072 | 10752 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4_ext_mxfp8` | 96 | 32 | 0 | 3072 | 11304 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4_fp32` | 98 | 20 | 0 | 3072 | 10534 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_c4_mxfp8` | 98 | 32 | 0 | 3072 | 11086 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_int8_b2_g64bf16` | 67 | 36 | 0 | 3072 | 8024 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_tb2_p11_h2lut` | 46 | 24 | 0 | 3072 | 4124 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_tb2_p11_shuffle` | 100 | 24 | 0 | 3072 | 6550 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_mr4_tb2_p12_60cl` | 55 | 28 | 0 | 3072 | 4372 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_16` | 64 | 28 | 0 | 8192 | 4764 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_16_atomic` | 64 | 36 | 0 | 8192 | 4922 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_16_fast` | 68 | 28 | 0 | 16384 | 5158 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_16_fast_atomic` | 68 | 32 | 0 | 16384 | 5318 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_16_fast_fp32` | 68 | 28 | 0 | 16384 | 5072 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_16_fp32` | 64 | 28 | 0 | 8192 | 4742 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_32` | 76 | 32 | 0 | 16384 | 6854 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_32_atomic` | 76 | 36 | 0 | 16384 | 7012 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_32_fp32` | 76 | 32 | 0 | 16384 | 6768 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_48` | 104 | 32 | 0 | 16384 | 7324 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_48_atomic` | 104 | 40 | 0 | 16384 | 7488 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_48_fp32` | 104 | 32 | 0 | 16384 | 7238 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_64` | 100 | 32 | 0 | 16384 | 7248 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_64_atomic` | 100 | 40 | 0 | 16384 | 7412 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b1m2_64_fp32` | 100 | 32 | 0 | 16384 | 7162 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_16` | 54 | 36 | 0 | 8192 | 8574 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_16_atomic` | 56 | 44 | 0 | 8192 | 8728 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_16_fast` | 52 | 36 | 0 | 16384 | 9000 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_16_fast_atomic` | 56 | 40 | 0 | 16384 | 9154 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_16_fast_fp32` | 52 | 36 | 0 | 16384 | 8978 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_16_fp32` | 54 | 36 | 0 | 8192 | 8552 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_16_mxfp8` | 54 | 48 | 0 | 8192 | 9684 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32` | 64 | 40 | 0 | 16384 | 10524 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_2bn64` | 96 | 44 | 0 | 16384 | 16046 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_atomic` | 64 | 44 | 0 | 16384 | 10690 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_bf4` | 61 | 44 | 0 | 16384 | 12956 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_bk32` | 59 | 44 | 0 | 8192 | 16816 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_fp32` | 64 | 40 | 0 | 16384 | 10502 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_mxfp8` | 64 | 52 | 0 | 16384 | 11642 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_pad66` | 64 | 36 | 0 | 16384 | 8400 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_pad68` | 64 | 36 | 0 | 16384 | 8408 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_32_pad72` | 64 | 36 | 0 | 16384 | 8408 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48` | 90 | 44 | 0 | 16384 | 10966 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_2bn64` | 104 | 40 | 0 | 16384 | 16042 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_atomic` | 92 | 48 | 0 | 16384 | 11132 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_bf4` | 81 | 44 | 0 | 16384 | 13480 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_fp32` | 90 | 44 | 0 | 16384 | 10944 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_mxfp8` | 90 | 52 | 0 | 16384 | 12086 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_pad66` | 84 | 40 | 0 | 16384 | 8730 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_pad68` | 84 | 40 | 0 | 16384 | 8738 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_48_pad72` | 84 | 40 | 0 | 16384 | 8738 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64` | 88 | 44 | 0 | 16384 | 10884 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_2bn64` | 104 | 40 | 0 | 16384 | 15998 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_atomic` | 88 | 48 | 0 | 16384 | 11050 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_bf4` | 81 | 44 | 0 | 16384 | 13318 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_fp32` | 88 | 44 | 0 | 16384 | 10862 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_mxfp8` | 88 | 52 | 0 | 16384 | 12004 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_optc_soa` | 104 | 52 | 0 | 16384 | 34702 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_pad66` | 84 | 40 | 0 | 16384 | 8656 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_pad68` | 84 | 40 | 0 | 16384 | 8664 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_pad72` | 84 | 40 | 0 | 16384 | 8664 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_rf2x` | 96 | 40 | 0 | 16384 | 15152 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_tail` | 72 | 36 | 0 | 16384 | 9154 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_tail64_nsg8` | 84 | 40 | 0 | 16384 | 19366 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_64_tail_fp32` | 72 | 36 | 0 | 16384 | 9132 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_8` | 54 | 36 | 0 | 8192 | 8586 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_8_bk32` | 53 | 40 | 0 | 8192 | 16488 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_8_bk64` | 61 | 40 | 0 | 16384 | 12686 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_8_fp32` | 54 | 36 | 0 | 8192 | 8564 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_16` | 55 | 36 | 0 | 8192 | 9028 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_16_fp32` | 55 | 36 | 0 | 8192 | 9006 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_32` | 64 | 40 | 0 | 16384 | 10990 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_32_fp32` | 64 | 40 | 0 | 16384 | 10968 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_32_pad66` | 67 | 36 | 0 | 16384 | 8662 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_32_pad68` | 67 | 36 | 0 | 16384 | 8670 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_32_pad72` | 67 | 36 | 0 | 16384 | 8670 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_48` | 90 | 44 | 0 | 16384 | 11432 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_48_fp32` | 90 | 44 | 0 | 16384 | 11410 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_48_pad66` | 88 | 40 | 0 | 16384 | 8996 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_48_pad68` | 88 | 40 | 0 | 16384 | 9004 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_48_pad72` | 88 | 40 | 0 | 16384 | 9004 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_64` | 88 | 44 | 0 | 16384 | 11350 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_64_fp32` | 88 | 44 | 0 | 16384 | 11328 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_64_pad66` | 88 | 40 | 0 | 16384 | 8918 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_64_pad68` | 88 | 40 | 0 | 16384 | 8926 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_basent_64_pad72` | 88 | 40 | 0 | 16384 | 8926 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_16` | 57 | 36 | 0 | 8192 | 9148 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_16_fp32` | 57 | 36 | 0 | 8192 | 9126 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_32` | 64 | 40 | 0 | 16384 | 11110 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_32_fp32` | 64 | 40 | 0 | 16384 | 11088 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_32_pad66` | 68 | 36 | 0 | 16384 | 8770 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_32_pad68` | 68 | 36 | 0 | 16384 | 8778 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_32_pad72` | 68 | 36 | 0 | 16384 | 8778 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_48` | 88 | 44 | 0 | 16384 | 11536 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_48_fp32` | 88 | 44 | 0 | 16384 | 11514 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_48_pad66` | 88 | 40 | 0 | 16384 | 9104 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_48_pad68` | 88 | 40 | 0 | 16384 | 9112 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_48_pad72` | 88 | 40 | 0 | 16384 | 9112 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_64` | 88 | 44 | 0 | 16384 | 11470 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_64_fp32` | 88 | 44 | 0 | 16384 | 11448 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_64_pad66` | 88 | 40 | 0 | 16384 | 9026 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_64_pad68` | 88 | 40 | 0 | 16384 | 9034 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_baser_64_pad72` | 88 | 40 | 0 | 16384 | 9034 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_i8_16` | 54 | 40 | 0 | 4096 | 9860 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_i8_32` | 63 | 44 | 0 | 8192 | 12946 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_i8_48` | 89 | 44 | 0 | 12288 | 13378 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2_i8_64` | 88 | 44 | 0 | 16384 | 13302 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_16` | 68 | 28 | 0 | 8192 | 4934 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_16_atomic` | 68 | 32 | 0 | 8192 | 5092 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_16_fast` | 68 | 28 | 0 | 16384 | 5264 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_16_fast_atomic` | 68 | 32 | 0 | 16384 | 5424 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_16_fast_fp32` | 68 | 28 | 0 | 16384 | 5242 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_16_fp32` | 68 | 28 | 0 | 8192 | 4912 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_32` | 76 | 32 | 0 | 16384 | 6964 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_32_atomic` | 76 | 36 | 0 | 16384 | 7122 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_32_fp32` | 76 | 32 | 0 | 16384 | 6942 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_48` | 104 | 36 | 0 | 16384 | 7438 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_48_atomic` | 104 | 40 | 0 | 16384 | 7602 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_48_fp32` | 104 | 36 | 0 | 16384 | 7416 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_64` | 100 | 36 | 0 | 16384 | 7362 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_64_atomic` | 100 | 40 | 0 | 16384 | 7526 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_b2m2_64_fp32` | 100 | 36 | 0 | 16384 | 7340 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_16` | 48 | 28 | 0 | 8192 | 3386 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_16_atomic` | 48 | 32 | 0 | 8192 | 3538 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_16_fast` | 52 | 28 | 0 | 16384 | 3792 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_16_fast_atomic` | 52 | 32 | 0 | 16384 | 3946 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_16_fast_fp32` | 52 | 28 | 0 | 16384 | 3770 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_16_fp32` | 48 | 28 | 0 | 8192 | 3364 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_16_mxfp8` | 48 | 40 | 0 | 8192 | 4458 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_32` | 60 | 32 | 0 | 16384 | 5314 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_32_2bn64` | 96 | 32 | 0 | 16384 | 5572 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_32_atomic` | 60 | 36 | 0 | 16384 | 5478 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_32_bf4` | 69 | 32 | 0 | 16384 | 7622 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_32_bk32` | 59 | 32 | 0 | 8192 | 11504 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_32_fp32` | 60 | 32 | 0 | 16384 | 5292 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_32_mxfp8` | 60 | 44 | 0 | 16384 | 6386 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_48` | 86 | 32 | 0 | 16384 | 5750 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_48_2bn64` | 104 | 28 | 0 | 16384 | 5568 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_48_atomic` | 86 | 40 | 0 | 16384 | 5914 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_48_bf4` | 81 | 36 | 0 | 16384 | 8146 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_48_fp32` | 86 | 32 | 0 | 16384 | 5728 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_48_mxfp8` | 86 | 44 | 0 | 16384 | 6822 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64` | 84 | 32 | 0 | 16384 | 5674 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_2bn64` | 104 | 28 | 0 | 16384 | 5524 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_atomic` | 84 | 40 | 0 | 16384 | 5838 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_bf4` | 81 | 36 | 0 | 16384 | 7984 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_fp32` | 84 | 32 | 0 | 16384 | 5652 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_mxfp8` | 84 | 44 | 0 | 16384 | 6746 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_optc_soa` | 100 | 48 | 0 | 16384 | 13078 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_tail` | 72 | 28 | 0 | 16384 | 3934 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_tail64_nsg8` | 84 | 32 | 0 | 16384 | 8970 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_64_tail_fp32` | 72 | 28 | 0 | 16384 | 3912 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_8` | 48 | 28 | 0 | 8192 | 3398 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_8_bk32` | 45 | 28 | 0 | 8192 | 11172 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_8_bk64` | 67 | 28 | 0 | 16384 | 7366 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_8_fp32` | 48 | 28 | 0 | 8192 | 3376 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_16` | 48 | 24 | 0 | 8192 | 3626 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_16_atomic` | 48 | 32 | 0 | 8192 | 3778 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_16_fast` | 52 | 24 | 0 | 16384 | 4032 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_16_fast_atomic` | 52 | 32 | 0 | 16384 | 4186 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_16_fast_fp32` | 52 | 24 | 0 | 16384 | 4010 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_16_fp32` | 48 | 24 | 0 | 8192 | 3604 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_16_mxfp8` | 48 | 40 | 0 | 8192 | 4698 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_32` | 60 | 28 | 0 | 16384 | 5710 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_32_2bn64` | 104 | 32 | 0 | 16384 | 5708 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_32_atomic` | 60 | 36 | 0 | 16384 | 5874 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_32_bf4` | 63 | 32 | 0 | 16384 | 7960 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_32_bk32` | 54 | 32 | 0 | 8192 | 11982 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_32_fp32` | 60 | 28 | 0 | 16384 | 5688 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_32_mxfp8` | 60 | 44 | 0 | 16384 | 6782 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_48` | 86 | 32 | 0 | 16384 | 6178 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_48_2bn64` | 104 | 28 | 0 | 16384 | 5760 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_48_atomic` | 86 | 36 | 0 | 16384 | 6342 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_48_bf4` | 81 | 32 | 0 | 16384 | 8484 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_48_fp32` | 86 | 32 | 0 | 16384 | 6156 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_48_mxfp8` | 86 | 44 | 0 | 16384 | 7250 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64` | 84 | 32 | 0 | 16384 | 6102 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_2bn64` | 104 | 28 | 0 | 16384 | 5716 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_atomic` | 84 | 36 | 0 | 16384 | 6266 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_bf4` | 79 | 32 | 0 | 16384 | 8322 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_fp32` | 84 | 32 | 0 | 16384 | 6080 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_mxfp8` | 84 | 44 | 0 | 16384 | 7174 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_optc_soa` | 100 | 48 | 0 | 16384 | 13390 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_tail` | 72 | 28 | 0 | 16384 | 4174 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_tail64_nsg8` | 88 | 28 | 0 | 16384 | 9312 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_64_tail_fp32` | 72 | 28 | 0 | 16384 | 4152 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_8` | 48 | 24 | 0 | 8192 | 3638 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_8_bk32` | 50 | 28 | 0 | 8192 | 11648 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_8_bk64` | 57 | 28 | 0 | 16384 | 7704 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_nax_c4_ext_8_fp32` | 48 | 24 | 0 | 8192 | 3616 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mixed_c4_b2` | 112 | 36 | 0 | 3072 | 13934 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mixed_c4_c4` | 106 | 32 | 0 | 3072 | 10992 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mixed_c4_c4_ext` | 105 | 28 | 0 | 3072 | 11218 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mixed_c8_b2` | 117 | 36 | 0 | 6144 | 16602 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mixed_c8_c4` | 110 | 32 | 0 | 6144 | 13580 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mixed_c8_c4_ext` | 109 | 28 | 0 | 6144 | 13824 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mr1_only_b2` | 100 | 36 | 0 | 6144 | 10186 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mr1_only_c4` | 98 | 32 | 0 | 6144 | 7448 |  |
| `p3_moe_c4_b2_nax.metal` | `p3_w2_persist_mr1_only_c4_ext` | 98 | 28 | 0 | 6144 | 7620 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_abi_smoke` | 12 | 4 | 0 | 0 | 206 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_act_quant_inplace_b1` | 7 | 20 | 0 | 0 | 678 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_audit_all_e2m3_pairs` | 9 | 16 | 0 | 0 | 516 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_audit_all_fp8_pairs` | 10 | 12 | 0 | 0 | 966 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_b1_mhc_norm_from_pre_hsq` | 14 | 44 | 0 | 32 | 2338 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_b1_superop_attn_folded` | 52 | 144 | 0 | 2580 | 26270 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_b1_superop_attn_plain` | 52 | 92 | 0 | 2580 | 11954 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_b1_wob_hcpost_hsq` | 42 | 36 | 0 | 128 | 2838 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_sk1_lf` | 96 | 64 | 0 | 16384 | 55038 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_sk1_rf` | 100 | 64 | 0 | 16384 | 55062 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_skn_lf` | 100 | 68 | 0 | 16384 | 56392 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_skn_rf` | 96 | 68 | 0 | 16384 | 56354 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm24_sk1_gm` | 75 | 60 | 0 | 16384 | 32586 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm24_skn_gm` | 77 | 64 | 0 | 16384 | 33296 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_bn64_bk32_8k` | 106 | 56 | 0 | 8192 | 10140 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_bn64_bk32_8k_gm` | 68 | 56 | 0 | 8192 | 15678 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_bn64_bk32_8k_skn` | 108 | 56 | 0 | 8192 | 10120 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_bn64_bk32_8k_skn_gm` | 68 | 60 | 0 | 8192 | 16314 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_sk1_lf` | 80 | 60 | 0 | 16384 | 26046 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_skn_lf` | 82 | 60 | 0 | 16384 | 26070 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_skn_gm_lf` | 100 | 72 | 0 | 16384 | 35334 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn_gm_lf` | 100 | 72 | 0 | 16384 | 35156 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn_lf` | 98 | 68 | 0 | 16384 | 26850 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm72_sk1_rf` | 88 | 64 | 0 | 16384 | 53614 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm72_skn_rf` | 88 | 68 | 0 | 16384 | 54816 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm96_sk1_rf` | 88 | 64 | 0 | 16384 | 53464 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm96_skn_rf` | 88 | 68 | 0 | 16384 | 54662 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_geo4t_gemv_b1` | 49 | 24 | 0 | 2048 | 3786 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_geo4t_gemv_bn` | 63 | 28 | 0 | 8192 | 4940 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_geo4t_shared_swiglu` | 54 | 44 | 0 | 2176 | 8532 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_geo4t_woa_aq` | 56 | 32 | 0 | 2176 | 4656 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_geo4t_wqb_rope_b1` | 48 | 40 | 0 | 2064 | 5456 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_geo4t_wqb_rope_bn` | 63 | 40 | 0 | 8256 | 6826 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_gemv_32_b1` | 40 | 28 | 0 | 0 | 4068 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_gemv_32_bn` | 58 | 28 | 0 | 0 | 5538 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_gemv_8_b1` | 38 | 28 | 0 | 0 | 4206 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_gemv_8_bn` | 52 | 24 | 0 | 0 | 5626 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_shared_swiglu` | 49 | 48 | 0 | 128 | 9122 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_woa_aq` | 49 | 36 | 0 | 128 | 4930 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_wqb_rope_8_b1` | 41 | 48 | 0 | 0 | 5830 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dv_pair5b_wqb_rope_8_bn` | 56 | 40 | 0 | 0 | 7412 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dvfs_burn` | 80 | 24 | 0 | 0 | 1244 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_audit_all_pairs` | 10 | 16 | 0 | 0 | 834 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm32_sk1` | 90 | 56 | 0 | 16384 | 12336 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm32_sk1_gm` | 86 | 56 | 0 | 16384 | 17532 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm32_skn` | 89 | 52 | 0 | 16384 | 11462 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm32_skn_gm` | 85 | 52 | 0 | 16384 | 17338 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm64_sk1` | 106 | 60 | 0 | 16384 | 12862 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm64_sk1_gm` | 102 | 64 | 0 | 16384 | 18932 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm64_skn` | 105 | 60 | 0 | 16384 | 12028 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_woa_bm64_skn_gm` | 101 | 60 | 0 | 16384 | 18948 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm32_sk1` | 88 | 72 | 0 | 16384 | 13560 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm32_sk1_gm` | 83 | 72 | 0 | 16384 | 18882 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm32_skn` | 85 | 60 | 0 | 16384 | 11816 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm32_skn_gm` | 80 | 60 | 0 | 16384 | 17796 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm64_sk1` | 104 | 80 | 0 | 16384 | 14232 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm64_sk1_gm` | 99 | 80 | 0 | 16384 | 20434 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm64_skn` | 101 | 68 | 0 | 16384 | 12536 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_wqb_rope_bm64_skn_gm` | 96 | 68 | 0 | 16384 | 19558 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_gemv_b1` | 67 | 52 | 0 | 0 | 4654 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_gemv_b1_reduce` | 8 | 20 | 0 | 0 | 604 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm32_sk1` | 88 | 56 | 0 | 16384 | 13442 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm32_sk1_gm` | 84 | 56 | 0 | 16384 | 19694 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm32_skn` | 89 | 52 | 0 | 16384 | 12542 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm32_skn_gm` | 85 | 52 | 0 | 16384 | 19468 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm64_sk1` | 104 | 60 | 0 | 16384 | 14062 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm64_sk1_gm` | 100 | 64 | 0 | 16384 | 21396 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm64_skn` | 105 | 60 | 0 | 16384 | 13200 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_woa_bm64_skn_gm` | 101 | 60 | 0 | 16384 | 21380 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm32_sk1` | 87 | 76 | 0 | 16384 | 14670 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm32_sk1_gm` | 82 | 76 | 0 | 16384 | 21068 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm32_skn` | 88 | 60 | 0 | 16384 | 12918 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm32_skn_gm` | 84 | 64 | 0 | 16384 | 19976 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm64_sk1` | 103 | 80 | 0 | 16384 | 15430 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm64_sk1_gm` | 98 | 80 | 0 | 16384 | 22928 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm64_skn` | 104 | 68 | 0 | 16384 | 13726 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_wqb_rope_bm64_skn_gm` | 99 | 72 | 0 | 16384 | 22046 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_burst_n32_8sg` | 75 | 36 | 0 | 4096 | 6238 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_c256_bn` | 78 | 36 | 0 | 192 | 3972 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_l16_8sg_b1` | 41 | 32 | 0 | 0 | 2434 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_b4_fp8act` | 55 | 52 | 0 | 4096 | 15074 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_shared_w13_swiglu_aq_b4` | 113 | 48 | 0 | 8192 | 5398 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_aq_n32_8sg_b4` | 97 | 36 | 0 | 4096 | 4392 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_raw_b1` | 42 | 24 | 0 | 0 | 2170 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_idx_wqb_rope_fp4_aq_bm32_sk1` | 77 | 76 | 0 | 16384 | 29234 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_idx_wqb_rope_fp4_aq_bm32_sk1_gm` | 72 | 76 | 0 | 16384 | 35592 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_idx_wqb_rope_fp4_aq_bm64_sk1` | 93 | 84 | 0 | 16384 | 29960 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_idx_wqb_rope_fp4_aq_bm64_sk1_gm` | 92 | 84 | 0 | 16384 | 37420 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_otf_e4m3_i8_1dg64_hwrint_bk64` | 48 | 52 | 0 | 14720 | 8402 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_precompute_chunk_rope_tables` | 21 | 24 | 0 | 0 | 1390 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm24_sk1_gm` | 74 | 76 | 0 | 16384 | 33198 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm24_skn_gm` | 77 | 64 | 0 | 16384 | 33260 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_soa_quant_woa_x` | 13 | 32 | 0 | 0 | 1326 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_bf16` | 22 | 24 | 0 | 0 | 1786 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_bf16_8sg` | 22 | 24 | 0 | 0 | 3686 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_swiglu_aq` | 14 | 36 | 0 | 0 | 1344 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_swiglu_aq_8sg` | 14 | 36 | 0 | 0 | 1360 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_woa_aq` | 12 | 24 | 0 | 0 | 920 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_woa_aq_8sg` | 12 | 24 | 0 | 0 | 936 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_wqb_rope` | 19 | 48 | 0 | 0 | 5436 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_splitk_reduce_wqb_rope_8sg` | 19 | 48 | 0 | 0 | 5430 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_streamk_dense_bm32` | 77 | 64 | 0 | 16384 | 74108 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_streamk_fixup_bf16` | 35 | 32 | 0 | 0 | 3372 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_streamk_fixup_swiglu_aq` | 35 | 48 | 0 | 0 | 3754 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_streamk_swiglu_bm32` | 78 | 64 | 0 | 16384 | 74186 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_swiglu_bm128_sk1_lf` | 100 | 72 | 0 | 16384 | 56284 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_swiglu_bm128_skn_lf` | 100 | 68 | 0 | 16384 | 56294 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_swiglu_bm96_sk1_rf` | 84 | 72 | 0 | 16384 | 54350 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_swiglu_bm96_skn_rf` | 88 | 68 | 0 | 16384 | 54390 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm128_lf` | 104 | 80 | 0 | 16384 | 58674 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm128_rf` | 100 | 80 | 0 | 16384 | 58488 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm32_lf` | 87 | 76 | 0 | 16384 | 35108 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm32_rf` | 87 | 76 | 0 | 16384 | 35126 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm48_lf` | 112 | 84 | 0 | 16384 | 37498 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm48_rf` | 112 | 84 | 0 | 16384 | 37510 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm64_lf` | 112 | 84 | 0 | 16384 | 37260 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm64_rf` | 112 | 84 | 0 | 16384 | 37272 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm72_rf` | 92 | 80 | 0 | 16384 | 57358 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_dense_bm96_rf` | 92 | 80 | 0 | 16384 | 57174 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_swiglu_bm128_lf` | 100 | 88 | 0 | 16384 | 59698 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_swiglu_bm32_rf` | 85 | 88 | 0 | 16384 | 35602 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_swiglu_bm48_rf` | 104 | 96 | 0 | 16384 | 38000 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_swiglu_bm64_rf` | 104 | 96 | 0 | 16384 | 37726 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_swiglu_bm96_rf` | 88 | 88 | 0 | 16384 | 58138 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_woa_bm32_rf` | 84 | 80 | 0 | 16384 | 34998 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_woa_bm48_rf` | 104 | 88 | 0 | 16384 | 37220 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_woa_bm64_rf` | 104 | 88 | 0 | 16384 | 36978 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_wqb_bm32_rf` | 82 | 88 | 0 | 16384 | 36864 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wb16k_wqb_bm64_rf` | 104 | 96 | 0 | 16384 | 38986 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm128_sk1_rf` | 92 | 56 | 0 | 16384 | 56158 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm24_sk1_gm` | 79 | 64 | 0 | 16384 | 35096 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_sk1_gm_soa` | 104 | 52 | 0 | 16384 | 21614 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm96_sk1_rf` | 88 | 56 | 0 | 16384 | 54262 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_bm128_sk1_rf` | 92 | 76 | 0 | 16384 | 58586 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_bm96_sk1_rf` | 80 | 76 | 0 | 16384 | 56620 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm24_sk1_gm` | 80 | 84 | 0 | 16384 | 39516 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_lf[nan0_fast0]` | 94 | 68 | 0 | 16384 | 15752 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_lf_gm[nan0_fast0]` | 96 | 72 | 0 | 16384 | 24062 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_rf[nan0_fast0]` | 96 | 68 | 0 | 16384 | 15754 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_rf_gm[nan0_fast0]` | 96 | 72 | 0 | 16384 | 24062 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_sk1[nan0_fast0]` | 63 | 56 | 0 | 16384 | 25360 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_sk1_gm[nan0_fast0]` | 64 | 56 | 0 | 16384 | 30310 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_skn[nan0_fast0]` | 65 | 56 | 0 | 16384 | 25412 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_skn_gm[nan0_fast0]` | 60 | 60 | 0 | 16384 | 30892 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_sk1[nan0_fast0]` | 71 | 60 | 0 | 16384 | 26088 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_sk1_gm[nan0_fast0]` | 72 | 60 | 0 | 16384 | 32472 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_skn[nan0_fast0]` | 73 | 60 | 0 | 16384 | 26134 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_skn_gm[nan0_fast0]` | 69 | 64 | 0 | 16384 | 33178 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_sk1[nan0_fast0]` | 96 | 64 | 0 | 16384 | 26962 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_sk1_gm[nan0_fast0]` | 96 | 64 | 0 | 16384 | 34478 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_skn[nan0_fast0]` | 96 | 68 | 0 | 16384 | 27018 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_skn_gm[nan0_fast0]` | 96 | 72 | 0 | 16384 | 35366 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1[nan0_fast0]` | 92 | 64 | 0 | 16384 | 26820 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_gm[nan0_fast0]` | 96 | 64 | 0 | 16384 | 34288 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_gm_lf[nan0_fast0]` | 96 | 64 | 0 | 16384 | 34296 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_lf[nan0_fast0]` | 92 | 64 | 0 | 16384 | 26838 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn[nan0_fast0]` | 96 | 68 | 0 | 16384 | 26884 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn_gm[nan0_fast0]` | 96 | 72 | 0 | 16384 | 35188 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_b1[nan0_fast0]` | 42 | 28 | 0 | 0 | 2278 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_b4[nan0_fast0]` | 61 | 40 | 0 | 4096 | 5334 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_bn[nan0_fast0]` | 58 | 24 | 0 | 3072 | 3810 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_b1[nan0_fast0]` | 42 | 28 | 0 | 64 | 2404 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_b4[nan0_fast0]` | 56 | 36 | 0 | 256 | 4550 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_bn[nan0_fast0]` | 58 | 32 | 0 | 192 | 4010 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_shared_w13_swiglu_aq[nan0_fast0]` | 88 | 52 | 0 | 6144 | 7146 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_aq_n32_8sg_b1[nan0_fast0]` | 48 | 32 | 0 | 128 | 4282 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_aq_n32_8sg_bn[nan0_fast0]` | 58 | 40 | 0 | 3072 | 4102 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n32_8sg_b4[nan0_fast0]` | 59 | 48 | 0 | 4096 | 5794 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n32_8sg_b6[nan0_fast0]` | 59 | 48 | 0 | 6144 | 6980 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n4_4sg_b1[nan0_fast0]` | 43 | 40 | 0 | 0 | 3696 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n4_4sg_bn[nan0_fast0]` | 60 | 44 | 0 | 240 | 5744 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf[nan0_fast0]` | 94 | 68 | 0 | 16384 | 15700 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf_gm[nan0_fast0]` | 96 | 72 | 0 | 16384 | 24026 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_sk1[nan0_fast0]` | 62 | 72 | 0 | 16384 | 25970 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_sk1_gm[nan0_fast0]` | 57 | 72 | 0 | 16384 | 30916 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_skn[nan0_fast0]` | 65 | 56 | 0 | 16384 | 25360 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_skn_gm[nan0_fast0]` | 60 | 60 | 0 | 16384 | 30852 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_sk1[nan0_fast0]` | 70 | 72 | 0 | 16384 | 26694 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_sk1_gm[nan0_fast0]` | 68 | 76 | 0 | 16384 | 33076 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_skn[nan0_fast0]` | 73 | 60 | 0 | 16384 | 26080 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_skn_gm[nan0_fast0]` | 69 | 64 | 0 | 16384 | 33138 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_sk1[nan0_fast0]` | 92 | 80 | 0 | 16384 | 27500 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_sk1_gm[nan0_fast0]` | 92 | 80 | 0 | 16384 | 35016 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_skn[nan0_fast0]` | 96 | 68 | 0 | 16384 | 26970 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_skn_gm[nan0_fast0]` | 96 | 72 | 0 | 16384 | 35330 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_sk1[nan0_fast0]` | 92 | 80 | 0 | 16384 | 27338 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_sk1_gm[nan0_fast0]` | 92 | 80 | 0 | 16384 | 34814 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_skn[nan0_fast0]` | 96 | 68 | 0 | 16384 | 26836 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_skn_gm[nan0_fast0]` | 96 | 72 | 0 | 16384 | 35152 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1[nan0_fast0]` | 88 | 64 | 0 | 16384 | 27238 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_gm[nan0_fast0]` | 92 | 64 | 0 | 16384 | 34726 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_lf[nan0_fast0]` | 88 | 64 | 0 | 16384 | 27244 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_lf_gm[nan0_fast0]` | 92 | 64 | 0 | 16384 | 34726 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_sk1[nan0_fast0]` | 65 | 64 | 0 | 16384 | 27864 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_sk1_gm[nan0_fast0]` | 62 | 64 | 0 | 16384 | 32798 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_skn[nan0_fast0]` | 69 | 56 | 0 | 16384 | 26022 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_skn_gm[nan0_fast0]` | 67 | 60 | 0 | 16384 | 31488 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_sk1[nan0_fast0]` | 73 | 64 | 0 | 16384 | 28598 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_sk1_gm[nan0_fast0]` | 71 | 64 | 0 | 16384 | 34976 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_skn[nan0_fast0]` | 77 | 60 | 0 | 16384 | 26790 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_skn_gm[nan0_fast0]` | 75 | 60 | 0 | 16384 | 33840 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_sk1[nan0_fast0]` | 96 | 72 | 0 | 16384 | 29472 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_sk1_gm[nan0_fast0]` | 100 | 72 | 0 | 16384 | 36996 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_skn[nan0_fast0]` | 100 | 68 | 0 | 16384 | 27694 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_skn_gm[nan0_fast0]` | 104 | 68 | 0 | 16384 | 36056 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_sk1[nan0_fast0]` | 96 | 72 | 0 | 16384 | 29250 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_sk1_gm[nan0_fast0]` | 100 | 72 | 0 | 16384 | 36734 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_skn[nan0_fast0]` | 100 | 68 | 0 | 16384 | 27496 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_skn_gm[nan0_fast0]` | 104 | 68 | 0 | 16384 | 35814 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_sk1[nan0_fast0]` | 66 | 80 | 0 | 16384 | 32228 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_sk1_gm[nan0_fast0]` | 63 | 80 | 0 | 16384 | 37224 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_skn[nan0_fast0]` | 67 | 52 | 0 | 16384 | 25884 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_skn_gm[nan0_fast0]` | 65 | 56 | 0 | 16384 | 31354 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_sk1[nan0_fast0]` | 74 | 84 | 0 | 16384 | 32958 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_sk1_gm[nan0_fast0]` | 72 | 84 | 0 | 16384 | 39402 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_skn[nan0_fast0]` | 75 | 56 | 0 | 16384 | 26588 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_skn_gm[nan0_fast0]` | 73 | 56 | 0 | 16384 | 33648 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_sk1[nan0_fast0]` | 100 | 88 | 0 | 16384 | 33772 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_sk1_gm[nan0_fast0]` | 100 | 88 | 0 | 16384 | 41360 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_skn[nan0_fast0]` | 100 | 64 | 0 | 16384 | 27486 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_skn_gm[nan0_fast0]` | 100 | 64 | 0 | 16384 | 35852 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1[nan0_fast0]` | 100 | 88 | 0 | 16384 | 33566 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_gm[nan0_fast0]` | 100 | 88 | 0 | 16384 | 41110 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_gm_lf[nan0_fast0]` | 100 | 88 | 0 | 16384 | 41106 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_lf[nan0_fast0]` | 100 | 88 | 0 | 16384 | 33566 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_skn[nan0_fast0]` | 100 | 64 | 0 | 16384 | 27352 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_skn_gm[nan0_fast0]` | 100 | 64 | 0 | 16384 | 35674 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_lf[nan1_fast0]` | 96 | 68 | 0 | 16384 | 15756 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_lf_gm[nan1_fast0]` | 100 | 72 | 0 | 16384 | 24062 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_rf[nan1_fast0]` | 96 | 68 | 0 | 16384 | 15758 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_rf_gm[nan1_fast0]` | 96 | 72 | 0 | 16384 | 24062 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_sk1[nan1_fast0]` | 72 | 56 | 0 | 16384 | 25380 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_sk1_gm[nan1_fast0]` | 67 | 56 | 0 | 16384 | 30318 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_skn[nan1_fast0]` | 74 | 56 | 0 | 16384 | 25436 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_skn_gm[nan1_fast0]` | 69 | 60 | 0 | 16384 | 30896 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_sk1[nan1_fast0]` | 80 | 60 | 0 | 16384 | 26096 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_sk1_gm[nan1_fast0]` | 75 | 60 | 0 | 16384 | 32468 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_skn[nan1_fast0]` | 82 | 60 | 0 | 16384 | 26138 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_skn_gm[nan1_fast0]` | 77 | 64 | 0 | 16384 | 33182 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_sk1[nan1_fast0]` | 100 | 64 | 0 | 16384 | 26994 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_sk1_gm[nan1_fast0]` | 96 | 64 | 0 | 16384 | 34510 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_skn[nan1_fast0]` | 98 | 68 | 0 | 16384 | 27050 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_skn_gm[nan1_fast0]` | 96 | 72 | 0 | 16384 | 35398 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1[nan1_fast0]` | 96 | 64 | 0 | 16384 | 26852 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_gm[nan1_fast0]` | 96 | 64 | 0 | 16384 | 34320 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_gm_lf[nan1_fast0]` | 96 | 64 | 0 | 16384 | 34328 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_lf[nan1_fast0]` | 96 | 64 | 0 | 16384 | 26870 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn[nan1_fast0]` | 98 | 68 | 0 | 16384 | 26916 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn_gm[nan1_fast0]` | 96 | 72 | 0 | 16384 | 35220 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_b1[nan1_fast0]` | 43 | 32 | 0 | 0 | 2526 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_b4[nan1_fast0]` | 67 | 44 | 0 | 4096 | 5796 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_bn[nan1_fast0]` | 65 | 28 | 0 | 3072 | 4206 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_b1[nan1_fast0]` | 44 | 32 | 0 | 64 | 2652 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_b4[nan1_fast0]` | 64 | 40 | 0 | 256 | 5012 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_bn[nan1_fast0]` | 67 | 36 | 0 | 192 | 4396 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_shared_w13_swiglu_aq[nan1_fast0]` | 96 | 52 | 0 | 6144 | 7938 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_aq_n32_8sg_b1[nan1_fast0]` | 51 | 36 | 0 | 128 | 4788 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_aq_n32_8sg_bn[nan1_fast0]` | 64 | 40 | 0 | 3072 | 4496 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n32_8sg_b4[nan1_fast0]` | 66 | 48 | 0 | 4096 | 6246 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n32_8sg_b6[nan1_fast0]` | 69 | 52 | 0 | 6144 | 7572 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n4_4sg_b1[nan1_fast0]` | 45 | 44 | 0 | 0 | 3944 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n4_4sg_bn[nan1_fast0]` | 68 | 48 | 0 | 240 | 6142 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf[nan1_fast0]` | 96 | 68 | 0 | 16384 | 15704 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf_gm[nan1_fast0]` | 100 | 72 | 0 | 16384 | 24026 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_sk1[nan1_fast0]` | 71 | 72 | 0 | 16384 | 25982 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_sk1_gm[nan1_fast0]` | 66 | 72 | 0 | 16384 | 30924 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_skn[nan1_fast0]` | 74 | 56 | 0 | 16384 | 25384 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_skn_gm[nan1_fast0]` | 69 | 60 | 0 | 16384 | 30856 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_sk1[nan1_fast0]` | 79 | 72 | 0 | 16384 | 26700 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_sk1_gm[nan1_fast0]` | 74 | 76 | 0 | 16384 | 33084 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_skn[nan1_fast0]` | 82 | 60 | 0 | 16384 | 26084 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_skn_gm[nan1_fast0]` | 77 | 64 | 0 | 16384 | 33146 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_sk1[nan1_fast0]` | 95 | 80 | 0 | 16384 | 27532 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_sk1_gm[nan1_fast0]` | 96 | 80 | 0 | 16384 | 35048 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_skn[nan1_fast0]` | 98 | 68 | 0 | 16384 | 26998 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_skn_gm[nan1_fast0]` | 96 | 72 | 0 | 16384 | 35362 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_sk1[nan1_fast0]` | 95 | 80 | 0 | 16384 | 27370 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_sk1_gm[nan1_fast0]` | 96 | 80 | 0 | 16384 | 34846 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_skn[nan1_fast0]` | 98 | 68 | 0 | 16384 | 26864 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_skn_gm[nan1_fast0]` | 96 | 72 | 0 | 16384 | 35184 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1[nan1_fast0]` | 92 | 64 | 0 | 16384 | 27270 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_gm[nan1_fast0]` | 92 | 64 | 0 | 16384 | 34758 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_lf[nan1_fast0]` | 92 | 64 | 0 | 16384 | 27276 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_lf_gm[nan1_fast0]` | 92 | 64 | 0 | 16384 | 34758 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_sk1[nan1_fast0]` | 74 | 64 | 0 | 16384 | 27876 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_sk1_gm[nan1_fast0]` | 71 | 64 | 0 | 16384 | 32810 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_skn[nan1_fast0]` | 78 | 56 | 0 | 16384 | 26030 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_skn_gm[nan1_fast0]` | 76 | 60 | 0 | 16384 | 31506 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_sk1[nan1_fast0]` | 82 | 64 | 0 | 16384 | 28604 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_sk1_gm[nan1_fast0]` | 79 | 64 | 0 | 16384 | 34982 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_skn[nan1_fast0]` | 86 | 60 | 0 | 16384 | 26800 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_skn_gm[nan1_fast0]` | 84 | 60 | 0 | 16384 | 33856 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_sk1[nan1_fast0]` | 98 | 72 | 0 | 16384 | 29504 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_sk1_gm[nan1_fast0]` | 100 | 72 | 0 | 16384 | 37028 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_skn[nan1_fast0]` | 102 | 68 | 0 | 16384 | 27730 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_skn_gm[nan1_fast0]` | 104 | 68 | 0 | 16384 | 36092 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_sk1[nan1_fast0]` | 98 | 72 | 0 | 16384 | 29282 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_sk1_gm[nan1_fast0]` | 100 | 72 | 0 | 16384 | 36766 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_skn[nan1_fast0]` | 102 | 68 | 0 | 16384 | 27532 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_skn_gm[nan1_fast0]` | 104 | 68 | 0 | 16384 | 35850 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_sk1[nan1_fast0]` | 75 | 80 | 0 | 16384 | 32238 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_sk1_gm[nan1_fast0]` | 72 | 80 | 0 | 16384 | 37236 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_skn[nan1_fast0]` | 76 | 52 | 0 | 16384 | 25892 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_skn_gm[nan1_fast0]` | 75 | 56 | 0 | 16384 | 31366 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_sk1[nan1_fast0]` | 83 | 84 | 0 | 16384 | 32958 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_sk1_gm[nan1_fast0]` | 80 | 84 | 0 | 16384 | 39402 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_skn[nan1_fast0]` | 84 | 56 | 0 | 16384 | 26592 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_skn_gm[nan1_fast0]` | 82 | 56 | 0 | 16384 | 33652 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_sk1[nan1_fast0]` | 99 | 88 | 0 | 16384 | 33800 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_sk1_gm[nan1_fast0]` | 100 | 88 | 0 | 16384 | 41388 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_skn[nan1_fast0]` | 100 | 64 | 0 | 16384 | 27522 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_skn_gm[nan1_fast0]` | 104 | 64 | 0 | 16384 | 35888 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1[nan1_fast0]` | 99 | 88 | 0 | 16384 | 33594 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_gm[nan1_fast0]` | 100 | 88 | 0 | 16384 | 41138 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_gm_lf[nan1_fast0]` | 100 | 88 | 0 | 16384 | 41134 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_lf[nan1_fast0]` | 98 | 88 | 0 | 16384 | 33594 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_skn[nan1_fast0]` | 100 | 64 | 0 | 16384 | 27388 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_skn_gm[nan1_fast0]` | 104 | 64 | 0 | 16384 | 35710 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_lf[nan0_fast1]` | 90 | 60 | 0 | 16384 | 9288 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_lf_gm[nan0_fast1]` | 90 | 64 | 0 | 16384 | 17652 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_rf[nan0_fast1]` | 92 | 60 | 0 | 16384 | 9310 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm128_nsg8_skn_rf_gm[nan0_fast1]` | 90 | 64 | 0 | 16384 | 17658 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_sk1[nan0_fast1]` | 56 | 48 | 0 | 16384 | 10654 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_sk1_gm[nan0_fast1]` | 56 | 48 | 0 | 16384 | 15630 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_skn[nan0_fast1]` | 56 | 48 | 0 | 16384 | 10532 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm16_skn_gm[nan0_fast1]` | 60 | 52 | 0 | 16384 | 16028 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_sk1[nan0_fast1]` | 66 | 52 | 0 | 16384 | 11392 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_sk1_gm[nan0_fast1]` | 64 | 52 | 0 | 16384 | 17798 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_skn[nan0_fast1]` | 69 | 52 | 0 | 16384 | 11252 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm32_skn_gm[nan0_fast1]` | 64 | 56 | 0 | 16384 | 18344 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_sk1[nan0_fast1]` | 90 | 56 | 0 | 16384 | 12256 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_sk1_gm[nan0_fast1]` | 90 | 56 | 0 | 16384 | 19802 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_skn[nan0_fast1]` | 92 | 60 | 0 | 16384 | 12138 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm48_skn_gm[nan0_fast1]` | 90 | 64 | 0 | 16384 | 20526 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1[nan0_fast1]` | 90 | 56 | 0 | 16384 | 12120 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_gm[nan0_fast1]` | 90 | 56 | 0 | 16384 | 19610 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_gm_lf[nan0_fast1]` | 90 | 56 | 0 | 16384 | 19602 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_sk1_lf[nan0_fast1]` | 88 | 56 | 0 | 16384 | 12100 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn[nan0_fast1]` | 92 | 60 | 0 | 16384 | 12004 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_dense_bm64_skn_gm[nan0_fast1]` | 90 | 64 | 0 | 16384 | 20348 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_b1[nan0_fast1]` | 38 | 28 | 0 | 0 | 2112 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_b4[nan0_fast1]` | 74 | 40 | 0 | 4096 | 4772 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n32_8sg_bn[nan0_fast1]` | 69 | 24 | 0 | 3072 | 3368 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_b1[nan0_fast1]` | 39 | 28 | 0 | 64 | 2240 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_b4[nan0_fast1]` | 52 | 32 | 0 | 256 | 4150 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_n4_4sg_bn[nan0_fast1]` | 72 | 32 | 0 | 192 | 3572 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_shared_w13_swiglu_aq[nan0_fast1]` | 92 | 52 | 0 | 6144 | 6262 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_aq_n32_8sg_b1[nan0_fast1]` | 55 | 32 | 0 | 128 | 3994 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_woa_aq_n32_8sg_bn[nan0_fast1]` | 69 | 40 | 0 | 3072 | 3660 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n32_8sg_b4[nan0_fast1]` | 52 | 44 | 0 | 4096 | 5396 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n32_8sg_b6[nan0_fast1]` | 54 | 48 | 0 | 6144 | 6390 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n4_4sg_b1[nan0_fast1]` | 40 | 40 | 0 | 0 | 3526 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_gemv_wqb_rope_n4_4sg_bn[nan0_fast1]` | 69 | 44 | 0 | 240 | 5304 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf[nan0_fast1]` | 90 | 60 | 0 | 16384 | 9236 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf_gm[nan0_fast1]` | 90 | 64 | 0 | 16384 | 17614 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_sk1[nan0_fast1]` | 56 | 64 | 0 | 16384 | 11264 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_sk1_gm[nan0_fast1]` | 56 | 68 | 0 | 16384 | 16224 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_skn[nan0_fast1]` | 56 | 48 | 0 | 16384 | 10474 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm16_skn_gm[nan0_fast1]` | 60 | 52 | 0 | 16384 | 15994 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_sk1[nan0_fast1]` | 67 | 68 | 0 | 16384 | 12000 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_sk1_gm[nan0_fast1]` | 64 | 68 | 0 | 16384 | 18408 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_skn[nan0_fast1]` | 69 | 52 | 0 | 16384 | 11200 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm32_skn_gm[nan0_fast1]` | 64 | 56 | 0 | 16384 | 18306 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_sk1[nan0_fast1]` | 88 | 72 | 0 | 16384 | 12802 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_sk1_gm[nan0_fast1]` | 88 | 72 | 0 | 16384 | 20350 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_skn[nan0_fast1]` | 92 | 60 | 0 | 16384 | 12086 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm48_skn_gm[nan0_fast1]` | 90 | 64 | 0 | 16384 | 20488 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_sk1[nan0_fast1]` | 88 | 72 | 0 | 16384 | 12640 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_sk1_gm[nan0_fast1]` | 88 | 72 | 0 | 16384 | 20148 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_skn[nan0_fast1]` | 92 | 60 | 0 | 16384 | 11952 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w13_swiglu_bm64_skn_gm[nan0_fast1]` | 90 | 64 | 0 | 16384 | 20310 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1[nan0_fast1]` | 88 | 56 | 0 | 16384 | 12516 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_gm[nan0_fast1]` | 86 | 56 | 0 | 16384 | 20036 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_lf[nan0_fast1]` | 86 | 56 | 0 | 16384 | 12500 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_shared_w2_combine_bm64_sk1_lf_gm[nan0_fast1]` | 86 | 56 | 0 | 16384 | 20028 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_sk1[nan0_fast1]` | 56 | 52 | 0 | 16384 | 13336 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_sk1_gm[nan0_fast1]` | 56 | 52 | 0 | 16384 | 18326 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_skn[nan0_fast1]` | 60 | 48 | 0 | 16384 | 11506 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm16_skn_gm[nan0_fast1]` | 60 | 48 | 0 | 16384 | 16984 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_sk1[nan0_fast1]` | 64 | 56 | 0 | 16384 | 14064 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_sk1_gm[nan0_fast1]` | 66 | 56 | 0 | 16384 | 20476 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_skn[nan0_fast1]` | 68 | 52 | 0 | 16384 | 12270 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm32_skn_gm[nan0_fast1]` | 68 | 52 | 0 | 16384 | 19334 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_sk1[nan0_fast1]` | 88 | 64 | 0 | 16384 | 14916 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_sk1_gm[nan0_fast1]` | 88 | 64 | 0 | 16384 | 22478 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_skn[nan0_fast1]` | 92 | 60 | 0 | 16384 | 13168 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm48_skn_gm[nan0_fast1]` | 92 | 60 | 0 | 16384 | 21562 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_sk1[nan0_fast1]` | 88 | 64 | 0 | 16384 | 14692 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_sk1_gm[nan0_fast1]` | 88 | 64 | 0 | 16384 | 22214 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_skn[nan0_fast1]` | 92 | 60 | 0 | 16384 | 12970 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_woa_bm64_skn_gm[nan0_fast1]` | 92 | 60 | 0 | 16384 | 21320 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_sk1[nan0_fast1]` | 56 | 72 | 0 | 16384 | 17698 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_sk1_gm[nan0_fast1]` | 56 | 72 | 0 | 16384 | 22728 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_skn[nan0_fast1]` | 56 | 44 | 0 | 16384 | 11378 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm16_skn_gm[nan0_fast1]` | 56 | 48 | 0 | 16384 | 16852 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_sk1[nan0_fast1]` | 66 | 76 | 0 | 16384 | 18412 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_sk1_gm[nan0_fast1]` | 66 | 76 | 0 | 16384 | 24882 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_skn[nan0_fast1]` | 68 | 48 | 0 | 16384 | 12076 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm32_skn_gm[nan0_fast1]` | 66 | 48 | 0 | 16384 | 19138 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_sk1[nan0_fast1]` | 90 | 80 | 0 | 16384 | 19210 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_sk1_gm[nan0_fast1]` | 90 | 80 | 0 | 16384 | 26816 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_skn[nan0_fast1]` | 92 | 56 | 0 | 16384 | 12970 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm48_skn_gm[nan0_fast1]` | 92 | 56 | 0 | 16384 | 21334 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1[nan0_fast1]` | 90 | 80 | 0 | 16384 | 19004 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_gm[nan0_fast1]` | 90 | 80 | 0 | 16384 | 26566 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_gm_lf[nan0_fast1]` | 90 | 80 | 0 | 16384 | 26562 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_sk1_lf[nan0_fast1]` | 90 | 80 | 0 | 16384 | 19022 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_skn[nan0_fast1]` | 92 | 56 | 0 | 16384 | 12836 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_wqb_rope_bm64_skn_gm[nan0_fast1]` | 92 | 56 | 0 | 16384 | 21148 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_sk1[e2_h0_nz0_r0]` | 108 | 64 | 0 | 16384 | 41656 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_sk1_gm[e2_h0_nz0_r0]` | 105 | 64 | 0 | 16384 | 47988 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_skn[e2_h0_nz0_r0]` | 102 | 68 | 0 | 16384 | 41582 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_skn_gm[e2_h0_nz0_r0]` | 99 | 68 | 0 | 16384 | 48546 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_sk1[e2_h0_nz0_r0]` | 124 | 72 | 0 | 16384 | 42550 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_sk1_gm[e2_h0_nz0_r0]` | 124 | 72 | 0 | 16384 | 49992 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_skn[e2_h0_nz0_r0]` | 118 | 76 | 0 | 16384 | 42512 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_skn_gm[e2_h0_nz0_r0]` | 120 | 76 | 0 | 16384 | 50796 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n32_8sg_b1[e2_h0_nz0_r0]` | 66 | 40 | 0 | 0 | 3526 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n32_8sg_b4[e2_h0_nz0_r0]` | 82 | 52 | 0 | 4096 | 6148 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n32_8sg_bn[e2_h0_nz0_r0]` | 79 | 44 | 0 | 3072 | 5086 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n4_4sg_b1[e2_h0_nz0_r0]` | 66 | 40 | 0 | 0 | 3470 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n4_4sg_bn[e2_h0_nz0_r0]` | 80 | 44 | 0 | 192 | 4990 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_shared_w13_swiglu_aq[e2_h0_nz0_r0]` | 95 | 64 | 0 | 6144 | 8470 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_woa_aq_n32_8sg_bn[e2_h0_nz0_r0]` | 64 | 52 | 0 | 3072 | 5060 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_woa_raw_b1[e2_h0_nz0_r0]` | 68 | 36 | 0 | 0 | 3172 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_wqb_rope_n4_4sg_b1[e2_h0_nz0_r0]` | 69 | 52 | 0 | 0 | 4836 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_wqb_rope_n4_4sg_bn[e2_h0_nz0_r0]` | 94 | 56 | 0 | 192 | 6598 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_sk1[e2_h0_nz0_r0]` | 104 | 72 | 0 | 16384 | 42390 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_sk1_gm[e2_h0_nz0_r0]` | 101 | 76 | 0 | 16384 | 48672 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_skn[e2_h0_nz0_r0]` | 100 | 68 | 0 | 16384 | 41624 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_skn_gm[e2_h0_nz0_r0]` | 97 | 72 | 0 | 16384 | 48562 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_sk1[e2_h0_nz0_r0]` | 120 | 76 | 0 | 16384 | 43282 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_sk1_gm[e2_h0_nz0_r0]` | 117 | 80 | 0 | 16384 | 50722 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_skn[e2_h0_nz0_r0]` | 116 | 76 | 0 | 16384 | 42602 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_skn_gm[e2_h0_nz0_r0]` | 113 | 80 | 0 | 16384 | 50864 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_sk1[e2_h0_nz0_r0]` | 97 | 48 | 0 | 16384 | 40714 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_sk1_gm[e2_h0_nz0_r0]` | 95 | 52 | 0 | 16384 | 46932 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_skn[e2_h0_nz0_r0]` | 100 | 48 | 0 | 16384 | 40008 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_skn_gm[e2_h0_nz0_r0]` | 98 | 52 | 0 | 16384 | 47036 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_sk1[e2_h0_nz0_r0]` | 113 | 48 | 0 | 16384 | 41650 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_sk1_gm[e2_h0_nz0_r0]` | 112 | 52 | 0 | 16384 | 49140 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_skn[e2_h0_nz0_r0]` | 116 | 56 | 0 | 16384 | 40956 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_skn_gm[e2_h0_nz0_r0]` | 113 | 56 | 0 | 16384 | 49164 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_sk1[e2_h0_nz0_r0]` | 98 | 76 | 0 | 16384 | 43130 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_sk1_gm[e2_h0_nz0_r0]` | 95 | 76 | 0 | 16384 | 49288 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_skn[e2_h0_nz0_r0]` | 94 | 64 | 0 | 16384 | 41226 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_skn_gm[e2_h0_nz0_r0]` | 91 | 64 | 0 | 16384 | 48160 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_sk1[e2_h0_nz0_r0]` | 114 | 84 | 0 | 16384 | 44094 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_sk1_gm[e2_h0_nz0_r0]` | 112 | 84 | 0 | 16384 | 51546 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_skn[e2_h0_nz0_r0]` | 110 | 72 | 0 | 16384 | 42170 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_skn_gm[e2_h0_nz0_r0]` | 112 | 72 | 0 | 16384 | 50484 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_sk1[e2_h1_nz1_r1]` | 110 | 64 | 0 | 16384 | 42836 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_sk1_gm[e2_h1_nz1_r1]` | 107 | 64 | 0 | 16384 | 49238 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_skn[e2_h1_nz1_r1]` | 104 | 68 | 0 | 16384 | 42868 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm32_skn_gm[e2_h1_nz1_r1]` | 101 | 68 | 0 | 16384 | 49916 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_sk1[e2_h1_nz1_r1]` | 126 | 72 | 0 | 16384 | 43910 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_sk1_gm[e2_h1_nz1_r1]` | 123 | 72 | 0 | 16384 | 51360 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_skn[e2_h1_nz1_r1]` | 120 | 76 | 0 | 16384 | 43860 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_dense_bm64_skn_gm[e2_h1_nz1_r1]` | 118 | 76 | 0 | 16384 | 52158 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n32_8sg_b1[e2_h1_nz1_r1]` | 53 | 40 | 0 | 0 | 3674 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n32_8sg_b4[e2_h1_nz1_r1]` | 81 | 52 | 0 | 4096 | 6288 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n32_8sg_bn[e2_h1_nz1_r1]` | 78 | 44 | 0 | 3072 | 5228 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n4_4sg_b1[e2_h1_nz1_r1]` | 53 | 40 | 0 | 0 | 3618 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_n4_4sg_bn[e2_h1_nz1_r1]` | 82 | 44 | 0 | 192 | 5132 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_shared_w13_swiglu_aq[e2_h1_nz1_r1]` | 95 | 64 | 0 | 6144 | 8852 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_woa_aq_n32_8sg_bn[e2_h1_nz1_r1]` | 66 | 52 | 0 | 3072 | 5346 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_woa_raw_b1[e2_h1_nz1_r1]` | 54 | 36 | 0 | 0 | 3274 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_wqb_rope_n4_4sg_b1[e2_h1_nz1_r1]` | 55 | 52 | 0 | 0 | 4932 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_gemv_wqb_rope_n4_4sg_bn[e2_h1_nz1_r1]` | 91 | 56 | 0 | 192 | 6894 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_sk1[e2_h1_nz1_r1]` | 104 | 76 | 0 | 16384 | 43886 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_sk1_gm[e2_h1_nz1_r1]` | 101 | 80 | 0 | 16384 | 49906 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_skn[e2_h1_nz1_r1]` | 100 | 72 | 0 | 16384 | 43056 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm32_skn_gm[e2_h1_nz1_r1]` | 97 | 76 | 0 | 16384 | 50090 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_sk1[e2_h1_nz1_r1]` | 120 | 80 | 0 | 16384 | 44814 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_sk1_gm[e2_h1_nz1_r1]` | 117 | 84 | 0 | 16384 | 52258 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_skn[e2_h1_nz1_r1]` | 116 | 80 | 0 | 16384 | 44030 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_shared_w13_swiglu_bm64_skn_gm[e2_h1_nz1_r1]` | 113 | 84 | 0 | 16384 | 52304 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_sk1[e2_h1_nz1_r1]` | 97 | 52 | 0 | 16384 | 41992 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_sk1_gm[e2_h1_nz1_r1]` | 95 | 52 | 0 | 16384 | 48294 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_skn[e2_h1_nz1_r1]` | 100 | 48 | 0 | 16384 | 41324 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm32_skn_gm[e2_h1_nz1_r1]` | 98 | 52 | 0 | 16384 | 48398 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_sk1[e2_h1_nz1_r1]` | 113 | 52 | 0 | 16384 | 42986 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_sk1_gm[e2_h1_nz1_r1]` | 116 | 52 | 0 | 16384 | 50464 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_skn[e2_h1_nz1_r1]` | 116 | 56 | 0 | 16384 | 42314 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_woa_bm64_skn_gm[e2_h1_nz1_r1]` | 113 | 60 | 0 | 16384 | 50526 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_sk1[e2_h1_nz1_r1]` | 98 | 80 | 0 | 16384 | 44302 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_sk1_gm[e2_h1_nz1_r1]` | 95 | 80 | 0 | 16384 | 50530 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_skn[e2_h1_nz1_r1]` | 94 | 64 | 0 | 16384 | 42484 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm32_skn_gm[e2_h1_nz1_r1]` | 91 | 68 | 0 | 16384 | 49336 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_sk1[e2_h1_nz1_r1]` | 114 | 84 | 0 | 16384 | 45424 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_sk1_gm[e2_h1_nz1_r1]` | 116 | 84 | 0 | 16384 | 52892 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_skn[e2_h1_nz1_r1]` | 110 | 72 | 0 | 16384 | 43548 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e2m3_wqb_rope_bm64_skn_gm[e2_h1_nz1_r1]` | 112 | 76 | 0 | 16384 | 51820 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_sk1[e3_u0_m1]` | 77 | 72 | 0 | 16384 | 48498 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_sk1_gm[e3_u0_m1]` | 74 | 72 | 0 | 16384 | 60180 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_skn[e3_u0_m1]` | 75 | 72 | 0 | 16384 | 48478 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_skn_gm[e3_u0_m1]` | 72 | 72 | 0 | 16384 | 60834 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_sk1[e3_u0_m1]` | 96 | 76 | 0 | 16384 | 49620 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_sk1_gm[e3_u0_m1]` | 96 | 76 | 0 | 16384 | 63290 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_skn[e3_u0_m1]` | 96 | 80 | 0 | 16384 | 49762 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_skn_gm[e3_u0_m1]` | 96 | 80 | 0 | 16384 | 64208 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_n4_4sg_bn[e3_u0_m1]` | 64 | 44 | 0 | 64 | 4538 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_shared_w13_swiglu[e3_u0_m1]` | 61 | 60 | 0 | 128 | 5160 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_woa_aq_bn[e3_u0_m1]` | 61 | 36 | 0 | 128 | 2726 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_wqb_rope_bn[e3_u0_m1]` | 65 | 48 | 0 | 64 | 4338 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_sk1[e3_u0_m1]` | 75 | 68 | 0 | 16384 | 212512 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_sk1_gm[e3_u0_m1]` | 73 | 72 | 0 | 16384 | 218032 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_skn[e3_u0_m1]` | 76 | 72 | 0 | 16384 | 211550 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_skn_gm[e3_u0_m1]` | 74 | 76 | 0 | 16384 | 217756 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_sk1[e3_u0_m1]` | 91 | 72 | 0 | 16384 | 215484 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_sk1_gm[e3_u0_m1]` | 89 | 76 | 0 | 16384 | 221284 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_skn[e3_u0_m1]` | 92 | 80 | 0 | 16384 | 215102 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_skn_gm[e3_u0_m1]` | 90 | 84 | 0 | 16384 | 221718 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_sk1[e3_u0_m1]` | 81 | 68 | 0 | 16384 | 212380 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_sk1_gm[e3_u0_m1]` | 78 | 68 | 0 | 16384 | 218870 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_skn[e3_u0_m1]` | 81 | 68 | 0 | 16384 | 212402 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_skn_gm[e3_u0_m1]` | 78 | 72 | 0 | 16384 | 219420 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_sk1[e3_u0_m1]` | 96 | 76 | 0 | 16384 | 214826 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_sk1_gm[e3_u0_m1]` | 93 | 76 | 0 | 16384 | 222296 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_skn[e3_u0_m1]` | 97 | 76 | 0 | 16384 | 215032 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_skn_gm[e3_u0_m1]` | 96 | 80 | 0 | 16384 | 223382 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_sk1[e3_u0_m1]` | 78 | 68 | 0 | 16384 | 213214 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_sk1_gm[e3_u0_m1]` | 75 | 72 | 0 | 16384 | 219554 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_skn[e3_u0_m1]` | 81 | 72 | 0 | 16384 | 212436 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_skn_gm[e3_u0_m1]` | 78 | 76 | 0 | 16384 | 219480 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_sk1[e3_u0_m1]` | 94 | 72 | 0 | 16384 | 216376 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_sk1_gm[e3_u0_m1]` | 92 | 76 | 0 | 16384 | 223878 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_skn[e3_u0_m1]` | 97 | 80 | 0 | 16384 | 215044 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_skn_gm[e3_u0_m1]` | 96 | 84 | 0 | 16384 | 223394 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_sk1[e3_u1_m2]` | 90 | 76 | 0 | 16384 | 35862 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_sk1_gm[e3_u1_m2]` | 85 | 76 | 0 | 16384 | 47472 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_skn[e3_u1_m2]` | 88 | 76 | 0 | 16384 | 35966 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_skn_gm[e3_u1_m2]` | 83 | 76 | 0 | 16384 | 48260 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_sk1[e3_u1_m2]` | 106 | 80 | 0 | 16384 | 37060 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_sk1_gm[e3_u1_m2]` | 101 | 80 | 0 | 16384 | 50652 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_skn[e3_u1_m2]` | 104 | 84 | 0 | 16384 | 37254 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_skn_gm[e3_u1_m2]` | 104 | 84 | 0 | 16384 | 51626 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_n4_4sg_bn[e3_u1_m2]` | 64 | 44 | 0 | 64 | 4546 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_shared_w13_swiglu[e3_u1_m2]` | 59 | 60 | 0 | 128 | 5160 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_woa_aq_bn[e3_u1_m2]` | 61 | 36 | 0 | 128 | 2726 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_wqb_rope_bn[e3_u1_m2]` | 65 | 48 | 0 | 64 | 4338 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_sk1[e3_u1_m2]` | 86 | 68 | 0 | 16384 | 221118 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_sk1_gm[e3_u1_m2]` | 84 | 72 | 0 | 16384 | 226414 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_skn[e3_u1_m2]` | 87 | 72 | 0 | 16384 | 220402 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_skn_gm[e3_u1_m2]` | 86 | 76 | 0 | 16384 | 226324 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_sk1[e3_u1_m2]` | 102 | 72 | 0 | 16384 | 223632 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_sk1_gm[e3_u1_m2]` | 100 | 76 | 0 | 16384 | 230058 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_skn[e3_u1_m2]` | 103 | 80 | 0 | 16384 | 223424 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_skn_gm[e3_u1_m2]` | 102 | 84 | 0 | 16384 | 230680 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_sk1[e3_u1_m2]` | 91 | 72 | 0 | 16384 | 220752 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_sk1_gm[e3_u1_m2]` | 88 | 72 | 0 | 16384 | 227268 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_skn[e3_u1_m2]` | 92 | 72 | 0 | 16384 | 220736 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_skn_gm[e3_u1_m2]` | 89 | 76 | 0 | 16384 | 227820 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_sk1[e3_u1_m2]` | 107 | 76 | 0 | 16384 | 223272 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_sk1_gm[e3_u1_m2]` | 104 | 76 | 0 | 16384 | 230718 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_skn[e3_u1_m2]` | 108 | 80 | 0 | 16384 | 223482 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_skn_gm[e3_u1_m2]` | 105 | 84 | 0 | 16384 | 231828 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_sk1[e3_u1_m2]` | 89 | 68 | 0 | 16384 | 221614 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_sk1_gm[e3_u1_m2]` | 86 | 72 | 0 | 16384 | 227948 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_skn[e3_u1_m2]` | 93 | 72 | 0 | 16384 | 220976 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_skn_gm[e3_u1_m2]` | 90 | 76 | 0 | 16384 | 228070 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_sk1[e3_u1_m2]` | 105 | 72 | 0 | 16384 | 224842 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_sk1_gm[e3_u1_m2]` | 102 | 76 | 0 | 16384 | 232320 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_skn[e3_u1_m2]` | 107 | 80 | 0 | 16384 | 223566 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_skn_gm[e3_u1_m2]` | 106 | 84 | 0 | 16384 | 231950 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_sk1[e3_u2_m3]` | 75 | 64 | 0 | 16384 | 26674 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_sk1_gm[e3_u2_m3]` | 73 | 64 | 0 | 16384 | 32026 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_skn[e3_u2_m3]` | 72 | 64 | 0 | 16384 | 26514 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm32_skn_gm[e3_u2_m3]` | 70 | 64 | 0 | 16384 | 32498 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_sk1[e3_u2_m3]` | 91 | 68 | 0 | 16384 | 27490 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_sk1_gm[e3_u2_m3]` | 89 | 68 | 0 | 16384 | 33692 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_skn[e3_u2_m3]` | 88 | 72 | 0 | 16384 | 27450 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_dense_bm64_skn_gm[e3_u2_m3]` | 86 | 72 | 0 | 16384 | 34514 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_n4_4sg_bn[e3_u2_m3]` | 59 | 40 | 0 | 64 | 2800 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_shared_w13_swiglu[e3_u2_m3]` | 60 | 56 | 0 | 128 | 5074 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_woa_aq_bn[e3_u2_m3]` | 61 | 36 | 0 | 128 | 2726 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_gemv_wqb_rope_bn[e3_u2_m3]` | 65 | 48 | 0 | 64 | 4338 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_sk1[e3_u2_m3]` | 83 | 68 | 0 | 16384 | 26900 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_sk1_gm[e3_u2_m3]` | 81 | 68 | 0 | 16384 | 32266 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_skn[e3_u2_m3]` | 84 | 60 | 0 | 16384 | 26214 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm32_skn_gm[e3_u2_m3]` | 82 | 68 | 0 | 16384 | 32292 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_sk1[e3_u2_m3]` | 99 | 72 | 0 | 16384 | 27736 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_sk1_gm[e3_u2_m3]` | 97 | 72 | 0 | 16384 | 34046 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_skn[e3_u2_m3]` | 100 | 68 | 0 | 16384 | 27104 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_rm_swiglu_bm64_skn_gm[e3_u2_m3]` | 98 | 76 | 0 | 16384 | 34264 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_sk1[e3_u2_m3]` | 80 | 60 | 0 | 16384 | 26958 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_sk1_gm[e3_u2_m3]` | 77 | 60 | 0 | 16384 | 33364 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_skn[e3_u2_m3]` | 81 | 60 | 0 | 16384 | 26966 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm32_skn_gm[e3_u2_m3]` | 78 | 64 | 0 | 16384 | 34054 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_sk1[e3_u2_m3]` | 96 | 64 | 0 | 16384 | 27978 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_sk1_gm[e3_u2_m3]` | 93 | 64 | 0 | 16384 | 35510 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_skn[e3_u2_m3]` | 97 | 68 | 0 | 16384 | 27986 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_dense_bm64_skn_gm[e3_u2_m3]` | 94 | 72 | 0 | 16384 | 36346 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_sk1[e3_u2_m3]` | 79 | 68 | 0 | 16384 | 27638 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_sk1_gm[e3_u2_m3]` | 76 | 68 | 0 | 16384 | 34064 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_skn[e3_u2_m3]` | 81 | 60 | 0 | 16384 | 26944 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm32_skn_gm[e3_u2_m3]` | 78 | 68 | 0 | 16384 | 34024 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_sk1[e3_u2_m3]` | 95 | 72 | 0 | 16384 | 28566 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_sk1_gm[e3_u2_m3]` | 92 | 72 | 0 | 16384 | 36078 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_skn[e3_u2_m3]` | 97 | 68 | 0 | 16384 | 27958 |  |
| `p4_dense_mxfp8_nax.metal` | `k_p4_e3m3_t64_swiglu_bm64_skn_gm[e3_u2_m3]` | 94 | 76 | 0 | 16384 | 36318 |  |
| `p4_wo_b_lora.metal` | `p4_wo_b_lora_a_small_bf16` | 17 | 20 | 0 | 32 | 1002 |  |
| `p4_wo_b_lora.metal` | `p4_wo_b_lora_a_tiled_bf16` | 47 | 16 | 0 | 4224 | 4170 |  |
| `p4_wo_b_lora.metal` | `p4_wo_b_lora_b_add_small_bf16` | 11 | 16 | 0 | 0 | 544 |  |
| `p4_wo_b_lora.metal` | `p4_wo_b_lora_b_add_tiled_bf16` | 30 | 16 | 0 | 6336 | 4122 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_eq_bin_fallback` | 49 | 52 | 0 | 12676 | 6716 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_gt_ovf_fallback` | 44 | 48 | 0 | 13720 | 17382 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_p1_sample_blocks` | 112 | 56 | 0 | 16384 | 13384 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_p1_sample_noblocks` | 108 | 52 | 0 | 16384 | 12042 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_p2_stream_blocks` | 112 | 80 | 0 | 16384 | 17998 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_p2_stream_noblocks` | 108 | 60 | 0 | 16384 | 15410 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_pass3_merge` | 22 | 40 | 0 | 15380 | 16430 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_write_ovf_args` | 8 | 16 | 0 | 0 | 288 |  |
| `p5_indexer_w0p1v2.metal` | `p5_bw1_zero_counters` | 2 | 8 | 0 | 0 | 98 |  |
| `p5_indexer_w0p1v2.metal` | `p5_d4_w0_1_b3_wpos_probe` | 64 | 52 | 0 | 8704 | 15314 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_multitg_m1` | 15 | 32 | 0 | 1028 | 3262 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_multitg_m1_csr` | 17 | 32 | 0 | 1028 | 2638 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_multitg_m2` | 25 | 32 | 0 | 1072 | 4524 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_multitg_m2_csr` | 29 | 32 | 0 | 1072 | 3554 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_multitg_m2_sc` | 31 | 32 | 0 | 1072 | 4676 |  |
| `p5_indexer_w0p1v2.metal` | `p5_fill_identity_blocks` | 12 | 20 | 0 | 0 | 936 |  |
| `p5_indexer_w0p1v2.metal` | `p5_index_select_rows_bf16_512` | 35 | 24 | 0 | 1224 | 4320 |  |
| `p5_indexer_w0p1v2.metal` | `p5_merge_topk_pair` | 27 | 24 | 0 | 15380 | 12668 |  |
| `p5_indexer_w0p1v2.metal` | `p5_pass3_hier_merge_3a` | 32 | 28 | 0 | 14360 | 8040 |  |
| `p5_indexer_w0p1v2.metal` | `p5_pass3_hier_merge_3b` | 23 | 28 | 0 | 9244 | 11482 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass1_tau` | 23 | 40 | 0 | 1032 | 5778 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_fp4_tgmem_blocks` | 88 | 96 | 0 | 5360 | 23818 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_fp4_tgmem_noblocks` | 83 | 80 | 0 | 5360 | 17878 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_fp4_tgmem_pad128_blocks` | 89 | 96 | 0 | 8624 | 24190 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_fp4_tgmem_pad128_noblocks` | 85 | 80 | 0 | 8624 | 18272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_ki8_blocks` | 126 | 100 | 0 | 12468 | 21220 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_ki8_noblocks` | 121 | 84 | 0 | 12468 | 19604 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass3_merge` | 22 | 32 | 0 | 13336 | 18218 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass3_merge_scores` | 22 | 36 | 0 | 15392 | 18150 |  |
| `p5_indexer_w0p1v2.metal` | `p5_short_ctx_select_sort_512` | 35 | 20 | 0 | 3272 | 5600 |  |
| `p5_indexer_w0p1v2.metal` | `p5_sort_chronological` | 16 | 16 | 0 | 8192 | 928 |  |
| `p5_indexer_w0p1v2.metal` | `p5_sort_chronological_sc` | 19 | 16 | 0 | 12288 | 1114 |  |
| `p5_indexer_w0p1v2.metal` | `p5_turbo2_build_hist_bmax` | 17 | 20 | 0 | 1024 | 1236 |  |
| `p5_indexer_w0p1v2.metal` | `p5_turbo2_postcand_soa128` | 32 | 52 | 0 | 16384 | 3978 |  |
| `p5_indexer_w0p1v2.metal` | `p5_turbo2_score_soa128` | 28 | 48 | 0 | 16384 | 3600 |  |
| `p5_indexer_w0p1v2.metal` | `p5_v3_verify_hq_dbuf32_k32` | 116 | 72 | 0 | 16384 | 11204 |  |
| `p5_indexer_w0p1v2.metal` | `p5_v3_verify_postcand_soa_4tg` | 100 | 64 | 0 | 16384 | 14998 |  |
| `p5_indexer_w0p1v2.metal` | `p5_v3_walkfirst_reg16k_scalar_noalloca` | 104 | 24 | 0 | 10320 | 18896 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_bf16_ordered_exact` | 3 | 12 | 0 | 0 | 172 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_fallback_score_fusehist` | 96 | 64 | 0 | 16384 | 11394 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_indexer_bq16` | 72 | 68 | 0 | 16384 | 12350 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_indexer_csr_atomic_hist_bq16` | 80 | 64 | 0 | 16384 | 12540 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_pass1_sample` | 112 | 68 | 0 | 16384 | 14924 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_pass1_tau` | 23 | 32 | 0 | 1032 | 4950 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_pass2_stream` | 118 | 92 | 0 | 16384 | 15768 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_pass3_merge_blocks` | 25 | 36 | 0 | 15388 | 12502 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_pass3_merge_keys` | 25 | 36 | 0 | 6172 | 12502 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_pathb_sample_tau` | 52 | 56 | 0 | 2056 | 16526 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_pathb_stream_bmp` | 63 | 84 | 0 | 8192 | 8052 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_postcand_nax` | 60 | 52 | 0 | 16384 | 10448 |  |
| `p5_indexer_w0p1v2.metal` | `p5_verify_prefix_grouped_kouter_headtiled_k32` | 53 | 68 | 0 | 8192 | 5884 |  |
| `p5_indexer_w0p1v2.metal` | `p5_write_ovf_indirect_args` | 17 | 24 | 0 | 0 | 484 |  |
| `p5_indexer_w0p1v2.metal` | `p5_zero_u32` | 2 | 8 | 0 | 0 | 98 | DEAD_STUB_TEXT=98B |
| `p5_indexer_w0p1v2.metal` | `rt2_p5_build_union_qmask_clustered_t1` | 33 | 56 | 0 | 16384 | 11058 |  |
| `p5_indexer_w0p1v2.metal` | `rt2_p5_index_select_rows_bf16_512_blkid_det` | 55 | 32 | 0 | 4296 | 10182 |  |
| `p5_indexer_w0p1v2.metal` | `rt2_p5_verify_postcand_4blk_skip_n16` | 80 | 60 | 0 | 8256 | 8210 |  |
| `p5_indexer_w0p1v2.metal` | `rt2_p5_verify_postcand_headtiled_union_n32` | 84 | 60 | 0 | 8256 | 10194 |  |
| `p5_indexer_w0p1v2.metal` | `v41_ci_validate_topk_asc` | 8 | 12 | 0 | 0 | 482 |  |
| `p5_indexer_w0p1v2.metal` | `v41_p5_dual_shift_v3_exact` | 100 | 104 | 0 | 12592 | 22782 |  |
| `p5_indexer_w0p1v2.metal` | `v41_p5_spec_diag_sample` | 8 | 20 | 0 | 0 | 1502 |  |
| `p5_indexer_w0p1v2.metal` | `v41_p5_tau_tile_pub_u32` | 4 | 16 | 0 | 0 | 220 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k16[db0_pg1_fh1_ms0_va0]` | 89 | 64 | 0 | 12800 | 10142 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k32[db0_pg1_fh1_ms0_va0]` | 120 | 64 | 0 | 8704 | 11782 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p1_bq32[db0_pg1_fh1_ms0_va0]` | 108 | 52 | 0 | 16384 | 12958 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_blocks[db0_pg1_fh1_ms0_va0]` | 124 | 92 | 0 | 16384 | 23154 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_noblocks[db0_pg1_fh1_ms0_va0]` | 124 | 76 | 0 | 16384 | 23272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_postcand_score_direct_nax[db0_pg1_fh1_ms0_va0]` | 124 | 52 | 0 | 14848 | 10642 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass1_sample[db0_pg1_fh1_ms0_va0]` | 113 | 64 | 0 | 16384 | 12884 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_blocks[db0_pg1_fh1_ms0_va0]` | 120 | 88 | 0 | 16384 | 16280 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_noblocks[db0_pg1_fh1_ms0_va0]` | 120 | 84 | 0 | 16384 | 17656 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k16[db1_pg1_fh1_ms0_va0]` | 89 | 68 | 0 | 12800 | 11372 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k32[db1_pg1_fh1_ms0_va0]` | 124 | 68 | 0 | 8704 | 13030 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p1_bq32[db1_pg1_fh1_ms0_va0]` | 112 | 60 | 0 | 16384 | 14348 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_blocks[db1_pg1_fh1_ms0_va0]` | 124 | 92 | 0 | 16384 | 23154 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_noblocks[db1_pg1_fh1_ms0_va0]` | 124 | 76 | 0 | 16384 | 23272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_postcand_score_direct_nax[db1_pg1_fh1_ms0_va0]` | 124 | 52 | 0 | 14848 | 10642 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass1_sample[db1_pg1_fh1_ms0_va0]` | 119 | 64 | 0 | 16384 | 14092 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_blocks[db1_pg1_fh1_ms0_va0]` | 120 | 88 | 0 | 16384 | 16280 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_noblocks[db1_pg1_fh1_ms0_va0]` | 120 | 84 | 0 | 16384 | 17656 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k16[db0_pg1_fh1_ms1_va0]` | 89 | 64 | 0 | 12800 | 10142 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k32[db0_pg1_fh1_ms1_va0]` | 120 | 64 | 0 | 8704 | 11782 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p1_bq32[db0_pg1_fh1_ms1_va0]` | 108 | 52 | 0 | 16384 | 12958 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_blocks[db0_pg1_fh1_ms1_va0]` | 124 | 92 | 0 | 16384 | 23154 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_noblocks[db0_pg1_fh1_ms1_va0]` | 124 | 76 | 0 | 16384 | 23272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_postcand_score_direct_nax[db0_pg1_fh1_ms1_va0]` | 124 | 60 | 0 | 14848 | 10908 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass1_sample[db0_pg1_fh1_ms1_va0]` | 116 | 56 | 0 | 16384 | 13670 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_blocks[db0_pg1_fh1_ms1_va0]` | 124 | 92 | 0 | 16384 | 17272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_noblocks[db0_pg1_fh1_ms1_va0]` | 125 | 88 | 0 | 16384 | 18778 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k16[db1_pg1_fh1_ms1_va0]` | 89 | 68 | 0 | 12800 | 11372 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k32[db1_pg1_fh1_ms1_va0]` | 124 | 68 | 0 | 8704 | 13030 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p1_bq32[db1_pg1_fh1_ms1_va0]` | 112 | 60 | 0 | 16384 | 14348 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_blocks[db1_pg1_fh1_ms1_va0]` | 124 | 92 | 0 | 16384 | 23154 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_noblocks[db1_pg1_fh1_ms1_va0]` | 124 | 76 | 0 | 16384 | 23272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_postcand_score_direct_nax[db1_pg1_fh1_ms1_va0]` | 124 | 60 | 0 | 14848 | 10908 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass1_sample[db1_pg1_fh1_ms1_va0]` | 120 | 60 | 0 | 16384 | 14996 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_blocks[db1_pg1_fh1_ms1_va0]` | 124 | 92 | 0 | 16384 | 17272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_noblocks[db1_pg1_fh1_ms1_va0]` | 125 | 88 | 0 | 16384 | 18778 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k16[db1_pg1_fh1_ms1_va1]` | 89 | 68 | 0 | 12800 | 11372 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_coalesced_nax_k32[db1_pg1_fh1_ms1_va1]` | 124 | 68 | 0 | 8704 | 13030 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p1_bq32[db1_pg1_fh1_ms1_va1]` | 112 | 60 | 0 | 16384 | 14348 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_blocks[db1_pg1_fh1_ms1_va1]` | 124 | 92 | 0 | 16384 | 23154 |  |
| `p5_indexer_w0p1v2.metal` | `p5_decode_shared_kv_p2_bq32_noblocks[db1_pg1_fh1_ms1_va1]` | 124 | 76 | 0 | 16384 | 23272 |  |
| `p5_indexer_w0p1v2.metal` | `p5_postcand_score_direct_nax[db1_pg1_fh1_ms1_va1]` | 124 | 60 | 0 | 14848 | 10908 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass1_sample[db1_pg1_fh1_ms1_va1]` | 120 | 60 | 0 | 16384 | 14996 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_blocks[db1_pg1_fh1_ms1_va1]` | 120 | 96 | 0 | 16384 | 16702 |  |
| `p5_indexer_w0p1v2.metal` | `p5_prefill_pass2_stream_noblocks[db1_pg1_fh1_ms1_va1]` | 120 | 92 | 0 | 16384 | 18224 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_direct_paged_bq1_bf16` | 124 | 72 | 0 | 11792 | 13948 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_direct_paged_bq1_epi_bf16` | 124 | 96 | 0 | 11792 | 36646 |  |
| `p6_csa2_w0p2v3.metal` | `p6_quilt_v3_bq4_h16_bk64_kfp4` | 93 | 52 | 0 | 15360 | 12410 |  |
| `p6_csa2_w0p2v3.metal` | `p6_unpack_kv_rows_bf16` | 28 | 20 | 0 | 0 | 1940 |  |
| `p6_csa2_w0p2v3.metal` | `p6_unpack_turbo_soa128_bf16` | 29 | 32 | 0 | 0 | 3980 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_1x8_nv64_short_bf16[pexp0]` | 82 | 48 | 0 | 6176 | 10836 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_1x8_nv64_short_epi_bf16[pexp0]` | 82 | 76 | 0 | 6176 | 37588 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_mode1_paged_bf16[pexp0]` | 120 | 68 | 0 | 11792 | 13628 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_mode1_paged_epi_bf16[pexp0]` | 120 | 88 | 0 | 11792 | 40438 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_bf16[pexp0]` | 124 | 56 | 0 | 10768 | 11624 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_epi_bf16[pexp0]` | 124 | 80 | 0 | 10768 | 38388 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_epi_qmxfp8[pexp0]` | 123 | 80 | 0 | 10768 | 37734 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_straddle_bf16[pexp0]` | 120 | 52 | 0 | 10768 | 10458 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_straddle_epi_bf16[pexp0]` | 120 | 80 | 0 | 10768 | 37192 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_straddle_epi_qmxfp8[pexp0]` | 123 | 80 | 0 | 10768 | 37866 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_short_bf16[pexp0]` | 124 | 60 | 0 | 10272 | 12512 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_short_epi_bf16[pexp0]` | 125 | 88 | 0 | 10272 | 39122 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_short_epi_qmxfp8[pexp0]` | 125 | 88 | 0 | 10272 | 39798 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_1x8_nv64_short_bf16[pexp1]` | 82 | 48 | 0 | 6176 | 10836 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_1x8_nv64_short_epi_bf16[pexp1]` | 82 | 76 | 0 | 6176 | 37588 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_mode1_paged_bf16[pexp1]` | 120 | 68 | 0 | 11792 | 13628 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_mode1_paged_epi_bf16[pexp1]` | 120 | 88 | 0 | 11792 | 40438 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_bf16[pexp1]` | 124 | 56 | 0 | 10768 | 11624 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_epi_bf16[pexp1]` | 124 | 80 | 0 | 10768 | 38388 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_epi_qmxfp8[pexp1]` | 123 | 80 | 0 | 10768 | 37734 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_straddle_bf16[pexp1]` | 120 | 52 | 0 | 10768 | 10458 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_straddle_epi_bf16[pexp1]` | 120 | 80 | 0 | 10768 | 37192 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_64h_packed_straddle_epi_qmxfp8[pexp1]` | 123 | 80 | 0 | 10768 | 37866 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_short_bf16[pexp1]` | 124 | 60 | 0 | 10272 | 12512 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_short_epi_bf16[pexp1]` | 125 | 88 | 0 | 10272 | 39122 |  |
| `p6_csa2_w0p2v3.metal` | `p6_csa2_w0p2v3_short_epi_qmxfp8[pexp1]` | 125 | 88 | 0 | 10272 | 39798 |  |
| `p7_head_embed_engram.metal` | `p7_embed_gather_huff8_u8len` | 15 | 20 | 0 | 0 | 4978 |  |
| `p7_head_embed_engram.metal` | `p7_embed_gather_sz12` | 20 | 28 | 0 | 0 | 7090 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gate_add` | 24 | 48 | 0 | 776 | 3528 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gate_add_256t_vec4` | 50 | 36 | 0 | 388 | 3512 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gate_add_256t_vec4_splitd` | 31 | 44 | 0 | 104 | 3396 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_designb_tans12_2s` | 23 | 20 | 0 | 0 | 3422 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_ecf4_bitpack` | 21 | 24 | 0 | 0 | 3422 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_ecf4_multislab` | 23 | 20 | 0 | 0 | 4076 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_ecf4_multislab_aq` | 74 | 28 | 0 | 0 | 24666 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_ecf8_opt` | 19 | 28 | 0 | 0 | 2814 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_fp6_e2m3_nz_multislab` | 21 | 16 | 0 | 0 | 6272 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_fp6_e2m3_nz_single` | 28 | 16 | 0 | 0 | 6106 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_tans12_2s_multislab` | 23 | 24 | 0 | 0 | 16694 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_tans12_2s_par_multislab` | 20 | 24 | 0 | 0 | 17060 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_tans12_2s_par_single` | 20 | 28 | 0 | 0 | 16486 |  |
| `p7_head_embed_engram.metal` | `p7_engram_gather_tans12_2s_single` | 23 | 28 | 0 | 0 | 16120 |  |
| `p7_head_embed_engram.metal` | `p7_engram_hist_commit_prefill` | 15 | 20 | 0 | 0 | 1200 |  |
| `p7_head_embed_engram.metal` | `p7_engram_ngram_hash_decode` | 32 | 32 | 0 | 0 | 2160 |  |
| `p7_head_embed_engram.metal` | `p7_engram_ngram_hash_prefill` | 26 | 40 | 0 | 0 | 3542 |  |
| `p7_head_embed_engram.metal` | `p7_engram_ngram_hash_verify_tree` | 27 | 44 | 0 | 0 | 4884 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm128_64_asym_8sg_dram` | 96 | 48 | 0 | 16384 | 5544 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm128_64_asym_8sg_fused` | 100 | 44 | 0 | 16384 | 24404 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm128_8sg_1iter_fused` | 84 | 44 | 0 | 16384 | 17090 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm128_8sg_2iter_dram` | 114 | 40 | 0 | 16384 | 5614 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm128_8sg_2iter_fused` | 116 | 48 | 0 | 16384 | 31686 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm64_8sg_mt1_fused` | 60 | 44 | 0 | 16384 | 9906 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm64_8sg_mt2_fused` | 84 | 44 | 0 | 16384 | 17090 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm64_8sg_mt3_fused` | 100 | 44 | 0 | 16384 | 24404 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_bm64_8sg_mt4_fused` | 116 | 48 | 0 | 16384 | 31686 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b1` | 56 | 16 | 0 | 0 | 1424 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b16` | 119 | 60 | 0 | 0 | 9902 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b2` | 74 | 16 | 0 | 0 | 1896 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b3` | 77 | 16 | 0 | 0 | 2330 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b4` | 87 | 20 | 0 | 0 | 2930 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b5` | 99 | 20 | 0 | 0 | 3408 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b6` | 99 | 24 | 0 | 0 | 3984 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_b8` | 101 | 32 | 0 | 0 | 5164 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_gemv_var` | 96 | 20 | 0 | 0 | 3474 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_nax_128x64_dram` | 76 | 44 | 0 | 16384 | 3720 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_nax_32x64_dram` | 52 | 36 | 0 | 16384 | 4152 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_g64_nax_64x64_dram` | 60 | 40 | 0 | 16384 | 3288 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm128_64_asym_8sg_dram` | 96 | 48 | 0 | 16384 | 6588 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm128_64_asym_8sg_fused` | 96 | 48 | 0 | 16384 | 24744 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm128_8sg_1iter_fused` | 80 | 44 | 0 | 16384 | 17344 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm128_8sg_2iter_dram` | 113 | 40 | 0 | 16384 | 6422 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm128_8sg_2iter_fused` | 112 | 48 | 0 | 16384 | 32088 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm64_8sg_mt1_fused` | 60 | 44 | 0 | 16384 | 10070 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm64_8sg_mt2_fused` | 80 | 44 | 0 | 16384 | 17344 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm64_8sg_mt3_fused` | 96 | 48 | 0 | 16384 | 24744 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_bm64_8sg_mt4_fused` | 112 | 48 | 0 | 16384 | 32088 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b1` | 51 | 16 | 0 | 0 | 1288 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b16` | 113 | 60 | 0 | 0 | 9988 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b2` | 70 | 16 | 0 | 0 | 1776 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b3` | 72 | 16 | 0 | 0 | 2236 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b4` | 82 | 20 | 0 | 0 | 2852 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b5` | 96 | 20 | 0 | 0 | 3300 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b6` | 98 | 24 | 0 | 0 | 3958 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_b8` | 98 | 32 | 0 | 0 | 5146 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_gemv_var` | 93 | 16 | 0 | 0 | 3266 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_nax_128x64_dram` | 72 | 44 | 0 | 16384 | 4334 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_nax_32x64_dram` | 49 | 36 | 0 | 16384 | 4702 |  |
| `p7_head_embed_engram.metal` | `p7_head_int8_row_nax_64x64_dram` | 56 | 40 | 0 | 16384 | 3574 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm128_64_asym_8sg_dram` | 96 | 48 | 0 | 16384 | 5644 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm128_64_asym_8sg_fused` | 100 | 48 | 0 | 16384 | 24510 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm128_8sg_1iter_fused` | 84 | 44 | 0 | 16384 | 17132 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm128_8sg_2iter_dram` | 114 | 40 | 0 | 16384 | 5718 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm128_8sg_2iter_fused` | 116 | 48 | 0 | 16384 | 31792 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm64_8sg_mt1_fused` | 60 | 44 | 0 | 16384 | 9944 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm64_8sg_mt2_fused` | 84 | 44 | 0 | 16384 | 17132 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm64_8sg_mt3_fused` | 100 | 48 | 0 | 16384 | 24510 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_bm64_8sg_mt4_fused` | 116 | 48 | 0 | 16384 | 31792 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b1` | 56 | 16 | 0 | 0 | 1424 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b16` | 119 | 60 | 0 | 0 | 9902 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b2` | 74 | 16 | 0 | 0 | 1896 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b3` | 77 | 16 | 0 | 0 | 2330 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b4` | 87 | 20 | 0 | 0 | 2930 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b5` | 99 | 20 | 0 | 0 | 3408 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b6` | 99 | 24 | 0 | 0 | 3984 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_b8` | 101 | 32 | 0 | 0 | 5164 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_gemv_var` | 96 | 20 | 0 | 0 | 3474 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_nax_128x64_dram` | 76 | 44 | 0 | 16384 | 3746 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_nax_32x64_dram` | 52 | 36 | 0 | 16384 | 4178 |  |
| `p7_head_embed_engram.metal` | `p7_head_q80_nax_64x64_dram` | 60 | 40 | 0 | 16384 | 3314 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_argmax_lse_final` | 14 | 28 | 0 | 96 | 1864 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_argmax_lse_h1_final` | 20 | 36 | 0 | 128 | 2186 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_32_asym_8sg_dram` | 96 | 56 | 0 | 16384 | 12674 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_64_asym_8sg_dram` | 104 | 56 | 0 | 16384 | 11256 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_64_asym_8sg_fused` | 104 | 56 | 0 | 16384 | 30068 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_64_asym_8sg_fused_h1` | 104 | 56 | 0 | 16384 | 30928 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_64_asym_8sg_fused_masked` | 104 | 56 | 0 | 16384 | 27730 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_8sg_1iter_fused` | 88 | 52 | 0 | 16384 | 22732 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_8sg_1iter_fused_h1` | 88 | 56 | 0 | 16384 | 23304 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_8sg_1iter_fused_masked` | 88 | 56 | 0 | 16384 | 21232 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_8sg_2iter_dram` | 120 | 48 | 0 | 16384 | 11358 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_8sg_2iter_fused` | 120 | 56 | 0 | 16384 | 37252 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_8sg_2iter_fused_h1` | 120 | 56 | 0 | 16384 | 38400 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm128_8sg_2iter_fused_masked` | 120 | 56 | 0 | 16384 | 34140 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_32_asym_8sg_dram` | 84 | 52 | 0 | 16384 | 11926 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_2iter_dram_bf16` | 126 | 44 | 0 | 16384 | 14128 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt1_fused` | 68 | 52 | 0 | 16384 | 15478 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt1_fused_h1` | 68 | 56 | 0 | 16384 | 15766 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt1_fused_masked` | 68 | 56 | 0 | 16384 | 14774 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt2_fused` | 88 | 52 | 0 | 16384 | 22732 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt2_fused_h1` | 88 | 56 | 0 | 16384 | 23304 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt2_fused_masked` | 88 | 56 | 0 | 16384 | 21232 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt3_fused` | 104 | 56 | 0 | 16384 | 30068 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt3_fused_h1` | 104 | 56 | 0 | 16384 | 30928 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt3_fused_masked` | 104 | 56 | 0 | 16384 | 27730 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt4_dram_bf16` | 120 | 48 | 0 | 16384 | 14000 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt4_fused` | 120 | 56 | 0 | 16384 | 37252 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt4_fused_h1` | 120 | 56 | 0 | 16384 | 38400 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_8sg_mt4_fused_masked` | 120 | 56 | 0 | 16384 | 34140 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_bm64_bn64_fused_topk` | 88 | 68 | 0 | 16384 | 15842 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_fused_topk_merge` | 21 | 32 | 0 | 2560 | 3314 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b1` | 62 | 24 | 0 | 0 | 5076 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b10_argmax_lse` | 104 | 52 | 0 | 320 | 6306 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b11_argmax_lse` | 107 | 52 | 0 | 352 | 6652 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b12_argmax_lse` | 107 | 56 | 0 | 384 | 7080 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b16` | 102 | 72 | 0 | 0 | 15520 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b1_argmax_lse` | 68 | 36 | 0 | 64 | 5412 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b2` | 71 | 24 | 0 | 0 | 5604 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b2_argmax_lse` | 75 | 40 | 0 | 128 | 6066 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b3` | 92 | 24 | 0 | 0 | 6088 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b3_argmax_lse` | 95 | 40 | 0 | 192 | 6572 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b4` | 91 | 32 | 0 | 0 | 7074 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b4_argmax_lse` | 97 | 44 | 0 | 256 | 7528 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b5` | 98 | 32 | 0 | 0 | 7678 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b5_argmax_lse` | 107 | 44 | 0 | 320 | 8124 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b6` | 100 | 36 | 0 | 0 | 8404 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b6_argmax_lse` | 105 | 44 | 0 | 384 | 8770 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b7_argmax_lse` | 107 | 48 | 0 | 448 | 9506 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b8` | 101 | 44 | 0 | 0 | 9818 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b8_argmax_lse` | 112 | 48 | 0 | 512 | 10166 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_b9_argmax_lse` | 98 | 48 | 0 | 288 | 6278 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_var` | 95 | 28 | 0 | 0 | 7982 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_gemv_var_dram_bf16` | 93 | 28 | 0 | 0 | 7938 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_nax_inline_128x64` | 76 | 56 | 0 | 16384 | 16378 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_nax_inline_32x64` | 60 | 48 | 0 | 16384 | 28904 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_nax_inline_64x64` | 60 | 52 | 0 | 16384 | 15946 |  |
| `p7_head_embed_engram.metal` | `p7_head_sz12_nax_inline_64x64_tail256` | 60 | 52 | 0 | 16384 | 15926 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bf16_i4b_bm16_bn128_g128` | 52 | 52 | 0 | 8192 | 17044 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bf16_i4b_bm16_bn128_g32` | 56 | 56 | 0 | 8192 | 16680 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bf16_i4b_bm16_bn128_g64` | 49 | 56 | 0 | 8192 | 16414 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm32_g128_mc1` | 52 | 60 | 0 | 8192 | 15148 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm32_g32_mc1` | 52 | 68 | 0 | 8192 | 14954 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm32_g64_mc1` | 52 | 64 | 0 | 8192 | 14674 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm64_g128_mc1` | 75 | 68 | 0 | 16384 | 18498 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm64_g128_mc2_seq` | 97 | 68 | 0 | 16384 | 35512 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm64_g128_mc3_seq` | 115 | 68 | 0 | 16384 | 52452 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm64_g32_mc1` | 80 | 68 | 0 | 16384 | 18366 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm64_g64_mc1` | 74 | 68 | 0 | 16384 | 18040 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm64_g64_mc2_seq` | 94 | 68 | 0 | 16384 | 34496 |  |
| `p7_head_embed_engram.metal` | `p7_t0_bm64_g64_mc3_seq` | 112 | 68 | 0 | 16384 | 51064 |  |
| `p7_head_embed_engram.metal` | `p7_t0_cand32_argmax` | 8 | 28 | 0 | 0 | 594 |  |
| `p7_head_embed_engram.metal` | `p7_t0_global_top32_merge` | 25 | 40 | 0 | 3436 | 4480 |  |
| `p7_head_embed_engram.metal` | `p7_t0_margin_fail_sz12_block_max` | 76 | 36 | 0 | 256 | 5750 |  |
| `p7_head_embed_engram.metal` | `p7_t0_margin_fail_sz12_row_reduce` | 12 | 24 | 0 | 64 | 1370 |  |
| `p7_head_embed_engram.metal` | `p7_t0_q4_gemv_b1_g128` | 30 | 32 | 0 | 256 | 17216 |  |
| `p7_head_embed_engram.metal` | `p7_t0_q4_gemv_b1_g32` | 28 | 32 | 0 | 256 | 15678 |  |
| `p7_head_embed_engram.metal` | `p7_t0_q4_gemv_b1_g64` | 28 | 32 | 0 | 256 | 16122 |  |
| `p7_head_embed_engram.metal` | `p7_t0_quant_act_i8_g128` | 21 | 28 | 0 | 16 | 1486 |  |
| `p7_head_embed_engram.metal` | `p7_t0_quant_act_i8_g32` | 19 | 28 | 0 | 0 | 1018 |  |
| `p7_head_embed_engram.metal` | `p7_t0_quant_act_i8_g64` | 20 | 28 | 0 | 16 | 1148 |  |
| `p7_head_embed_engram.metal` | `p7_t0_stage2_sz12_rescore32` | 35 | 28 | 0 | 0 | 3008 |  |
| `p7_head_embed_engram.metal` | `p7_t0_sum_act_fp16_g128` | 10 | 12 | 0 | 8 | 810 |  |
| `p7_head_embed_engram.metal` | `p7_t0_sum_act_fp16_g32` | 8 | 12 | 0 | 0 | 558 |  |
| `p7_head_embed_engram.metal` | `p7_t0_sum_act_fp16_g64` | 8 | 12 | 0 | 8 | 666 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_fp6_e2m3_nz` | 30 | 16 | 0 | 0 | 6432 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_fp6_e2m3_nz_slabs` | 30 | 16 | 0 | 0 | 6750 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_fp6_sc127` | 37 | 12 | 0 | 0 | 6032 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_fp6_sc127_slabs` | 37 | 16 | 0 | 0 | 6372 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_m5eng_pq` | 16 | 20 | 0 | 0 | 4156 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_m5eng_pq_slabs` | 18 | 20 | 0 | 0 | 4646 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_q4_g64` | 36 | 12 | 0 | 0 | 1728 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_q4_g64_slabs` | 35 | 12 | 0 | 0 | 2104 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_q5_g256` | 35 | 12 | 0 | 0 | 1726 |  |
| `p7_head_embed_engram.metal` | `p7_tb3_engram_gather_q5_g256_slabs` | 35 | 12 | 0 | 0 | 2068 |  |
| `p8_mhc_gate_w0p3v2.metal` | `k_pa1_slim_80bin_16k` | 88 | 68 | 0 | 16384 | 74232 |  |
| `p8_mhc_gate_w0p3v2.metal` | `k_pa1_slim_union_16k_20bin` | 98 | 68 | 0 | 16384 | 75162 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_csort_hist_32tg_u16` | 9 | 12 | 0 | 1536 | 350 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_csort_histogram` | 8 | 20 | 0 | 1536 | 516 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_csort_prefix_scan_and_tiles` | 17 | 20 | 0 | 64 | 1140 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_csort_scan_scatter_32tg_u16` | 45 | 36 | 0 | 1600 | 3058 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_csort_scatter` | 9 | 28 | 0 | 0 | 454 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_csort_zero_counts` | 2 | 8 | 0 | 0 | 124 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_ab_bf16_fused` | 17 | 64 | 0 | 3252 | 4046 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_batched_rm4` | 28 | 12 | 0 | 0 | 1818 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_batched_rm8` | 44 | 12 | 0 | 0 | 3016 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_logits_decode` | 24 | 12 | 0 | 0 | 626 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_logits_decode_b1` | 21 | 16 | 0 | 16 | 534 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_logits_sgmm` | 54 | 16 | 0 | 8704 | 3534 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_logits_sgmm_m16` | 51 | 16 | 0 | 4480 | 2114 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_nax` | 45 | 24 | 0 | 4096 | 3488 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_nax_bm16` | 41 | 28 | 0 | 2048 | 3470 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_sk1_bm16_bn16` | 84 | 12 | 0 | 1024 | 11592 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_sk1_bm16_bn4` | 37 | 12 | 0 | 1024 | 3234 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_bf16_sk1_bm16_bn8` | 52 | 12 | 0 | 1024 | 6008 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_f2b_a_plus_b_16row` | 65 | 68 | 0 | 4484 | 13728 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_f2b_a_plus_b_1row` | 25 | 68 | 0 | 104 | 5412 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_f2b_a_plus_b_32row` | 64 | 68 | 0 | 8708 | 15434 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode_b1` | 13 | 16 | 0 | 16 | 442 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode_b1_oz3` | 22 | 16 | 0 | 16 | 652 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_nax_m16_oz3` | 52 | 16 | 0 | 2048 | 2424 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_nax_oz3` | 67 | 44 | 0 | 6144 | 8734 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_sgmm` | 47 | 16 | 0 | 8704 | 3426 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_sgmm_m16` | 38 | 16 | 0 | 4480 | 1708 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_topk` | 17 | 56 | 0 | 3248 | 3700 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gateb_direct_m16_1sg_mtp_512` | 34 | 92 | 0 | 2176 | 10176 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gateb_direct_m16_1sg_target_512` | 66 | 92 | 0 | 4224 | 17108 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_1pass_a2a_80tg` | 62 | 84 | 0 | 9364 | 15266 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_1pass_a2b_160tg` | 62 | 84 | 0 | 4756 | 14594 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_b1_fn_gemv_96tg` | 14 | 12 | 0 | 16 | 476 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_b1_norm_1tg_1024` | 41 | 64 | 0 | 260 | 6374 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_b1_norm_20tg` | 28 | 52 | 0 | 64 | 2736 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_b1_reset_bar_ps` | 1 | 4 | 0 | 0 | 108 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_b1_sinkhorn_only` | 28 | 36 | 0 | 96 | 3494 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_d4p3_fn_gemm_batched` | 21 | 16 | 0 | 16 | 806 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_d4p3_norm_only_batched` | 74 | 68 | 0 | 68 | 14578 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_d4p3_sinkhorn_batched` | 29 | 40 | 0 | 96 | 3650 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_prefill_g64bf16` | 31 | 68 | 0 | 104 | 6424 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_prefill_nbins` | 30 | 68 | 0 | 104 | 5520 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_post_only` | 46 | 16 | 0 | 0 | 1502 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_compressor_r2` | 24 | 32 | 0 | 0 | 1548 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_emit_last_tokens` | 8 | 16 | 0 | 0 | 542 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_ngram_hash` | 27 | 32 | 0 | 0 | 2848 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_swa128_winring` | 59 | 40 | 0 | 16384 | 11116 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_swa128_winring_b` | 52 | 44 | 0 | 128 | 9864 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_update_engram_hist` | 14 | 20 | 0 | 0 | 1252 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_multiseq_write_winring` | 27 | 32 | 0 | 0 | 3986 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode[rmgate4]` | 16 | 12 | 0 | 0 | 544 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode_oz3[rmgate4]` | 26 | 16 | 0 | 0 | 1684 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode[rmgate8]` | 16 | 12 | 0 | 0 | 544 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode_oz3[rmgate8]` | 30 | 16 | 0 | 0 | 2884 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode[rmgate16]` | 16 | 12 | 0 | 0 | 544 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_gate_fp32_logits_decode_oz3[rmgate16]` | 38 | 16 | 0 | 0 | 5284 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec1_post0]` | 62 | 20 | 0 | 512 | 3016 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec1_post0]` | 105 | 20 | 0 | 512 | 4454 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec1_post1]` | 73 | 24 | 0 | 512 | 3458 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec1_post1]` | 106 | 28 | 0 | 512 | 4908 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec2_post0]` | 57 | 20 | 0 | 512 | 3086 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec2_post0]` | 105 | 20 | 0 | 512 | 4520 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec2_post1]` | 62 | 24 | 0 | 512 | 3524 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec2_post1]` | 106 | 28 | 0 | 512 | 4970 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec4_post0]` | 57 | 20 | 0 | 512 | 3114 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec4_post0]` | 105 | 20 | 0 | 512 | 4548 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec4_post1]` | 62 | 24 | 0 | 512 | 3552 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec4_post1]` | 106 | 28 | 0 | 512 | 4998 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec8_post0]` | 57 | 20 | 0 | 512 | 3114 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec8_post0]` | 105 | 20 | 0 | 512 | 4548 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec8_post1]` | 62 | 24 | 0 | 512 | 3552 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec8_post1]` | 106 | 28 | 0 | 512 | 4998 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec16_post0]` | 57 | 20 | 0 | 512 | 3114 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec16_post0]` | 105 | 20 | 0 | 512 | 4548 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1[bd32_rmdec16_post1]` | 62 | 24 | 0 | 512 | 3552 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_decode_b1_oz3[bd32_rmdec16_post1]` | 106 | 28 | 0 | 512 | 4998 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd512_rm64_post0]` | 60 | 24 | 0 | 12800 | 6806 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd512_rm64_post0]` | 122 | 24 | 0 | 8192 | 9548 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd512_rm64_post1]` | 82 | 36 | 0 | 15360 | 10422 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd512_rm64_post1]` | 121 | 32 | 0 | 10752 | 14138 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd256_rm64_post0]` | 60 | 24 | 0 | 12800 | 6814 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd256_rm64_post0]` | 122 | 24 | 0 | 8192 | 9558 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd256_rm64_post1]` | 82 | 36 | 0 | 15360 | 10430 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd256_rm64_post1]` | 119 | 32 | 0 | 10752 | 14146 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd256_rm32_post0]` | 56 | 24 | 0 | 12800 | 6690 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd256_rm32_post0]` | 117 | 24 | 0 | 8192 | 9400 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd256_rm32_post1]` | 76 | 36 | 0 | 15360 | 10282 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd256_rm32_post1]` | 112 | 32 | 0 | 10752 | 13980 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd128_rm32_post0]` | 56 | 24 | 0 | 12800 | 6690 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd128_rm32_post0]` | 117 | 24 | 0 | 8192 | 9400 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd128_rm32_post1]` | 76 | 36 | 0 | 15360 | 10282 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd128_rm32_post1]` | 112 | 32 | 0 | 10752 | 13980 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd32_rm32_post0]` | 52 | 24 | 0 | 12800 | 6586 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd32_rm32_post0]` | 115 | 24 | 0 | 8192 | 9112 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_nax_oz3[bd32_rm32_post1]` | 64 | 36 | 0 | 15360 | 10178 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k1_sgmm[bd32_rm32_post1]` | 114 | 32 | 0 | 10752 | 13808 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_decode_splitd[splits80_needx0]` | 32 | 64 | 0 | 104 | 5670 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_decode_splitd[splits80_needx1]` | 32 | 64 | 0 | 104 | 5692 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_decode_splitd[splits8_needx0]` | 31 | 64 | 0 | 104 | 5710 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_decode_splitd[splits8_needx1]` | 32 | 64 | 0 | 104 | 5728 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_decode_splitd[splits2_needx0]` | 32 | 64 | 0 | 104 | 5686 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_decode_splitd[splits2_needx1]` | 30 | 64 | 0 | 104 | 5706 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_prefill[bd256_needx0]` | 30 | 60 | 0 | 104 | 5570 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_prefill[bd256_needx1]` | 30 | 64 | 0 | 104 | 5594 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_prefill[bd512_needx0]` | 30 | 60 | 0 | 104 | 5570 |  |
| `p8_mhc_gate_w0p3v2.metal` | `p8_mhc_k2_prefill[bd512_needx1]` | 30 | 64 | 0 | 104 | 5594 |  |
| `p9_dspark_q4_mtp.metal` | `o56_p9x_finish` | 32 | 96 | 0 | 5476 | 19120 |  |
| `p9_dspark_q4_mtp.metal` | `o56_p9x_scan` | 63 | 44 | 0 | 4192 | 10184 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_argmax_lse_final` | 15 | 24 | 0 | 96 | 1090 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_g128_bm32_bn64_5acc` | 80 | 52 | 0 | 8192 | 7216 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_g128_bm64_bn32_3acc` | 96 | 48 | 0 | 8192 | 5472 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_g128_bm64_bn64_3acc` | 96 | 52 | 0 | 16384 | 5478 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_g128_gemv` | 56 | 40 | 0 | 16384 | 3916 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_g32_gemv` | 56 | 40 | 0 | 16384 | 3902 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_g64_gemv` | 56 | 40 | 0 | 16384 | 3902 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_shared_g128_bm64_bn64_3acc` | 96 | 52 | 0 | 16384 | 5700 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_shared_g32_bm64_bn64_3acc` | 96 | 52 | 0 | 16384 | 5706 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_int4b_shared_g64_bm64_bn64_3acc` | 96 | 52 | 0 | 16384 | 5686 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_mxfp4_g32_bm64_bn64_3acc` | 96 | 52 | 0 | 16384 | 5398 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_mxfp4_g32_gemv` | 57 | 36 | 0 | 16384 | 3102 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_mxfp4_g32_singlepass` | 100 | 44 | 0 | 16384 | 5024 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_q4_g32_bm64_bn64_3acc` | 96 | 52 | 0 | 16384 | 5490 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_q4_g32_gemv` | 55 | 36 | 0 | 16384 | 3246 |  |
| `p9_dspark_q4_mtp.metal` | `p9_draft_head_q4_g32_singlepass` | 96 | 40 | 0 | 16384 | 5086 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_advance_ctx_pos` | 4 | 12 | 0 | 0 | 194 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_append_context` | 25 | 48 | 0 | 16 | 3672 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_attn_mid_norm_rope_quant` | 25 | 48 | 0 | 32 | 3814 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_confidence_head` | 9 | 24 | 0 | 32 | 716 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_mxfp8_bm32_sk1_ind` | 68 | 52 | 0 | 16384 | 15924 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_mxfp8_bm32_skn_ind` | 68 | 56 | 0 | 16384 | 16870 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_mxfp8_bm64_sk1_ind` | 92 | 60 | 0 | 16384 | 17696 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_mxfp8_bm64_skn_ind` | 96 | 64 | 0 | 16384 | 18816 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_mxfp8_splitk_reduce_ind` | 11 | 12 | 0 | 0 | 492 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_sliding_window_attn_nax` | 80 | 64 | 0 | 14336 | 11970 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_sliding_window_attn_sk4` | 72 | 56 | 0 | 0 | 3848 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_sliding_window_attn_sk4_reduce` | 47 | 48 | 0 | 0 | 3866 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_swa_5x_bm16_nax` | 96 | 60 | 0 | 14336 | 11990 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_verify_reject_sample` | 44 | 92 | 0 | 340 | 13650 |  |
| `p9_dspark_q4_mtp.metal` | `p9_dspark_verify_reject_sample_sparse` | 44 | 72 | 0 | 256 | 9398 |  |
| `p9_dspark_q4_mtp.metal` | `p9_f32_to_f16_clamped` | 3 | 12 | 0 | 0 | 150 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_logits_row` | 38 | 76 | 0 | 4308 | 25546 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_logits_row_f16` | 34 | 68 | 0 | 4304 | 11704 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_logits_row_masked` | 38 | 72 | 0 | 4308 | 25424 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_v2_tier0_blockmax` | 30 | 104 | 0 | 14488 | 13564 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_v2_tier1_merge_sample` | 30 | 88 | 0 | 3024 | 6750 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_v2_tier1_splitv_topk` | 33 | 36 | 0 | 10384 | 12656 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_v2_tier2_bstar_verify` | 30 | 56 | 0 | 96 | 9768 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_v2_tier2_final_apply` | 40 | 84 | 0 | 196 | 4530 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_v2_tier2_pass1_stats` | 26 | 52 | 0 | 136 | 8090 |  |
| `p9_dspark_q4_mtp.metal` | `p9_filter_v2_tier2_radix_select` | 43 | 64 | 0 | 12324 | 17402 |  |
| `p9_dspark_q4_mtp.metal` | `p9_markov_q8_persistent_chain_160tg` | 72 | 60 | 0 | 16384 | 11088 |  |
| `p9_dspark_q4_mtp.metal` | `p9_markov_q8_persistent_chain_b12_160tg` | 81 | 56 | 0 | 3200 | 16536 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk8_argmax_lse_final` | 15 | 28 | 0 | 96 | 1052 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk8_gather_embed` | 9 | 20 | 0 | 0 | 710 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk8_stoch_final` | 18 | 36 | 0 | 160 | 1374 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_gemv_b12_fused` | 60 | 32 | 0 | 3072 | 12468 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_gemv_b12_stoch` | 60 | 68 | 0 | 3072 | 14562 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_nax_32x128_8sg_16k_fused` | 52 | 36 | 0 | 16384 | 3258 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_nax_32x128_8sg_16k_stoch` | 52 | 76 | 0 | 16384 | 4926 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_nax_32x128_8sg_factored_fused` | 88 | 32 | 0 | 16384 | 8464 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_nax_32x128_8sg_factored_stoch` | 91 | 68 | 0 | 16384 | 14728 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_streamk_bk32_160tg` | 52 | 44 | 0 | 16384 | 4810 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mk_q8_streamk_fixup` | 32 | 36 | 0 | 0 | 4620 |  |
| `p9_dspark_q4_mtp.metal` | `p9_mtp_q3_g64_gemv` | 31 | 28 | 0 | 0 | 1388 |  |
| `p9_dspark_q4_mtp.metal` | `p9_philox4x32_10_sample_u01` | 11 | 32 | 0 | 0 | 1600 |  |
| `p9_dspark_q4_mtp.metal` | `p9_radik_topp_finish` | 40 | 84 | 0 | 4320 | 22824 |  |
| `p9_dspark_q4_mtp.metal` | `p9_radik_topp_select` | 46 | 64 | 0 | 5332 | 9946 |  |
| `p9_dspark_q4_mtp.metal` | `p9_row_lse_df64` | 27 | 44 | 0 | 128 | 7032 |  |
| `p9_dspark_q4_mtp.metal` | `p9_tg_k25_finish` | 32 | 92 | 0 | 5476 | 18512 |  |
| `p9_dspark_q4_mtp.metal` | `p9_tg_k25_scan` | 26 | 40 | 0 | 2376 | 3366 |  |
| `p9_dspark_q4_mtp.metal` | `p9_tier1_dfa_advance_state` | 11 | 28 | 0 | 0 | 840 |  |
| `p9_dspark_q4_mtp.metal` | `p9_tier1_dfa_fill_bitmask` | 9 | 20 | 0 | 0 | 778 |  |
| `p9_dspark_q4_mtp.metal` | `p9_treespark_hsd_verify_commit` | 66 | 96 | 0 | 2092 | 36972 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_filter_logits_row_fast` | 40 | 84 | 0 | 8528 | 17032 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_option_d1_sz12_topk_s1` | 72 | 60 | 0 | 16384 | 9964 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_wave33e_s1_bf16` | 29 | 32 | 0 | 4192 | 6784 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_wave33e_s1_bf16_bias` | 29 | 32 | 0 | 4192 | 6802 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_wave33e_s1_bf16_bitonic1k` | 30 | 32 | 0 | 8288 | 8492 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_wave33e_s1_f32` | 29 | 32 | 0 | 4192 | 6776 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_wave33e_s1_f32_bitonic1k` | 30 | 28 | 0 | 8288 | 8480 |  |
| `p9_dspark_q4_mtp.metal` | `p9_up5_wave33e_s2` | 27 | 44 | 0 | 4108 | 5954 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dense_aff8_g64` | 64 | 44 | 0 | 16384 | 20232 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dense_aff8_g64_gemv` | 23 | 24 | 0 | 32 | 1072 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_abi_smoke` | 13 | 4 | 0 | 0 | 202 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_acorr_bm16_v2_ds32` | 54 | 68 | 0 | 7264 | 6068 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_acorr_bm16_v2_ds64` | 53 | 72 | 0 | 11360 | 6684 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_block_attn_bm16_v2_ds32` | 43 | 52 | 0 | 7136 | 3736 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_block_attn_bm16_v2_ds64` | 46 | 56 | 0 | 11232 | 4226 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_block_attn_bm32_v2` | 46 | 56 | 0 | 13472 | 4226 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_block_gate_tanh` | 14 | 16 | 0 | 32 | 706 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_dblast_k4_online_lse` | 23 | 32 | 0 | 96 | 3440 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_post_head_c3star_lc` | 11 | 24 | 0 | 0 | 944 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_rmsnorm_bf16` | 17 | 24 | 0 | 32 | 1028 |  |
| `p9_up5_dfly2_q4_draft.metal` | `p9_up5_dfly2_save_anc_and_fuse_bf16` | 26 | 36 | 0 | 64 | 2162 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v0_i8_i8_bk64_nsg8` | 44 | 36 | 0 | 8192 | 2398 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v2_base_tgbf16_b2` | 80 | 48 | 0 | 16384 | 6098 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v5_g32_ue8m0_nsg4` | 95 | 48 | 0 | 16384 | 4902 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v6a_g64_bf16_bk64_nsg8` | 82 | 44 | 0 | 16384 | 4446 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v6b_g64_bf16_bk32_tga_nsg8` | 94 | 44 | 0 | 16384 | 4964 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v6c_g64_bf16_mreuse2_bm128_nsg8` | 126 | 52 | 16 | 16384 | 6666 | STACK_SPILL=16B |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v6d_g64_fp16_bk64_nsg8` | 82 | 44 | 0 | 16384 | 4374 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v7_g128_bf16_bk64_nsg8` | 98 | 44 | 0 | 16384 | 5218 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v9_stage_a_g32_ue8m0` | 9 | 20 | 0 | 0 | 518 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v9_stage_a_g64_bf16` | 9 | 16 | 0 | 0 | 600 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_h1_v9_stage_a_g64_fp16` | 9 | 16 | 0 | 0 | 600 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_p4_bf16_unrolled_bk64` | 26 | 12 | 0 | 8192 | 1644 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_p4_otf_e4m3_i8_1dg64_hwrint_bk64` | 26 | 16 | 0 | 4096 | 4174 |  |
| `omlx/native/deepseek_v41_metal41/probes/p3_int8_nax_bench_v2.metal` | `k_p4_otf_e4m3_i8_1dg64_lut_bk64` | 83 | 12 | 0 | 4096 | 2188 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up3_h4/w0_h4_slc_sweep.metal` | `slc_read_sweep` | 11 | 20 | 0 | 32 | 454 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up3_h4/w0_h4_slc_sweep.metal` | `stamp_lines` | 19 | 12 | 0 | 0 | 478 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up3_h4/w0_h4_slc_sweep.metal` | `uma_p3_bw_kernel` | 12 | 32 | 0 | 32 | 560 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_cold_slc_flush` | 6 | 12 | 0 | 0 | 252 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_decode_attn_full_pv` | 56 | 40 | 0 | 19840 | 8738 | TGMEM_GT_16K=19840B |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_e_uniq_hist` | 9 | 16 | 0 | 1568 | 616 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_moe_p3_bm16_bk32` | 40 | 28 | 0 | 4096 | 2842 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_moe_p3_bm16_bk64` | 44 | 28 | 0 | 8192 | 2910 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_moe_p3_mr4` | 17 | 16 | 0 | 0 | 908 |  |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_null_kernel` | 1 | 8 | 0 | 0 | 102 | DEAD_STUB_TEXT=102B |
| `omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal` | `w0_up4_d2_v3_prefill_gemm_nax` | 68 | 36 | 0 | 4096 | 4372 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `deepseek_v41_packed_attention_bfloat16_bk64_dc32_h64_d512_wm8` | 126 | 76 | 432 | 10496 | 111198 | STACK_SPILL=432B |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `deepseek_v41_packed_attention_bfloat16_bk64_dc32_h64_d512_wm8_directq` | 126 | 76 | 416 | 5376 | 108842 | STACK_SPILL=416B |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `deepseek_v41_packed_attention_bfloat16_bk64_dc32_h64_d512_wm8_directq_unpacked` | 126 | 72 | 384 | 5376 | 87796 | STACK_SPILL=384B |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `deepseek_v41_prefill_unpack_kv` | 14 | 40 | 0 | 0 | 1976 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `deepseek_v4_sparse_attention_bfloat16_bk256_dc32_h64_d512_wm8` | 126 | 68 | 704 | 26624 | 178486 | STACK_SPILL=704B TGMEM_GT_16K=26624B |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `deepseek_v4_sparse_attention_float16_bk256_dc32_h64_d512_wm8` | 126 | 68 | 1760 | 26624 | 183810 | STACK_SPILL=1760B TGMEM_GT_16K=26624B |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_apply_b1` | 26 | 28 | 0 | 4096 | 1506 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_apply_b2` | 26 | 28 | 0 | 8192 | 1540 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_apply_b4` | 26 | 28 | 0 | 16384 | 1540 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_copy_b1` | 12 | 20 | 0 | 0 | 398 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_copy_b2` | 12 | 20 | 0 | 0 | 414 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_copy_b4` | 12 | 20 | 0 | 0 | 414 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_halo_b1` | 14 | 28 | 0 | 0 | 862 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_halo_b2` | 14 | 28 | 0 | 0 | 878 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `kv_roll_halo_b4` | 14 | 28 | 0 | 0 | 878 |  |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_bfloat16_ntfalse` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_bfloat16_nttrue` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_float16_ntfalse` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_float16_nttrue` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_float32_nttrue` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_accum_bfloat16_float32` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_accum_float16_float32` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_ntfalse_MN_naligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_ntfalse_MN_naligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_ntfalse_MN_taligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_ntfalse_MN_taligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_nttrue_MN_naligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_nttrue_MN_naligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_nttrue_MN_taligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_bfloat16_nttrue_MN_taligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_ntfalse_MN_naligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_ntfalse_MN_naligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_ntfalse_MN_taligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_ntfalse_MN_taligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_nttrue_MN_naligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_nttrue_MN_naligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_nttrue_MN_taligned_K_naligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_gemm_splitk_float16_nttrue_MN_taligned_K_taligned` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_ring_scores_bfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_ring_scores_float16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_ring_values_bfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_dspark_ring_values_float16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_bfloat16_bq16_bk16_bd256_wm2_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_bfloat16_bq16_bk8_bd256_wm2_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_bfloat16_bq32_bk16_bd256_wm4_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_bfloat16_bq32_bk8_bd256_wm4_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_float16_bq16_bk16_bd256_wm2_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_float16_bq16_bk8_bd256_wm2_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_float16_bq32_bk16_bd256_wm4_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_glm_exact_attention_float16_bq32_bk8_bd256_wm4_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_bfloat16_bq16_bk16_bd256_wm2_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_bfloat16_bq16_bk8_bd256_wm2_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_bfloat16_bq32_bk16_bd256_wm4_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_bfloat16_bq32_bk8_bd256_wm4_wn1_maskbfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_float16_bq16_bk16_bd256_wm2_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_float16_bq16_bk8_bd256_wm2_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_float16_bq32_bk16_bd256_wm4_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_attention_float16_bq32_bk8_bd256_wm4_wn1_maskfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_chunk_reduce_bfloat16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_qwen35_fa256_chunk_reduce_float16` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_bfloat16_t_128_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_bfloat16_t_192_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_bfloat16_t_256_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_bfloat16_t_64_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_bfloat16_t_96_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float16_t_128_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float16_t_192_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float16_t_256_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float16_t_64_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float16_t_96_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float_128_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float_192_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float_256_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float_64_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_1_float_96_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_bfloat16_t_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_bfloat16_t_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_bfloat16_t_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_bfloat16_t_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float16_t_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float16_t_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float16_t_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float16_t_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_2pass_2_float_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_bfloat16_t_128_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_bfloat16_t_192_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_bfloat16_t_256_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_bfloat16_t_64_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_bfloat16_t_96_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float16_t_128_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float16_t_192_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float16_t_256_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float16_t_64_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float16_t_96_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float_128_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float_192_128` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float_256_256` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float_64_64` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `omlx_sdpa_decode_float_96_96` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk128_dc32_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk128_dc32_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk128_dc64_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk128_dc64_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk256_dc32_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk256_dc32_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk64_dc64_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_bfloat16_bk64_dc64_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk128_dc32_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk128_dc32_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk128_dc64_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk128_dc64_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk256_dc32_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk256_dc32_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk64_dc64_gqa12_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `qwen4_qsa_sparse_gqa_float16_bk64_dc64_gqa8_hp16_d256_wm2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_bfloat16_bk128_dc16_h32_d512_pe0_wm4` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_bfloat16_bk128_dc16_h32_d512_pe64_wm4` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_bfloat16_bk128_dc16_h64_d512_pe0_wm8` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_bfloat16_bk128_dc16_h64_d512_pe64_wm8` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_float16_bk128_dc16_h32_d512_pe0_wm4` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_float16_bk128_dc16_h32_d512_pe64_wm4` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_float16_bk128_dc16_h64_d512_pe0_wm8` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/attention/omlx_attention_kernels.metallib` | `steel_sparse_mla_float16_bk128_dc16_h64_d512_pe64_wm8` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmm_t5_bfloat16_t_gs_128` | 50 | 28 | 0 | 16896 | 4084 | TGMEM_GT_16K=16896B |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmm_t5_bfloat16_t_gs_64` | 50 | 28 | 0 | 8704 | 3650 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmm_t5_float16_t_gs_128` | 50 | 28 | 0 | 16896 | 4054 | TGMEM_GT_16K=16896B |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmm_t5_float16_t_gs_64` | 50 | 28 | 0 | 8704 | 3620 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmm_t5_float_gs_128` | -1 | -1 | -1 | -1 | -1 | lower_err: addComputePipeline: Threadgroup memory size (33792) exceeds the maximum threadgroup memory allowed (32768) |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmm_t5_float_gs_64` | 49 | 28 | 0 | 17408 | 2994 | TGMEM_GT_16K=17408B |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_fast_t5_bfloat16_t_gs_128` | 85 | 24 | 0 | 1024 | 20302 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_fast_t5_bfloat16_t_gs_64` | 77 | 24 | 0 | 1024 | 10646 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_fast_t5_float16_t_gs_128` | 79 | 24 | 0 | 1024 | 20164 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_fast_t5_float16_t_gs_64` | 77 | 24 | 0 | 1024 | 10534 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_fast_t5_float_gs_128` | 99 | 24 | 0 | 1024 | 20452 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_fast_t5_float_gs_64` | 98 | 24 | 0 | 1024 | 10528 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_128_nv_2_kl_8` | 36 | 28 | 0 | 0 | 1418 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_128_nv_3_kl_8` | 42 | 28 | 0 | 0 | 1662 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_128_nv_4_kl_8` | 48 | 28 | 0 | 0 | 1912 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_128_nv_5_kl_8` | 54 | 28 | 0 | 0 | 2156 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_64_nv_2_kl_8` | 52 | 28 | 0 | 0 | 2212 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_64_nv_3_kl_8` | 49 | 28 | 0 | 0 | 2184 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_64_nv_4_kl_8` | 60 | 28 | 0 | 0 | 2500 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_bfloat16_t_gs_64_nv_5_kl_8` | 54 | 28 | 0 | 0 | 2244 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_2_kl_4_batch23_lut` | 36 | 28 | 0 | 1024 | 1416 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_2_kl_8` | 36 | 28 | 0 | 0 | 1320 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_2_kl_8_batch23_lut` | 36 | 28 | 0 | 1024 | 1432 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_3_kl_4_batch23_lut` | 42 | 28 | 0 | 1024 | 1618 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_3_kl_8` | 42 | 28 | 0 | 0 | 1536 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_3_kl_8_batch23_lut` | 42 | 28 | 0 | 1024 | 1648 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_4_kl_4_batch4_lut` | 48 | 28 | 0 | 1024 | 1820 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_4_kl_8` | 48 | 28 | 0 | 0 | 1752 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_4_kl_8_batch4_lut` | 48 | 28 | 0 | 1024 | 1864 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_128_nv_5_kl_8` | 54 | 28 | 0 | 0 | 1960 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_64_nv_2_kl_8` | 52 | 28 | 0 | 0 | 1992 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_64_nv_3_kl_8` | 49 | 28 | 0 | 0 | 1964 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_64_nv_4_kl_8` | 60 | 28 | 0 | 0 | 2230 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float16_t_gs_64_nv_5_kl_8` | 54 | 28 | 0 | 0 | 2018 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_128_nv_2_kl_8` | 42 | 28 | 0 | 0 | 1324 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_128_nv_3_kl_8` | 48 | 28 | 0 | 0 | 1534 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_128_nv_4_kl_8` | 58 | 28 | 0 | 0 | 1754 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_128_nv_5_kl_8` | 69 | 28 | 0 | 0 | 1970 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_64_nv_2_kl_8` | 50 | 28 | 0 | 0 | 1700 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_64_nv_3_kl_8` | 48 | 28 | 0 | 0 | 1580 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_64_nv_4_kl_8` | 58 | 28 | 0 | 0 | 1806 |  |
| `omlx/custom_kernels/lowbit/omlx_lowbit_kernels.metallib` | `affine_qmv_wide_t5_float_gs_64_nv_5_kl_8` | 66 | 28 | 0 | 0 | 2036 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k128_m0` | 25 | 28 | 0 | 0 | 2592 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k128_m0_s` | 26 | 32 | 0 | 0 | 3058 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k128_m2` | 31 | 28 | 0 | 0 | 2624 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k128_m2_s` | 30 | 36 | 0 | 0 | 3080 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k128_m3` | 12 | 16 | 0 | 0 | 1176 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k256_m0` | 27 | 24 | 0 | 1024 | 2758 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k256_m0_s` | 26 | 32 | 0 | 1024 | 3218 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k256_m2` | 30 | 28 | 0 | 1024 | 2778 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k256_m2_s` | 30 | 36 | 0 | 1024 | 3224 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_bfloat16_t_k256_m3` | 12 | 16 | 0 | 1024 | 1338 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k128_m0` | 25 | 28 | 0 | 0 | 2548 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k128_m0_s` | 26 | 36 | 0 | 0 | 3016 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k128_m2` | 26 | 28 | 0 | 0 | 2608 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k128_m2_s` | 27 | 36 | 0 | 0 | 3080 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k128_m3` | 12 | 16 | 0 | 0 | 1160 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k256_m0` | 27 | 28 | 0 | 1024 | 2714 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k256_m0_s` | 26 | 32 | 0 | 1024 | 3176 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k256_m2` | 28 | 28 | 0 | 1024 | 2774 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k256_m2_s` | 28 | 36 | 0 | 1024 | 3234 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_act_float16_t_k256_m3` | 12 | 16 | 0 | 1024 | 1322 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b2_s0` | 60 | 32 | 0 | 0 | 6060 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b2_s0_pair` | 59 | 36 | 0 | 0 | 6038 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b2_s1` | 60 | 32 | 0 | 0 | 5996 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b2_s1_pair` | 59 | 36 | 0 | 0 | 5984 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b3_s0` | 67 | 32 | 0 | 0 | 7054 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b3_s0_pair` | 71 | 36 | 0 | 0 | 6966 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b3_s1` | 67 | 32 | 0 | 0 | 7000 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b3_s1_pair` | 71 | 36 | 0 | 0 | 6912 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b4_s0` | 56 | 32 | 0 | 0 | 5654 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b4_s0_pair` | 55 | 40 | 0 | 0 | 5636 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b4_s1` | 58 | 32 | 0 | 0 | 5598 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b4_s1_pair` | 55 | 40 | 0 | 0 | 5582 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b5_s0` | 72 | 32 | 0 | 0 | 8426 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b5_s0_pair` | 79 | 36 | 0 | 0 | 8330 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b5_s1` | 74 | 32 | 0 | 0 | 8360 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b5_s1_pair` | 79 | 36 | 0 | 0 | 8276 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b6_s0` | 54 | 32 | 0 | 0 | 5180 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b6_s0_pair` | 51 | 36 | 0 | 0 | 5108 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b6_s1` | 54 | 32 | 0 | 0 | 5126 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b6_s1_pair` | 51 | 36 | 0 | 0 | 5054 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b8_s0` | 38 | 28 | 0 | 0 | 3506 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b8_s0_pair` | 40 | 32 | 0 | 0 | 3478 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b8_s1` | 38 | 28 | 0 | 0 | 3452 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_bfloat16_t_b8_s1_pair` | 40 | 32 | 0 | 0 | 3424 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b2_s0` | 60 | 32 | 0 | 0 | 5782 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b2_s0_pair` | 59 | 36 | 0 | 0 | 5756 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b2_s1` | 60 | 32 | 0 | 0 | 5716 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b2_s1_pair` | 59 | 36 | 0 | 0 | 5702 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b3_s0` | 67 | 32 | 0 | 0 | 6866 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b3_s0_pair` | 71 | 36 | 0 | 0 | 6776 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b3_s1` | 67 | 32 | 0 | 0 | 6812 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b3_s1_pair` | 71 | 36 | 0 | 0 | 6722 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b4_s0` | 56 | 32 | 0 | 0 | 5378 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b4_s0_pair` | 55 | 40 | 0 | 0 | 5354 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b4_s1` | 58 | 32 | 0 | 0 | 5324 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b4_s1_pair` | 55 | 40 | 0 | 0 | 5300 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b5_s0` | 72 | 32 | 0 | 0 | 8234 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b5_s0_pair` | 79 | 36 | 0 | 0 | 8140 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b5_s1` | 74 | 32 | 0 | 0 | 8174 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b5_s1_pair` | 79 | 36 | 0 | 0 | 8086 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b6_s0` | 54 | 32 | 0 | 0 | 5068 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b6_s0_pair` | 51 | 36 | 0 | 0 | 5002 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b6_s1` | 54 | 32 | 0 | 0 | 5014 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b6_s1_pair` | 51 | 36 | 0 | 0 | 4948 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b8_s0` | 38 | 28 | 0 | 0 | 3186 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b8_s0_pair` | 40 | 32 | 0 | 0 | 3158 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b8_s1` | 38 | 28 | 0 | 0 | 3132 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gather_qmv_float16_t_b8_s1_pair` | 40 | 32 | 0 | 0 | 3104 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_bfloat16_t_bfloat16_t_k128` | 37 | 36 | 0 | 0 | 3116 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_bfloat16_t_bfloat16_t_k256` | 38 | 36 | 0 | 1024 | 3278 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_float16_t_float16_t_k128` | 34 | 40 | 0 | 0 | 3030 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_float16_t_float16_t_k256` | 35 | 40 | 0 | 1024 | 3184 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_float_bfloat16_t_k128` | 34 | 36 | 0 | 0 | 3114 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_float_bfloat16_t_k256` | 35 | 36 | 0 | 1024 | 3270 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_float_float16_t_k128` | 29 | 40 | 0 | 0 | 3072 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_gnorm_float_float16_t_k256` | 29 | 40 | 0 | 1024 | 3234 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_norm_bfloat16_t` | 28 | 32 | 0 | 128 | 2272 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_norm_float16_t` | 28 | 32 | 0 | 128 | 2152 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b2_pair_r1` | 58 | 32 | 0 | 0 | 5796 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b2_pair_r4` | 65 | 32 | 0 | 0 | 6714 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b2_pair_r8` | 87 | 32 | 0 | 0 | 8084 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b2_r1` | 57 | 28 | 0 | 0 | 5758 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b2_r4` | 67 | 28 | 0 | 0 | 6688 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b2_r8` | 84 | 28 | 0 | 0 | 8060 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b3_pair_r1` | 63 | 36 | 0 | 0 | 6798 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b3_pair_r4` | 74 | 36 | 0 | 0 | 7848 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b3_pair_r8` | 91 | 36 | 0 | 0 | 9256 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b3_r1` | 62 | 28 | 0 | 0 | 6706 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b3_r4` | 75 | 28 | 0 | 0 | 7710 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b3_r8` | 91 | 28 | 0 | 0 | 9174 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b4_pair_r1` | 56 | 36 | 0 | 0 | 5396 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b4_pair_r4` | 70 | 36 | 0 | 0 | 6364 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b4_pair_r8` | 85 | 36 | 0 | 0 | 7730 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b4_r1` | 55 | 32 | 0 | 0 | 5374 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b4_r4` | 66 | 32 | 0 | 0 | 6320 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b4_r8` | 85 | 32 | 0 | 0 | 7688 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b5_pair_r1` | 76 | 36 | 0 | 0 | 8140 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b5_pair_r4` | 85 | 36 | 0 | 0 | 9398 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b5_pair_r8` | 98 | 36 | 0 | 0 | 10756 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b5_r1` | 75 | 28 | 0 | 0 | 8044 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b5_r4` | 85 | 28 | 0 | 0 | 9300 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b5_r8` | 98 | 28 | 0 | 0 | 10662 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b6_pair_r1` | 48 | 32 | 0 | 0 | 4928 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b6_pair_r4` | 63 | 32 | 0 | 0 | 5866 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b6_pair_r8` | 88 | 32 | 0 | 0 | 7212 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b6_r1` | 44 | 28 | 0 | 0 | 4834 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b6_r4` | 60 | 28 | 0 | 0 | 5766 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b6_r8` | 86 | 28 | 0 | 0 | 7110 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b8_pair_r1` | 38 | 32 | 0 | 0 | 3390 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b8_pair_r4` | 60 | 32 | 0 | 0 | 4368 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b8_pair_r8` | 72 | 32 | 0 | 0 | 5444 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b8_r1` | 35 | 28 | 0 | 0 | 3300 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b8_r4` | 55 | 28 | 0 | 0 | 4268 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_bfloat16_t_b8_r8` | 70 | 28 | 0 | 0 | 5344 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b2_pair_r1` | 58 | 32 | 0 | 0 | 5526 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b2_pair_r4` | 65 | 32 | 0 | 0 | 6422 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b2_pair_r8` | 87 | 32 | 0 | 0 | 7908 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b2_r1` | 57 | 28 | 0 | 0 | 5492 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b2_r4` | 67 | 28 | 0 | 0 | 6398 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b2_r8` | 84 | 28 | 0 | 0 | 7886 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b3_pair_r1` | 63 | 36 | 0 | 0 | 6610 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b3_pair_r4` | 74 | 36 | 0 | 0 | 7668 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b3_pair_r8` | 91 | 36 | 0 | 0 | 9092 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b3_r1` | 62 | 28 | 0 | 0 | 6516 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b3_r4` | 75 | 28 | 0 | 0 | 7530 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b3_r8` | 91 | 28 | 0 | 0 | 9008 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b4_pair_r1` | 56 | 36 | 0 | 0 | 5114 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b4_pair_r4` | 70 | 36 | 0 | 0 | 6090 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b4_pair_r8` | 85 | 36 | 0 | 0 | 7550 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b4_r1` | 55 | 32 | 0 | 0 | 5102 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b4_r4` | 66 | 32 | 0 | 0 | 6036 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b4_r8` | 85 | 32 | 0 | 0 | 7498 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b5_pair_r1` | 76 | 36 | 0 | 0 | 7946 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b5_pair_r4` | 85 | 36 | 0 | 0 | 9230 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b5_pair_r8` | 98 | 36 | 0 | 0 | 10604 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b5_r1` | 75 | 28 | 0 | 0 | 7846 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b5_r4` | 85 | 28 | 0 | 0 | 9132 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b5_r8` | 98 | 28 | 0 | 0 | 10510 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b6_pair_r1` | 48 | 32 | 0 | 0 | 4822 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b6_pair_r4` | 63 | 32 | 0 | 0 | 5756 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b6_pair_r8` | 88 | 32 | 0 | 0 | 7128 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b6_r1` | 44 | 28 | 0 | 0 | 4726 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b6_r4` | 60 | 28 | 0 | 0 | 5658 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b6_r8` | 86 | 28 | 0 | 0 | 7026 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b8_pair_r1` | 38 | 32 | 0 | 0 | 3072 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b8_pair_r4` | 60 | 32 | 0 | 0 | 4040 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b8_pair_r8` | 72 | 32 | 0 | 0 | 5152 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b8_r1` | 35 | 28 | 0 | 0 | 2980 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b8_r4` | 55 | 28 | 0 | 0 | 3942 |  |
| `omlx/custom_kernels/oqh/omlx_oqh_kernels.metallib` | `oqh_qmv_float16_t_b8_r8` | 70 | 28 | 0 | 0 | 5038 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `affine_qmm_t_head_flat_bfloat16_t_gs_64_b_8_alN_true` | 49 | 44 | 0 | 5120 | 5062 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `affine_qmm_t_head_flat_float16_t_gs_64_b_8_alN_true` | 50 | 44 | 0 | 5120 | 5002 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_2_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 44 | 0 | 3840 | 16336 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_2_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 52 | 0 | 5120 | 21812 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_3_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 44 | 0 | 3840 | 18268 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_3_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 52 | 0 | 5120 | 23808 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_4_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 44 | 0 | 3840 | 16864 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_4_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 52 | 0 | 5120 | 22340 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_6_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 44 | 0 | 3840 | 20162 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_6_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 52 | 0 | 5120 | 25702 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_8_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 40 | 0 | 3840 | 16040 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_bfloat16_t_gs_64_b_8_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 48 | 0 | 5120 | 21516 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_2_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 44 | 0 | 3840 | 14624 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_2_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 52 | 0 | 5120 | 19698 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_3_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 44 | 0 | 3840 | 16360 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_3_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 52 | 0 | 5120 | 21516 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_4_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 44 | 0 | 3840 | 15540 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_4_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 52 | 0 | 5120 | 20634 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_6_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 44 | 0 | 3840 | 18234 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_6_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 52 | 0 | 5120 | 23406 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_8_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 40 | 0 | 3840 | 15380 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_blocks_rhs_float16_t_gs_64_b_8_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 48 | 0 | 5120 | 20476 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_2_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 52 | 0 | 3840 | 16526 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_2_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 60 | 0 | 5120 | 22106 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_3_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 52 | 0 | 3840 | 18458 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_3_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 60 | 0 | 5120 | 24038 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_4_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 52 | 0 | 3840 | 17188 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_4_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 60 | 0 | 5120 | 22704 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_6_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 52 | 0 | 3840 | 20352 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_6_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 60 | 0 | 5120 | 25932 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_8_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 48 | 0 | 3840 | 16360 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_bfloat16_t_gs_64_b_8_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 56 | 0 | 5120 | 21940 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_2_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 52 | 0 | 3840 | 14814 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_2_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 60 | 0 | 5120 | 19992 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_3_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 52 | 0 | 3840 | 16550 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_3_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 60 | 0 | 5120 | 21746 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_4_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 52 | 0 | 3840 | 15856 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_4_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 60 | 0 | 5120 | 20996 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_6_bm_16_bn_32_bk_32_wm_1_wn_2` | 49 | 52 | 0 | 3840 | 18424 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_6_bm_32_bn_32_bk_32_wm_1_wn_2` | 63 | 60 | 0 | 5120 | 23632 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_8_bm_16_bn_32_bk_32_wm_1_wn_2` | 50 | 48 | 0 | 3840 | 15696 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_affine_gather_pair_concat_blocks_rhs_float16_t_gs_64_b_8_bm_32_bn_32_bk_32_wm_1_wn_2` | 67 | 56 | 0 | 5120 | 20904 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_bfloat16_t_bm_16_bn_32_bk_32_wm_1_wn_2` | 47 | 44 | 0 | 3840 | 20028 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_bfloat16_t_bm_16_bn_64_bk_32_wm_1_wn_2` | 59 | 48 | 0 | 6400 | 33852 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_bfloat16_t_bm_32_bn_32_bk_32_wm_1_wn_2` | 69 | 52 | 0 | 5120 | 25564 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_bfloat16_t_bm_32_bn_64_bk_32_wm_1_wn_2` | 86 | 64 | 0 | 7680 | 42198 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_bfloat16_t_bm_8_bn_32_bk_32_wm_1_wn_2` | 38 | 36 | 0 | 3200 | 17480 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_float16_t_bm_16_bn_32_bk_32_wm_1_wn_2` | 47 | 44 | 0 | 3840 | 19284 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_float16_t_bm_16_bn_64_bk_32_wm_1_wn_2` | 61 | 48 | 0 | 6400 | 32762 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_float16_t_bm_32_bn_32_bk_32_wm_1_wn_2` | 62 | 52 | 0 | 5120 | 24444 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_float16_t_bm_32_bn_64_bk_32_wm_1_wn_2` | 84 | 64 | 0 | 7680 | 40670 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_blocks_rhs_float16_t_bm_8_bn_32_bk_32_wm_1_wn_2` | 38 | 36 | 0 | 3200 | 16972 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_bfloat16_t_bm_16_bn_32_bk_32_wm_1_wn_2` | 47 | 52 | 0 | 3840 | 20244 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_bfloat16_t_bm_16_bn_64_bk_32_wm_1_wn_2` | 59 | 56 | 0 | 6400 | 34010 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_bfloat16_t_bm_32_bn_32_bk_32_wm_1_wn_2` | 61 | 60 | 0 | 5120 | 25720 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_bfloat16_t_bm_32_bn_64_bk_32_wm_1_wn_2` | 86 | 72 | 0 | 7680 | 42356 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_bfloat16_t_bm_8_bn_32_bk_32_wm_1_wn_2` | 38 | 44 | 0 | 3200 | 17700 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_float16_t_bm_16_bn_32_bk_32_wm_1_wn_2` | 47 | 52 | 0 | 3840 | 19500 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_float16_t_bm_16_bn_64_bk_32_wm_1_wn_2` | 61 | 56 | 0 | 6400 | 32920 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_float16_t_bm_32_bn_32_bk_32_wm_1_wn_2` | 64 | 60 | 0 | 5120 | 24600 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_float16_t_bm_32_bn_64_bk_32_wm_1_wn_2` | 84 | 72 | 0 | 7680 | 40828 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_blocks_rhs_float16_t_bm_8_bn_32_bk_32_wm_1_wn_2` | 38 | 44 | 0 | 3200 | 17192 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_bfloat16_t_bm_16_bn_32_bk_32_wm_1_wn_2` | 47 | 48 | 0 | 3840 | 20190 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_bfloat16_t_bm_16_bn_64_bk_32_wm_1_wn_2` | 59 | 52 | 0 | 6400 | 34022 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_bfloat16_t_bm_32_bn_32_bk_32_wm_1_wn_2` | 61 | 56 | 0 | 5120 | 25774 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_bfloat16_t_bm_32_bn_64_bk_32_wm_1_wn_2` | 86 | 68 | 0 | 7680 | 42408 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_bfloat16_t_bm_8_bn_32_bk_32_wm_1_wn_2` | 38 | 44 | 0 | 3200 | 17714 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_float16_t_bm_16_bn_32_bk_32_wm_1_wn_2` | 47 | 48 | 0 | 3840 | 19446 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_float16_t_bm_16_bn_64_bk_32_wm_1_wn_2` | 61 | 52 | 0 | 6400 | 32932 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_float16_t_bm_32_bn_32_bk_32_wm_1_wn_2` | 64 | 56 | 0 | 5120 | 24654 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_float16_t_bm_32_bn_64_bk_32_wm_1_wn_2` | 84 | 68 | 0 | 7680 | 40880 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `deepseek_mxfp4_gather_pair_concat_blocks_rhs_float16_t_bm_8_bn_32_bk_32_wm_1_wn_2` | 38 | 44 | 0 | 3200 | 17206 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `k2_ane_copy_planar` | 2 | 4 | 0 | 0 | 96 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_bfloat16_t_score_float_topk_10_t_256` | 18 | 20 | 0 | 80 | 588 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_bfloat16_t_score_float_topk_16_t_256` | 21 | 20 | 0 | 128 | 684 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_bfloat16_t_score_float_topk_4_t_256` | 12 | 20 | 0 | 32 | 456 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_bfloat16_t_score_float_topk_6_t_256` | 14 | 20 | 0 | 48 | 554 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_bfloat16_t_score_float_topk_8_t_256` | 17 | 20 | 0 | 64 | 616 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_float16_t_score_float_topk_10_t_256` | 18 | 20 | 0 | 80 | 578 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_float16_t_score_float_topk_16_t_256` | 21 | 20 | 0 | 128 | 670 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_float16_t_score_float_topk_4_t_256` | 12 | 20 | 0 | 32 | 450 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_float16_t_score_float_topk_6_t_256` | 14 | 20 | 0 | 48 | 544 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `moe_weighted_sum_tiled_float16_t_score_float_topk_8_t_256` | 17 | 20 | 0 | 64 | 604 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `nvfp4_gather_qmm_rhs` | 44 | 40 | 0 | 3840 | 4016 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_bfloat16_m2` | 48 | 28 | 0 | 0 | 5478 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_bfloat16_m3` | 54 | 28 | 0 | 0 | 2688 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_bfloat16_m4` | 55 | 28 | 0 | 0 | 3072 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_bfloat16_m5` | 69 | 32 | 0 | 0 | 3450 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_bfloat16_m6` | 74 | 36 | 0 | 0 | 3866 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_float16_m2` | 48 | 28 | 0 | 0 | 5222 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_float16_m3` | 54 | 28 | 0 | 0 | 2574 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_float16_m4` | 55 | 28 | 0 | 0 | 2912 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_float16_m5` | 69 | 32 | 0 | 0 | 3260 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `omlx_dspark_exact_mxfp8_qmv_pair_float16_m6` | 74 | 36 | 0 | 0 | 3638 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_decode_weights_q4` | 48 | 12 | 0 | 0 | 1838 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_decode_weights_q5` | 48 | 12 | 0 | 0 | 1996 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_decode_weights_q6` | 48 | 12 | 0 | 0 | 2008 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_decode_weights_q8` | 48 | 12 | 0 | 0 | 2030 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_quantize_bfloat16_t_am0` | 20 | 28 | 0 | 32 | 1436 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_quantize_bfloat16_t_am1` | 25 | 24 | 0 | 0 | 1194 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_quantize_float16_t_am0` | 20 | 24 | 0 | 32 | 1410 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `oq_a8_quantize_float16_t_am1` | 25 | 24 | 0 | 0 | 1180 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_commit_guard` | 1 | 0 | 0 | 0 | 68 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_cpu_output_bfloat16_t` | 3 | 28 | 0 | 0 | 446 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_cpu_output_float16_t` | 3 | 28 | 0 | 0 | 412 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_cpu_swiglu_output_bfloat16_t` | 13 | 36 | 0 | 0 | 870 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_cpu_swiglu_output_float16_t` | 14 | 36 | 0 | 0 | 846 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_cpu_output_bfloat16_t` | 3 | 32 | 0 | 0 | 552 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_cpu_output_float16_t` | 3 | 32 | 0 | 0 | 506 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_cpu_swiglu_output_bfloat16_t` | 13 | 40 | 0 | 0 | 1062 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_cpu_swiglu_output_float16_t` | 17 | 44 | 0 | 0 | 1020 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_output_bfloat16_t` | 3 | 24 | 0 | 0 | 446 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_output_float16_t` | 3 | 24 | 0 | 0 | 412 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_swiglu_output_bfloat16_t` | 13 | 36 | 0 | 0 | 872 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_dual_swiglu_output_float16_t` | 14 | 36 | 0 | 0 | 860 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_output_bfloat16_t` | 3 | 20 | 0 | 0 | 272 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_output_float16_t` | 3 | 20 | 0 | 0 | 250 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_swiglu_output_bfloat16_t` | 13 | 28 | 0 | 0 | 680 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_merge_swiglu_output_float16_t` | 14 | 32 | 0 | 0 | 680 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_bfloat16_t` | 6 | 12 | 0 | 2112 | 352 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_cpu_bfloat16_t` | 6 | 16 | 0 | 2112 | 362 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_cpu_float16_t` | 6 | 16 | 0 | 2112 | 350 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_dual_bfloat16_t` | 6 | 16 | 0 | 2112 | 408 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_dual_cpu_bfloat16_t` | 6 | 16 | 0 | 2112 | 418 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_dual_cpu_float16_t` | 6 | 16 | 0 | 2112 | 406 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_dual_float16_t` | 6 | 16 | 0 | 2112 | 386 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_pack_input_float16_t` | 6 | 12 | 0 | 2112 | 330 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_sum_dual_cpu_output_bfloat16_t` | 3 | 20 | 0 | 0 | 228 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_sum_dual_cpu_output_float16_t` | 3 | 20 | 0 | 0 | 226 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_sum_dual_output_bfloat16_t` | 3 | 16 | 0 | 0 | 212 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_sum_dual_output_float16_t` | 3 | 16 | 0 | 0 | 210 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_sum_output_bfloat16_t` | 3 | 16 | 0 | 0 | 194 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_sum_output_float16_t` | 3 | 16 | 0 | 0 | 192 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_swiglu_suffix_bfloat16_t` | 13 | 20 | 0 | 0 | 558 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_ane_swiglu_suffix_float16_t` | 13 | 24 | 0 | 0 | 552 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_cpu_merge_output_bfloat16_t` | 3 | 20 | 0 | 0 | 232 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_cpu_merge_output_float16_t` | 8 | 20 | 0 | 0 | 232 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_cpu_pack_input_bfloat16_t` | 2 | 12 | 0 | 0 | 160 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_cpu_pack_input_float16_t` | 2 | 12 | 0 | 0 | 148 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13454 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12452 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 21180 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 7816 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4268 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6072 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_64` | 92 | 32 | 0 | 13824 | 9776 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 8716 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 128 | 27648 | 21926 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_64` | 98 | 44 | 0 | 18432 | 13272 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 12944 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12000 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 20430 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 7148 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4070 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 5716 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 9076 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 8272 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 96 | 27648 | 20560 | STACK_SPILL=96B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm128_t_float16_t_bm_64_bk_64_bn_64` | 98 | 44 | 0 | 18432 | 12592 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13454 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12496 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 21560 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_16_bk_64_bn_64` | 78 | 28 | 0 | 11520 | 7864 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4268 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6120 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 9824 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 8716 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 128 | 27648 | 22046 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 13316 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 12944 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12052 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 20786 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_16_bk_64_bn_64` | 69 | 28 | 0 | 11520 | 7206 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4070 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 5766 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 9134 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 8272 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 112 | 27648 | 21054 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q2_affine_qmm_t_float16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 12642 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13432 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12490 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 21112 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 7932 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_32_bk_32_bn_32` | 48 | 32 | 0 | 5120 | 4272 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6108 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 9890 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 8752 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 112 | 27648 | 21986 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_64` | 96 | 44 | 0 | 18432 | 13388 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13006 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12118 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 20536 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 7428 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_32_bk_32_bn_32` | 48 | 32 | 0 | 5120 | 4126 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 5840 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 9356 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 8388 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 96 | 27648 | 20872 | STACK_SPILL=96B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_float16_t_bm_64_bk_64_bn_64` | 96 | 44 | 0 | 18432 | 12848 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 52 | 0 | 10240 | 8944 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm128_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 52 | 0 | 10240 | 8580 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13432 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12534 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 21574 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_16_bk_64_bn_64` | 78 | 28 | 0 | 11520 | 7980 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_32_bk_32_bn_32` | 48 | 32 | 0 | 5120 | 4272 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6156 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 9938 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 8752 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 128 | 27648 | 22110 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 13432 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13006 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12170 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 21060 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_16_bk_64_bn_64` | 78 | 28 | 0 | 11520 | 7480 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_32_bk_32_bn_32` | 48 | 32 | 0 | 5120 | 4126 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 5890 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 9408 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 8388 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 128 | 27648 | 21564 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_float16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 12892 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 52 | 0 | 10240 | 8944 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q4_affine_qmm_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 52 | 0 | 10240 | 8580 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 14352 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 13354 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 23086 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 9704 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4734 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 7036 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 11600 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 9606 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 128 | 27648 | 24004 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_64` | 98 | 44 | 0 | 18432 | 15096 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13776 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12852 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 22194 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 8908 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4520 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6624 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 10770 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 9098 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 96 | 27648 | 22404 | STACK_SPILL=96B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_float16_t_bm_64_bk_64_bn_64` | 98 | 44 | 0 | 18432 | 14232 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 56 | 0 | 10240 | 9862 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm128_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 56 | 0 | 10240 | 9354 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 14352 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 13398 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 23468 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_16_bk_64_bn_64` | 69 | 28 | 0 | 11520 | 9752 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4734 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 7084 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 11648 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 9606 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 112 | 27648 | 23836 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 15140 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13776 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12896 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 22468 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_16_bk_64_bn_64` | 69 | 28 | 0 | 11520 | 8956 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4520 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6672 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 10818 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 9098 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 112 | 27648 | 22922 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_float16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 14274 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 56 | 0 | 10240 | 9862 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q5_affine_qmm_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 56 | 0 | 10240 | 9354 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 14454 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 13446 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 23230 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 9884 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4822 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 7128 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 11778 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 9708 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 128 | 27648 | 24280 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_64` | 98 | 44 | 0 | 18432 | 15270 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13874 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12944 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 22364 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 9088 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4608 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6716 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 10948 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 9200 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 112 | 27648 | 23262 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_float16_t_bm_64_bk_64_bn_64` | 98 | 44 | 0 | 18432 | 14406 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 56 | 0 | 10240 | 9964 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm128_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 56 | 0 | 10240 | 9456 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 14454 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 13490 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 23574 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_16_bk_64_bn_64` | 69 | 28 | 0 | 11520 | 9932 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4822 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 7176 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 11826 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 44 | 0 | 10240 | 9708 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 56 | 112 | 27648 | 24112 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 15314 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_128_bk_32_bn_64` | 117 | 64 | 0 | 15360 | 13874 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12988 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_128_bk_64_bn_64` | 126 | 64 | 144 | 27648 | 22690 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_16_bk_64_bn_64` | 69 | 28 | 0 | 11520 | 9136 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_32_bk_32_bn_32` | 53 | 32 | 0 | 5120 | 4608 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_32_bk_64_bn_32` | 62 | 32 | 0 | 9216 | 6764 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 10996 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_64_bk_32_bn_64` | 87 | 44 | 0 | 10240 | 9200 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_64_bk_64_bn_128` | 126 | 56 | 112 | 27648 | 23206 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_float16_t_bm_64_bk_64_bn_64` | 101 | 44 | 0 | 18432 | 14450 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 56 | 0 | 10240 | 9964 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q6_affine_qmm_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 56 | 0 | 10240 | 9456 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 60 | 0 | 15360 | 13214 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12208 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 60 | 144 | 27648 | 20824 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 7538 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 28 | 0 | 5120 | 4136 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 28 | 0 | 9216 | 5890 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 9432 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 40 | 0 | 10240 | 8470 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 52 | 112 | 27648 | 21758 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_bfloat16_t_bm_64_bk_64_bn_64` | 96 | 40 | 0 | 18432 | 12930 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_128_bk_32_bn_64` | 117 | 60 | 0 | 15360 | 12960 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_128_bk_64_bn_32` | 110 | 48 | 0 | 23040 | 12006 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_128_bk_64_bn_64` | 126 | 60 | 144 | 27648 | 20538 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 7366 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_32_bk_32_bn_32` | 53 | 28 | 0 | 5120 | 4076 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_32_bk_64_bn_32` | 62 | 28 | 0 | 9216 | 5786 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_32_bk_64_bn_64` | 89 | 32 | 0 | 13824 | 9228 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_64_bk_32_bn_64` | 87 | 40 | 0 | 10240 | 8270 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_64_bk_64_bn_128` | 126 | 52 | 112 | 27648 | 21460 | STACK_SPILL=112B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_float16_t_bm_64_bk_64_bn_64` | 96 | 40 | 0 | 18432 | 12680 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 52 | 0 | 10240 | 8726 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm128_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 52 | 0 | 10240 | 8526 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_128_bk_32_bn_64` | 117 | 60 | 0 | 15360 | 13214 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12252 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_128_bk_64_bn_64` | 126 | 60 | 144 | 27648 | 21296 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_16_bk_64_bn_64` | 78 | 28 | 0 | 11520 | 7586 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_32_bk_32_bn_32` | 53 | 28 | 0 | 5120 | 4136 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_32` | 62 | 28 | 0 | 9216 | 5938 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 9480 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 40 | 0 | 10240 | 8470 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_128` | 126 | 52 | 128 | 27648 | 21846 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_bfloat16_t_bm_64_bk_64_bn_64` | 101 | 40 | 0 | 18432 | 12974 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_128_bk_32_bn_64` | 117 | 60 | 0 | 15360 | 12960 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_128_bk_64_bn_32` | 114 | 48 | 0 | 23040 | 12048 | TGMEM_GT_16K=23040B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_128_bk_64_bn_64` | 126 | 60 | 144 | 27648 | 20926 | STACK_SPILL=144B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_16_bk_64_bn_64` | 75 | 28 | 0 | 11520 | 7422 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_32_bk_32_bn_32` | 53 | 28 | 0 | 5120 | 4076 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_32_bk_64_bn_32` | 62 | 28 | 0 | 9216 | 5840 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_32_bk_64_bn_64` | 90 | 32 | 0 | 13824 | 9284 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_64_bk_32_bn_64` | 87 | 40 | 0 | 10240 | 8270 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_64_bk_64_bn_128` | 126 | 52 | 128 | 27648 | 21722 | STACK_SPILL=128B TGMEM_GT_16K=27648B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_float16_t_bm_64_bk_64_bn_64` | 101 | 40 | 0 | 18432 | 12732 | TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_split_bfloat16_t_bm_64_bk_32_bn_64` | 86 | 52 | 0 | 10240 | 8726 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels.metallib` | `qwen35_q8_affine_qmm_t_split_float16_t_bm_64_bk_32_bn_64` | 85 | 52 | 0 | 10240 | 8526 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_1_wn_2` | 106 | 36 | 0 | 0 | 4198 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_1_wn_2_packed` | 102 | 36 | 0 | 0 | 4550 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_1_wn_4` | 106 | 36 | 0 | 0 | 4198 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_1_wn_4_packed` | 102 | 36 | 0 | 0 | 4550 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_2_wn_2` | 106 | 36 | 0 | 0 | 4220 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_2_wn_2_packed` | 102 | 36 | 0 | 0 | 4572 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_2_wn_4` | 106 | 36 | 0 | 0 | 4220 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_2_wn_4_packed` | 102 | 36 | 0 | 0 | 4572 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_4_wn_2` | 106 | 36 | 0 | 0 | 4220 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_4_wn_2_packed` | 102 | 36 | 0 | 0 | 4572 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_4_wn_4` | 106 | 36 | 0 | 0 | 4220 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_4_wn_4_packed` | 102 | 36 | 0 | 0 | 4572 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_8_wn_2` | 106 | 36 | 0 | 0 | 4220 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_bfloat16_t_wm_8_wn_2_packed` | 102 | 36 | 0 | 0 | 4572 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_float16_t_wm_1_wn_2` | 106 | 36 | 0 | 0 | 4006 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_float16_t_wm_1_wn_4` | 106 | 36 | 0 | 0 | 4006 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_float16_t_wm_2_wn_2` | 106 | 36 | 0 | 0 | 4028 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_float16_t_wm_2_wn_4` | 106 | 36 | 0 | 0 | 4028 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_float16_t_wm_4_wn_2` | 106 | 36 | 0 | 0 | 4028 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_float16_t_wm_4_wn_4` | 106 | 36 | 0 | 0 | 4028 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am0_float16_t_wm_8_wn_2` | 106 | 36 | 0 | 0 | 4028 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_1_wn_2` | 105 | 36 | 0 | 0 | 4352 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_1_wn_2_packed` | 107 | 36 | 0 | 0 | 4712 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_1_wn_4` | 105 | 36 | 0 | 0 | 4352 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_1_wn_4_packed` | 107 | 36 | 0 | 0 | 4712 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_2_wn_2` | 105 | 36 | 0 | 0 | 4370 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_2_wn_2_packed` | 107 | 36 | 0 | 0 | 4730 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_2_wn_4` | 105 | 36 | 0 | 0 | 4370 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_2_wn_4_packed` | 107 | 36 | 0 | 0 | 4730 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_4_wn_2` | 105 | 36 | 0 | 0 | 4370 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_4_wn_2_packed` | 107 | 36 | 0 | 0 | 4730 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_4_wn_4` | 105 | 36 | 0 | 0 | 4370 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_4_wn_4_packed` | 107 | 36 | 0 | 0 | 4730 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_8_wn_2` | 105 | 36 | 0 | 0 | 4370 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_bfloat16_t_wm_8_wn_2_packed` | 107 | 36 | 0 | 0 | 4730 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_float16_t_wm_1_wn_2` | 105 | 36 | 0 | 0 | 4160 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_float16_t_wm_1_wn_4` | 105 | 36 | 0 | 0 | 4160 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_float16_t_wm_2_wn_2` | 105 | 36 | 0 | 0 | 4178 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_float16_t_wm_2_wn_4` | 105 | 36 | 0 | 0 | 4178 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_float16_t_wm_4_wn_2` | 105 | 36 | 0 | 0 | 4178 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_float16_t_wm_4_wn_4` | 105 | 36 | 0 | 0 | 4178 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q4_am1_float16_t_wm_8_wn_2` | 105 | 36 | 0 | 0 | 4178 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_bfloat16_t_wm_1_wn_2` | 104 | 32 | 0 | 0 | 5886 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_bfloat16_t_wm_1_wn_4` | 104 | 32 | 0 | 0 | 5886 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_bfloat16_t_wm_2_wn_2` | 104 | 32 | 0 | 0 | 5908 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_bfloat16_t_wm_2_wn_4` | 104 | 32 | 0 | 0 | 5908 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_bfloat16_t_wm_4_wn_2` | 104 | 32 | 0 | 0 | 5908 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_bfloat16_t_wm_4_wn_4` | 104 | 32 | 0 | 0 | 5908 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_bfloat16_t_wm_8_wn_2` | 104 | 32 | 0 | 0 | 5908 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_float16_t_wm_1_wn_2` | 104 | 32 | 0 | 0 | 5654 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_float16_t_wm_1_wn_4` | 104 | 32 | 0 | 0 | 5654 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_float16_t_wm_2_wn_2` | 104 | 32 | 0 | 0 | 5676 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_float16_t_wm_2_wn_4` | 104 | 32 | 0 | 0 | 5676 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_float16_t_wm_4_wn_2` | 104 | 32 | 0 | 0 | 5676 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_float16_t_wm_4_wn_4` | 104 | 32 | 0 | 0 | 5676 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am0_float16_t_wm_8_wn_2` | 104 | 32 | 0 | 0 | 5676 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_bfloat16_t_wm_1_wn_2` | 105 | 32 | 0 | 0 | 6038 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_bfloat16_t_wm_1_wn_4` | 105 | 32 | 0 | 0 | 6038 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_bfloat16_t_wm_2_wn_2` | 105 | 32 | 0 | 0 | 6056 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_bfloat16_t_wm_2_wn_4` | 105 | 32 | 0 | 0 | 6056 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_bfloat16_t_wm_4_wn_2` | 105 | 32 | 0 | 0 | 6056 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_bfloat16_t_wm_4_wn_4` | 105 | 32 | 0 | 0 | 6056 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_bfloat16_t_wm_8_wn_2` | 105 | 32 | 0 | 0 | 6056 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_float16_t_wm_1_wn_2` | 105 | 32 | 0 | 0 | 5814 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_float16_t_wm_1_wn_4` | 105 | 32 | 0 | 0 | 5814 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_float16_t_wm_2_wn_2` | 105 | 32 | 0 | 0 | 5832 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_float16_t_wm_2_wn_4` | 105 | 32 | 0 | 0 | 5832 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_float16_t_wm_4_wn_2` | 105 | 32 | 0 | 0 | 5832 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_float16_t_wm_4_wn_4` | 105 | 32 | 0 | 0 | 5832 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q5_am1_float16_t_wm_8_wn_2` | 105 | 32 | 0 | 0 | 5832 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_bfloat16_t_wm_1_wn_2` | 106 | 32 | 0 | 0 | 5362 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_bfloat16_t_wm_1_wn_4` | 106 | 32 | 0 | 0 | 5362 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_bfloat16_t_wm_2_wn_2` | 106 | 32 | 0 | 0 | 5384 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_bfloat16_t_wm_2_wn_4` | 106 | 32 | 0 | 0 | 5384 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_bfloat16_t_wm_4_wn_2` | 106 | 32 | 0 | 0 | 5384 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_bfloat16_t_wm_4_wn_4` | 106 | 32 | 0 | 0 | 5384 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_bfloat16_t_wm_8_wn_2` | 106 | 32 | 0 | 0 | 5384 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_float16_t_wm_1_wn_2` | 106 | 32 | 0 | 0 | 5170 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_float16_t_wm_1_wn_4` | 106 | 32 | 0 | 0 | 5170 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_float16_t_wm_2_wn_2` | 106 | 32 | 0 | 0 | 5192 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_float16_t_wm_2_wn_4` | 106 | 32 | 0 | 0 | 5192 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_float16_t_wm_4_wn_2` | 106 | 32 | 0 | 0 | 5192 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_float16_t_wm_4_wn_4` | 106 | 32 | 0 | 0 | 5192 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am0_float16_t_wm_8_wn_2` | 106 | 32 | 0 | 0 | 5192 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_bfloat16_t_wm_1_wn_2` | 105 | 32 | 0 | 0 | 5476 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_bfloat16_t_wm_1_wn_4` | 105 | 32 | 0 | 0 | 5476 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_bfloat16_t_wm_2_wn_2` | 105 | 32 | 0 | 0 | 5494 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_bfloat16_t_wm_2_wn_4` | 105 | 32 | 0 | 0 | 5494 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_bfloat16_t_wm_4_wn_2` | 105 | 32 | 0 | 0 | 5494 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_bfloat16_t_wm_4_wn_4` | 105 | 32 | 0 | 0 | 5494 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_bfloat16_t_wm_8_wn_2` | 105 | 32 | 0 | 0 | 5494 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_float16_t_wm_1_wn_2` | 105 | 32 | 0 | 0 | 5284 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_float16_t_wm_1_wn_4` | 105 | 32 | 0 | 0 | 5284 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_float16_t_wm_2_wn_2` | 105 | 32 | 0 | 0 | 5302 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_float16_t_wm_2_wn_4` | 105 | 32 | 0 | 0 | 5302 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_float16_t_wm_4_wn_2` | 105 | 32 | 0 | 0 | 5302 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_float16_t_wm_4_wn_4` | 105 | 32 | 0 | 0 | 5302 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_a8_qmm_t_nax_v8_q6_am1_float16_t_wm_8_wn_2` | 105 | 32 | 0 | 0 | 5302 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am0_bfloat16_t_wm_1_wn_2` | 120 | 40 | 0 | 0 | 7932 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am0_bfloat16_t_wm_2_wn_2` | 120 | 40 | 0 | 0 | 7934 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am0_float16_t_wm_1_wn_2` | 120 | 40 | 0 | 0 | 7738 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am0_float16_t_wm_2_wn_2` | 120 | 40 | 0 | 0 | 7742 |  |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am1_bfloat16_t_wm_1_wn_2` | 126 | 40 | 32 | 0 | 8072 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am1_bfloat16_t_wm_2_wn_2` | 126 | 40 | 32 | 0 | 8074 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am1_float16_t_wm_1_wn_2` | 126 | 40 | 32 | 0 | 7880 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `oq_q8_a8_qmm_t_nax_am1_float16_t_wm_2_wn_2` | 126 | 40 | 32 | 0 | 7882 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 48 | 9216 | 10058 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 36 | 16 | 9216 | 5944 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 5988 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 9310 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 7226 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 40 | 16 | 9216 | 6744 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 48 | 9216 | 9682 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 36 | 16 | 9216 | 5752 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 5794 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 8926 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 6970 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 40 | 16 | 9216 | 6488 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 7418 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm128_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 7162 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 32 | 9216 | 10490 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 36 | 16 | 9216 | 6032 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 5988 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 9366 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 7374 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 40 | 16 | 9216 | 6834 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 32 | 9216 | 10098 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 36 | 16 | 9216 | 5836 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 5794 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 8998 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 7114 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 40 | 16 | 9216 | 6574 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 7566 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q4_affine_qmm_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 7306 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 48 | 9216 | 11834 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 36 | 16 | 9216 | 7644 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6866 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 11082 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 8934 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 40 | 16 | 9216 | 8444 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 48 | 9216 | 11450 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 36 | 16 | 9216 | 7452 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6674 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 10698 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 8678 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 40 | 16 | 9216 | 8188 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 9190 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm128_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 8934 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 32 | 9216 | 12262 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 36 | 16 | 9216 | 7732 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6866 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 11154 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 9082 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 40 | 16 | 9216 | 8538 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 32 | 9216 | 11878 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 36 | 16 | 9216 | 7540 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6674 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 10770 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 8826 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 40 | 16 | 9216 | 8282 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 9338 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q5_affine_qmm_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 9082 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 48 | 9216 | 11996 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 36 | 16 | 9216 | 7824 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6946 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 11358 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 9114 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 40 | 16 | 9216 | 8624 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 48 | 9216 | 11612 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 36 | 16 | 9216 | 7632 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6754 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 10974 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 8858 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 40 | 16 | 9216 | 8368 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 9370 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm128_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 9114 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 32 | 9216 | 12402 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 36 | 16 | 9216 | 7918 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6946 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 11410 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 9268 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 40 | 16 | 9216 | 8712 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 60 | 32 | 9216 | 12010 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 36 | 16 | 9216 | 7726 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 5120 | 6754 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 52 | 48 | 18432 | 11026 | STACK_SPILL=48B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 44 | 16 | 9216 | 9012 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 40 | 16 | 9216 | 8456 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 9524 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q6_affine_qmm_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 56 | 16 | 9216 | 9268 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 56 | 48 | 9216 | 9666 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 32 | 16 | 9216 | 5498 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 5120 | 5708 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 48 | 64 | 18432 | 9574 | STACK_SPILL=64B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 9216 | 6780 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 36 | 16 | 9216 | 6298 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 56 | 48 | 9216 | 9274 | STACK_SPILL=48B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 68 | 32 | 16 | 9216 | 5314 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 5120 | 5516 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 48 | 64 | 18432 | 9190 | STACK_SPILL=64B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 9216 | 6532 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 96 | 36 | 16 | 9216 | 6050 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 7036 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm128_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 6788 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_bfloat16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 56 | 32 | 9216 | 10090 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_bfloat16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 32 | 16 | 9216 | 5586 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_bfloat16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 5120 | 5708 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 48 | 64 | 18432 | 9140 | STACK_SPILL=64B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 9216 | 6928 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_bfloat16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 36 | 16 | 9216 | 6388 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_float16_t_bm_128_bk_64_bn_64_wm_2_wn_2` | 126 | 56 | 32 | 9216 | 9708 | STACK_SPILL=32B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_float16_t_bm_32_bk_64_bn_64_wm_2_wn_2` | 60 | 32 | 16 | 9216 | 5398 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_float16_t_bm_64_bk_32_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 5120 | 5516 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_128_wm_2_wn_2` | 126 | 48 | 64 | 18432 | 8756 | STACK_SPILL=64B TGMEM_GT_16K=18432B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 40 | 16 | 9216 | 6676 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_float16_t_bm_64_bk_64_bn_64_wm_4_wn_1` | 92 | 36 | 16 | 9216 | 6136 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_split_bfloat16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 7184 | STACK_SPILL=16B |
| `omlx/custom_kernels/quant_matmul/omlx_quant_matmul_kernels_nax.metallib` | `qwen35_q8_affine_qmm_t_nax_split_float16_t_bm_64_bk_64_bn_64_wm_2_wn_2` | 88 | 52 | 16 | 9216 | 6932 | STACK_SPILL=16B |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_decode_scores_bfloat16_of32_h32_d128_t256` | 95 | 20 | 0 | 8320 | 3310 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_decode_scores_bfloat16_osame_h32_d128_t256` | 95 | 20 | 0 | 8320 | 3314 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_decode_scores_float16_of32_h32_d128_t256` | 95 | 20 | 0 | 8320 | 2930 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_decode_scores_float16_osame_h32_d128_t256` | 95 | 20 | 0 | 8320 | 2930 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_clear_t256` | 6 | 8 | 0 | 0 | 212 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_count_bfloat16_topk2048_t1024` | 14 | 32 | 0 | 256 | 1762 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_count_bfloat16_topk512_t1024` | 14 | 32 | 0 | 256 | 1762 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_count_float16_topk2048_t1024` | 14 | 32 | 0 | 256 | 1762 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_count_float16_topk512_t1024` | 14 | 32 | 0 | 256 | 1762 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_emit_bfloat16_topk2048_t1024` | 20 | 36 | 0 | 256 | 2492 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_emit_bfloat16_topk512_t1024` | 20 | 36 | 0 | 256 | 2426 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_emit_float16_topk2048_t1024` | 20 | 36 | 0 | 256 | 2492 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_emit_float16_topk512_t1024` | 20 | 36 | 0 | 256 | 2426 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_hi_bfloat16_topk2048_t1024` | 11 | 28 | 0 | 1024 | 1368 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_hi_bfloat16_topk512_t1024` | 11 | 28 | 0 | 1024 | 1368 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_hi_float16_topk2048_t1024` | 11 | 28 | 0 | 1024 | 1368 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_hi_float16_topk512_t1024` | 11 | 28 | 0 | 1024 | 1368 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_lo_bfloat16_topk2048_t1024` | 12 | 32 | 0 | 1024 | 1396 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_lo_bfloat16_topk512_t1024` | 12 | 32 | 0 | 1024 | 1396 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_lo_float16_topk2048_t1024` | 12 | 32 | 0 | 1024 | 1396 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_hist_lo_float16_topk512_t1024` | 12 | 32 | 0 | 1024 | 1396 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_reduce_hi_t256` | 9 | 24 | 0 | 0 | 1980 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dsa_topk_rp_reduce_lo_t32` | 14 | 20 | 0 | 0 | 1720 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `dspark_fp32_topk_indices_topk512_t256` | 17 | 16 | 0 | 1096 | 2750 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `minimax_msa_block_scores_bfloat16_bm64_bn128_bk16_wm2_wn2` | 104 | 44 | 0 | 9472 | 17650 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `minimax_msa_block_scores_float16_bm64_bn128_bk16_wm2_wn2` | 104 | 44 | 0 | 9472 | 17650 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `minimax_msa_block_scores_float32_bm64_bn128_bk16_wm2_wn2` | 112 | 44 | 0 | 15616 | 17648 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `minimax_msa_topk_select_topk16_t256` | 24 | 56 | 0 | 2112 | 4244 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `qwen4_qsa_fp32_topk_indices_topk512_t256` | 17 | 16 | 0 | 1096 | 2822 |  |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `qwen4_qsa_indexer_score_bfloat16_bm64_bn64_bk16_wm2_wn2` | 126 | 68 | 160 | 6144 | 21302 | STACK_SPILL=160B |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `qwen4_qsa_indexer_score_float16_bm64_bn64_bk16_wm2_wn2` | 126 | 68 | 160 | 6144 | 21302 | STACK_SPILL=160B |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `steel_dsa_indexer_score_bfloat16_bm64_bn64_bk16_wm2_wn2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `steel_dsa_indexer_score_float16_bm64_bn64_bk16_wm2_wn2` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `steel_dsa_topk_indices_bfloat16_topk2048_t1024` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `steel_dsa_topk_indices_bfloat16_topk512_t1024` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `steel_dsa_topk_indices_float16_topk2048_t1024` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
| `omlx/custom_kernels/sparse_index/omlx_sparse_index_kernels.metallib` | `steel_dsa_topk_indices_float16_topk512_t1024` | -1 | -1 | -1 | -1 | -1 | lower_err: unknown |
