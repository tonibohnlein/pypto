from prefill_fwd import (
    BLOCK_SIZE,
    EPS,
    HALF_DIM,
    HEAD_DIM,
    HEAD_DIM_INV,
    HIDDEN,
    KV_HIDDEN,
    NUM_KV_HEADS,
    Q_HEAD_BATCH,
    Q_HEAD_PAD,
    Q_PER_KV,
    ROPE_Q_ROWS,
    ROPE_SPMD_BLOCKS,
    ROPE_T_GROUP,
    TOK_TILE,
    TOTAL_Q_GROUPS,
    pl,
)


@pl.jit
def kernel(  # noqa: PLR0913 - pinned model ABI
    input_inv_rms_tile: pl.Tensor[[TOK_TILE, 1], pl.FP32],
    q_proj_tile: pl.Tensor[[TOK_TILE, HIDDEN], pl.FP32],
    k_proj_tile: pl.Tensor[[TOK_TILE, KV_HIDDEN], pl.FP32],
    v_proj_tile: pl.Tensor[[TOK_TILE, KV_HIDDEN], pl.FP32],
    q_norm_weight: pl.Tensor[[1, HEAD_DIM], pl.FP32],
    k_norm_weight: pl.Tensor[[1, HEAD_DIM], pl.FP32],
    rope_cos: pl.Tensor[[TOK_TILE, HEAD_DIM], pl.FP32],
    rope_sin: pl.Tensor[[TOK_TILE, HEAD_DIM], pl.FP32],
    slot_mapping: pl.Tensor[[TOK_TILE], pl.INT32],
    all_q_padded_tile: pl.Out[pl.Tensor[[TOK_TILE * TOTAL_Q_GROUPS * Q_HEAD_PAD, HEAD_DIM], pl.BF16]],
    k_cache_bsnd: pl.InOut[pl.Tensor[[2 * TOK_TILE, KV_HIDDEN], pl.BF16]],
    v_cache_bsnd: pl.InOut[pl.Tensor[[2 * TOK_TILE, KV_HIDDEN], pl.BF16]],
):
    finalize_tok = 128
    final_ti0 = 0
    layer_idx = 0
    layer_cache_base = 0
    chunk_start = 0
    p0 = 0
    slot_token_p0 = 0
    with pl.spmd(ROPE_SPMD_BLOCKS, name_hint="rope_kv_cache"):
        rope_core = pl.tile.get_block_idx()
        rope_group_count = (finalize_tok + ROPE_T_GROUP - 1) // ROPE_T_GROUP
        rope_work_count = rope_group_count * NUM_KV_HEADS
        for rope_work in pl.range(rope_core, rope_work_count, ROPE_SPMD_BLOCKS):
            rope_group = rope_work // NUM_KV_HEADS
            ki = rope_work - rope_group * NUM_KV_HEADS
            rel_ti0 = rope_group * ROPE_T_GROUP
            ti0 = final_ti0 + rel_ti0
            group_tok = pl.min(ROPE_T_GROUP, finalize_tok - rel_ti0)
            pos0 = chunk_start + p0 + ti0
            cos_lo_g = pl.slice(
                rope_cos,
                [ROPE_T_GROUP, HALF_DIM],
                [pos0, 0],
                valid_shape=[group_tok, HALF_DIM],
            )
            cos_hi_g = pl.slice(
                rope_cos,
                [ROPE_T_GROUP, HALF_DIM],
                [pos0, HALF_DIM],
                valid_shape=[group_tok, HALF_DIM],
            )
            sin_lo_g = pl.slice(
                rope_sin,
                [ROPE_T_GROUP, HALF_DIM],
                [pos0, 0],
                valid_shape=[group_tok, HALF_DIM],
            )
            sin_hi_g = pl.slice(
                rope_sin,
                [ROPE_T_GROUP, HALF_DIM],
                [pos0, HALF_DIM],
                valid_shape=[group_tok, HALF_DIM],
            )
            input_inv_rms_g = pl.slice(input_inv_rms_tile, [ROPE_T_GROUP, 1], [ti0, 0])
            k_norm_g = pl.slice(k_norm_weight, [1, HEAD_DIM], [layer_idx, 0])
            q_norm_g = pl.slice(q_norm_weight, [1, HEAD_DIM], [layer_idx, 0])
            kv_col = ki * HEAD_DIM
            k_raw = pl.row_expand_mul(
                pl.slice(
                    k_proj_tile,
                    [ROPE_T_GROUP, HEAD_DIM],
                    [ti0, kv_col],
                ),
                input_inv_rms_g,
            )
            k_sq = pl.reshape(pl.row_sum(pl.mul(k_raw, k_raw)), [ROPE_T_GROUP, 1])
            k_inv_rms = pl.recip(pl.sqrt(pl.add(pl.mul(k_sq, HEAD_DIM_INV), EPS)))
            k_normed = pl.col_expand_mul(
                pl.row_expand_mul(k_raw, k_inv_rms),
                k_norm_g,
            )
            k_lo_g = pl.slice(k_normed, [ROPE_T_GROUP, HALF_DIM], [0, 0])
            k_hi_g = pl.slice(k_normed, [ROPE_T_GROUP, HALF_DIM], [0, HALF_DIM])
            k_rot_lo_g = pl.sub(
                pl.mul(k_lo_g, cos_lo_g),
                pl.mul(k_hi_g, sin_lo_g),
            )
            k_rot_hi_g = pl.add(
                pl.mul(k_hi_g, cos_hi_g),
                pl.mul(k_lo_g, sin_hi_g),
            )
            cache_col = ki * HEAD_DIM
            v_scaled_g = pl.row_expand_mul(
                pl.slice(
                    v_proj_tile,
                    [ROPE_T_GROUP, HEAD_DIM],
                    [ti0, cache_col],
                ),
                input_inv_rms_g,
            )
            q_base = ki * Q_PER_KV
            q_raw_g = pl.row_expand_mul(
                pl.slice(
                    q_proj_tile,
                    [ROPE_T_GROUP, Q_HEAD_BATCH * HEAD_DIM],
                    [ti0, q_base * HEAD_DIM],
                ),
                input_inv_rms_g,
            )
            q_flat = pl.reshape(q_raw_g, [ROPE_Q_ROWS, HEAD_DIM])
            q_sq = pl.reshape(pl.row_sum(pl.mul(q_flat, q_flat)), [ROPE_Q_ROWS, 1])
            q_inv_rms = pl.recip(pl.sqrt(pl.add(pl.mul(q_sq, HEAD_DIM_INV), EPS)))
            q_normed = pl.col_expand_mul(
                pl.row_expand_mul(q_flat, q_inv_rms),
                q_norm_g,
            )
            for dt in pl.range(ROPE_T_GROUP):
                if dt < group_tok:
                    ti = ti0 + dt
                    cache_slot = pl.cast(pl.tensor.read(slot_mapping, [slot_token_p0 + ti]), pl.INDEX)
                    cache_slot_block = cache_slot // BLOCK_SIZE
                    cache_slot_offset = cache_slot - cache_slot_block * BLOCK_SIZE
                    cache_row = layer_cache_base + cache_slot_block * BLOCK_SIZE + cache_slot_offset
                    k_cache_bsnd = pl.assemble(
                        k_cache_bsnd,
                        pl.cast(pl.slice(k_rot_lo_g, [1, HALF_DIM], [dt, 0]), target_type=pl.BF16),
                        [cache_row, cache_col],
                    )
                    k_cache_bsnd = pl.assemble(
                        k_cache_bsnd,
                        pl.cast(pl.slice(k_rot_hi_g, [1, HALF_DIM], [dt, 0]), target_type=pl.BF16),
                        [cache_row, cache_col + HALF_DIM],
                    )
                    v_cache_bsnd = pl.assemble(
                        v_cache_bsnd,
                        pl.cast(pl.slice(v_scaled_g, [1, HEAD_DIM], [dt, 0]), target_type=pl.BF16),
                        [cache_row, cache_col],
                    )
                    q_row0 = dt * Q_HEAD_BATCH
                    q_block = pl.slice(q_normed, [Q_HEAD_BATCH, HEAD_DIM], [q_row0, 0])
                    q_lo = pl.slice(q_block, [Q_HEAD_BATCH, HALF_DIM], [0, 0])
                    q_hi = pl.slice(q_block, [Q_HEAD_BATCH, HALF_DIM], [0, HALF_DIM])
                    cos_lo = pl.slice(cos_lo_g, [1, HALF_DIM], [dt, 0])
                    cos_hi = pl.slice(cos_hi_g, [1, HALF_DIM], [dt, 0])
                    sin_lo = pl.slice(sin_lo_g, [1, HALF_DIM], [dt, 0])
                    sin_hi = pl.slice(sin_hi_g, [1, HALF_DIM], [dt, 0])
                    q_rot_lo = pl.sub(
                        pl.col_expand_mul(q_lo, cos_lo),
                        pl.col_expand_mul(q_hi, sin_lo),
                    )
                    q_rot_hi = pl.add(
                        pl.col_expand_mul(q_hi, cos_hi),
                        pl.col_expand_mul(q_lo, sin_hi),
                    )
                    q_pad_row0 = ti * TOTAL_Q_GROUPS * Q_HEAD_PAD + ki * Q_HEAD_PAD
                    all_q_padded_tile = pl.assemble(
                        all_q_padded_tile,
                        pl.cast(q_rot_lo, target_type=pl.BF16),
                        [q_pad_row0, 0],
                    )
                    all_q_padded_tile = pl.assemble(
                        all_q_padded_tile,
                        pl.cast(q_rot_hi, target_type=pl.BF16),
                        [q_pad_row0, HALF_DIM],
                    )
                    all_q_padded_tile = pl.assemble(
                        all_q_padded_tile,
                        pl.cast(
                            pl.full(
                                [Q_HEAD_PAD - Q_HEAD_BATCH, HEAD_DIM],
                                dtype=pl.FP32,
                                value=0.0,
                            ),
                            target_type=pl.BF16,
                        ),
                        [q_pad_row0 + Q_HEAD_BATCH, 0],
                    )
