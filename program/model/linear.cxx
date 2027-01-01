// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Portable BF16 linear projection family (wave32 WMMA on gfx11, scalar
// reference fallback), adapted from the Qwen3-ASR port. Epilogue 4 applies
// SiLU after BF16 rounding (Qwen3-TTS text projection).

#include "model_math.h"

template <bool HasBias, int Epilogue>
[[loom::inline]] BFloat linear_epilogue(float acc, float bias, float aux) {
  float v = acc;
  if constexpr (HasBias) {
    v = v + bias;
  }
  v = bf16_round(v);
  if constexpr (Epilogue == 1) {
    v = bf16_gelu(v);
  }
  if constexpr (Epilogue == 2 || Epilogue == 3) {
    v = bf16_round(v + aux);
  }
  if constexpr (Epilogue == 4) {
    v = bf16_round(v / (1.0f + loom::scalar::expf(-v)));
  }
  return static_cast<BFloat>(v);
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
static loom::kernel::configuration config_linear() {
  QWEN_TTS_LAUNCH_1024();
}

// --- BF16 projection family: wave32 matrix-core path + portable fallback ---

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_tts.linear")
void qwen_tts_linear_tile(Index rows, Index cols, Index has_bias,
                          Index epilogue, Index wmma_ok,
                          loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output, Index tokens);

[[loom::inline]] BFloat linear_epilogue_dynamic(Index has_bias, Index epilogue,
                                               float acc, float bias_value,
                                               float aux_value) {
  float v = acc;
  if (has_bias != Index{0}) {
    v = v + bias_value;
  }
  v = bf16_round(v);
  if (epilogue == Index{1}) {
    v = bf16_gelu(v);
  }
  if (epilogue == Index{2} || epilogue == Index{3}) {
    v = bf16_round(v + aux_value);
  }
  if (epilogue == Index{4}) {
    v = bf16_round(v / (1.0f + loom::scalar::expf(-v)));
  }
  return static_cast<BFloat>(v);
}

[[loom::inline]] void linear_scalar_publish(
    Index has_bias, Index epilogue, float acc, float b, Index token, Index row,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, const BFloat> rv,
    loom::type::view<loom::type::shape<kTokensPerChunk,
                                       loom::type::dynamic>, const BFloat> pv) {
  float a = 0.0f;
  if (epilogue == Index{2}) {
    a = static_cast<float>(loom::view::load(rv, token, row));
  } else if (epilogue == Index{3}) {
    Index p = token % Index{kTokensPerChunk};
    loom::assume(loom::predicate::range(p, 0, kTokensPerChunk - 1));
    a = static_cast<float>(loom::view::load(pv, p, row));
  }
  loom::view::store(linear_epilogue_dynamic(has_bias, epilogue, acc, b, a), ov,
                    token, row);
}

[[loom::inline]] void linear_scalar_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 1, 1048576));
  loom::assume(loom::predicate::range(cols, 1, 1048576));
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{rows, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux),
      loom::type::indices{tokens, rows});
  auto pv = loom::buffer::view<kTokensPerChunk, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{rows});
  Index groups = (tokens + Index{7}) / Index{8};
  Index total = groups * rows;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index row_max = rows - Index{1};
  Index col_max = cols - Index{1};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % rows;
    Index group = task / rows;
    loom::assume(loom::predicate::range(row, 0, row_max));
    loom::assume(loom::predicate::lt(group, groups));
    Index base = group * Index{8};
    Index last = tokens - Index{1};
    Index t0 = loom::index::min(base + Index{0}, last);
    Index t1 = loom::index::min(base + Index{1}, last);
    Index t2 = loom::index::min(base + Index{2}, last);
    Index t3 = loom::index::min(base + Index{3}, last);
    Index t4 = loom::index::min(base + Index{4}, last);
    Index t5 = loom::index::min(base + Index{5}, last);
    Index t6 = loom::index::min(base + Index{6}, last);
    Index t7 = loom::index::min(base + Index{7}, last);
    loom::assume(loom::predicate::lt(t0, tokens));
    loom::assume(loom::predicate::lt(t1, tokens));
    loom::assume(loom::predicate::lt(t2, tokens));
    loom::assume(loom::predicate::lt(t3, tokens));
    loom::assume(loom::predicate::lt(t4, tokens));
    loom::assume(loom::predicate::lt(t5, tokens));
    loom::assume(loom::predicate::lt(t6, tokens));
    loom::assume(loom::predicate::lt(t7, tokens));
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;
    for (Index k = lane; k < cols; k = k + lanes) {
      loom::assume(loom::predicate::range(k, 0, col_max));
      float w = static_cast<float>(loom::view::load(wv, row, k));
      a0 = a0 + w * static_cast<float>(loom::view::load(iv, t0, k));
      a1 = a1 + w * static_cast<float>(loom::view::load(iv, t1, k));
      a2 = a2 + w * static_cast<float>(loom::view::load(iv, t2, k));
      a3 = a3 + w * static_cast<float>(loom::view::load(iv, t3, k));
      a4 = a4 + w * static_cast<float>(loom::view::load(iv, t4, k));
      a5 = a5 + w * static_cast<float>(loom::view::load(iv, t5, k));
      a6 = a6 + w * static_cast<float>(loom::view::load(iv, t6, k));
      a7 = a7 + w * static_cast<float>(loom::view::load(iv, t7, k));
    }
    float r0 = loom::kernel::workgroup::reduce::addf(a0);
    float r1 = loom::kernel::workgroup::reduce::addf(a1);
    float r2 = loom::kernel::workgroup::reduce::addf(a2);
    float r3 = loom::kernel::workgroup::reduce::addf(a3);
    float r4 = loom::kernel::workgroup::reduce::addf(a4);
    float r5 = loom::kernel::workgroup::reduce::addf(a5);
    float r6 = loom::kernel::workgroup::reduce::addf(a6);
    float r7 = loom::kernel::workgroup::reduce::addf(a7);
    if (lane == Index{0}) {
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      Index o0 = base + Index{0};
      if (o0 < tokens) {
        loom::assume(loom::predicate::lt(o0, tokens));
        linear_scalar_publish(has_bias, epilogue, r0, b, o0, row, ov, rv, pv);
      }
      Index o1 = base + Index{1};
      if (o1 < tokens) {
        loom::assume(loom::predicate::lt(o1, tokens));
        linear_scalar_publish(has_bias, epilogue, r1, b, o1, row, ov, rv, pv);
      }
      Index o2 = base + Index{2};
      if (o2 < tokens) {
        loom::assume(loom::predicate::lt(o2, tokens));
        linear_scalar_publish(has_bias, epilogue, r2, b, o2, row, ov, rv, pv);
      }
      Index o3 = base + Index{3};
      if (o3 < tokens) {
        loom::assume(loom::predicate::lt(o3, tokens));
        linear_scalar_publish(has_bias, epilogue, r3, b, o3, row, ov, rv, pv);
      }
      Index o4 = base + Index{4};
      if (o4 < tokens) {
        loom::assume(loom::predicate::lt(o4, tokens));
        linear_scalar_publish(has_bias, epilogue, r4, b, o4, row, ov, rv, pv);
      }
      Index o5 = base + Index{5};
      if (o5 < tokens) {
        loom::assume(loom::predicate::lt(o5, tokens));
        linear_scalar_publish(has_bias, epilogue, r5, b, o5, row, ov, rv, pv);
      }
      Index o6 = base + Index{6};
      if (o6 < tokens) {
        loom::assume(loom::predicate::lt(o6, tokens));
        linear_scalar_publish(has_bias, epilogue, r6, b, o6, row, ov, rv, pv);
      }
      Index o7 = base + Index{7};
      if (o7 < tokens) {
        loom::assume(loom::predicate::lt(o7, tokens));
        linear_scalar_publish(has_bias, epilogue, r7, b, o7, row, ov, rv, pv);
      }
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_linear_tile)
[[loom::priority(1)]]
void qwen_tts_linear_tile_fallback(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  (void)wmma_ok;
  linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                        aux, output, tokens);
}

// Stores the rows of a 16-row tile from `tok_base` on. If the prompt is no
// multiple of 16, the last tile starts early and repeats rows of the one before
// it. Each row must be stored once: epilogue 2 adds in place in the prefill, so
// a second store would add the projection twice.
[[loom::inline]] void wmma_publish_tile(
    Index tokens, Index tok_base, Index row_base, Index origin_row,
    Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::view<loom::type::shape<16, 16>, float> scratch,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov,
    Index rows) {
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux),
      loom::type::indices{tokens, rows});
  auto pv = loom::buffer::view<kTokensPerChunk, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{rows});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index idx = lane; idx < Index{256}; idx = idx + lanes) {
    Index r = idx / Index{16};
    Index c = idx % Index{16};
    Index token = origin_row + r;
    if (token < tokens && token >= tok_base) {
      loom::assume(loom::predicate::lt(token, tokens));
      loom::assume(loom::predicate::range(c, 0, 15));
      Index row = row_base + c;
      loom::assume(loom::predicate::lt(row, rows));
      float value = loom::view::load(scratch, r, c);
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      float a = 0.0f;
      if (epilogue == Index{2}) {
        a = static_cast<float>(loom::view::load(rv, token, row));
      } else if (epilogue == Index{3}) {
        Index p = token % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p, 0, kTokensPerChunk - 1));
        a = static_cast<float>(loom::view::load(pv, p, row));
      }
      loom::view::store(
          linear_epilogue_dynamic(has_bias, epilogue, value, b, a),
          ov, token, row);
    }
  }
}

template <int MTiles>
[[loom::inline]] void wmma_linear_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  loom::assume(loom::predicate::range(tokens, 16, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto layout = loom::encoding::layout::strided(1u, cols);
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{cols, rows}, layout);
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto* scratch_ptr = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto scratch = loom::buffer::view<16, 16>(scratch_ptr, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index m_tiles = (tokens + Index{MTiles * 16 - 1}) / Index{MTiles * 16};
  Index n_tiles = rows / Index{16};
  Index total = m_tiles * n_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index shape16 = Index{16};
  Index row_last = rows - Index{16};
  Index col_last = cols - Index{16};
  auto tile_shape = loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index n_tile = task % n_tiles;
    Index m_group = task / n_tiles;
    Index row_base = n_tile * shape16;
    Index tok_base = m_group * Index{MTiles * 16};
    loom::assume(loom::predicate::range(row_base, 0, row_last));
    loom::assume(loom::predicate::lt(m_group, m_tiles));
    Index last_start = tokens - Index{16};
    Index origin0 = loom::index::min(tok_base, last_start);
    loom::assume(loom::predicate::range(origin0, 0, last_start));
    if constexpr (MTiles == 1) {
      auto acc0 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      for (Index k = Index{0}; k < cols; k = k + shape16) {
        loom::assume(loom::predicate::range(k, 0, col_last));
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            wv, loom::type::indices{k, row_base}, tile_shape);
        auto lhs = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        acc0 = loom::vector::mma(lhs, rhs, acc0);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc0, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      lds_wg_barrier();
      wmma_publish_tile(tokens, tok_base, row_base, origin0, has_bias,
                        epilogue, bias, aux, scratch, ov, rows);
      lds_wg_barrier();
    } else {
      Index origin1 = loom::index::min(tok_base + Index{16}, last_start);
      loom::assume(loom::predicate::range(origin1, 0, last_start));
      auto acc0 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      auto acc1 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      for (Index k = Index{0}; k < cols; k = k + shape16) {
        loom::assume(loom::predicate::range(k, 0, col_last));
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            wv, loom::type::indices{k, row_base}, tile_shape);
        auto lhs0 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        auto lhs1 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin1, k}, tile_shape);
        acc0 = loom::vector::mma(lhs0, rhs, acc0);
        acc1 = loom::vector::mma(lhs1, rhs, acc1);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc0, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      lds_wg_barrier();
      wmma_publish_tile(tokens, tok_base, row_base, origin0, has_bias,
                        epilogue, bias, aux, scratch, ov, rows);
      lds_wg_barrier();
      if (tok_base + Index{16} < tokens) {
        loom::vector::fragment::store<loom::vector::fragment::role::result>(
            acc1, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
        lds_wg_barrier();
        wmma_publish_tile(tokens, tok_base + Index{16}, row_base, origin1,
                          has_bias, epilogue, bias, aux, scratch, ov, rows);
        lds_wg_barrier();
      }
    }
    (void)lane;
    (void)lanes;
  }
}

#ifndef QWEN_TTS_PREFILL_VARIANT
#define QWEN_TTS_PREFILL_VARIANT 2
#endif

#if QWEN_TTS_PREFILL_VARIANT != 2 || defined(QWEN_TTS_EXPORT_PREFILL_VARIANTS)
// Products from 33 tokens on, for `cols` that are a multiple of 64. A wave copies
// four 16 x 16 blocks of weights at a time into workgroup memory, with loads that
// cover whole 128-byte lines, and requests the input for all four blocks before
// it waits. Each sum takes its columns in the order of wmma_linear_dynamic, so
// the results are the same bits.
[[loom::inline]] void wmma_linear_wide(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 64, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 64));
  loom::assume(loom::predicate::range(tokens, 16, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto pairs = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const int>(weight),
      loom::type::indices{rows, cols / Index{2}});
  auto* scratch_ptr = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto scratch = loom::buffer::view<16, 16>(scratch_ptr, {});
  auto* block_ptr = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{1024});
  auto block_rows = loom::buffer::view<64, 16>(block_ptr, {});
  auto blocks = loom::buffer::view<16, 64>(
      block_ptr, {}, loom::encoding::layout::strided(1u, Index{16}));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index shape16 = Index{16};
  Index m_tiles = (tokens + Index{63}) / Index{64};
  Index n_tiles = rows / shape16;
  Index total = m_tiles * n_tiles;
  Index row_last = rows - Index{16};
  Index row_end = rows - Index{12};
  Index col_last = cols - Index{64};
  Index last_start = tokens - Index{16};
  auto tile_shape = loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#define WIDE_LHS(ORIGIN, BLOCK)                                               \
  loom::vector::fragment::load<loom::vector::fragment::role::lhs, BFloat16>(  \
      iv, loom::type::indices{ORIGIN, k + Index{16 * (BLOCK)}}, tile_shape)
#define WIDE_STORE(WORDS, ROW)                                                \
  loom::vector::store(__builtin_bit_cast(BFloat8, WORDS), block_rows,         \
                      loom::type::indices{slot + Index{ROW}, half})
#define WIDE_SUM(BLOCK)                                                       \
  auto rhs##BLOCK = loom::vector::fragment::load<                             \
      loom::vector::fragment::role::rhs, BFloat16>(                           \
      blocks, loom::type::indices{Index{0}, Index{16 * (BLOCK)}}, tile_shape); \
  acc0 = loom::vector::mma(a0##BLOCK, rhs##BLOCK, acc0);                      \
  acc1 = loom::vector::mma(a1##BLOCK, rhs##BLOCK, acc1);                      \
  acc2 = loom::vector::mma(a2##BLOCK, rhs##BLOCK, acc2);                      \
  acc3 = loom::vector::mma(a3##BLOCK, rhs##BLOCK, acc3)
#define WIDE_PUBLISH(ACC, FIRST, ORIGIN)                                      \
  do {                                                                        \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(      \
        ACC, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);   \
    lds_wg_barrier();                                                         \
    wmma_publish_tile(tokens, FIRST, row_base, ORIGIN, has_bias, epilogue,    \
                      bias, aux, scratch, ov, rows);                          \
    lds_wg_barrier();                                                         \
  } while (0)
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total;
       task = task + static_cast<Index>(loom::kernel::workgroup::count.x)) {
    loom::assume(loom::predicate::lt(task, total));
    Index row_base = task % n_tiles * shape16;
    Index tok_base = task / n_tiles * Index{64};
    loom::assume(loom::predicate::range(row_base, 0, row_last));
    Index origin0 = loom::index::min(tok_base, last_start);
    Index origin1 = loom::index::min(tok_base + Index{16}, last_start);
    Index origin2 = loom::index::min(tok_base + Index{32}, last_start);
    Index origin3 = loom::index::min(tok_base + Index{48}, last_start);
    loom::assume(loom::predicate::range(origin0, 0, last_start));
    loom::assume(loom::predicate::range(origin1, 0, last_start));
    loom::assume(loom::predicate::range(origin2, 0, last_start));
    loom::assume(loom::predicate::range(origin3, 0, last_start));
    auto acc0 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (Index k = Index{0}; k < cols; k = k + Index{64}) {
      loom::assume(loom::predicate::range(k, 0, col_last));
      // Each lane reads 16 bytes of every fourth row, eight lanes one line.
      Index line = lane >> Index{3};
      Index part = lane & Index{7};
      Index slot = (part >> Index{1}) * Index{16} + line;
      Index half = (part & Index{1}) * Index{8};
      Index pair = k / Index{2} + part * Index{4};
      Index row = row_base + line;
      loom::assume(loom::predicate::lt(row, row_end));
      Int4 w0 = loom::vector::load<Int4>(pairs, loom::type::indices{row, pair});
      Int4 w1 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{4}, pair});
      Int4 w2 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{8}, pair});
      Int4 w3 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{12}, pair});
      auto a00 = WIDE_LHS(origin0, 0);
      auto a01 = WIDE_LHS(origin0, 1);
      auto a02 = WIDE_LHS(origin0, 2);
      auto a03 = WIDE_LHS(origin0, 3);
      auto a10 = WIDE_LHS(origin1, 0);
      auto a11 = WIDE_LHS(origin1, 1);
      auto a12 = WIDE_LHS(origin1, 2);
      auto a13 = WIDE_LHS(origin1, 3);
      auto a20 = WIDE_LHS(origin2, 0);
      auto a21 = WIDE_LHS(origin2, 1);
      auto a22 = WIDE_LHS(origin2, 2);
      auto a23 = WIDE_LHS(origin2, 3);
      auto a30 = WIDE_LHS(origin3, 0);
      auto a31 = WIDE_LHS(origin3, 1);
      auto a32 = WIDE_LHS(origin3, 2);
      auto a33 = WIDE_LHS(origin3, 3);
      WIDE_STORE(w0, 0);
      WIDE_STORE(w1, 4);
      WIDE_STORE(w2, 8);
      WIDE_STORE(w3, 12);
      lds_wg_barrier();
      WIDE_SUM(0);
      WIDE_SUM(1);
      WIDE_SUM(2);
      WIDE_SUM(3);
      lds_wg_barrier();
    }
    WIDE_PUBLISH(acc0, tok_base, origin0);
    if (tok_base + Index{16} < tokens)
      WIDE_PUBLISH(acc1, tok_base + Index{16}, origin1);
    if (tok_base + Index{32} < tokens)
      WIDE_PUBLISH(acc2, tok_base + Index{32}, origin2);
    if (tok_base + Index{48} < tokens)
      WIDE_PUBLISH(acc3, tok_base + Index{48}, origin3);
  }
#undef WIDE_LHS
#undef WIDE_STORE
#undef WIDE_SUM
#undef WIDE_PUBLISH
}
#endif

#if QWEN_TTS_PREFILL_VARIANT == 1 || defined(QWEN_TTS_EXPORT_PREFILL_VARIANTS)
// Variant A (tokens >= 65, cols % 64 == 0): identical tile compute and bit-exact
// accumulation order as wmma_linear_wide, but traverses output rows outermost
// (n_tile = task / m_tiles, m_group = task % m_tiles) so workgroups needing the
// same 16-row weight tile run side by side and share weights in L2/MALL.
// Callers keep tokens <= 64 on the untouched wmma_linear_wide path.
[[loom::inline]] void wmma_linear_wide_l2order(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 64, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 64));
  loom::assume(loom::predicate::range(tokens, 65, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto pairs = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const int>(weight),
      loom::type::indices{rows, cols / Index{2}});
  auto* scratch_ptr = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto scratch = loom::buffer::view<16, 16>(scratch_ptr, {});
  auto* block_ptr = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{1024});
  auto block_rows = loom::buffer::view<64, 16>(block_ptr, {});
  auto blocks = loom::buffer::view<16, 64>(
      block_ptr, {}, loom::encoding::layout::strided(1u, Index{16}));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index shape16 = Index{16};
  Index m_tiles = (tokens + Index{63}) / Index{64};
  Index n_tiles = rows / shape16;
  Index total = m_tiles * n_tiles;
  Index row_last = rows - Index{16};
  Index row_end = rows - Index{12};
  Index col_last = cols - Index{64};
  Index last_start = tokens - Index{16};
  auto tile_shape = loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#define WIDE_A_LHS(ORIGIN, BLOCK)                                             \
  loom::vector::fragment::load<loom::vector::fragment::role::lhs, BFloat16>(  \
      iv, loom::type::indices{ORIGIN, k + Index{16 * (BLOCK)}}, tile_shape)
#define WIDE_A_STORE(WORDS, ROW)                                              \
  loom::vector::store(__builtin_bit_cast(BFloat8, WORDS), block_rows,         \
                      loom::type::indices{slot + Index{ROW}, half})
#define WIDE_A_SUM(BLOCK)                                                     \
  auto rhs##BLOCK = loom::vector::fragment::load<                             \
      loom::vector::fragment::role::rhs, BFloat16>(                           \
      blocks, loom::type::indices{Index{0}, Index{16 * (BLOCK)}}, tile_shape); \
  acc0 = loom::vector::mma(a0##BLOCK, rhs##BLOCK, acc0);                      \
  acc1 = loom::vector::mma(a1##BLOCK, rhs##BLOCK, acc1);                      \
  acc2 = loom::vector::mma(a2##BLOCK, rhs##BLOCK, acc2);                      \
  acc3 = loom::vector::mma(a3##BLOCK, rhs##BLOCK, acc3)
#define WIDE_A_PUBLISH(ACC, FIRST, ORIGIN)                                    \
  do {                                                                        \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(      \
        ACC, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);   \
    lds_wg_barrier();                                                         \
    wmma_publish_tile(tokens, FIRST, row_base, ORIGIN, has_bias, epilogue,    \
                      bias, aux, scratch, ov, rows);                          \
    lds_wg_barrier();                                                         \
  } while (0)
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total;
       task = task + static_cast<Index>(loom::kernel::workgroup::count.x)) {
    loom::assume(loom::predicate::lt(task, total));
    // N-outer, M-inner: waves sharing the same weight rows execute together.
    Index n_tile = task / m_tiles;
    Index m_group = task % m_tiles;
    Index row_base = n_tile * shape16;
    Index tok_base = m_group * Index{64};
    loom::assume(loom::predicate::range(row_base, 0, row_last));
    Index origin0 = loom::index::min(tok_base, last_start);
    Index origin1 = loom::index::min(tok_base + Index{16}, last_start);
    Index origin2 = loom::index::min(tok_base + Index{32}, last_start);
    Index origin3 = loom::index::min(tok_base + Index{48}, last_start);
    loom::assume(loom::predicate::range(origin0, 0, last_start));
    loom::assume(loom::predicate::range(origin1, 0, last_start));
    loom::assume(loom::predicate::range(origin2, 0, last_start));
    loom::assume(loom::predicate::range(origin3, 0, last_start));
    auto acc0 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (Index k = Index{0}; k < cols; k = k + Index{64}) {
      loom::assume(loom::predicate::range(k, 0, col_last));
      Index line = lane >> Index{3};
      Index part = lane & Index{7};
      Index slot = (part >> Index{1}) * Index{16} + line;
      Index half = (part & Index{1}) * Index{8};
      Index pair = k / Index{2} + part * Index{4};
      Index row = row_base + line;
      loom::assume(loom::predicate::lt(row, row_end));
      Int4 w0 = loom::vector::load<Int4>(pairs, loom::type::indices{row, pair});
      Int4 w1 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{4}, pair});
      Int4 w2 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{8}, pair});
      Int4 w3 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{12}, pair});
      auto a00 = WIDE_A_LHS(origin0, 0);
      auto a01 = WIDE_A_LHS(origin0, 1);
      auto a02 = WIDE_A_LHS(origin0, 2);
      auto a03 = WIDE_A_LHS(origin0, 3);
      auto a10 = WIDE_A_LHS(origin1, 0);
      auto a11 = WIDE_A_LHS(origin1, 1);
      auto a12 = WIDE_A_LHS(origin1, 2);
      auto a13 = WIDE_A_LHS(origin1, 3);
      auto a20 = WIDE_A_LHS(origin2, 0);
      auto a21 = WIDE_A_LHS(origin2, 1);
      auto a22 = WIDE_A_LHS(origin2, 2);
      auto a23 = WIDE_A_LHS(origin2, 3);
      auto a30 = WIDE_A_LHS(origin3, 0);
      auto a31 = WIDE_A_LHS(origin3, 1);
      auto a32 = WIDE_A_LHS(origin3, 2);
      auto a33 = WIDE_A_LHS(origin3, 3);
      WIDE_A_STORE(w0, 0);
      WIDE_A_STORE(w1, 4);
      WIDE_A_STORE(w2, 8);
      WIDE_A_STORE(w3, 12);
      lds_wg_barrier();
      WIDE_A_SUM(0);
      WIDE_A_SUM(1);
      WIDE_A_SUM(2);
      WIDE_A_SUM(3);
      lds_wg_barrier();
    }
    WIDE_A_PUBLISH(acc0, tok_base, origin0);
    if (tok_base + Index{16} < tokens)
      WIDE_A_PUBLISH(acc1, tok_base + Index{16}, origin1);
    if (tok_base + Index{32} < tokens)
      WIDE_A_PUBLISH(acc2, tok_base + Index{32}, origin2);
    if (tok_base + Index{48} < tokens)
      WIDE_A_PUBLISH(acc3, tok_base + Index{48}, origin3);
  }
#undef WIDE_A_LHS
#undef WIDE_A_STORE
#undef WIDE_A_SUM
#undef WIDE_A_PUBLISH
}
#endif


#if QWEN_TTS_PREFILL_VARIANT == 2 || defined(QWEN_TTS_EXPORT_PREFILL_VARIANTS)
// Round 3 streamed K=64 prefill tile (M=64, N=16, K=64 full 128-byte weight
// cachelines with pipelined 1xK16 LHS prefetch). Cuts VGPRs from 216 (4 waves)
// to 96 (10 waves/SIMD, 2.5x occupancy), shrinks code size ~3.7x, cuts max
// outstanding vmem loads from 34 to 10, and keeps exact k=0,16,32,48 WMMA order.
[[loom::inline]] void wmma_linear_wide_stream(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 64, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 64));
  loom::assume(loom::predicate::range(tokens, 33, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto pairs = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const int>(weight),
      loom::type::indices{rows, cols / Index{2}});
  auto* scratch_ptr = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto scratch = loom::buffer::view<16, 16>(scratch_ptr, {});
  auto* block_ptr = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{1024});
  auto block_rows = loom::buffer::view<64, 16>(block_ptr, {});
  auto blocks = loom::buffer::view<16, 64>(
      block_ptr, {}, loom::encoding::layout::strided(1u, Index{16}));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index shape16 = Index{16};
  Index m_tiles = (tokens + Index{63}) / Index{64};
  Index n_tiles = rows / shape16;
  Index total = m_tiles * n_tiles;
  Index row_last = rows - Index{16};
  Index row_end = rows - Index{12};
  Index col_last = cols - Index{64};
  Index last_start = tokens - Index{16};
  Index line = lane >> Index{3};
  Index part = lane & Index{7};
  Index slot = (part >> Index{1}) * Index{16} + line;
  Index half = (part & Index{1}) * Index{8};
  auto tile_shape = loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#define STR_LHS(ORIGIN, BK)                                                   \
  loom::vector::fragment::load<loom::vector::fragment::role::lhs, BFloat16>(  \
      iv, loom::type::indices{ORIGIN, k + Index{BK}}, tile_shape)
#define STR_STORE(WORDS, ROW)                                                 \
  loom::vector::store(__builtin_bit_cast(BFloat8, WORDS), block_rows,         \
                      loom::type::indices{slot + Index{ROW}, half})
#define STR_PUBLISH(ACC, FIRST, ORIGIN)                                       \
  do {                                                                        \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(      \
        ACC, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);   \
    lds_wg_barrier();                                                         \
    wmma_publish_tile(tokens, FIRST, row_base, ORIGIN, has_bias, epilogue,    \
                      bias, aux, scratch, ov, rows);                          \
    lds_wg_barrier();                                                         \
  } while (0)
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total;
       task = task + static_cast<Index>(loom::kernel::workgroup::count.x)) {
    loom::assume(loom::predicate::lt(task, total));
    Index n_tile = (m_tiles == Index{1}) ? task : (task / m_tiles);
    Index m_group = (m_tiles == Index{1}) ? Index{0} : (task % m_tiles);
    Index row_base = n_tile * shape16;
    Index tok_base = m_group * Index{64};
    loom::assume(loom::predicate::range(row_base, 0, row_last));
    Index o0 = loom::index::min(tok_base, last_start);
    Index o1 = loom::index::min(tok_base + Index{16}, last_start);
    Index o2 = loom::index::min(tok_base + Index{32}, last_start);
    Index o3 = loom::index::min(tok_base + Index{48}, last_start);
    loom::assume(loom::predicate::range(o0, 0, last_start));
    loom::assume(loom::predicate::range(o1, 0, last_start));
    loom::assume(loom::predicate::range(o2, 0, last_start));
    loom::assume(loom::predicate::range(o3, 0, last_start));
    auto acc0 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc1 = acc0, acc2 = acc0, acc3 = acc0;
    Index row = row_base + line;
    loom::assume(loom::predicate::lt(row, row_end));
    for (Index k = Index{0}; k < cols; k = k + Index{64}) {
      loom::assume(loom::predicate::range(k, 0, col_last));
      Index pair = k / Index{2} + part * Index{4};
      Int4 w0 = loom::vector::load<Int4>(pairs, loom::type::indices{row, pair});
      Int4 w1 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{4}, pair});
      Int4 w2 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{8}, pair});
      Int4 w3 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{12}, pair});
      auto a0 = STR_LHS(o0, 0);
      auto a1 = STR_LHS(o1, 0);
      auto a2 = STR_LHS(o2, 0);
      auto a3 = STR_LHS(o3, 0);
      STR_STORE(w0, 0);
      STR_STORE(w1, 4);
      STR_STORE(w2, 8);
      STR_STORE(w3, 12);
      lds_wg_barrier();
      auto r0 = loom::vector::fragment::load<
          loom::vector::fragment::role::rhs, BFloat16>(
          blocks, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      acc0 = loom::vector::mma(a0, r0, acc0);
      acc1 = loom::vector::mma(a1, r0, acc1);
      acc2 = loom::vector::mma(a2, r0, acc2);
      acc3 = loom::vector::mma(a3, r0, acc3);
      for (Index bk = Index{16}; bk < Index{64}; bk = bk + Index{16}) {
        loom::assume(loom::predicate::range(bk, 16, 48));
        auto b0 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{o0, k + bk}, tile_shape);
        auto b1 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{o1, k + bk}, tile_shape);
        auto b2 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{o2, k + bk}, tile_shape);
        auto b3 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{o3, k + bk}, tile_shape);
        auto rk = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            blocks, loom::type::indices{Index{0}, bk}, tile_shape);
        acc0 = loom::vector::mma(b0, rk, acc0);
        acc1 = loom::vector::mma(b1, rk, acc1);
        acc2 = loom::vector::mma(b2, rk, acc2);
        acc3 = loom::vector::mma(b3, rk, acc3);
      }
      lds_wg_barrier();
    }
    STR_PUBLISH(acc0, tok_base, o0);
    if (tok_base + Index{16} < tokens)
      STR_PUBLISH(acc1, tok_base + Index{16}, o1);
    if (tok_base + Index{32} < tokens)
      STR_PUBLISH(acc2, tok_base + Index{32}, o2);
    if (tok_base + Index{48} < tokens)
      STR_PUBLISH(acc3, tok_base + Index{48}, o3);
  }
#undef STR_LHS
#undef STR_STORE
#undef STR_PUBLISH
}

// Round 3 single-pass M=96 prefill tile (65 <= tokens <= 96, cols % 64 == 0).
// Full 128-byte coalesced weight loads overlapped with bk=0 LHS BEFORE the
// barrier (fixing var_b's stall), pipelined 1xK16 LHS prefetch for bk=16,32,48.
// Reads EVERY weight matrix ONCE (1x instead of 2x) for 84-token prompts with
// 128 VGPRs (8 waves/SIMD, 2x var_a occupancy) and 0 spills.
[[loom::inline]] void wmma_linear_wide_m96(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 64, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 64));
  loom::assume(loom::predicate::range(tokens, 65, 96));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto pairs = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const int>(weight),
      loom::type::indices{rows, cols / Index{2}});
  auto* scratch_ptr = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto scratch = loom::buffer::view<16, 16>(scratch_ptr, {});
  auto* block_ptr = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{1024});
  auto block_rows = loom::buffer::view<64, 16>(block_ptr, {});
  auto blocks = loom::buffer::view<16, 64>(
      block_ptr, {}, loom::encoding::layout::strided(1u, Index{16}));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index shape16 = Index{16};
  Index n_tiles = rows / shape16;
  Index row_last = rows - Index{16};
  Index row_end = rows - Index{12};
  Index col_last = cols - Index{64};
  Index last_start = tokens - Index{16};
  Index o0 = Index{0}, o1 = Index{16}, o2 = Index{32}, o3 = Index{48};
  Index o4 = loom::index::min(Index{64}, last_start);
  Index o5 = loom::index::min(Index{80}, last_start);
  loom::assume(loom::predicate::range(o0, 0, last_start));
  loom::assume(loom::predicate::range(o1, 0, last_start));
  loom::assume(loom::predicate::range(o2, 0, last_start));
  loom::assume(loom::predicate::range(o3, 0, last_start));
  loom::assume(loom::predicate::range(o4, 0, last_start));
  loom::assume(loom::predicate::range(o5, 0, last_start));
  Index line = lane >> Index{3};
  Index part = lane & Index{7};
  Index slot = (part >> Index{1}) * Index{16} + line;
  Index half = (part & Index{1}) * Index{8};
  auto tile_shape = loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#define M96_LHS(ORIGIN, BK)                                                   \
  loom::vector::fragment::load<loom::vector::fragment::role::lhs, BFloat16>(  \
      iv, loom::type::indices{ORIGIN, k + (BK)}, tile_shape)
#define M96_STORE(WORDS, ROW)                                                 \
  loom::vector::store(__builtin_bit_cast(BFloat8, WORDS), block_rows,         \
                      loom::type::indices{slot + Index{ROW}, half})
#define M96_PUBLISH(ACC, FIRST, ORIGIN)                                       \
  do {                                                                        \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(      \
        ACC, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);   \
    lds_wg_barrier();                                                         \
    wmma_publish_tile(tokens, FIRST, row_base, ORIGIN, has_bias, epilogue,    \
                      bias, aux, scratch, ov, rows);                          \
    lds_wg_barrier();                                                         \
  } while (0)
  for (Index n_tile = static_cast<Index>(loom::kernel::workgroup::id.x);
       n_tile < n_tiles;
       n_tile = n_tile + static_cast<Index>(loom::kernel::workgroup::count.x)) {
    loom::assume(loom::predicate::lt(n_tile, n_tiles));
    Index row_base = n_tile * shape16;
    loom::assume(loom::predicate::range(row_base, 0, row_last));
    auto acc0 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc1 = acc0, acc2 = acc0, acc3 = acc0, acc4 = acc0, acc5 = acc0;
    Index row = row_base + line;
    loom::assume(loom::predicate::lt(row, row_end));
    for (Index k = Index{0}; k < cols; k = k + Index{64}) {
      loom::assume(loom::predicate::range(k, 0, col_last));
      Index pair = k / Index{2} + part * Index{4};
      Int4 w0 = loom::vector::load<Int4>(pairs, loom::type::indices{row, pair});
      Int4 w1 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{4}, pair});
      Int4 w2 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{8}, pair});
      Int4 w3 = loom::vector::load<Int4>(
          pairs, loom::type::indices{row + Index{12}, pair});
      auto a0 = M96_LHS(o0, Index{0});
      auto a1 = M96_LHS(o1, Index{0});
      auto a2 = M96_LHS(o2, Index{0});
      auto a3 = M96_LHS(o3, Index{0});
      auto a4 = M96_LHS(o4, Index{0});
      auto a5 = M96_LHS(o5, Index{0});
      M96_STORE(w0, 0);
      M96_STORE(w1, 4);
      M96_STORE(w2, 8);
      M96_STORE(w3, 12);
      lds_wg_barrier();
      auto r0 = loom::vector::fragment::load<
          loom::vector::fragment::role::rhs, BFloat16>(
          blocks, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      acc0 = loom::vector::mma(a0, r0, acc0);
      acc1 = loom::vector::mma(a1, r0, acc1);
      acc2 = loom::vector::mma(a2, r0, acc2);
      acc3 = loom::vector::mma(a3, r0, acc3);
      acc4 = loom::vector::mma(a4, r0, acc4);
      acc5 = loom::vector::mma(a5, r0, acc5);
      for (Index bk = Index{16}; bk < Index{64}; bk = bk + Index{16}) {
        loom::assume(loom::predicate::range(bk, 16, 48));
        auto b0 = M96_LHS(o0, bk);
        auto b1 = M96_LHS(o1, bk);
        auto b2 = M96_LHS(o2, bk);
        auto b3 = M96_LHS(o3, bk);
        auto b4 = M96_LHS(o4, bk);
        auto b5 = M96_LHS(o5, bk);
        auto r = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            blocks, loom::type::indices{Index{0}, bk}, tile_shape);
        acc0 = loom::vector::mma(b0, r, acc0);
        acc1 = loom::vector::mma(b1, r, acc1);
        acc2 = loom::vector::mma(b2, r, acc2);
        acc3 = loom::vector::mma(b3, r, acc3);
        acc4 = loom::vector::mma(b4, r, acc4);
        acc5 = loom::vector::mma(b5, r, acc5);
      }
      lds_wg_barrier();
    }
    M96_PUBLISH(acc0, Index{0}, o0);
    M96_PUBLISH(acc1, Index{16}, o1);
    M96_PUBLISH(acc2, Index{32}, o2);
    M96_PUBLISH(acc3, Index{48}, o3);
    M96_PUBLISH(acc4, Index{64}, o4);
    if (tokens > Index{80})
      M96_PUBLISH(acc5, Index{80}, o5);
  }
#undef M96_LHS
#undef M96_STORE
#undef M96_PUBLISH
}
#endif

// Vectorized BFloat8 small-M (2 <= tokens < 16) wave32 GEMV for gfx11.
// Reuses each weight BFloat8 load across 2 (tokens == 2 fast path, e.g.
// predictor step 0) or up to 4 tokens per pass with pure wave-local
// subgroup::reduce::addf (zero LDS, zero barriers).
[[loom::inline]] void linear_vec_smallm_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 1, 1048576));
  loom::assume(loom::predicate::range(cols, 8, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 8));
  loom::assume(loom::predicate::range(tokens, 1, 15));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{rows, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux),
      loom::type::indices{tokens, rows});
  auto pv = loom::buffer::view<kTokensPerChunk, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{rows});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index col_vec_max = cols - Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (tokens == Index{2}) {
    Index k_steps = (cols + Index{255}) / Index{256};
    Index k_off = global_wave % k_steps;
    for (Index row = global_wave; row < rows; row = row + wave_stride) {
      loom::assume(loom::predicate::ge(row, Index{0}));
      loom::assume(loom::predicate::lt(row, rows));
      Float8 s0 = zero;
      Float8 s1 = zero;
      for (Index ks = Index{0}; ks < k_steps; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= k_steps) step = step - k_steps;
        Index c = step * Index{256} + sub_lane * Index{8};
        if (c < cols) {
          loom::assume(loom::predicate::range(c, 0, col_vec_max));
          BFloat8 w = loom::vector::load<BFloat8>(wv, loom::type::indices{row, c});
          BFloat8 x0 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
          BFloat8 x1 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c});
          Float8 wf = loom::convert<Float8>(w);
          s0 = vector_fmaf(wf, loom::convert<Float8>(x0), s0);
          s1 = vector_fmaf(wf, loom::convert<Float8>(x1), s1);
        }
      }
      float r0 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(s0, 0.0f));
      float r1 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(s1, 0.0f));
      if (sub_lane == Index{0}) {
        float b = 0.0f;
        if (has_bias != Index{0}) {
          b = static_cast<float>(loom::view::load(bv, row));
        }
        linear_scalar_publish(has_bias, epilogue, r0, b, Index{0}, row, ov, rv, pv);
        linear_scalar_publish(has_bias, epilogue, r1, b, Index{1}, row, ov, rv, pv);
      }
    }
  } else {
    Index last_t = tokens - Index{1};
    for (Index row = global_wave; row < rows; row = row + wave_stride) {
      loom::assume(loom::predicate::ge(row, Index{0}));
      loom::assume(loom::predicate::lt(row, rows));
      float b = 0.0f;
      if (sub_lane == Index{0} && has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      for (Index tbase = Index{0}; tbase < tokens; tbase = tbase + Index{4}) {
        Index t0 = tbase;
        Index t1 = loom::index::min(tbase + Index{1}, last_t);
        Index t2 = loom::index::min(tbase + Index{2}, last_t);
        Index t3 = loom::index::min(tbase + Index{3}, last_t);
        loom::assume(loom::predicate::range(t0, 0, last_t));
        loom::assume(loom::predicate::range(t1, 0, last_t));
        loom::assume(loom::predicate::range(t2, 0, last_t));
        loom::assume(loom::predicate::range(t3, 0, last_t));
        Float8 s0 = zero;
        Float8 s1 = zero;
        Float8 s2 = zero;
        Float8 s3 = zero;
        for (Index c = sub_lane * Index{8}; c < cols; c = c + Index{256}) {
          loom::assume(loom::predicate::range(c, 0, col_vec_max));
          BFloat8 w = loom::vector::load<BFloat8>(wv, loom::type::indices{row, c});
          BFloat8 x0 = loom::vector::load<BFloat8>(iv, loom::type::indices{t0, c});
          BFloat8 x1 = loom::vector::load<BFloat8>(iv, loom::type::indices{t1, c});
          BFloat8 x2 = loom::vector::load<BFloat8>(iv, loom::type::indices{t2, c});
          BFloat8 x3 = loom::vector::load<BFloat8>(iv, loom::type::indices{t3, c});
          Float8 wf = loom::convert<Float8>(w);
          s0 = vector_fmaf(wf, loom::convert<Float8>(x0), s0);
          s1 = vector_fmaf(wf, loom::convert<Float8>(x1), s1);
          s2 = vector_fmaf(wf, loom::convert<Float8>(x2), s2);
          s3 = vector_fmaf(wf, loom::convert<Float8>(x3), s3);
        }
        float r0 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s0, 0.0f));
        float r1 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s1, 0.0f));
        float r2 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s2, 0.0f));
        float r3 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s3, 0.0f));
        if (sub_lane == Index{0}) {
          linear_scalar_publish(has_bias, epilogue, r0, b, t0, row, ov, rv, pv);
          Index o1 = tbase + Index{1};
          if (o1 < tokens) {
            loom::assume(loom::predicate::lt(o1, tokens));
            linear_scalar_publish(has_bias, epilogue, r1, b, o1, row, ov, rv, pv);
          }
          Index o2 = tbase + Index{2};
          if (o2 < tokens) {
            loom::assume(loom::predicate::lt(o2, tokens));
            linear_scalar_publish(has_bias, epilogue, r2, b, o2, row, ov, rv, pv);
          }
          Index o3 = tbase + Index{3};
          if (o3 < tokens) {
            loom::assume(loom::predicate::lt(o3, tokens));
            linear_scalar_publish(has_bias, epilogue, r3, b, o3, row, ov, rv, pv);
          }
        }
      }
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_linear_tile)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_linear_tile_wave32(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  if (tokens < Index{16}) {
    if (cols >= Index{8} && (cols % Index{8}) == Index{0}) {
      linear_vec_smallm_dynamic(rows, cols, has_bias, epilogue, input, weight,
                                bias, aux, output, tokens);
    } else {
      linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                            aux, output, tokens);
    }
  } else if (wmma_ok == Index{0}) {
    linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                          aux, output, tokens);
  } else if (tokens == Index{16}) {
    wmma_linear_dynamic<1>(rows, cols, has_bias, epilogue, input, weight,
                           bias, aux, output, tokens);
  } else if (tokens <= Index{32} || cols % Index{64} != Index{0}) {
    wmma_linear_dynamic<2>(rows, cols, has_bias, epilogue, input, weight,
                           bias, aux, output, tokens);
#if QWEN_TTS_PREFILL_VARIANT == 0
  } else {
    wmma_linear_wide(rows, cols, has_bias, epilogue, input, weight, bias, aux,
                     output, tokens);
  }
#elif QWEN_TTS_PREFILL_VARIANT == 1
  } else if (tokens <= Index{64}) {
    wmma_linear_wide(rows, cols, has_bias, epilogue, input, weight, bias, aux,
                     output, tokens);
  } else {
    wmma_linear_wide_l2order(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  }
#else
  } else if (tokens <= Index{64} || tokens > Index{96}) {
    wmma_linear_wide_stream(rows, cols, has_bias, epilogue, input, weight,
                            bias, aux, output, tokens);
  } else {
    wmma_linear_wide_m96(rows, cols, has_bias, epilogue, input, weight, bias,
                         aux, output, tokens);
  }
#endif
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void linear_body(loom::type::buffer<const BFloat> input,
                                  loom::type::buffer<const BFloat> weight,
                                  loom::type::buffer<const BFloat> bias,
                                  loom::type::buffer<const BFloat> aux,
                                  loom::type::buffer<BFloat> output,
                                  Index tokens) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsMax = static_cast<long long>(ColsN) - 1;
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  Index num_tokens = tokens;
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{num_tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto wv_view = wv;
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{num_tokens});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  if constexpr ((static_cast<long long>(ColsN) % 256) == 0) {
    if (num_tokens == Index{1}) {
    constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
    Index vec_step = lanes * Index{8};
    Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
         row < kRows; row = row + task_stride) {
      loom::assume(loom::predicate::range(row, 0, kRowsMax));
      Float8 sum = zero;
      for (Index channel = lane * Index{8}; channel < kCols;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kColsVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{Index{0}, channel});
        BFloat8 wv = loom::vector::load<BFloat8>(
            wv_view, loom::type::indices{row, channel});
        Float8 xf = loom::convert<Float8>(xv);
        Float8 wf = loom::convert<Float8>(wv);
        sum = vector_fmaf(wf, xf, sum);
      }
      float partial = loom::vector::reduce::addf(sum, 0.0f);
      float r = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        float b = 0.0f;
        if constexpr (HasBias) {
          auto bv = loom::buffer::view<RowsN>(
              loom::buffer::cast<const BFloat>(bias), {});
          b = static_cast<float>(loom::view::load(bv, row));
        }
        float a = 0.0f;
        if constexpr (Epilogue == 2) {
          auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
              loom::buffer::cast<const BFloat>(aux),
              loom::type::indices{Index{1}});
          a = static_cast<float>(loom::view::load(rv, Index{0}, row));
        }
        if constexpr (Epilogue == 3) {
          auto pv = loom::buffer::view<kTokensPerChunk, RowsN>(
              loom::buffer::cast<const BFloat>(aux), {});
          a = static_cast<float>(loom::view::load(pv, Index{0}, row));
        }
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r, b, a),
                          ov, Index{0}, row);
      }
    }
    } else {
    constexpr bool kWmmaOk =
        (static_cast<long long>(RowsN) >= 16) &&
        (static_cast<long long>(ColsN) >= 16) &&
        ((static_cast<long long>(RowsN) % 16) == 0) &&
        ((static_cast<long long>(ColsN) % 16) == 0);
    loom::template_apply<qwen_tts_linear_tile>(
        kRows, kCols, HasBias ? Index{1} : Index{0}, Index{Epilogue},
        kWmmaOk ? Index{1} : Index{0}, input, weight, bias, aux, output,
        num_tokens);
    }
  } else {
    constexpr bool kWmmaOk =
        (static_cast<long long>(RowsN) >= 16) &&
        (static_cast<long long>(ColsN) >= 16) &&
        ((static_cast<long long>(RowsN) % 16) == 0) &&
        ((static_cast<long long>(ColsN) % 16) == 0);
    loom::template_apply<qwen_tts_linear_tile>(
        kRows, kCols, HasBias ? Index{1} : Index{0}, Index{Epilogue},
        kWmmaOk ? Index{1} : Index{0}, input, weight, bias, aux, output,
        num_tokens);
  }
}



// --- Lean M=1 decode BF16 GEMV family (wave32 subgroup::reduce + fallback) -
//
// Dedicated single-token decode kernels avoid compiling WMMA (cutting VGPRs
// from 72 -> ~36-44 for 100% occupancy), eliminate LDS/barriers via pure
// wave-local subgroup::reduce::addf, and share input vectors across multiple
// weight rows per wave while keeping the exact 32-lane BFloat8 summation order.

template <int WavesPerWg, int RowsPerWave, int TotalRows>
static loom::kernel::configuration config_decode_gemv() {
  unsigned wg = loom::target::subgroup::size();
  if (wg == 32u) {
    constexpr unsigned kRowsPerWg =
        static_cast<unsigned>(WavesPerWg * RowsPerWave);
    constexpr unsigned kGroups =
        (static_cast<unsigned>(TotalRows) + kRowsPerWg - 1u) / kRowsPerWg;
    // With one wave per group, every row has its own group.
    constexpr unsigned kGrid =
        (WavesPerWg > 1 && kGroups > 1024u) ? 1024u : kGroups;
    return {{kGrid, 1u, 1u},
            {static_cast<unsigned>(WavesPerWg) * 32u, 1u, 1u}};
  }
  return {{1024u, 1u, 1u}, {wg, 1u, 1u}};
}

// Portable fallback for M=1 plain or residual-add BF16 GEMV.
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue>
[[loom::inline]] void linear_single_token_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{Index{1}});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{Index{1}});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
       row < kRows; row = row + task_stride) {
    loom::assume(loom::predicate::range(row, 0, kRowsMax));
    Float8 sum = zero;
    for (Index channel = lane * Index{8}; channel < kCols;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, kColsVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{Index{0}, channel});
      BFloat8 w = loom::vector::load<BFloat8>(
          wv, loom::type::indices{row, channel});
      sum = vector_fmaf(loom::convert<Float8>(w),
                               loom::convert<Float8>(xv), sum);
    }
    float partial = loom::vector::reduce::addf(sum, 0.0f);
    float r = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float a = 0.0f;
      if constexpr (Epilogue == 2) {
        auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
            aux, loom::type::indices{Index{1}});
        a = static_cast<float>(loom::view::load(rv, Index{0}, row));
      }
      loom::view::store(linear_epilogue<false, Epilogue>(r, 0.0f, a), ov,
                        Index{0}, row);
    }
  }
}

// Wave32 multi-row M=1 BF16 GEMV for gfx11 (ColsN multiple of 256, RowsN
// multiple of RowsPerWave).
// - When ColsN == 1024 and RowsPerWave == 4: holds all 4 BFloat8 input chunks
//   (16 VGPRs) in registers and computes 2 pairs of 2 rows with zero x reloads.
// - Otherwise (RowsPerWave == 2): streams K in steps of 256, loading each
//   BFloat8 input chunk once and issuing 2 independent weight loads per step.
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int RowsPerWave>
[[loom::inline]] void linear_single_token_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  static_assert(kColsV % 256 == 0, "ColsN must be a multiple of 256");
  static_assert(kRowsV % RowsPerWave == 0,
                "RowsN must be a multiple of RowsPerWave");
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{Index{1}});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{Index{1}});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (kColsV == 1024 && RowsPerWave == 4) {
    Index k0 = global_wave % Index{4};
    Index k1 = (k0 + Index{1}) % Index{4};
    Index k2 = (k0 + Index{2}) % Index{4};
    Index k3 = (k0 + Index{3}) % Index{4};
    Index c0 = k0 * Index{256} + sub_lane * Index{8};
    Index c1 = k1 * Index{256} + sub_lane * Index{8};
    Index c2 = k2 * Index{256} + sub_lane * Index{8};
    Index c3 = k3 * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c0, 0, 1016));
    loom::assume(loom::predicate::range(c1, 0, 1016));
    loom::assume(loom::predicate::range(c2, 0, 1016));
    loom::assume(loom::predicate::range(c3, 0, 1016));
    BFloat8 x0 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0});
    BFloat8 x1 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1});
    BFloat8 x2 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2});
    BFloat8 x3 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3});
    for (Index row_base = global_wave * Index{4}; row_base < Index{kRowsV};
         row_base = row_base + wave_stride * Index{4}) {
      loom::assume(loom::predicate::range(row_base, 0, kRowsV - 4));
      [[loom::unroll]]
      for (int p = 0; p < 2; ++p) {
        Index r0 = row_base + Index{p * 2};
        Index r1 = r0 + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
        loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
        BFloat8 w00 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c0});
        BFloat8 w10 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c0});
        Float8 xf0 = loom::convert<Float8>(x0);
        Float8 s0 = vector_fmaf(loom::convert<Float8>(w00), xf0, zero);
        Float8 s1 = vector_fmaf(loom::convert<Float8>(w10), xf0, zero);

        BFloat8 w01 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c1});
        BFloat8 w11 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c1});
        Float8 xf1 = loom::convert<Float8>(x1);
        s0 = vector_fmaf(loom::convert<Float8>(w01), xf1, s0);
        s1 = vector_fmaf(loom::convert<Float8>(w11), xf1, s1);

        BFloat8 w02 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c2});
        BFloat8 w12 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c2});
        Float8 xf2 = loom::convert<Float8>(x2);
        s0 = vector_fmaf(loom::convert<Float8>(w02), xf2, s0);
        s1 = vector_fmaf(loom::convert<Float8>(w12), xf2, s1);

        BFloat8 w03 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c3});
        BFloat8 w13 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c3});
        Float8 xf3 = loom::convert<Float8>(x3);
        s0 = vector_fmaf(loom::convert<Float8>(w03), xf3, s0);
        s1 = vector_fmaf(loom::convert<Float8>(w13), xf3, s1);

        float res0 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s0, 0.0f));
        float res1 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s1, 0.0f));
        if (sub_lane == Index{0}) {
          float a0 = 0.0f;
          float a1 = 0.0f;
          if constexpr (Epilogue == 2) {
            auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
                aux, loom::type::indices{Index{1}});
            a0 = static_cast<float>(loom::view::load(rv, Index{0}, r0));
            a1 = static_cast<float>(loom::view::load(rv, Index{0}, r1));
          }
          loom::view::store(linear_epilogue<false, Epilogue>(res0, 0.0f, a0),
                            ov, Index{0}, r0);
          loom::view::store(linear_epilogue<false, Epilogue>(res1, 0.0f, a1),
                            ov, Index{0}, r1);
        }
      }
    }
  } else {
    static_assert(RowsPerWave == 2, "Streaming wave32 GEMV uses RowsPerWave=2");
    constexpr long long kColsVecMax = kColsV - 8;
    constexpr long long kSteps = kColsV / 256;
    Index k_off = global_wave % Index{kSteps};
    for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
         row_base = row_base + wave_stride * Index{2}) {
      Index r0 = row_base;
      Index r1 = row_base + Index{1};
      loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
      loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
      Float8 s0 = zero;
      Float8 s1 = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
        BFloat8 w0 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c});
        BFloat8 w1 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c});
        Float8 xf = loom::convert<Float8>(xv);
        s0 = vector_fmaf(loom::convert<Float8>(w0), xf, s0);
        s1 = vector_fmaf(loom::convert<Float8>(w1), xf, s1);
      }
      float res0 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(s0, 0.0f));
      float res1 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(s1, 0.0f));
      if (sub_lane == Index{0}) {
        float a0 = 0.0f;
        float a1 = 0.0f;
        if constexpr (Epilogue == 2) {
          auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
              aux, loom::type::indices{Index{1}});
          a0 = static_cast<float>(loom::view::load(rv, Index{0}, r0));
          a1 = static_cast<float>(loom::view::load(rv, Index{0}, r1));
        }
        loom::view::store(linear_epilogue<false, Epilogue>(res0, 0.0f, a0),
                          ov, Index{0}, r0);
        loom::view::store(linear_epilogue<false, Epilogue>(res1, 0.0f, a1),
                          ov, Index{0}, r1);
      }
    }
  }
}

// Fused Q/K/V single-token wave32 body: maps [0..QRows) -> Q,
// [QRows..QRows+KVRows) -> K, [QRows+KVRows..QRows+2*KVRows) -> V in a single
// flat grid across all waves with zero per-projection sync overhead.
template <loom::type::size_type QRowsN, loom::type::size_type KVRowsN,
          loom::type::size_type ColsN, int RowsPerWave>
[[loom::inline]] void linear_qkv_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> q_weight,
    loom::type::buffer<const BFloat> k_weight,
    loom::type::buffer<const BFloat> v_weight,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  constexpr long long kQ = static_cast<long long>(QRowsN);
  constexpr long long kKV = static_cast<long long>(KVRowsN);
  constexpr long long kTotal = kQ + 2 * kKV;
  constexpr long long kColsV = static_cast<long long>(ColsN);
  static_assert(kQ % RowsPerWave == 0 && kKV % RowsPerWave == 0,
                "Q/KV rows must be divisible by RowsPerWave");
  static_assert(kColsV % 256 == 0, "ColsN must be a multiple of 256");

  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{Index{1}});
  auto qw = loom::buffer::view<QRowsN, ColsN>(q_weight, {});
  auto kw = loom::buffer::view<KVRowsN, ColsN>(k_weight, {});
  auto vw = loom::buffer::view<KVRowsN, ColsN>(v_weight, {});
  auto qo = loom::buffer::view<loom::type::dynamic, QRowsN>(
      q_out, loom::type::indices{Index{1}});
  auto ko = loom::buffer::view<loom::type::dynamic, KVRowsN>(
      k_out, loom::type::indices{Index{1}});
  auto vo = loom::buffer::view<loom::type::dynamic, KVRowsN>(
      v_out, loom::type::indices{Index{1}});

  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (kColsV == 1024 && RowsPerWave == 4) {
    Index k0 = global_wave % Index{4};
    Index k1 = (k0 + Index{1}) % Index{4};
    Index k2 = (k0 + Index{2}) % Index{4};
    Index k3 = (k0 + Index{3}) % Index{4};
    Index c0 = k0 * Index{256} + sub_lane * Index{8};
    Index c1 = k1 * Index{256} + sub_lane * Index{8};
    Index c2 = k2 * Index{256} + sub_lane * Index{8};
    Index c3 = k3 * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c0, 0, 1016));
    loom::assume(loom::predicate::range(c1, 0, 1016));
    loom::assume(loom::predicate::range(c2, 0, 1016));
    loom::assume(loom::predicate::range(c3, 0, 1016));
    BFloat8 x0 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0});
    BFloat8 x1 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1});
    BFloat8 x2 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2});
    BFloat8 x3 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3});

    for (Index gr = global_wave * Index{4}; gr < Index{kTotal};
         gr = gr + wave_stride * Index{4}) {
      loom::assume(loom::predicate::range(gr, 0, kTotal - 4));
      if (gr < Index{kQ}) {
        [[loom::unroll]]
        for (int p = 0; p < 2; ++p) {
          Index r0 = gr + Index{p * 2};
          Index r1 = r0 + Index{1};
          loom::assume(loom::predicate::range(r0, 0, kQ - 2));
          loom::assume(loom::predicate::range(r1, 1, kQ - 1));
          BFloat8 w00 = loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c0});
          BFloat8 w10 = loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c0});
          Float8 xf0 = loom::convert<Float8>(x0);
          Float8 s0 = vector_fmaf(loom::convert<Float8>(w00), xf0, zero);
          Float8 s1 = vector_fmaf(loom::convert<Float8>(w10), xf0, zero);
          BFloat8 w01 = loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c1});
          BFloat8 w11 = loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c1});
          Float8 xf1 = loom::convert<Float8>(x1);
          s0 = vector_fmaf(loom::convert<Float8>(w01), xf1, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w11), xf1, s1);
          BFloat8 w02 = loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c2});
          BFloat8 w12 = loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c2});
          Float8 xf2 = loom::convert<Float8>(x2);
          s0 = vector_fmaf(loom::convert<Float8>(w02), xf2, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w12), xf2, s1);
          BFloat8 w03 = loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c3});
          BFloat8 w13 = loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c3});
          Float8 xf3 = loom::convert<Float8>(x3);
          s0 = vector_fmaf(loom::convert<Float8>(w03), xf3, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w13), xf3, s1);
          float res0 = loom::kernel::subgroup::reduce::addf(
              loom::vector::reduce::addf(s0, 0.0f));
          float res1 = loom::kernel::subgroup::reduce::addf(
              loom::vector::reduce::addf(s1, 0.0f));
          if (sub_lane == Index{0}) {
            loom::view::store(static_cast<BFloat>(bf16_round(res0)), qo, Index{0}, r0);
            loom::view::store(static_cast<BFloat>(bf16_round(res1)), qo, Index{0}, r1);
          }
        }
      } else if (gr < Index{kQ + kKV}) {
        Index base = gr - Index{kQ};
        [[loom::unroll]]
        for (int p = 0; p < 2; ++p) {
          Index r0 = base + Index{p * 2};
          Index r1 = r0 + Index{1};
          loom::assume(loom::predicate::range(r0, 0, kKV - 2));
          loom::assume(loom::predicate::range(r1, 1, kKV - 1));
          BFloat8 w00 = loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c0});
          BFloat8 w10 = loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c0});
          Float8 xf0 = loom::convert<Float8>(x0);
          Float8 s0 = vector_fmaf(loom::convert<Float8>(w00), xf0, zero);
          Float8 s1 = vector_fmaf(loom::convert<Float8>(w10), xf0, zero);
          BFloat8 w01 = loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c1});
          BFloat8 w11 = loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c1});
          Float8 xf1 = loom::convert<Float8>(x1);
          s0 = vector_fmaf(loom::convert<Float8>(w01), xf1, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w11), xf1, s1);
          BFloat8 w02 = loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c2});
          BFloat8 w12 = loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c2});
          Float8 xf2 = loom::convert<Float8>(x2);
          s0 = vector_fmaf(loom::convert<Float8>(w02), xf2, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w12), xf2, s1);
          BFloat8 w03 = loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c3});
          BFloat8 w13 = loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c3});
          Float8 xf3 = loom::convert<Float8>(x3);
          s0 = vector_fmaf(loom::convert<Float8>(w03), xf3, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w13), xf3, s1);
          float res0 = loom::kernel::subgroup::reduce::addf(
              loom::vector::reduce::addf(s0, 0.0f));
          float res1 = loom::kernel::subgroup::reduce::addf(
              loom::vector::reduce::addf(s1, 0.0f));
          if (sub_lane == Index{0}) {
            loom::view::store(static_cast<BFloat>(bf16_round(res0)), ko, Index{0}, r0);
            loom::view::store(static_cast<BFloat>(bf16_round(res1)), ko, Index{0}, r1);
          }
        }
      } else {
        Index base = gr - Index{kQ + kKV};
        [[loom::unroll]]
        for (int p = 0; p < 2; ++p) {
          Index r0 = base + Index{p * 2};
          Index r1 = r0 + Index{1};
          loom::assume(loom::predicate::range(r0, 0, kKV - 2));
          loom::assume(loom::predicate::range(r1, 1, kKV - 1));
          BFloat8 w00 = loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c0});
          BFloat8 w10 = loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c0});
          Float8 xf0 = loom::convert<Float8>(x0);
          Float8 s0 = vector_fmaf(loom::convert<Float8>(w00), xf0, zero);
          Float8 s1 = vector_fmaf(loom::convert<Float8>(w10), xf0, zero);
          BFloat8 w01 = loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c1});
          BFloat8 w11 = loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c1});
          Float8 xf1 = loom::convert<Float8>(x1);
          s0 = vector_fmaf(loom::convert<Float8>(w01), xf1, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w11), xf1, s1);
          BFloat8 w02 = loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c2});
          BFloat8 w12 = loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c2});
          Float8 xf2 = loom::convert<Float8>(x2);
          s0 = vector_fmaf(loom::convert<Float8>(w02), xf2, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w12), xf2, s1);
          BFloat8 w03 = loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c3});
          BFloat8 w13 = loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c3});
          Float8 xf3 = loom::convert<Float8>(x3);
          s0 = vector_fmaf(loom::convert<Float8>(w03), xf3, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w13), xf3, s1);
          float res0 = loom::kernel::subgroup::reduce::addf(
              loom::vector::reduce::addf(s0, 0.0f));
          float res1 = loom::kernel::subgroup::reduce::addf(
              loom::vector::reduce::addf(s1, 0.0f));
          if (sub_lane == Index{0}) {
            loom::view::store(static_cast<BFloat>(bf16_round(res0)), vo, Index{0}, r0);
            loom::view::store(static_cast<BFloat>(bf16_round(res1)), vo, Index{0}, r1);
          }
        }
      }
    }
  } else {
    static_assert(RowsPerWave == 2, "Streaming QKV GEMV uses RowsPerWave=2");
    constexpr long long kColsVecMax = kColsV - 8;
    constexpr long long kSteps = kColsV / 256;
    Index k_off = global_wave % Index{kSteps};
    for (Index gr = global_wave * Index{2}; gr < Index{kTotal};
         gr = gr + wave_stride * Index{2}) {
      loom::assume(loom::predicate::range(gr, 0, kTotal - 2));
      Float8 s0 = zero;
      Float8 s1 = zero;
      if (gr < Index{kQ}) {
        Index r0 = gr;
        Index r1 = gr + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kQ - 2));
        loom::assume(loom::predicate::range(r1, 1, kQ - 1));
        for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
          Index step = ks + k_off;
          if (step >= Index{kSteps}) step = step - Index{kSteps};
          Index c = step * Index{256} + sub_lane * Index{8};
          loom::assume(loom::predicate::range(c, 0, kColsVecMax));
          BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
          BFloat8 w0 = loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c});
          BFloat8 w1 = loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c});
          Float8 xf = loom::convert<Float8>(xv);
          s0 = vector_fmaf(loom::convert<Float8>(w0), xf, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w1), xf, s1);
        }
        float res0 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s0, 0.0f));
        float res1 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s1, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(bf16_round(res0)), qo, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(bf16_round(res1)), qo, Index{0}, r1);
        }
      } else if (gr < Index{kQ + kKV}) {
        Index r0 = gr - Index{kQ};
        Index r1 = r0 + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kKV - 2));
        loom::assume(loom::predicate::range(r1, 1, kKV - 1));
        for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
          Index step = ks + k_off;
          if (step >= Index{kSteps}) step = step - Index{kSteps};
          Index c = step * Index{256} + sub_lane * Index{8};
          loom::assume(loom::predicate::range(c, 0, kColsVecMax));
          BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
          BFloat8 w0 = loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c});
          BFloat8 w1 = loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c});
          Float8 xf = loom::convert<Float8>(xv);
          s0 = vector_fmaf(loom::convert<Float8>(w0), xf, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w1), xf, s1);
        }
        float res0 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s0, 0.0f));
        float res1 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s1, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(bf16_round(res0)), ko, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(bf16_round(res1)), ko, Index{0}, r1);
        }
      } else {
        Index r0 = gr - Index{kQ + kKV};
        Index r1 = r0 + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kKV - 2));
        loom::assume(loom::predicate::range(r1, 1, kKV - 1));
        for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
          Index step = ks + k_off;
          if (step >= Index{kSteps}) step = step - Index{kSteps};
          Index c = step * Index{256} + sub_lane * Index{8};
          loom::assume(loom::predicate::range(c, 0, kColsVecMax));
          BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
          BFloat8 w0 = loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c});
          BFloat8 w1 = loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c});
          Float8 xf = loom::convert<Float8>(xv);
          s0 = vector_fmaf(loom::convert<Float8>(w0), xf, s0);
          s1 = vector_fmaf(loom::convert<Float8>(w1), xf, s1);
        }
        float res0 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s0, 0.0f));
        float res1 = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(s1, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(bf16_round(res0)), vo, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(bf16_round(res1)), vo, Index{0}, r1);
        }
      }
    }
  }
}

// Paired-row fused GateUp + SwiGLU M=1 bodies (portable fallback + gfx11 wave32).
// Matches qwen_tts_lin_*_gateup + qwen_tts_*_swiglu bit-for-bit:
//   g = bf16_round(dot_gate), act = bf16_round(g / (1 + expf(-g))),
//   u = bf16_round(dot_up),   out = bf16_round(act * u).
[[loom::inline]] BFloat swiglu_pair_epilogue(float rg, float ru) {
  float g = bf16_round(rg);
  float act = bf16_round(g / (1.0f + loom::scalar::expf(-g)));
  float u = bf16_round(ru);
  return static_cast<BFloat>(bf16_round(act * u));
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_gateup_swiglu_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> output) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{Index{1}});
  auto gw = loom::buffer::view<RowsN, ColsN>(gate_weight, {});
  auto uw = loom::buffer::view<RowsN, ColsN>(up_weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{Index{1}});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
       row < kRows; row = row + task_stride) {
    loom::assume(loom::predicate::range(row, 0, kRowsMax));
    Float8 sg = zero;
    Float8 su = zero;
    for (Index channel = lane * Index{8}; channel < kCols;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, kColsVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{Index{0}, channel});
      BFloat8 wg = loom::vector::load<BFloat8>(
          gw, loom::type::indices{row, channel});
      BFloat8 wu = loom::vector::load<BFloat8>(
          uw, loom::type::indices{row, channel});
      Float8 xf = loom::convert<Float8>(xv);
      sg = vector_fmaf(loom::convert<Float8>(wg), xf, sg);
      su = vector_fmaf(loom::convert<Float8>(wu), xf, su);
    }
    float rg = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(sg, 0.0f));
    float ru = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(su, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, row);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int PairsPerWave>
[[loom::inline]] void linear_gateup_swiglu_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  static_assert(kColsV % 256 == 0, "ColsN must be a multiple of 256");
  static_assert(kRowsV % PairsPerWave == 0,
                "RowsN must be divisible by PairsPerWave");
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{Index{1}});
  auto gw = loom::buffer::view<RowsN, ColsN>(gate_weight, {});
  auto uw = loom::buffer::view<RowsN, ColsN>(up_weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{Index{1}});

  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (kColsV == 1024 && PairsPerWave == 2) {
    Index k0 = global_wave % Index{4};
    Index k1 = (k0 + Index{1}) % Index{4};
    Index k2 = (k0 + Index{2}) % Index{4};
    Index k3 = (k0 + Index{3}) % Index{4};
    Index c0 = k0 * Index{256} + sub_lane * Index{8};
    Index c1 = k1 * Index{256} + sub_lane * Index{8};
    Index c2 = k2 * Index{256} + sub_lane * Index{8};
    Index c3 = k3 * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c0, 0, 1016));
    loom::assume(loom::predicate::range(c1, 0, 1016));
    loom::assume(loom::predicate::range(c2, 0, 1016));
    loom::assume(loom::predicate::range(c3, 0, 1016));
    BFloat8 x0 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0});
    BFloat8 x1 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1});
    BFloat8 x2 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2});
    BFloat8 x3 = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3});
    for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
         row_base = row_base + wave_stride * Index{2}) {
      Index r0 = row_base;
      Index r1 = row_base + Index{1};
      loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
      loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));

      // Compute 2 adjacent gate rows consecutively (avoids gw/uw DRAM row thrashing).
      BFloat8 g00 = loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c0});
      BFloat8 g10 = loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c0});
      Float8 xf0 = loom::convert<Float8>(x0);
      Float8 sg0 = vector_fmaf(loom::convert<Float8>(g00), xf0, zero);
      Float8 sg1 = vector_fmaf(loom::convert<Float8>(g10), xf0, zero);

      BFloat8 g01 = loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c1});
      BFloat8 g11 = loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c1});
      Float8 xf1 = loom::convert<Float8>(x1);
      sg0 = vector_fmaf(loom::convert<Float8>(g01), xf1, sg0);
      sg1 = vector_fmaf(loom::convert<Float8>(g11), xf1, sg1);

      BFloat8 g02 = loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c2});
      BFloat8 g12 = loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c2});
      Float8 xf2 = loom::convert<Float8>(x2);
      sg0 = vector_fmaf(loom::convert<Float8>(g02), xf2, sg0);
      sg1 = vector_fmaf(loom::convert<Float8>(g12), xf2, sg1);

      BFloat8 g03 = loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c3});
      BFloat8 g13 = loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c3});
      Float8 xf3 = loom::convert<Float8>(x3);
      sg0 = vector_fmaf(loom::convert<Float8>(g03), xf3, sg0);
      sg1 = vector_fmaf(loom::convert<Float8>(g13), xf3, sg1);

      float rg0 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(sg0, 0.0f));
      float rg1 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(sg1, 0.0f));

      // Compute 2 adjacent up rows consecutively, reusing register-resident x0..x3.
      BFloat8 u00 = loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c0});
      BFloat8 u10 = loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c0});
      Float8 su0 = vector_fmaf(loom::convert<Float8>(u00), xf0, zero);
      Float8 su1 = vector_fmaf(loom::convert<Float8>(u10), xf0, zero);

      BFloat8 u01 = loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c1});
      BFloat8 u11 = loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c1});
      su0 = vector_fmaf(loom::convert<Float8>(u01), xf1, su0);
      su1 = vector_fmaf(loom::convert<Float8>(u11), xf1, su1);

      BFloat8 u02 = loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c2});
      BFloat8 u12 = loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c2});
      su0 = vector_fmaf(loom::convert<Float8>(u02), xf2, su0);
      su1 = vector_fmaf(loom::convert<Float8>(u12), xf2, su1);

      BFloat8 u03 = loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c3});
      BFloat8 u13 = loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c3});
      su0 = vector_fmaf(loom::convert<Float8>(u03), xf3, su0);
      su1 = vector_fmaf(loom::convert<Float8>(u13), xf3, su1);

      float ru0 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(su0, 0.0f));
      float ru1 = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(su1, 0.0f));

      if (sub_lane == Index{0}) {
        loom::view::store(swiglu_pair_epilogue(rg0, ru0), ov, Index{0}, r0);
        loom::view::store(swiglu_pair_epilogue(rg1, ru1), ov, Index{0}, r1);
      }
    }
  } else {
    static_assert(PairsPerWave == 1, "Streaming GateUp+SwiGLU uses PairsPerWave=1");
    constexpr long long kColsVecMax = kColsV - 8;
    constexpr long long kSteps = kColsV / 256;
    Index k_off = global_wave % Index{kSteps};
    for (Index r = global_wave; r < Index{kRowsV}; r = r + wave_stride) {
      loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
      Float8 sg = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
        BFloat8 wg = loom::vector::load<BFloat8>(gw, loom::type::indices{r, c});
        sg = vector_fmaf(loom::convert<Float8>(wg), loom::convert<Float8>(xv), sg);
      }
      float rg = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(sg, 0.0f));
      Float8 su = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
        BFloat8 wu = loom::vector::load<BFloat8>(uw, loom::type::indices{r, c});
        su = vector_fmaf(loom::convert<Float8>(wu), loom::convert<Float8>(xv), su);
      }
      float ru = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(su, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, r);
      }
    }
  }
}

// Legacy separate-output GateUp wave32 body (kept for bench_kernels.loom).
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int PairsPerWave>
[[loom::inline]] void linear_gateup_plain_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> gate_out,
    loom::type::buffer<BFloat> up_out) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{Index{1}});
  auto gw = loom::buffer::view<RowsN, ColsN>(gate_weight, {});
  auto uw = loom::buffer::view<RowsN, ColsN>(up_weight, {});
  auto go = loom::buffer::view<loom::type::dynamic, RowsN>(
      gate_out, loom::type::indices{Index{1}});
  auto uo = loom::buffer::view<loom::type::dynamic, RowsN>(
      up_out, loom::type::indices{Index{1}});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = global_wave; r < Index{kRowsV}; r = r + wave_stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sg = zero;
    Float8 su = zero;
    for (Index c = sub_lane * Index{8}; c < Index{kColsV};
         c = c + Index{256}) {
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
      BFloat8 wg = loom::vector::load<BFloat8>(gw, loom::type::indices{r, c});
      BFloat8 wu = loom::vector::load<BFloat8>(uw, loom::type::indices{r, c});
      Float8 xf = loom::convert<Float8>(xv);
      sg = vector_fmaf(loom::convert<Float8>(wg), xf, sg);
      su = vector_fmaf(loom::convert<Float8>(wu), xf, su);
    }
    float rg = loom::kernel::subgroup::reduce::addf(
        loom::vector::reduce::addf(sg, 0.0f));
    float ru = loom::kernel::subgroup::reduce::addf(
        loom::vector::reduce::addf(su, 0.0f));
    if (sub_lane == Index{0}) {
      loom::view::store(static_cast<BFloat>(bf16_round(rg)), go, Index{0}, r);
      loom::view::store(static_cast<BFloat>(bf16_round(ru)), uo, Index{0}, r);
    }
  }
}

#define TTS_DECODE_PLAIN_KERNEL(sym, RowsN, ColsN, Waves, RowsPerWave)        \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> weight,                    \
                  loom::type::buffer<BFloat> output);                         \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> weight,                      \
                loom::type::buffer<BFloat> output) {                          \
    linear_single_token_fallback_body<RowsN, ColsN, 0>(input, weight, weight, \
                                                       output);               \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> weight,                     \
                 loom::type::buffer<BFloat> output)                           \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_single_token_wave32_body<RowsN, ColsN, 0, RowsPerWave>(            \
        input, weight, weight, output);                                       \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, RowsPerWave, RowsN>),              \
    loom::symbol(#sym)]]                                                      \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> weight,                           \
           loom::type::buffer<BFloat> output) {                               \
    loom::template_apply<sym##_impl>(input, weight, output);                  \
  }

#define TTS_DECODE_RESIDUAL_KERNEL(sym, RowsN, ColsN, Waves, RowsPerWave)     \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> weight,                    \
                  loom::type::buffer<const BFloat> aux,                       \
                  loom::type::buffer<BFloat> output);                         \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> weight,                      \
                loom::type::buffer<const BFloat> aux,                         \
                loom::type::buffer<BFloat> output) {                          \
    linear_single_token_fallback_body<RowsN, ColsN, 2>(input, weight, aux,    \
                                                       output);               \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> weight,                     \
                 loom::type::buffer<const BFloat> aux,                        \
                 loom::type::buffer<BFloat> output)                           \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_single_token_wave32_body<RowsN, ColsN, 2, RowsPerWave>(            \
        input, weight, aux, output);                                          \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, RowsPerWave, RowsN>),              \
    loom::symbol(#sym)]]                                                      \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> weight,                           \
           loom::type::buffer<const BFloat> aux,                              \
           loom::type::buffer<BFloat> output) {                               \
    loom::template_apply<sym##_impl>(input, weight, aux, output);             \
  }

#define TTS_DECODE_QKV_KERNEL(sym, QRows, KVRows, ColsN, Waves, RowsPerWave)  \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> qw,                        \
                  loom::type::buffer<const BFloat> kw,                        \
                  loom::type::buffer<const BFloat> vw,                        \
                  loom::type::buffer<BFloat> qo,                              \
                  loom::type::buffer<BFloat> ko,                              \
                  loom::type::buffer<BFloat> vo);                             \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> qw,                          \
                loom::type::buffer<const BFloat> kw,                          \
                loom::type::buffer<const BFloat> vw,                          \
                loom::type::buffer<BFloat> qo,                                \
                loom::type::buffer<BFloat> ko,                                \
                loom::type::buffer<BFloat> vo) {                              \
    linear_single_token_fallback_body<QRows, ColsN, 0>(input, qw, qw, qo);    \
    linear_single_token_fallback_body<KVRows, ColsN, 0>(input, kw, kw, ko);   \
    linear_single_token_fallback_body<KVRows, ColsN, 0>(input, vw, vw, vo);   \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> qw,                         \
                 loom::type::buffer<const BFloat> kw,                         \
                 loom::type::buffer<const BFloat> vw,                         \
                 loom::type::buffer<BFloat> qo,                               \
                 loom::type::buffer<BFloat> ko,                               \
                 loom::type::buffer<BFloat> vo)                               \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_qkv_wave32_body<QRows, KVRows, ColsN, RowsPerWave>(                \
        input, qw, kw, vw, qo, ko, vo);                                       \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, RowsPerWave, QRows + 2 * KVRows>), \
    loom::symbol(#sym)]]                                                      \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> qw,                               \
           loom::type::buffer<const BFloat> kw,                               \
           loom::type::buffer<const BFloat> vw,                               \
           loom::type::buffer<BFloat> qo,                                     \
           loom::type::buffer<BFloat> ko,                                     \
           loom::type::buffer<BFloat> vo) {                                   \
    loom::template_apply<sym##_impl>(input, qw, kw, vw, qo, ko, vo);          \
  }

#define TTS_DECODE_GATEUP_SWIGLU_KERNEL(sym, RowsN, ColsN, Waves, Pairs)      \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> gw,                        \
                  loom::type::buffer<const BFloat> uw,                        \
                  loom::type::buffer<BFloat> output);                         \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> gw,                          \
                loom::type::buffer<const BFloat> uw,                          \
                loom::type::buffer<BFloat> output) {                          \
    linear_gateup_swiglu_fallback_body<RowsN, ColsN>(input, gw, uw, output);  \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> gw,                         \
                 loom::type::buffer<const BFloat> uw,                         \
                 loom::type::buffer<BFloat> output)                           \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_gateup_swiglu_wave32_body<RowsN, ColsN, Pairs>(                    \
        input, gw, uw, output);                                               \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, Pairs, RowsN>),                    \
    loom::symbol(#sym)]]                                                      \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> gw,                               \
           loom::type::buffer<const BFloat> uw,                               \
           loom::type::buffer<BFloat> output) {                               \
    loom::template_apply<sym##_impl>(input, gw, uw, output);                  \
  }

#define TTS_DECODE_GATEUP_PLAIN_KERNEL(sym, RowsN, ColsN, Waves, Pairs)       \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> gw,                        \
                  loom::type::buffer<const BFloat> uw,                        \
                  loom::type::buffer<BFloat> go,                              \
                  loom::type::buffer<BFloat> uo);                             \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> gw,                          \
                loom::type::buffer<const BFloat> uw,                          \
                loom::type::buffer<BFloat> go,                                \
                loom::type::buffer<BFloat> uo) {                              \
    linear_single_token_fallback_body<RowsN, ColsN, 0>(input, gw, gw, go);    \
    linear_single_token_fallback_body<RowsN, ColsN, 0>(input, uw, uw, uo);    \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> gw,                         \
                 loom::type::buffer<const BFloat> uw,                         \
                 loom::type::buffer<BFloat> go,                               \
                 loom::type::buffer<BFloat> uo)                               \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_gateup_plain_wave32_body<RowsN, ColsN, Pairs>(                     \
        input, gw, uw, go, uo);                                               \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, Pairs, RowsN>),                    \
    loom::symbol(#sym)]]                                                      \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> gw,                               \
           loom::type::buffer<const BFloat> uw,                               \
           loom::type::buffer<BFloat> go,                                     \
           loom::type::buffer<BFloat> uo) {                                   \
    loom::template_apply<sym##_impl>(input, gw, uw, go, uo);                  \
  }

// Fused Q/K/V single-token decode kernels.
TTS_DECODE_QKV_KERNEL(qwen_tts_lin_talker_qkv, 2048, 1024, 2048, 4, 2)
TTS_DECODE_QKV_KERNEL(qwen_tts_lin_pred_qkv, 2048, 1024, 1024, 4, 4)

// Fused GateUp + SwiGLU single-token decode kernels.
TTS_DECODE_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_talker_gateup_swiglu, 6144, 2048, 4, 1)
TTS_DECODE_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_pred_gateup_swiglu, 3072, 1024, 4, 2)

// Legacy separate-output GateUp kernels (preserved for bench_kernels.loom).
TTS_DECODE_GATEUP_PLAIN_KERNEL(qwen_tts_lin_talker_gateup, 6144, 2048, 4, 1)
TTS_DECODE_GATEUP_PLAIN_KERNEL(qwen_tts_lin_pred_gateup, 3072, 1024, 4, 1)

// Lean dedicated M=1 decode kernels (no WMMA compiled in -> 100% occupancy).
TTS_DECODE_RESIDUAL_KERNEL(qwen_tts_lin_po_decode, 1024, 2048, 2, 2)
TTS_DECODE_RESIDUAL_KERNEL(qwen_tts_lin_pdown_decode, 1024, 3072, 2, 2)
TTS_DECODE_PLAIN_KERNEL(qwen_tts_lin_plm_decode, 2048, 1024, 4, 4)
TTS_DECODE_PLAIN_KERNEL(qwen_tts_lin_codec_head_06b_decode, 3072, 1024, 4, 4)
TTS_DECODE_RESIDUAL_KERNEL(qwen_tts_lin_o_decode, 2048, 2048, 4, 2)
TTS_DECODE_RESIDUAL_KERNEL(qwen_tts_lin_down_decode, 2048, 6144, 4, 2)
TTS_DECODE_PLAIN_KERNEL(qwen_tts_lin_codec_head_decode, 3072, 2048, 4, 2)

// --- Fused predictor embed + MTP projection (1.7B, M=1) & M=2 MTP ---------

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_pred_embed_mtp_decode")
void qwen_tts_pred_embed_mtp_decode_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output, int code_slot);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_pred_embed_mtp_decode_impl)
[[loom::priority(1)]]
void qwen_tts_pred_embed_mtp_decode_fb(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output, int code_slot) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  loom::assume(loom::predicate::range(code_slot, 0, kCodebooks - 1));
  Index slot_i = loom::index::cast(code_slot);
  Index code_index = frame * Index{kCodebooks} + slot_i;
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));

  auto ev = loom::buffer::view<kCodecVocab, 2048>(codec_weight, {});
  auto wv = loom::buffer::view<1024, 2048>(mtp_w, {});
  auto bv = loom::buffer::view<1024>(mtp_b, {});
  auto ov = loom::buffer::view<1, 1024>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < Index{1024}; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, 1023));
    Float8 s = zero;
    for (Index c = lane * Index{8}; c < Index{2048}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, 2040));
      BFloat8 xv = loom::vector::load<BFloat8>(ev, loom::type::indices{token_i, c});
      BFloat8 wraw = loom::vector::load<BFloat8>(wv, loom::type::indices{r, c});
      s = vector_fmaf(loom::convert<Float8>(wraw), loom::convert<Float8>(xv), s);
    }
    float acc = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(s, 0.0f));
    if (lane == Index{0}) {
      float b = static_cast<float>(loom::view::load(bv, r));
      loom::view::store(linear_epilogue<true, 0>(acc, b, 0.0f), ov, Index{0}, r);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_pred_embed_mtp_decode_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_pred_embed_mtp_decode_w32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output, int code_slot)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  loom::assume(loom::predicate::range(code_slot, 0, kCodebooks - 1));
  Index slot_i = loom::index::cast(code_slot);
  Index code_index = frame * Index{kCodebooks} + slot_i;
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));

  auto ev = loom::buffer::view<kCodecVocab, 2048>(codec_weight, {});
  auto wv = loom::buffer::view<1024, 2048>(mtp_w, {});
  auto bv = loom::buffer::view<1024>(mtp_b, {});
  auto ov = loom::buffer::view<1, 1024>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  constexpr long long kSteps = 2048 / 256;
  Index k_off = global_wave % Index{kSteps};
  for (Index row_base = global_wave * Index{2}; row_base < Index{1024};
       row_base = row_base + wave_stride * Index{2}) {
    Index r0 = row_base;
    Index r1 = row_base + Index{1};
    loom::assume(loom::predicate::range(r0, 0, 1022));
    loom::assume(loom::predicate::range(r1, 1, 1023));
    Float8 s0 = zero;
    Float8 s1 = zero;
    for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
      Index step = ks + k_off;
      if (step >= Index{kSteps}) step = step - Index{kSteps};
      Index c = step * Index{256} + sub_lane * Index{8};
      loom::assume(loom::predicate::range(c, 0, 2040));
      BFloat8 xv = loom::vector::load<BFloat8>(ev, loom::type::indices{token_i, c});
      BFloat8 w0 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c});
      BFloat8 w1 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c});
      Float8 xf = loom::convert<Float8>(xv);
      s0 = vector_fmaf(loom::convert<Float8>(w0), xf, s0);
      s1 = vector_fmaf(loom::convert<Float8>(w1), xf, s1);
    }
    float res0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
    float res1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
    if (sub_lane == Index{0}) {
      float b0 = static_cast<float>(loom::view::load(bv, r0));
      float b1 = static_cast<float>(loom::view::load(bv, r1));
      loom::view::store(linear_epilogue<true, 0>(res0, b0, 0.0f), ov, Index{0}, r0);
      loom::view::store(linear_epilogue<true, 0>(res1, b1, 0.0f), ov, Index{0}, r1);
    }
  }
}

[[loom::kernel(config_decode_gemv<2, 2, 1024>),
  loom::symbol("qwen_tts_pred_embed_mtp_decode")]]
void qwen_tts_pred_embed_mtp_decode(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output, int code_slot) {
  loom::template_apply<qwen_tts_pred_embed_mtp_decode_impl>(
      work, streams, codec_weight, mtp_w, mtp_b, output, code_slot);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_mtp_m2")
void qwen_tts_lin_mtp_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_mtp_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_mtp_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output) {
  linear_body<1024, 2048, true, 0>(input, mtp_w, mtp_b, mtp_w, output, Index{2});
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_mtp_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_mtp_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 2048>(input, {});
  auto wv = loom::buffer::view<1024, 2048>(mtp_w, {});
  auto bv = loom::buffer::view<1024>(mtp_b, {});
  auto ov = loom::buffer::view<2, 1024>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  constexpr long long kSteps = 2048 / 256;
  Index k_off = global_wave % Index{kSteps};
  for (Index row_base = global_wave * Index{2}; row_base < Index{1024};
       row_base = row_base + wave_stride * Index{2}) {
    Index r0 = row_base;
    Index r1 = row_base + Index{1};
    loom::assume(loom::predicate::range(r0, 0, 1022));
    loom::assume(loom::predicate::range(r1, 1, 1023));
    Float8 s00 = zero, s01 = zero, s10 = zero, s11 = zero;
    for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
      Index step = ks + k_off;
      if (step >= Index{kSteps}) step = step - Index{kSteps};
      Index c = step * Index{256} + sub_lane * Index{8};
      loom::assume(loom::predicate::range(c, 0, 2040));
      Float8 x0 = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
      Float8 x1 = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c}));
      Float8 w0 = loom::convert<Float8>(
          loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c}));
      Float8 w1 = loom::convert<Float8>(
          loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c}));
      s00 = vector_fmaf(w0, x0, s00);
      s01 = vector_fmaf(w0, x1, s01);
      s10 = vector_fmaf(w1, x0, s10);
      s11 = vector_fmaf(w1, x1, s11);
    }
    float res00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
    float res01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
    float res10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
    float res11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
    if (sub_lane == Index{0}) {
      float b0 = static_cast<float>(loom::view::load(bv, r0));
      float b1 = static_cast<float>(loom::view::load(bv, r1));
      loom::view::store(linear_epilogue<true, 0>(res00, b0, 0.0f), ov, Index{0}, r0);
      loom::view::store(linear_epilogue<true, 0>(res01, b0, 0.0f), ov, Index{1}, r0);
      loom::view::store(linear_epilogue<true, 0>(res10, b1, 0.0f), ov, Index{0}, r1);
      loom::view::store(linear_epilogue<true, 0>(res11, b1, 0.0f), ov, Index{1}, r1);
    }
  }
}

[[loom::kernel(config_decode_gemv<2, 2, 1024>),
  loom::symbol("qwen_tts_lin_mtp_m2")]]
void qwen_tts_lin_mtp_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_tts_lin_mtp_m2_impl>(input, mtp_w, mtp_b, output);
}

// --- Pass 6b: Epilogue sq_partials + Inline-RMSNorm wave32 decode GEMVs ---

template <int NPartials, long long DimV>
[[loom::inline]] float load_inv_rms_from_partials_w32(
    loom::type::buffer<const float> sq_partials, Index sub_lane) {
  auto sqv = loom::buffer::view<NPartials>(sq_partials, {});
  float partial = 0.0f;
  if constexpr (NPartials == 128) {
    Index idx = sub_lane * Index{4};
    loom::assume(loom::predicate::range(idx, 0, 124));
    Float4 v = loom::vector::load<Float4>(sqv, loom::type::indices{idx});
    partial = loom::vector::reduce::addf(v, 0.0f);
  } else {
    static_assert(NPartials % 256 == 0, "NPartials must be 128 or multiple of 256");
    constexpr int kChunks = NPartials / 256;
    Float8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    [[loom::unroll]] for (int k = 0; k < kChunks; ++k) {
      Index idx = Index{k * 256} + sub_lane * Index{8};
      loom::assume(loom::predicate::range(idx, 0, NPartials - 8));
      acc = acc + loom::vector::load<Float8>(sqv, loom::type::indices{idx});
    }
    partial = loom::vector::reduce::addf(acc, 0.0f);
  }
  float sq_sum = loom::kernel::subgroup::reduce::addf(partial);
  return loom::scalar::rsqrtf(sq_sum / static_cast<float>(DimV) + 1.0e-6f);
}

[[loom::inline]] Float8 apply_inline_rmsnorm8(BFloat8 xv, BFloat8 wraw,
                                              Float8 inv_vec) {
  Float8 xf = loom::convert<Float8>(xv);
  Float8 wf = loom::convert<Float8>(wraw);
  return (xf * inv_vec) * wf;
}

template <loom::type::size_type DimN>
[[loom::inline]] float compute_inv_rms_fallback(
    loom::type::buffer<const BFloat> input) {
  constexpr Index kDim = Index{static_cast<long long>(DimN)};
  constexpr long long kDimVecMax = static_cast<long long>(DimN) - 8;
  auto iv = loom::buffer::view<1, DimN>(input, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{8};
  Float8 sq8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index c = lane * Index{8}; c < kDim; c = c + vec_step) {
    loom::assume(loom::predicate::range(c, 0, kDimVecMax));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
    sq8 = vector_fmaf(xf, xf, sq8);
  }
  float sq_sum = loom::kernel::workgroup::reduce::addf(
      loom::vector::reduce::addf(sq8, 0.0f));
  return loom::scalar::rsqrtf(sq_sum / static_cast<float>(DimN) + 1.0e-6f);
}

// Residual-add M=1 decode GEMV storing per-WG sum-of-squares (1 float/WG = 4x smaller).
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials>
[[loom::inline]] void linear_residual_sq_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  constexpr long long kSteps = kColsV / 256;
  static_assert(kRowsV == static_cast<long long>(NPartials) * 8,
                "NPartials must equal RowsN / 8 (4 waves x 2 rows)");
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto rv = loom::buffer::view<1, RowsN>(aux, {});
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  auto sqv = loom::buffer::view<NPartials>(sq_partials, {});
  auto* wg_sq_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{4});
  auto wg_sq = loom::buffer::view<4>(wg_sq_mem, {});
  Index wg_id = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wg_id, 0, NPartials - 1));
  loom::assume(loom::predicate::range(wid, 0, 3));
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index global_wave = wg_id * Index{4} + wid;
  Index r0 = global_wave * Index{2};
  Index r1 = r0 + Index{1};
  loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
  loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
  Index k_off = global_wave % Index{kSteps};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Float8 s0 = zero;
  Float8 s1 = zero;
  for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
    Index step = ks + k_off;
    if (step >= Index{kSteps}) step = step - Index{kSteps};
    Index c = step * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c, 0, kColsVecMax));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
    Float8 w0 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c}));
    Float8 w1 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c}));
    s0 = vector_fmaf(w0, xf, s0);
    s1 = vector_fmaf(w1, xf, s1);
  }
  float res0 = loom::kernel::subgroup::reduce::addf(
      loom::vector::reduce::addf(s0, 0.0f));
  float res1 = loom::kernel::subgroup::reduce::addf(
      loom::vector::reduce::addf(s1, 0.0f));
  if (sub_lane == Index{0}) {
    float a0 = static_cast<float>(loom::view::load(rv, Index{0}, r0));
    float a1 = static_cast<float>(loom::view::load(rv, Index{0}, r1));
    BFloat out0 = linear_epilogue<false, 2>(res0, 0.0f, a0);
    BFloat out1 = linear_epilogue<false, 2>(res1, 0.0f, a1);
    loom::view::store(out0, ov, Index{0}, r0);
    loom::view::store(out1, ov, Index{0}, r1);
    float f0 = static_cast<float>(out0);
    float f1 = static_cast<float>(out1);
    loom::view::store(f0 * f0 + f1 * f1, wg_sq, wid);
  }
  lds_wg_barrier();
  if (wid == Index{0} && sub_lane == Index{0}) {
    float sum4 = loom::view::load(wg_sq, Index{0}) +
                 loom::view::load(wg_sq, Index{1}) +
                 loom::view::load(wg_sq, Index{2}) +
                 loom::view::load(wg_sq, Index{3});
    loom::view::store(sum4, sqv, wg_id);
  }
}

#define TTS_BLOCK_COLUMN(J)                                                   \
  Index b##J = first + Index{J};                                              \
  if (b##J >= Index{kSteps}) b##J = b##J - Index{kSteps};                     \
  Index c##J = b##J * Index{256} + sub_lane * Index{8};                       \
  loom::assume(loom::predicate::range(c##J, 0, kColsV - 8));
#define TTS_BLOCK_INPUT(J)                                                    \
  BFloat8 x##J =                                                              \
      loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c##J});
#define TTS_BLOCK_WEIGHT(J)                                                   \
  BFloat8 w##J = loom::vector::load<BFloat8>(wv, loom::type::indices{r, c##J});
#define TTS_BLOCK_CONVERT(J) Float8 f##J = loom::convert<Float8>(x##J);
#define TTS_BLOCK_ADD(J) s = vector_fmaf(loom::convert<Float8>(w##J), f##J, s);
#define TTS_FOUR_BLOCKS(M) M(0) M(1) M(2) M(3)
#define TTS_EIGHT_BLOCKS(M) TTS_FOUR_BLOCKS(M) M(4) M(5) M(6) M(7)
#define TTS_ADD_BLOCKS(BLOCKS)                                                \
  BLOCKS(TTS_BLOCK_COLUMN) BLOCKS(TTS_BLOCK_INPUT) BLOCKS(TTS_BLOCK_WEIGHT)   \
  BLOCKS(TTS_BLOCK_CONVERT) BLOCKS(TTS_BLOCK_ADD)

// The same with one row per wave and eight waves per group. A wave requests
// Burst blocks of 256 columns before it waits for the first of them. Each row
// starts at the same block as with two rows per wave, and the squares are added
// in the same order, so no result changes.
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials, int Burst>
[[loom::inline]] void linear_residual_sq_one_row_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kSteps = kColsV / 256;
  static_assert(Burst == 4 || Burst == 8);
  static_assert(kSteps % Burst == 0);
  static_assert(kRowsV == static_cast<long long>(NPartials) * 8);
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto rv = loom::buffer::view<1, RowsN>(aux, {});
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  auto sqv = loom::buffer::view<NPartials>(sq_partials, {});
  auto* wg_sq_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{8});
  auto wg_sq = loom::buffer::view<8>(wg_sq_mem, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index wg_id = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wg_id, 0, NPartials - 1));
  loom::assume(loom::predicate::range(wid, 0, 7));
  Index r = wg_id * Index{8} + wid;
  loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
  Index k_off = (r / Index{2}) % Index{kSteps};
  float a = static_cast<float>(loom::view::load(rv, Index{0}, r));
  Float8 s = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index round = Index{0}; round < Index{kSteps / Burst}; round = round + Index{1}) {
    Index first = k_off + round * Index{Burst};
    if constexpr (Burst == 8) {
      TTS_ADD_BLOCKS(TTS_EIGHT_BLOCKS)
    } else {
      TTS_ADD_BLOCKS(TTS_FOUR_BLOCKS)
    }
  }
  float res = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s, 0.0f));
  if (sub_lane == Index{0}) {
    BFloat out = linear_epilogue<false, 2>(res, 0.0f, a);
    loom::view::store(out, ov, Index{0}, r);
    float f = static_cast<float>(out);
    loom::view::store(f * f, wg_sq, wid);
  }
  lds_wg_barrier();
  if (wid == Index{0} && sub_lane == Index{0}) {
    float s01 = loom::view::load(wg_sq, Index{0}) + loom::view::load(wg_sq, Index{1});
    float s23 = loom::view::load(wg_sq, Index{2}) + loom::view::load(wg_sq, Index{3});
    float s45 = loom::view::load(wg_sq, Index{4}) + loom::view::load(wg_sq, Index{5});
    float s67 = loom::view::load(wg_sq, Index{6}) + loom::view::load(wg_sq, Index{7});
    loom::view::store(s01 + s23 + s45 + s67, sqv, wg_id);
  }
}

#undef TTS_BLOCK_COLUMN
#undef TTS_BLOCK_INPUT
#undef TTS_BLOCK_WEIGHT
#undef TTS_BLOCK_CONVERT
#undef TTS_BLOCK_ADD
#undef TTS_FOUR_BLOCKS
#undef TTS_EIGHT_BLOCKS
#undef TTS_ADD_BLOCKS

// Four waves per group: two rows per wave, Burst is not used. Eight: one row.
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials, int Waves, int Burst>
[[loom::inline]] void linear_residual_sq_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials) {
  if constexpr (Waves == 8) {
    linear_residual_sq_one_row_body<RowsN, ColsN, NPartials, Burst>(
        input, weight, aux, output, sq_partials);
  } else {
    linear_residual_sq_wave32_body<RowsN, ColsN, NPartials>(
        input, weight, aux, output, sq_partials);
  }
}

#define TTS_DECODE_RESIDUAL_SQ_KERNEL(sym, RowsN, ColsN, Waves, NPartials, Burst) \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> weight,                    \
                  loom::type::buffer<const BFloat> aux,                       \
                  loom::type::buffer<BFloat> output,                          \
                  loom::type::buffer<float> sq_partials);                     \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> weight,                      \
                loom::type::buffer<const BFloat> aux,                         \
                loom::type::buffer<BFloat> output,                            \
                loom::type::buffer<float> sq_partials) {                      \
    (void)sq_partials;                                                        \
    linear_single_token_fallback_body<RowsN, ColsN, 2>(input, weight, aux,    \
                                                       output);               \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> weight,                     \
                 loom::type::buffer<const BFloat> aux,                        \
                 loom::type::buffer<BFloat> output,                           \
                 loom::type::buffer<float> sq_partials)                       \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_residual_sq_body<RowsN, ColsN, NPartials, Waves, Burst>(           \
        input, weight, aux, output, sq_partials);                             \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, 8 / Waves, RowsN>), loom::symbol(#sym)]] \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> weight,                           \
           loom::type::buffer<const BFloat> aux,                              \
           loom::type::buffer<BFloat> output,                                 \
           loom::type::buffer<float> sq_partials) {                           \
    loom::template_apply<sym##_impl>(input, weight, aux, output,              \
                                     sq_partials);                            \
  }

TTS_DECODE_RESIDUAL_SQ_KERNEL(qwen_tts_lin_po_decode_sq, 1024, 2048, 4, 128, 1)
TTS_DECODE_RESIDUAL_SQ_KERNEL(qwen_tts_lin_pdown_decode_sq, 1024, 3072, 4, 128, 1)
TTS_DECODE_RESIDUAL_SQ_KERNEL(qwen_tts_lin_o_decode_sq, 2048, 2048, 8, 256, 4)
TTS_DECODE_RESIDUAL_SQ_KERNEL(qwen_tts_lin_down_decode_sq, 2048, 6144, 8, 256, 8)

// Fused pred_embed + MTP projection + sq_partials (1.7B steps 1..14)
LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_pred_embed_mtp_decode_sq")
void qwen_tts_pred_embed_mtp_decode_sq_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials, int code_slot);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_pred_embed_mtp_decode_sq_impl)
[[loom::priority(1)]]
void qwen_tts_pred_embed_mtp_decode_sq_fb(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials, int code_slot) {
  (void)sq_partials;
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  loom::assume(loom::predicate::range(code_slot, 0, kCodebooks - 1));
  Index slot_i = loom::index::cast(code_slot);
  Index code_index = frame * Index{kCodebooks} + slot_i;
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));
  auto ev = loom::buffer::view<kCodecVocab, 2048>(codec_weight, {});
  auto wv = loom::buffer::view<1024, 2048>(mtp_w, {});
  auto bv = loom::buffer::view<1024>(mtp_b, {});
  auto ov = loom::buffer::view<1, 1024>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < Index{1024}; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, 1023));
    Float8 s = zero;
    for (Index c = lane * Index{8}; c < Index{2048}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, 2040));
      BFloat8 xv = loom::vector::load<BFloat8>(ev, loom::type::indices{token_i, c});
      BFloat8 wraw = loom::vector::load<BFloat8>(wv, loom::type::indices{r, c});
      s = vector_fmaf(loom::convert<Float8>(wraw), loom::convert<Float8>(xv), s);
    }
    float acc = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(s, 0.0f));
    if (lane == Index{0}) {
      float b = static_cast<float>(loom::view::load(bv, r));
      loom::view::store(linear_epilogue<true, 0>(acc, b, 0.0f), ov, Index{0}, r);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_pred_embed_mtp_decode_sq_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_pred_embed_mtp_decode_sq_w32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials, int code_slot)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  loom::assume(loom::predicate::range(code_slot, 0, kCodebooks - 1));
  Index slot_i = loom::index::cast(code_slot);
  Index code_index = frame * Index{kCodebooks} + slot_i;
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));

  auto ev = loom::buffer::view<kCodecVocab, 2048>(codec_weight, {});
  auto wv = loom::buffer::view<1024, 2048>(mtp_w, {});
  auto bv = loom::buffer::view<1024>(mtp_b, {});
  auto ov = loom::buffer::view<1, 1024>(output, {});
  auto sqv = loom::buffer::view<128>(sq_partials, {});
  auto* wg_sq_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{4});
  auto wg_sq = loom::buffer::view<4>(wg_sq_mem, {});
  Index wg_id = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wg_id, 0, 127));
  loom::assume(loom::predicate::range(wid, 0, 3));
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index global_wave = wg_id * Index{4} + wid;
  Index r0 = global_wave * Index{2};
  Index r1 = r0 + Index{1};
  loom::assume(loom::predicate::range(r0, 0, 1022));
  loom::assume(loom::predicate::range(r1, 1, 1023));
  constexpr long long kSteps = 2048 / 256;
  Index k_off = global_wave % Index{kSteps};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Float8 s0 = zero;
  Float8 s1 = zero;
  for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
    Index step = ks + k_off;
    if (step >= Index{kSteps}) step = step - Index{kSteps};
    Index c = step * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c, 0, 2040));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(ev, loom::type::indices{token_i, c}));
    Float8 w0 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c}));
    Float8 w1 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c}));
    s0 = vector_fmaf(w0, xf, s0);
    s1 = vector_fmaf(w1, xf, s1);
  }
  float res0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
  float res1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
  if (sub_lane == Index{0}) {
    float b0 = static_cast<float>(loom::view::load(bv, r0));
    float b1 = static_cast<float>(loom::view::load(bv, r1));
    BFloat out0 = linear_epilogue<true, 0>(res0, b0, 0.0f);
    BFloat out1 = linear_epilogue<true, 0>(res1, b1, 0.0f);
    loom::view::store(out0, ov, Index{0}, r0);
    loom::view::store(out1, ov, Index{0}, r1);
    float f0 = static_cast<float>(out0);
    float f1 = static_cast<float>(out1);
    loom::view::store(f0 * f0 + f1 * f1, wg_sq, wid);
  }
  lds_wg_barrier();
  if (wid == Index{0} && sub_lane == Index{0}) {
    float sum4 = loom::view::load(wg_sq, Index{0}) +
                 loom::view::load(wg_sq, Index{1}) +
                 loom::view::load(wg_sq, Index{2}) +
                 loom::view::load(wg_sq, Index{3});
    loom::view::store(sum4, sqv, wg_id);
  }
}

[[loom::kernel(config_decode_gemv<4, 2, 1024>),
  loom::symbol("qwen_tts_pred_embed_mtp_decode_sq")]]
void qwen_tts_pred_embed_mtp_decode_sq(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const BFloat> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials, int code_slot) {
  loom::template_apply<qwen_tts_pred_embed_mtp_decode_sq_impl>(
      work, streams, codec_weight, mtp_w, mtp_b, output, sq_partials,
      code_slot);
}

// Inline-RMSNorm fallback for plain GEMV
template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_norm_plain_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
  float inv = compute_inv_rms_fallback<ColsN>(input);
  Float8 inv_vec = inv;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < kRows; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsMax));
    Float8 s = zero;
    for (Index c = lane * Index{8}; c < kCols; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
      BFloat8 lnraw = loom::vector::load<BFloat8>(lnv, loom::type::indices{c});
      Float8 xf = apply_inline_rmsnorm8(xv, lnraw, inv_vec);
      Float8 wf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(wv, loom::type::indices{r, c}));
      s = vector_fmaf(wf, xf, s);
    }
    float acc = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(s, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(linear_epilogue<false, 0>(acc, 0.0f, 0.0f),
                        ov, Index{0}, r);
    }
  }
}

// Inline-RMSNorm fallback for GateUp+SwiGLU
template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_norm_gateup_swiglu_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const BFloat> gw,
    loom::type::buffer<const BFloat> uw,
    loom::type::buffer<BFloat> output) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
  float inv = compute_inv_rms_fallback<ColsN>(input);
  Float8 inv_vec = inv;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto gvw = loom::buffer::view<RowsN, ColsN>(gw, {});
  auto uvw = loom::buffer::view<RowsN, ColsN>(uw, {});
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < kRows; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsMax));
    Float8 sg = zero, su = zero;
    for (Index c = lane * Index{8}; c < kCols; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c});
      BFloat8 lnraw = loom::vector::load<BFloat8>(lnv, loom::type::indices{c});
      Float8 xf = apply_inline_rmsnorm8(xv, lnraw, inv_vec);
      sg = vector_fmaf(
          loom::convert<Float8>(loom::vector::load<BFloat8>(gvw, loom::type::indices{r, c})),
          xf, sg);
      su = vector_fmaf(
          loom::convert<Float8>(loom::vector::load<BFloat8>(uvw, loom::type::indices{r, c})),
          xf, su);
    }
    float rg = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(sg, 0.0f));
    float ru = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(su, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, r);
    }
  }
}

// Sum of one weight row of 1024 columns. Each lane has eight columns of four
// blocks and adds them in the order given.
[[loom::inline]] float row_sum_1024(BFloat8 w0, BFloat8 w1, BFloat8 w2,
                                    BFloat8 w3, Float8 x0, Float8 x1,
                                    Float8 x2, Float8 x3) {
  Float8 s = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  s = vector_fmaf(loom::convert<Float8>(w0), x0, s);
  s = vector_fmaf(loom::convert<Float8>(w1), x1, s);
  s = vector_fmaf(loom::convert<Float8>(w2), x2, s);
  s = vector_fmaf(loom::convert<Float8>(w3), x3, s);
  return loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s, 0.0f));
}

// Inline-RMSNorm wave32 QKV body (1024 -> RowsPerWave=4, 2048 -> RowsPerWave=2)
template <loom::type::size_type QRowsN, loom::type::size_type KVRowsN,
          loom::type::size_type ColsN, int RowsPerWave, int NPartials>
[[loom::inline]] void linear_norm_qkv_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const BFloat> q_weight,
    loom::type::buffer<const BFloat> k_weight,
    loom::type::buffer<const BFloat> v_weight,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  constexpr long long kQ = static_cast<long long>(QRowsN);
  constexpr long long kKV = static_cast<long long>(KVRowsN);
  constexpr long long kTotal = kQ + 2 * kKV;
  constexpr long long kColsV = static_cast<long long>(ColsN);
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto qw = loom::buffer::view<QRowsN, ColsN>(q_weight, {});
  auto kw = loom::buffer::view<KVRowsN, ColsN>(k_weight, {});
  auto vw = loom::buffer::view<KVRowsN, ColsN>(v_weight, {});
  auto qo = loom::buffer::view<1, QRowsN>(q_out, {});
  auto ko = loom::buffer::view<1, KVRowsN>(k_out, {});
  auto vo = loom::buffer::view<1, KVRowsN>(v_out, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 inv_vec = load_inv_rms_from_partials_w32<NPartials, kColsV>(
      sq_partials, sub_lane);
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (kColsV == 1024 && RowsPerWave == 1) {
    // One row per wave and one wave per group, so that no wave waits for the
    // rows of another. Each row starts at the same block of 256 columns as with
    // four rows per wave, which keeps the order of additions.
    Index row = global_wave;
    loom::assume(loom::predicate::range(row, 0, kTotal - 1));
    Index k0 = (row / Index{4}) % Index{4};
    Index k1 = (k0 + Index{1}) % Index{4};
    Index k2 = (k0 + Index{2}) % Index{4};
    Index k3 = (k0 + Index{3}) % Index{4};
    Index c0 = k0 * Index{256} + sub_lane * Index{8};
    Index c1 = k1 * Index{256} + sub_lane * Index{8};
    Index c2 = k2 * Index{256} + sub_lane * Index{8};
    Index c3 = k3 * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c0, 0, 1016));
    loom::assume(loom::predicate::range(c1, 0, 1016));
    loom::assume(loom::predicate::range(c2, 0, 1016));
    loom::assume(loom::predicate::range(c3, 0, 1016));
    Float8 xf0 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c0}), inv_vec);
    Float8 xf1 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c1}), inv_vec);
    Float8 xf2 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c2}), inv_vec);
    Float8 xf3 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c3}), inv_vec);
    if (row < Index{kQ}) {
      Index r = row;
      loom::assume(loom::predicate::range(r, 0, kQ - 1));
      BFloat8 w0 = loom::vector::load<BFloat8>(qw, loom::type::indices{r, c0});
      BFloat8 w1 = loom::vector::load<BFloat8>(qw, loom::type::indices{r, c1});
      BFloat8 w2 = loom::vector::load<BFloat8>(qw, loom::type::indices{r, c2});
      BFloat8 w3 = loom::vector::load<BFloat8>(qw, loom::type::indices{r, c3});
      float a = row_sum_1024(w0, w1, w2, w3, xf0, xf1, xf2, xf3);
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a), qo, Index{0}, r);
      }
    } else if (row < Index{kQ + kKV}) {
      Index r = row - Index{kQ};
      loom::assume(loom::predicate::range(r, 0, kKV - 1));
      BFloat8 w0 = loom::vector::load<BFloat8>(kw, loom::type::indices{r, c0});
      BFloat8 w1 = loom::vector::load<BFloat8>(kw, loom::type::indices{r, c1});
      BFloat8 w2 = loom::vector::load<BFloat8>(kw, loom::type::indices{r, c2});
      BFloat8 w3 = loom::vector::load<BFloat8>(kw, loom::type::indices{r, c3});
      float a = row_sum_1024(w0, w1, w2, w3, xf0, xf1, xf2, xf3);
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a), ko, Index{0}, r);
      }
    } else {
      Index r = row - Index{kQ + kKV};
      loom::assume(loom::predicate::range(r, 0, kKV - 1));
      BFloat8 w0 = loom::vector::load<BFloat8>(vw, loom::type::indices{r, c0});
      BFloat8 w1 = loom::vector::load<BFloat8>(vw, loom::type::indices{r, c1});
      BFloat8 w2 = loom::vector::load<BFloat8>(vw, loom::type::indices{r, c2});
      BFloat8 w3 = loom::vector::load<BFloat8>(vw, loom::type::indices{r, c3});
      float a = row_sum_1024(w0, w1, w2, w3, xf0, xf1, xf2, xf3);
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a), vo, Index{0}, r);
      }
    }
  } else if constexpr (kColsV == 1024 && RowsPerWave == 4) {
    Index k0 = global_wave % Index{4};
    Index k1 = (k0 + Index{1}) % Index{4};
    Index k2 = (k0 + Index{2}) % Index{4};
    Index k3 = (k0 + Index{3}) % Index{4};
    Index c0 = k0 * Index{256} + sub_lane * Index{8};
    Index c1 = k1 * Index{256} + sub_lane * Index{8};
    Index c2 = k2 * Index{256} + sub_lane * Index{8};
    Index c3 = k3 * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c0, 0, 1016));
    loom::assume(loom::predicate::range(c1, 0, 1016));
    loom::assume(loom::predicate::range(c2, 0, 1016));
    loom::assume(loom::predicate::range(c3, 0, 1016));
    Float8 xf0 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c0}), inv_vec);
    Float8 xf1 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c1}), inv_vec);
    Float8 xf2 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c2}), inv_vec);
    Float8 xf3 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c3}), inv_vec);

    for (Index row_base = global_wave * Index{4}; row_base < Index{kTotal};
         row_base = row_base + wave_stride * Index{4}) {
      if (row_base < Index{kQ}) {
        Index r0 = row_base, r1 = row_base + Index{1}, r2 = row_base + Index{2}, r3 = row_base + Index{3};
        loom::assume(loom::predicate::range(r0, 0, kQ - 4));
        loom::assume(loom::predicate::range(r1, 1, kQ - 3));
        loom::assume(loom::predicate::range(r2, 2, kQ - 2));
        loom::assume(loom::predicate::range(r3, 3, kQ - 1));
        Float8 s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c0})), xf0, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c0})), xf0, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r2, c0})), xf0, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r3, c0})), xf0, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c1})), xf1, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c1})), xf1, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r2, c1})), xf1, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r3, c1})), xf1, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c2})), xf2, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c2})), xf2, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r2, c2})), xf2, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r3, c2})), xf2, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c3})), xf3, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c3})), xf3, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r2, c3})), xf3, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r3, c3})), xf3, s3);
        float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
        float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
        float a2 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s2, 0.0f));
        float a3 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s3, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(a0), qo, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(a1), qo, Index{0}, r1);
          loom::view::store(static_cast<BFloat>(a2), qo, Index{0}, r2);
          loom::view::store(static_cast<BFloat>(a3), qo, Index{0}, r3);
        }
      } else if (row_base < Index{kQ + kKV}) {
        Index base = row_base - Index{kQ};
        Index r0 = base, r1 = base + Index{1}, r2 = base + Index{2}, r3 = base + Index{3};
        loom::assume(loom::predicate::range(r0, 0, kKV - 4));
        loom::assume(loom::predicate::range(r1, 1, kKV - 3));
        loom::assume(loom::predicate::range(r2, 2, kKV - 2));
        loom::assume(loom::predicate::range(r3, 3, kKV - 1));
        Float8 s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c0})), xf0, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c0})), xf0, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r2, c0})), xf0, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r3, c0})), xf0, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c1})), xf1, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c1})), xf1, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r2, c1})), xf1, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r3, c1})), xf1, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c2})), xf2, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c2})), xf2, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r2, c2})), xf2, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r3, c2})), xf2, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c3})), xf3, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c3})), xf3, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r2, c3})), xf3, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r3, c3})), xf3, s3);
        float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
        float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
        float a2 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s2, 0.0f));
        float a3 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s3, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(a0), ko, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(a1), ko, Index{0}, r1);
          loom::view::store(static_cast<BFloat>(a2), ko, Index{0}, r2);
          loom::view::store(static_cast<BFloat>(a3), ko, Index{0}, r3);
        }
      } else {
        Index base = row_base - Index{kQ + kKV};
        Index r0 = base, r1 = base + Index{1}, r2 = base + Index{2}, r3 = base + Index{3};
        loom::assume(loom::predicate::range(r0, 0, kKV - 4));
        loom::assume(loom::predicate::range(r1, 1, kKV - 3));
        loom::assume(loom::predicate::range(r2, 2, kKV - 2));
        loom::assume(loom::predicate::range(r3, 3, kKV - 1));
        Float8 s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c0})), xf0, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c0})), xf0, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r2, c0})), xf0, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r3, c0})), xf0, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c1})), xf1, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c1})), xf1, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r2, c1})), xf1, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r3, c1})), xf1, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c2})), xf2, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c2})), xf2, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r2, c2})), xf2, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r3, c2})), xf2, s3);
        s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c3})), xf3, s0);
        s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c3})), xf3, s1);
        s2 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r2, c3})), xf3, s2);
        s3 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r3, c3})), xf3, s3);
        float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
        float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
        float a2 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s2, 0.0f));
        float a3 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s3, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(a0), vo, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(a1), vo, Index{0}, r1);
          loom::view::store(static_cast<BFloat>(a2), vo, Index{0}, r2);
          loom::view::store(static_cast<BFloat>(a3), vo, Index{0}, r3);
        }
      }
    }
  } else {
    constexpr long long kColsVecMax = kColsV - 8;
    constexpr long long kSteps = kColsV / 256;
    Index k_off = global_wave % Index{kSteps};
    for (Index row_base = global_wave * Index{2}; row_base < Index{kTotal};
         row_base = row_base + wave_stride * Index{2}) {
      if (row_base < Index{kQ}) {
        Index r0 = row_base, r1 = row_base + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kQ - 2));
        loom::assume(loom::predicate::range(r1, 1, kQ - 1));
        Float8 s0 = zero, s1 = zero;
        for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
          Index step = ks + k_off;
          if (step >= Index{kSteps}) step = step - Index{kSteps};
          Index c = step * Index{256} + sub_lane * Index{8};
          loom::assume(loom::predicate::range(c, 0, kColsVecMax));
          Float8 xf = apply_inline_rmsnorm8(
              loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
              loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_vec);
          s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c})), xf, s0);
          s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c})), xf, s1);
        }
        float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
        float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(a0), qo, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(a1), qo, Index{0}, r1);
        }
      } else if (row_base < Index{kQ + kKV}) {
        Index base = row_base - Index{kQ};
        Index r0 = base, r1 = base + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kKV - 2));
        loom::assume(loom::predicate::range(r1, 1, kKV - 1));
        Float8 s0 = zero, s1 = zero;
        for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
          Index step = ks + k_off;
          if (step >= Index{kSteps}) step = step - Index{kSteps};
          Index c = step * Index{256} + sub_lane * Index{8};
          loom::assume(loom::predicate::range(c, 0, kColsVecMax));
          Float8 xf = apply_inline_rmsnorm8(
              loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
              loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_vec);
          s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c})), xf, s0);
          s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c})), xf, s1);
        }
        float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
        float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(a0), ko, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(a1), ko, Index{0}, r1);
        }
      } else {
        Index base = row_base - Index{kQ + kKV};
        Index r0 = base, r1 = base + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kKV - 2));
        loom::assume(loom::predicate::range(r1, 1, kKV - 1));
        Float8 s0 = zero, s1 = zero;
        for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
          Index step = ks + k_off;
          if (step >= Index{kSteps}) step = step - Index{kSteps};
          Index c = step * Index{256} + sub_lane * Index{8};
          loom::assume(loom::predicate::range(c, 0, kColsVecMax));
          Float8 xf = apply_inline_rmsnorm8(
              loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
              loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_vec);
          s0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c})), xf, s0);
          s1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c})), xf, s1);
        }
        float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
        float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
        if (sub_lane == Index{0}) {
          loom::view::store(static_cast<BFloat>(a0), vo, Index{0}, r0);
          loom::view::store(static_cast<BFloat>(a1), vo, Index{0}, r1);
        }
      }
    }
  }
}

// Inline-RMSNorm wave32 GateUp+SwiGLU body (joint K-loop for 2048 too!)
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int PairsPerWave, int NPartials>
[[loom::inline]] void linear_norm_gateup_swiglu_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto gw = loom::buffer::view<RowsN, ColsN>(gate_weight, {});
  auto uw = loom::buffer::view<RowsN, ColsN>(up_weight, {});
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 inv_vec = load_inv_rms_from_partials_w32<NPartials, kColsV>(
      sq_partials, sub_lane);
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (kColsV == 1024 && PairsPerWave == 1) {
    // One pair of rows per wave, in the order of additions of two pairs per
    // wave. See linear_norm_qkv_wave32_body.
    Index row = global_wave;
    loom::assume(loom::predicate::range(row, 0, kRowsV - 1));
    Index k0 = (row / Index{2}) % Index{4};
    Index k1 = (k0 + Index{1}) % Index{4};
    Index k2 = (k0 + Index{2}) % Index{4};
    Index k3 = (k0 + Index{3}) % Index{4};
    Index c0 = k0 * Index{256} + sub_lane * Index{8};
    Index c1 = k1 * Index{256} + sub_lane * Index{8};
    Index c2 = k2 * Index{256} + sub_lane * Index{8};
    Index c3 = k3 * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c0, 0, 1016));
    loom::assume(loom::predicate::range(c1, 0, 1016));
    loom::assume(loom::predicate::range(c2, 0, 1016));
    loom::assume(loom::predicate::range(c3, 0, 1016));
    Float8 xf0 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c0}), inv_vec);
    Float8 xf1 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c1}), inv_vec);
    Float8 xf2 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c2}), inv_vec);
    Float8 xf3 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c3}), inv_vec);
    BFloat8 g0 = loom::vector::load<BFloat8>(gw, loom::type::indices{row, c0});
    BFloat8 g1 = loom::vector::load<BFloat8>(gw, loom::type::indices{row, c1});
    BFloat8 g2 = loom::vector::load<BFloat8>(gw, loom::type::indices{row, c2});
    BFloat8 g3 = loom::vector::load<BFloat8>(gw, loom::type::indices{row, c3});
    BFloat8 u0 = loom::vector::load<BFloat8>(uw, loom::type::indices{row, c0});
    BFloat8 u1 = loom::vector::load<BFloat8>(uw, loom::type::indices{row, c1});
    BFloat8 u2 = loom::vector::load<BFloat8>(uw, loom::type::indices{row, c2});
    BFloat8 u3 = loom::vector::load<BFloat8>(uw, loom::type::indices{row, c3});
    float rg = row_sum_1024(g0, g1, g2, g3, xf0, xf1, xf2, xf3);
    float ru = row_sum_1024(u0, u1, u2, u3, xf0, xf1, xf2, xf3);
    if (sub_lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, row);
    }
  } else if constexpr (kColsV == 1024 && PairsPerWave == 2) {
    Index k0 = global_wave % Index{4};
    Index k1 = (k0 + Index{1}) % Index{4};
    Index k2 = (k0 + Index{2}) % Index{4};
    Index k3 = (k0 + Index{3}) % Index{4};
    Index c0 = k0 * Index{256} + sub_lane * Index{8};
    Index c1 = k1 * Index{256} + sub_lane * Index{8};
    Index c2 = k2 * Index{256} + sub_lane * Index{8};
    Index c3 = k3 * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c0, 0, 1016));
    loom::assume(loom::predicate::range(c1, 0, 1016));
    loom::assume(loom::predicate::range(c2, 0, 1016));
    loom::assume(loom::predicate::range(c3, 0, 1016));
    Float8 xf0 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c0}), inv_vec);
    Float8 xf1 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c1}), inv_vec);
    Float8 xf2 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c2}), inv_vec);
    Float8 xf3 = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c3}), inv_vec);

    for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
         row_base = row_base + wave_stride * Index{2}) {
      Index r0 = row_base, r1 = row_base + Index{1};
      loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
      loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
      Float8 sg0 = zero, sg1 = zero, su0 = zero, su1 = zero;
      sg0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c0})), xf0, sg0);
      sg1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c0})), xf0, sg1);
      sg0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c1})), xf1, sg0);
      sg1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c1})), xf1, sg1);
      sg0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c2})), xf2, sg0);
      sg1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c2})), xf2, sg1);
      sg0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r0, c3})), xf3, sg0);
      sg1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r1, c3})), xf3, sg1);
      float rg0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg0, 0.0f));
      float rg1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg1, 0.0f));
      su0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c0})), xf0, su0);
      su1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c0})), xf0, su1);
      su0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c1})), xf1, su0);
      su1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c1})), xf1, su1);
      su0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c2})), xf2, su0);
      su1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c2})), xf2, su1);
      su0 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r0, c3})), xf3, su0);
      su1 = vector_fmaf(loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r1, c3})), xf3, su1);
      float ru0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su0, 0.0f));
      float ru1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su1, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(swiglu_pair_epilogue(rg0, ru0), ov, Index{0}, r0);
        loom::view::store(swiglu_pair_epilogue(rg1, ru1), ov, Index{0}, r1);
      }
    }
  } else {
    // Joint K-loop for Cols=2048: loads x & ln_w ONCE per K-step for BOTH gate & up!
    constexpr long long kColsVecMax = kColsV - 8;
    constexpr long long kSteps = kColsV / 256;
    Index k_off = global_wave % Index{kSteps};
    for (Index r = global_wave; r < Index{kRowsV}; r = r + wave_stride) {
      loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
      Float8 sg = zero, su = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        Float8 xf = apply_inline_rmsnorm8(
            loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
            loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_vec);
        Float8 wg = loom::convert<Float8>(
            loom::vector::load<BFloat8>(gw, loom::type::indices{r, c}));
        Float8 wu = loom::convert<Float8>(
            loom::vector::load<BFloat8>(uw, loom::type::indices{r, c}));
        sg = vector_fmaf(wg, xf, sg);
        su = vector_fmaf(wu, xf, su);
      }
      float rg = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg, 0.0f));
      float ru = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, r);
      }
    }
  }
}

// Inline-RMSNorm wave32 plain GEMV body (plm_decode_norm: 2048x1024, RowsPerWave=4)
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials>
[[loom::inline]] void linear_norm_plain_1024_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  static_assert(static_cast<long long>(ColsN) == 1024, "ColsN must be 1024");
  auto iv = loom::buffer::view<1, 1024>(input, {});
  auto lnv = loom::buffer::view<1024>(ln_w, {});
  auto wv = loom::buffer::view<RowsN, 1024>(weight, {});
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Float8 inv_vec = load_inv_rms_from_partials_w32<NPartials, 1024>(
      sq_partials, sub_lane);
  Index k0 = global_wave % Index{4};
  Index k1 = (k0 + Index{1}) % Index{4};
  Index k2 = (k0 + Index{2}) % Index{4};
  Index k3 = (k0 + Index{3}) % Index{4};
  Index c0 = k0 * Index{256} + sub_lane * Index{8};
  Index c1 = k1 * Index{256} + sub_lane * Index{8};
  Index c2 = k2 * Index{256} + sub_lane * Index{8};
  Index c3 = k3 * Index{256} + sub_lane * Index{8};
  loom::assume(loom::predicate::range(c0, 0, 1016));
  loom::assume(loom::predicate::range(c1, 0, 1016));
  loom::assume(loom::predicate::range(c2, 0, 1016));
  loom::assume(loom::predicate::range(c3, 0, 1016));
  Float8 xf0 = apply_inline_rmsnorm8(
      loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0}),
      loom::vector::load<BFloat8>(lnv, loom::type::indices{c0}), inv_vec);
  Float8 xf1 = apply_inline_rmsnorm8(
      loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1}),
      loom::vector::load<BFloat8>(lnv, loom::type::indices{c1}), inv_vec);
  Float8 xf2 = apply_inline_rmsnorm8(
      loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2}),
      loom::vector::load<BFloat8>(lnv, loom::type::indices{c2}), inv_vec);
  Float8 xf3 = apply_inline_rmsnorm8(
      loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3}),
      loom::vector::load<BFloat8>(lnv, loom::type::indices{c3}), inv_vec);
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
       row_base = row_base + wave_stride * Index{2}) {
    Index r0 = row_base, r1 = row_base + Index{1};
    loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
    loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
    Float8 s0 = zero, s1 = zero;
    BFloat8 w00 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c0});
    BFloat8 w10 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c0});
    BFloat8 w01 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c1});
    BFloat8 w11 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c1});
    s0 = vector_fmaf(loom::convert<Float8>(w00), xf0, s0);
    s1 = vector_fmaf(loom::convert<Float8>(w10), xf0, s1);
    BFloat8 w02 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c2});
    BFloat8 w12 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c2});
    s0 = vector_fmaf(loom::convert<Float8>(w01), xf1, s0);
    s1 = vector_fmaf(loom::convert<Float8>(w11), xf1, s1);
    BFloat8 w03 = loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c3});
    BFloat8 w13 = loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c3});
    s0 = vector_fmaf(loom::convert<Float8>(w02), xf2, s0);
    s1 = vector_fmaf(loom::convert<Float8>(w12), xf2, s1);
    s0 = vector_fmaf(loom::convert<Float8>(w03), xf3, s0);
    s1 = vector_fmaf(loom::convert<Float8>(w13), xf3, s1);
    float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
    float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
    if (sub_lane == Index{0}) {
      loom::view::store(static_cast<BFloat>(a0), ov, Index{0}, r0);
      loom::view::store(static_cast<BFloat>(a1), ov, Index{0}, r1);
    }
  }
}

#define TTS_DECODE_NORM_QKV_KERNEL(sym, QRowsN, KVRowsN, ColsN, Waves, Rpw, NPartials) \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> ln_w,                      \
                  loom::type::buffer<const float> sq_partials,                \
                  loom::type::buffer<const BFloat> qw,                        \
                  loom::type::buffer<const BFloat> kw,                        \
                  loom::type::buffer<const BFloat> vw,                        \
                  loom::type::buffer<BFloat> qo,                              \
                  loom::type::buffer<BFloat> ko,                              \
                  loom::type::buffer<BFloat> vo);                             \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> ln_w,                        \
                loom::type::buffer<const float> sq_partials,                  \
                loom::type::buffer<const BFloat> qw,                          \
                loom::type::buffer<const BFloat> kw,                          \
                loom::type::buffer<const BFloat> vw,                          \
                loom::type::buffer<BFloat> qo,                                \
                loom::type::buffer<BFloat> ko,                                \
                loom::type::buffer<BFloat> vo) {                              \
    (void)sq_partials;                                                        \
    linear_norm_plain_fallback_body<QRowsN, ColsN>(input, ln_w, qw, qo);      \
    linear_norm_plain_fallback_body<KVRowsN, ColsN>(input, ln_w, kw, ko);     \
    linear_norm_plain_fallback_body<KVRowsN, ColsN>(input, ln_w, vw, vo);     \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> ln_w,                       \
                 loom::type::buffer<const float> sq_partials,                 \
                 loom::type::buffer<const BFloat> qw,                         \
                 loom::type::buffer<const BFloat> kw,                         \
                 loom::type::buffer<const BFloat> vw,                         \
                 loom::type::buffer<BFloat> qo,                               \
                 loom::type::buffer<BFloat> ko,                               \
                 loom::type::buffer<BFloat> vo)                               \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_norm_qkv_wave32_body<QRowsN, KVRowsN, ColsN, Rpw, NPartials>(      \
        input, ln_w, sq_partials, qw, kw, vw, qo, ko, vo);                    \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, Rpw, (QRowsN) + 2 * (KVRowsN)>),   \
    loom::symbol(#sym)]]                                                      \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> ln_w,                             \
           loom::type::buffer<const float> sq_partials,                       \
           loom::type::buffer<const BFloat> qw,                               \
           loom::type::buffer<const BFloat> kw,                               \
           loom::type::buffer<const BFloat> vw,                               \
           loom::type::buffer<BFloat> qo,                                     \
           loom::type::buffer<BFloat> ko,                                     \
           loom::type::buffer<BFloat> vo) {                                   \
    loom::template_apply<sym##_impl>(input, ln_w, sq_partials, qw, kw, vw,    \
                                     qo, ko, vo);                             \
  }

#define TTS_DECODE_NORM_GATEUP_SWIGLU_KERNEL(sym, RowsN, ColsN, Waves, Pairs, NPartials) \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> ln_w,                      \
                  loom::type::buffer<const float> sq_partials,                \
                  loom::type::buffer<const BFloat> gw,                        \
                  loom::type::buffer<const BFloat> uw,                        \
                  loom::type::buffer<BFloat> output);                         \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> ln_w,                        \
                loom::type::buffer<const float> sq_partials,                  \
                loom::type::buffer<const BFloat> gw,                          \
                loom::type::buffer<const BFloat> uw,                          \
                loom::type::buffer<BFloat> output) {                          \
    (void)sq_partials;                                                        \
    linear_norm_gateup_swiglu_fallback_body<RowsN, ColsN>(input, ln_w, gw,    \
                                                          uw, output);        \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> ln_w,                       \
                 loom::type::buffer<const float> sq_partials,                 \
                 loom::type::buffer<const BFloat> gw,                         \
                 loom::type::buffer<const BFloat> uw,                         \
                 loom::type::buffer<BFloat> output)                           \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_norm_gateup_swiglu_wave32_body<RowsN, ColsN, Pairs, NPartials>(    \
        input, ln_w, sq_partials, gw, uw, output);                            \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, Pairs, RowsN>), loom::symbol(#sym)]] \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> ln_w,                             \
           loom::type::buffer<const float> sq_partials,                       \
           loom::type::buffer<const BFloat> gw,                               \
           loom::type::buffer<const BFloat> uw,                               \
           loom::type::buffer<BFloat> output) {                               \
    loom::template_apply<sym##_impl>(input, ln_w, sq_partials, gw, uw,        \
                                     output);                                 \
  }

TTS_DECODE_NORM_QKV_KERNEL(qwen_tts_lin_talker_qkv_norm, 2048, 1024, 2048, 4, 2, 256)
TTS_DECODE_NORM_QKV_KERNEL(qwen_tts_lin_pred_qkv_norm, 2048, 1024, 1024, 1, 1, 128)
TTS_DECODE_NORM_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_talker_gateup_swiglu_norm, 6144, 2048, 4, 1, 256)
TTS_DECODE_NORM_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_pred_gateup_swiglu_norm, 3072, 1024, 1, 1, 128)

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_plm_decode_norm")
void qwen_tts_lin_plm_decode_norm_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_plm_decode_norm_impl)
[[loom::priority(1)]]
void qwen_tts_lin_plm_decode_norm_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output) {
  (void)sq_partials;
  linear_norm_plain_fallback_body<2048, 1024>(input, ln_w, weight, output);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_plm_decode_norm_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_plm_decode_norm_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  linear_norm_plain_1024_wave32_body<2048, 1024, 128>(
      input, ln_w, sq_partials, weight, output);
}

[[loom::kernel(config_decode_gemv<4, 2, 2048>),
  loom::symbol("qwen_tts_lin_plm_decode_norm")]]
void qwen_tts_lin_plm_decode_norm(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_tts_lin_plm_decode_norm_impl>(
      input, ln_w, sq_partials, weight, output);
}

// --- Pass 7: Fused M=2 wave32 predictor step-0 kernels -------------------

// M=2 fused Q/K/V (2048+1024+1024 x 1024): reads Q/K/V weights ONCE for both tokens!
LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_pred_qkv_m2")
void qwen_tts_lin_pred_qkv_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> qw,
    loom::type::buffer<const BFloat> kw,
    loom::type::buffer<const BFloat> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_pred_qkv_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_pred_qkv_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> qw,
    loom::type::buffer<const BFloat> kw,
    loom::type::buffer<const BFloat> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo) {
  linear_body<2048, 1024, false, 0>(input, qw, qw, qw, qo, Index{2});
  linear_body<1024, 1024, false, 0>(input, kw, kw, kw, ko, Index{2});
  linear_body<1024, 1024, false, 0>(input, vw, vw, vw, vo, Index{2});
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_pred_qkv_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_pred_qkv_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> q_weight,
    loom::type::buffer<const BFloat> k_weight,
    loom::type::buffer<const BFloat> v_weight,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto qw = loom::buffer::view<2048, 1024>(q_weight, {});
  auto kw = loom::buffer::view<1024, 1024>(k_weight, {});
  auto vw = loom::buffer::view<1024, 1024>(v_weight, {});
  auto qo = loom::buffer::view<2, 2048>(q_out, {});
  auto ko = loom::buffer::view<2, 1024>(k_out, {});
  auto vo = loom::buffer::view<2, 1024>(v_out, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index k0 = global_wave % Index{4};
  Index k1 = (k0 + Index{1}) % Index{4};
  Index k2 = (k0 + Index{2}) % Index{4};
  Index k3 = (k0 + Index{3}) % Index{4};
  Index c0 = k0 * Index{256} + sub_lane * Index{8};
  Index c1 = k1 * Index{256} + sub_lane * Index{8};
  Index c2 = k2 * Index{256} + sub_lane * Index{8};
  Index c3 = k3 * Index{256} + sub_lane * Index{8};
  loom::assume(loom::predicate::range(c0, 0, 1016));
  loom::assume(loom::predicate::range(c1, 0, 1016));
  loom::assume(loom::predicate::range(c2, 0, 1016));
  loom::assume(loom::predicate::range(c3, 0, 1016));
  Float8 x00 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0}));
  Float8 x01 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1}));
  Float8 x02 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2}));
  Float8 x03 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3}));
  Float8 x10 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c0}));
  Float8 x11 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c1}));
  Float8 x12 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c2}));
  Float8 x13 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c3}));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index row_base = global_wave * Index{2}; row_base < Index{4096};
       row_base = row_base + wave_stride * Index{2}) {
    if (row_base < Index{2048}) {
      Index r0 = row_base, r1 = row_base + Index{1};
      loom::assume(loom::predicate::range(r0, 0, 2046));
      loom::assume(loom::predicate::range(r1, 1, 2047));
      Float8 s00 = zero, s01 = zero, s10 = zero, s11 = zero;
      Float8 w0, w1;
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c0}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c0}));
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c1}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c1}));
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c2}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c2}));
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r0, c3}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(qw, loom::type::indices{r1, c3}));
      s00 = vector_fmaf(w0, x03, s00); s01 = vector_fmaf(w0, x13, s01);
      s10 = vector_fmaf(w1, x03, s10); s11 = vector_fmaf(w1, x13, s11);
      float a00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
      float a01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
      float a10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
      float a11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a00), qo, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a01), qo, Index{1}, r0);
        loom::view::store(static_cast<BFloat>(a10), qo, Index{0}, r1);
        loom::view::store(static_cast<BFloat>(a11), qo, Index{1}, r1);
      }
    } else if (row_base < Index{3072}) {
      Index r0 = row_base - Index{2048}, r1 = r0 + Index{1};
      loom::assume(loom::predicate::range(r0, 0, 1022));
      loom::assume(loom::predicate::range(r1, 1, 1023));
      Float8 s00 = zero, s01 = zero, s10 = zero, s11 = zero;
      Float8 w0, w1;
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c0}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c0}));
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c1}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c1}));
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c2}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c2}));
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r0, c3}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(kw, loom::type::indices{r1, c3}));
      s00 = vector_fmaf(w0, x03, s00); s01 = vector_fmaf(w0, x13, s01);
      s10 = vector_fmaf(w1, x03, s10); s11 = vector_fmaf(w1, x13, s11);
      float a00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
      float a01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
      float a10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
      float a11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a00), ko, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a01), ko, Index{1}, r0);
        loom::view::store(static_cast<BFloat>(a10), ko, Index{0}, r1);
        loom::view::store(static_cast<BFloat>(a11), ko, Index{1}, r1);
      }
    } else {
      Index r0 = row_base - Index{3072}, r1 = r0 + Index{1};
      loom::assume(loom::predicate::range(r0, 0, 1022));
      loom::assume(loom::predicate::range(r1, 1, 1023));
      Float8 s00 = zero, s01 = zero, s10 = zero, s11 = zero;
      Float8 w0, w1;
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c0}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c0}));
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c1}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c1}));
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c2}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c2}));
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r0, c3}));
      w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(vw, loom::type::indices{r1, c3}));
      s00 = vector_fmaf(w0, x03, s00); s01 = vector_fmaf(w0, x13, s01);
      s10 = vector_fmaf(w1, x03, s10); s11 = vector_fmaf(w1, x13, s11);
      float a00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
      float a01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
      float a10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
      float a11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a00), vo, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a01), vo, Index{1}, r0);
        loom::view::store(static_cast<BFloat>(a10), vo, Index{0}, r1);
        loom::view::store(static_cast<BFloat>(a11), vo, Index{1}, r1);
      }
    }
  }
}

[[loom::kernel(config_decode_gemv<4, 2, 4096>),
  loom::symbol("qwen_tts_lin_pred_qkv_m2")]]
void qwen_tts_lin_pred_qkv_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> qw,
    loom::type::buffer<const BFloat> kw,
    loom::type::buffer<const BFloat> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo) {
  loom::template_apply<qwen_tts_lin_pred_qkv_m2_impl>(
      input, qw, kw, vw, qo, ko, vo);
}

// M=2 fused GateUp+SwiGLU (3072 x 1024): reads Gate/Up ONCE for both tokens!
LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_pred_gateup_swiglu_m2")
void qwen_tts_lin_pred_gateup_swiglu_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gw,
    loom::type::buffer<const BFloat> uw,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_pred_gateup_swiglu_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_pred_gateup_swiglu_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gw,
    loom::type::buffer<const BFloat> uw,
    loom::type::buffer<BFloat> output) {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto gvw = loom::buffer::view<3072, 1024>(gw, {});
  auto uvw = loom::buffer::view<3072, 1024>(uw, {});
  auto ov = loom::buffer::view<2, 3072>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < Index{3072}; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, 3071));
    Float8 sg0 = zero, sg1 = zero, su0 = zero, su1 = zero;
    for (Index c = lane * Index{8}; c < Index{1024}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, 1016));
      Float8 x0 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
      Float8 x1 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c}));
      Float8 wgf = loom::convert<Float8>(loom::vector::load<BFloat8>(gvw, loom::type::indices{r, c}));
      Float8 wuf = loom::convert<Float8>(loom::vector::load<BFloat8>(uvw, loom::type::indices{r, c}));
      sg0 = vector_fmaf(wgf, x0, sg0); sg1 = vector_fmaf(wgf, x1, sg1);
      su0 = vector_fmaf(wuf, x0, su0); su1 = vector_fmaf(wuf, x1, su1);
    }
    float rg0 = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(sg0, 0.0f));
    float rg1 = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(sg1, 0.0f));
    float ru0 = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(su0, 0.0f));
    float ru1 = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(su1, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg0, ru0), ov, Index{0}, r);
      loom::view::store(swiglu_pair_epilogue(rg1, ru1), ov, Index{1}, r);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_pred_gateup_swiglu_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_pred_gateup_swiglu_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto gw = loom::buffer::view<3072, 1024>(gate_weight, {});
  auto uw = loom::buffer::view<3072, 1024>(up_weight, {});
  auto ov = loom::buffer::view<2, 3072>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index k0 = global_wave % Index{4};
  Index k1 = (k0 + Index{1}) % Index{4};
  Index k2 = (k0 + Index{2}) % Index{4};
  Index k3 = (k0 + Index{3}) % Index{4};
  Index c0 = k0 * Index{256} + sub_lane * Index{8};
  Index c1 = k1 * Index{256} + sub_lane * Index{8};
  Index c2 = k2 * Index{256} + sub_lane * Index{8};
  Index c3 = k3 * Index{256} + sub_lane * Index{8};
  loom::assume(loom::predicate::range(c0, 0, 1016));
  loom::assume(loom::predicate::range(c1, 0, 1016));
  loom::assume(loom::predicate::range(c2, 0, 1016));
  loom::assume(loom::predicate::range(c3, 0, 1016));
  Float8 x00 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c0}));
  Float8 x01 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c1}));
  Float8 x02 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c2}));
  Float8 x03 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c3}));
  Float8 x10 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c0}));
  Float8 x11 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c1}));
  Float8 x12 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c2}));
  Float8 x13 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c3}));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = global_wave; r < Index{3072}; r = r + wave_stride) {
    loom::assume(loom::predicate::range(r, 0, 3071));
    Float8 sg0 = zero, sg1 = zero, su0 = zero, su1 = zero;
    Float8 wg, wu;
    wg = loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r, c0}));
    wu = loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r, c0}));
    sg0 = vector_fmaf(wg, x00, sg0); sg1 = vector_fmaf(wg, x10, sg1);
    su0 = vector_fmaf(wu, x00, su0); su1 = vector_fmaf(wu, x10, su1);
    wg = loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r, c1}));
    wu = loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r, c1}));
    sg0 = vector_fmaf(wg, x01, sg0); sg1 = vector_fmaf(wg, x11, sg1);
    su0 = vector_fmaf(wu, x01, su0); su1 = vector_fmaf(wu, x11, su1);
    wg = loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r, c2}));
    wu = loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r, c2}));
    sg0 = vector_fmaf(wg, x02, sg0); sg1 = vector_fmaf(wg, x12, sg1);
    su0 = vector_fmaf(wu, x02, su0); su1 = vector_fmaf(wu, x12, su1);
    wg = loom::convert<Float8>(loom::vector::load<BFloat8>(gw, loom::type::indices{r, c3}));
    wu = loom::convert<Float8>(loom::vector::load<BFloat8>(uw, loom::type::indices{r, c3}));
    sg0 = vector_fmaf(wg, x03, sg0); sg1 = vector_fmaf(wg, x13, sg1);
    su0 = vector_fmaf(wu, x03, su0); su1 = vector_fmaf(wu, x13, su1);
    float rg0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg0, 0.0f));
    float rg1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg1, 0.0f));
    float ru0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su0, 0.0f));
    float ru1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su1, 0.0f));
    if (sub_lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg0, ru0), ov, Index{0}, r);
      loom::view::store(swiglu_pair_epilogue(rg1, ru1), ov, Index{1}, r);
    }
  }
}

[[loom::kernel(config_decode_gemv<4, 1, 3072>),
  loom::symbol("qwen_tts_lin_pred_gateup_swiglu_m2")]]
void qwen_tts_lin_pred_gateup_swiglu_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gw,
    loom::type::buffer<const BFloat> uw,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_tts_lin_pred_gateup_swiglu_m2_impl>(
      input, gw, uw, output);
}

// M=2 residual-add wave32 GEMV (po_m2: 1024x2048, pdown_m2: 1024x3072)
template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_residual_m2_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  constexpr long long kSteps = kColsV / 256;
  auto iv = loom::buffer::view<2, ColsN>(input, {});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto rv = loom::buffer::view<2, RowsN>(aux, {});
  auto ov = loom::buffer::view<2, RowsN>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index k_off = global_wave % Index{kSteps};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
       row_base = row_base + wave_stride * Index{2}) {
    Index r0 = row_base, r1 = row_base + Index{1};
    loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
    loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
    Float8 s00 = zero, s01 = zero, s10 = zero, s11 = zero;
    for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
      Index step = ks + k_off;
      if (step >= Index{kSteps}) step = step - Index{kSteps};
      Index c = step * Index{256} + sub_lane * Index{8};
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      Float8 x0 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
      Float8 x1 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c}));
      Float8 w0 = loom::convert<Float8>(loom::vector::load<BFloat8>(wv, loom::type::indices{r0, c}));
      Float8 w1 = loom::convert<Float8>(loom::vector::load<BFloat8>(wv, loom::type::indices{r1, c}));
      s00 = vector_fmaf(w0, x0, s00); s01 = vector_fmaf(w0, x1, s01);
      s10 = vector_fmaf(w1, x0, s10); s11 = vector_fmaf(w1, x1, s11);
    }
    float res00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
    float res01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
    float res10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
    float res11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
    if (sub_lane == Index{0}) {
      float a00 = static_cast<float>(loom::view::load(rv, Index{0}, r0));
      float a01 = static_cast<float>(loom::view::load(rv, Index{1}, r0));
      float a10 = static_cast<float>(loom::view::load(rv, Index{0}, r1));
      float a11 = static_cast<float>(loom::view::load(rv, Index{1}, r1));
      loom::view::store(linear_epilogue<false, 2>(res00, 0.0f, a00), ov, Index{0}, r0);
      loom::view::store(linear_epilogue<false, 2>(res01, 0.0f, a01), ov, Index{1}, r0);
      loom::view::store(linear_epilogue<false, 2>(res10, 0.0f, a10), ov, Index{0}, r1);
      loom::view::store(linear_epilogue<false, 2>(res11, 0.0f, a11), ov, Index{1}, r1);
    }
  }
}

#define TTS_DECODE_RESIDUAL_M2_KERNEL(sym, RowsN, ColsN, Waves)               \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> weight,                    \
                  loom::type::buffer<const BFloat> aux,                       \
                  loom::type::buffer<BFloat> output);                         \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> weight,                      \
                loom::type::buffer<const BFloat> aux,                         \
                loom::type::buffer<BFloat> output) {                          \
    linear_body<RowsN, ColsN, false, 2>(input, weight, weight, aux, output,   \
                                        Index{2});                            \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_w32(loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> weight,                     \
                 loom::type::buffer<const BFloat> aux,                        \
                 loom::type::buffer<BFloat> output)                           \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    linear_residual_m2_wave32_body<RowsN, ColsN>(input, weight, aux, output); \
  }                                                                           \
  [[loom::kernel(config_decode_gemv<Waves, 2, RowsN>), loom::symbol(#sym)]]   \
  void sym(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> weight,                           \
           loom::type::buffer<const BFloat> aux,                              \
           loom::type::buffer<BFloat> output) {                               \
    loom::template_apply<sym##_impl>(input, weight, aux, output);             \
  }

TTS_DECODE_RESIDUAL_M2_KERNEL(qwen_tts_lin_po_m2, 1024, 2048, 2)
TTS_DECODE_RESIDUAL_M2_KERNEL(qwen_tts_lin_pdown_m2, 1024, 3072, 2)

// --- Command kernels (read runtime token counts from work or launch arg) ---

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void tts_linear_work_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, int token_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  linear_body<RowsN, ColsN, HasBias, Epilogue>(input, weight, bias, aux,
                                               output, tokens);
}
static loom::kernel::configuration config_qwen_tts_lin_tp1() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_tp1), loom::symbol("qwen_tts_lin_tp1")]]
void qwen_tts_lin_tp1(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, true, 4>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_tp2() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_tp2), loom::symbol("qwen_tts_lin_tp2")]]
void qwen_tts_lin_tp2(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, true, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_q() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_q), loom::symbol("qwen_tts_lin_q")]]
void qwen_tts_lin_q(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_kv() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_kv), loom::symbol("qwen_tts_lin_kv")]]
void qwen_tts_lin_kv(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_o() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_o), loom::symbol("qwen_tts_lin_o")]]
void qwen_tts_lin_o(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_gate() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_gate), loom::symbol("qwen_tts_lin_gate")]]
void qwen_tts_lin_gate(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<6144, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_up() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_up), loom::symbol("qwen_tts_lin_up")]]
void qwen_tts_lin_up(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<6144, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_down() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_down), loom::symbol("qwen_tts_lin_down")]]
void qwen_tts_lin_down(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 6144, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_codec_head() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_codec_head), loom::symbol("qwen_tts_lin_codec_head")]]
void qwen_tts_lin_codec_head(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<3072, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_mtp() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_mtp), loom::symbol("qwen_tts_lin_mtp")]]
void qwen_tts_lin_mtp(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 2048, true, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pq() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pq), loom::symbol("qwen_tts_lin_pq")]]
void qwen_tts_lin_pq(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pkv() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pkv), loom::symbol("qwen_tts_lin_pkv")]]
void qwen_tts_lin_pkv(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_po() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_po), loom::symbol("qwen_tts_lin_po")]]
void qwen_tts_lin_po(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 2048, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pgate() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pgate), loom::symbol("qwen_tts_lin_pgate")]]
void qwen_tts_lin_pgate(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<3072, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pdown() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pdown), loom::symbol("qwen_tts_lin_pdown")]]
void qwen_tts_lin_pdown(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 3072, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_plm() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_plm), loom::symbol("qwen_tts_lin_plm")]]
void qwen_tts_lin_plm(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}
