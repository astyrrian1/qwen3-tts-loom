// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Round 1-3 BF16 prefill (L2 wave order, streamed K=64, single-pass M=96) and
// 16-WG inline exact-split Cody-Waite 1-expf decode attention.
//
// Lives in a separate .cxx library listed in model.json programs.source.libraries
// so loom-import-cxx gives these kernels their own encoding-ID table, keeping
// commands.cxx well under the 65,535 bytecode table ceiling. Uses r3_-prefixed
// private helpers so merging/linking with commands.cxx never collides on
// non-static inline helpers from model_math.h.

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/fragment.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/target/amdgpu.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using BFloat = std::bfloat16_t;
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Int4 = int __attribute__((ext_vector_type(4)));
using Float8 = float __attribute__((ext_vector_type(8)));
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));
using BFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using BFloat16 = std::bfloat16_t __attribute__((ext_vector_type(16)));

LOOM_DEVICE [[loom::symbol("qwen_tts_fmaf4")]]
Float4 r3_vector_fmaf(Float4 a, Float4 b, Float4 c);

[[loom::inline]] static void r3_lds_wg_barrier() {
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
}

[[loom::inline]] static int r3_work_word(loom::type::buffer<unsigned char> work,
                                         int word) {
  auto header = loom::buffer::view<16>(
      loom::buffer::cast<int>(work), Offset{0}, {});
  return loom::view::load(header, loom::index::cast(word));
}

[[loom::inline]] static Index r3_work_row(loom::type::buffer<unsigned char> work) {
  int row = r3_work_word(work, kWorkRow0);
  loom::assume(loom::predicate::range(row, 0, 1));
  return loom::index::cast(row);
}

[[loom::inline]] static Index r3_resolve_position(
    int position_arg, loom::type::buffer<unsigned char> work) {
  int value = position_arg == -2 ? r3_work_word(work, kWorkTalkerPosition)
                                 : position_arg;
  loom::assume(loom::predicate::range(value, 0, kContextCapacity - 1));
  return loom::index::cast(value);
}

[[loom::inline]] static float r3_bf16_round(float value) {
  return static_cast<float>(static_cast<BFloat>(value));
}

[[loom::inline]] static float r3_bf16_gelu(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  float rounded = r3_bf16_round(x);
  float erf = loom::scalar::approximate::erff(rounded * kInvSqrt2);
  return r3_bf16_round(0.5f * rounded * (1.0f + erf));
}

[[loom::inline]] static BFloat r3_linear_epilogue_dynamic(Index has_bias, Index epilogue,
                                               float acc, float bias_value,
                                               float aux_value) {
  float v = acc;
  if (has_bias != Index{0}) {
    v = v + bias_value;
  }
  v = r3_bf16_round(v);
  if (epilogue == Index{1}) {
    v = r3_bf16_gelu(v);
  }
  if (epilogue == Index{2} || epilogue == Index{3}) {
    v = r3_bf16_round(v + aux_value);
  }
  if (epilogue == Index{4}) {
    v = r3_bf16_round(v / (1.0f + loom::scalar::expf(-v)));
  }
  return static_cast<BFloat>(v);
}

[[loom::inline]] static void r3_wmma_publish_tile(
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
          r3_linear_epilogue_dynamic(has_bias, epilogue, value, b, a),
          ov, token, row);
    }
  }
}


// Variant A (tokens >= 65, cols % 64 == 0): identical tile compute and bit-exact
// accumulation order as wmma_linear_wide, but traverses output rows outermost
// (n_tile = task / m_tiles, m_group = task % m_tiles) so workgroups needing the
// same 16-row weight tile run side by side and share weights in L2/MALL.
// Callers keep tokens <= 64 on the untouched wmma_linear_wide path.
[[loom::device, loom::symbol("qwen_tts_r3_wmma_linear_wide_l2order")]]
void qwen_tts_r3_wmma_linear_wide_l2order(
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
    r3_lds_wg_barrier();                                                         \
    r3_wmma_publish_tile(tokens, FIRST, row_base, ORIGIN, has_bias, epilogue,    \
                      bias, aux, scratch, ov, rows);                          \
    r3_lds_wg_barrier();                                                         \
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
      r3_lds_wg_barrier();
      WIDE_A_SUM(0);
      WIDE_A_SUM(1);
      WIDE_A_SUM(2);
      WIDE_A_SUM(3);
      r3_lds_wg_barrier();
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

// Round 3 streamed K=64 prefill tile (M=64, N=16, K=64 full 128-byte weight
// cachelines with pipelined 1xK16 LHS prefetch). In combined compile reports
// (amdgpu:gfx11-generic, 0 spills), cuts prefill VGPRs from 216 (tier 4) to 144
// (tier 7, +75% occ) and max outstanding vmem loads from 34-36 to 16, keeping
// exact k=0,16,32,48 WMMA order.
[[loom::device, loom::symbol("qwen_tts_r3_wmma_linear_wide_stream")]]
void qwen_tts_r3_wmma_linear_wide_stream(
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
    r3_lds_wg_barrier();                                                         \
    r3_wmma_publish_tile(tokens, FIRST, row_base, ORIGIN, has_bias, epilogue,    \
                      bias, aux, scratch, ov, rows);                          \
    r3_lds_wg_barrier();                                                         \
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
      r3_lds_wg_barrier();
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
      r3_lds_wg_barrier();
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
// Reads EVERY weight matrix ONCE (1x instead of 2x) for 84-token prompts
// (combined amdgpu:gfx11-generic reports: 144 VGPR, tier 7, wait_max 16, 0 spills).
[[loom::device, loom::symbol("qwen_tts_r3_wmma_linear_wide_m96")]]
void qwen_tts_r3_wmma_linear_wide_m96(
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
    r3_lds_wg_barrier();                                                         \
    r3_wmma_publish_tile(tokens, FIRST, row_base, ORIGIN, has_bias, epilogue,    \
                      bias, aux, scratch, ov, rows);                          \
    r3_lds_wg_barrier();                                                         \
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
      r3_lds_wg_barrier();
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
      r3_lds_wg_barrier();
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

// Exact-split non-FMA Cody-Waite sin/cos for RoPE angles 0 <= ang < 1024.
// Precondition: ang >= 0 (base_pos >= 0, freq > 0); negative inputs would
// truncate qi toward zero in static_cast<int>(ang * kTwoOverPi + 0.5f).
// Verified 0 / 65,536 BF16 mismatches across all (pos in [0, 1023], i in [0, 63])
// against IEEE-754 float32 sinf/cosf, eliminating the out-of-line __loom_math_0
// call, global Payne-Hanek table loads, and callable_boundary vmcnt(0) drain.
[[loom::device, loom::symbol("qwen_tts_r3_rope_sincos_cw")]]
Float2 rope_sincos_cw(float ang) {
  constexpr float kTwoOverPi = 0.6366197466850281f;     // 0x3f22f983
  constexpr float kPiOver2Hi = 1.5703125f;              // 0x3fc90000 (exact 12-bit)
  constexpr float kPiOver2Mid = 0.0004837512969970703f; // 0x39fda000 (exact 12-bit)
  constexpr float kPiOver2Lo = 7.549790126404332e-08f;  // 0x33a22169
  int qi = static_cast<int>(ang * kTwoOverPi + 0.5f);
  float qf = static_cast<float>(qi);
  float r = ((ang - qf * kPiOver2Hi) - qf * kPiOver2Mid) - qf * kPiOver2Lo;
  float r2 = r * r;
  float s = ((-1.9515295891e-4f * r2 + 8.3321608736e-3f) * r2 +
             (-1.6666654611e-1f)) *
                (r2 * r) +
            r;
  float c = ((2.443315711809948e-5f * r2 + (-1.388731625493765e-3f)) * r2 +
             4.166664568298827e-2f) *
                (r2 * r2) +
            (-0.5f * r2 + 1.0f);
  int quad = qi & 3;
  if (quad == 0) {
    return Float2{s, c};
  } else if (quad == 1) {
    return Float2{c, -s};
  } else if (quad == 2) {
    return Float2{-s, -c};
  } else {
    return Float2{-c, s};
  }
}

// Single-expf online softmax update (subgroup-uniform across all 32 lanes).
// Exact mathematical equivalence to two-expf update:
//   m_new = max(score, m); alpha = (l > 0) ? expf(m - m_new) : 0; p = expf(score - m_new).
#define ATTN_ONLINE_UPDATE(SCORE, VRAW, M_VAR, L_VAR, ACC_VAR)               \
  do {                                                                        \
    Float4 _vf = loom::convert<Float4>(VRAW);                                 \
    if ((L_VAR) == 0.0f) {                                                    \
      (M_VAR) = (SCORE);                                                      \
      (L_VAR) = 1.0f;                                                         \
      (ACC_VAR) = _vf;                                                        \
    } else if ((SCORE) == (M_VAR)) {                                          \
      (L_VAR) = (L_VAR) + 1.0f;                                               \
      (ACC_VAR) = (ACC_VAR) + _vf;                                            \
    } else {                                                                  \
      bool _gt = (SCORE) > (M_VAR);                                           \
      float _diff = _gt ? ((M_VAR) - (SCORE)) : ((SCORE) - (M_VAR));          \
      float _e = loom::scalar::expf(_diff);                                   \
      Float4 _ev = _e;                                                        \
      if (_gt) {                                                              \
        (L_VAR) = (L_VAR) * _e + 1.0f;                                        \
        (ACC_VAR) = (ACC_VAR) * _ev + _vf;                                    \
        (M_VAR) = (SCORE);                                                    \
      } else {                                                                \
        (L_VAR) = (L_VAR) + _e;                                               \
        (ACC_VAR) = r3_vector_fmaf(_vf, _ev, (ACC_VAR));                      \
      }                                                                       \
    }                                                                         \
  } while (0)

// loom-import-cxx requires loom::inline on non-kernel helpers that invoke
// subgroup::reduce intrinsics (LOWERING/059); caller declaration matches ABI.
[[loom::device, loom::inline, loom::symbol("qwen_tts_r3_qkv_rope_attn_decode_wave32")]]
void qwen_tts_r3_qkv_rope_attn_decode_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q_in,
    loom::type::buffer<const BFloat> k_in,
    loom::type::buffer<const BFloat> v_in,
    loom::type::buffer<const BFloat> q_norm_weight,
    loom::type::buffer<const BFloat> k_norm_weight,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output, int pos_arg)
{
  // 16 workgroups (1 per Q head), 4 waves/WG (128 threads = 1 Q head x 4 K-splits).
  // Preserves exact split = j % 4 accumulation order while doubling active CUs
  // (8 -> 16 of 40) and halving LDS and barrier width.
  Index qhead = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(qhead, 0, kDecoderHeads - 1));
  Index kv_head = qhead / Index{2};
  Index q_loc = qhead & Index{1};
  loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
  loom::assume(loom::predicate::range(q_loc, 0, 1));
  Index split = static_cast<Index>(loom::kernel::subgroup::id());
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(split, 0, 3));
  loom::assume(loom::predicate::range(sub_lane, 0, 31));

  int base_pos_i32 = loom::index::cast<int>(r3_resolve_position(pos_arg, work));
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Offset row_offset = loom::index::scale(r3_work_row(work), Offset{kStreamBytes});
  Offset kv_offset = row_offset + layer_offset;

  auto qv = loom::buffer::view<1, kDecoderDim>(q_in, {});
  auto kv_in_k = loom::buffer::view<1, kDecoderKvHeads * kDecoderHeadDim>(k_in, {});
  auto kv_in_v = loom::buffer::view<1, kDecoderKvHeads * kDecoderHeadDim>(v_in, {});
  auto qnw = loom::buffer::view<kDecoderHeadDim>(q_norm_weight, {});
  auto knw = loom::buffer::view<kDecoderHeadDim>(k_norm_weight, {});
  auto kv_rw = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                                  kDecoderHeadDim>(
      loom::buffer::cast<BFloat>(streams), kv_offset, {});
  auto kv_ro = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                                  kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), kv_offset, {});
  auto ov = loom::buffer::view<1, kDecoderDim>(output, {});

  auto* q_lds_mem = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{kDecoderHeadDim});
  auto q_lds = loom::buffer::view<kDecoderHeadDim>(q_lds_mem, {});
  auto* k_cur_mem = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{kDecoderHeadDim});
  auto k_cur = loom::buffer::view<kDecoderHeadDim>(k_cur_mem, {});
  auto* v_cur_mem = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{kDecoderHeadDim});
  auto v_cur = loom::buffer::view<kDecoderHeadDim>(v_cur_mem, {});
  auto* s_out_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{4 * kDecoderHeadDim});
  auto s_out = loom::buffer::view<4, kDecoderHeadDim>(s_out_mem, {});
  auto* s_max_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{4});
  auto s_max = loom::buffer::view<4>(s_max_mem, {});
  auto* s_sum_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{4});
  auto s_sum = loom::buffer::view<4>(s_sum_mem, {});

  float pos_f = static_cast<float>(base_pos_i32);
  Index i0 = sub_lane;
  Index i1 = sub_lane + Index{32};
  Index i2 = sub_lane + Index{64};
  Index i3 = sub_lane + Index{96};
  loom::assume(loom::predicate::range(i0, 0, 31));
  loom::assume(loom::predicate::range(i1, 32, 63));
  loom::assume(loom::predicate::range(i2, 64, 95));
  loom::assume(loom::predicate::range(i3, 96, 127));
  Index d0 = sub_lane * Index{4};
  loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));

  // Phase 1: Wave 0 computes K+V (only even Q head writes global kv_rw);
  // Wave 1 computes Q in parallel. Zero __loom_math_0 calls.
  if (split == Index{0}) {
    Index kbase = kv_head * Index{kDecoderHeadDim};
    float x0 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i0));
    float x1 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i1));
    float x2 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i2));
    float x3 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i3));
    float w0 = static_cast<float>(loom::view::load(knw, i0));
    float w1 = static_cast<float>(loom::view::load(knw, i1));
    float w2 = static_cast<float>(loom::view::load(knw, i2));
    float w3 = static_cast<float>(loom::view::load(knw, i3));
    BFloat4 vv = loom::vector::load<BFloat4>(
        kv_in_v, loom::type::indices{Index{0}, kbase + d0});
    float sq_sum = loom::kernel::subgroup::reduce::addf(
        x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    float inv = loom::scalar::rsqrtf(
        sq_sum / static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
    float v0 = r3_bf16_round(r3_bf16_round(x0 * inv) * w0);
    float v1 = r3_bf16_round(r3_bf16_round(x1 * inv) * w1);
    float v2 = r3_bf16_round(r3_bf16_round(x2 * inv) * w2);
    float v3 = r3_bf16_round(r3_bf16_round(x3 * inv) * w3);

    float freq0 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i0)));
    Float2 sc0 = rope_sincos_cw(pos_f * freq0);
    float s0 = r3_bf16_round(sc0[0]);
    float c0 = r3_bf16_round(sc0[1]);
    BFloat ko0 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v0 * c0) + r3_bf16_round(-v2 * s0)));
    BFloat ko2 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v2 * c0) + r3_bf16_round(v0 * s0)));

    float freq1 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i1)));
    Float2 sc1 = rope_sincos_cw(pos_f * freq1);
    float s1 = r3_bf16_round(sc1[0]);
    float c1 = r3_bf16_round(sc1[1]);
    BFloat ko1 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v1 * c1) + r3_bf16_round(-v3 * s1)));
    BFloat ko3 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v3 * c1) + r3_bf16_round(v1 * s1)));

    loom::view::store(ko0, k_cur, i0);
    loom::view::store(ko1, k_cur, i1);
    loom::view::store(ko2, k_cur, i2);
    loom::view::store(ko3, k_cur, i3);
    loom::vector::store(vv, v_cur, loom::type::indices{d0});
    if (q_loc == Index{0}) {
      loom::view::store(ko0, kv_rw, Index{0}, kv_head, base_pos, i0);
      loom::view::store(ko1, kv_rw, Index{0}, kv_head, base_pos, i1);
      loom::view::store(ko2, kv_rw, Index{0}, kv_head, base_pos, i2);
      loom::view::store(ko3, kv_rw, Index{0}, kv_head, base_pos, i3);
      loom::vector::store(vv, kv_rw,
                          loom::type::indices{Index{1}, kv_head, base_pos, d0});
    }
  } else if (split == Index{1}) {
    Index qbase = qhead * Index{kDecoderHeadDim};
    float x0 = static_cast<float>(loom::view::load(qv, Index{0}, qbase + i0));
    float x1 = static_cast<float>(loom::view::load(qv, Index{0}, qbase + i1));
    float x2 = static_cast<float>(loom::view::load(qv, Index{0}, qbase + i2));
    float x3 = static_cast<float>(loom::view::load(qv, Index{0}, qbase + i3));
    float w0 = static_cast<float>(loom::view::load(qnw, i0));
    float w1 = static_cast<float>(loom::view::load(qnw, i1));
    float w2 = static_cast<float>(loom::view::load(qnw, i2));
    float w3 = static_cast<float>(loom::view::load(qnw, i3));
    float sq_sum = loom::kernel::subgroup::reduce::addf(
        x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    float inv = loom::scalar::rsqrtf(
        sq_sum / static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
    float v0 = r3_bf16_round(r3_bf16_round(x0 * inv) * w0);
    float v1 = r3_bf16_round(r3_bf16_round(x1 * inv) * w1);
    float v2 = r3_bf16_round(r3_bf16_round(x2 * inv) * w2);
    float v3 = r3_bf16_round(r3_bf16_round(x3 * inv) * w3);

    float freq0 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i0)));
    Float2 sc0 = rope_sincos_cw(pos_f * freq0);
    float s0 = r3_bf16_round(sc0[0]);
    float c0 = r3_bf16_round(sc0[1]);
    BFloat qo0 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v0 * c0) + r3_bf16_round(-v2 * s0)));
    BFloat qo2 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v2 * c0) + r3_bf16_round(v0 * s0)));

    float freq1 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i1)));
    Float2 sc1 = rope_sincos_cw(pos_f * freq1);
    float s1 = r3_bf16_round(sc1[0]);
    float c1 = r3_bf16_round(sc1[1]);
    BFloat qo1 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v1 * c1) + r3_bf16_round(-v3 * s1)));
    BFloat qo3 = static_cast<BFloat>(
        r3_bf16_round(r3_bf16_round(v3 * c1) + r3_bf16_round(v1 * s1)));

    loom::view::store(qo0, q_lds, i0);
    loom::view::store(qo1, q_lds, i1);
    loom::view::store(qo2, q_lds, i2);
    loom::view::store(qo3, q_lds, i3);
  }
  r3_lds_wg_barrier();

  // Phase 2: 4 K-splits with single-expf uniform online softmax.
  Float4 qf = loom::convert<Float4>(
      loom::vector::load<BFloat4>(q_lds, loom::type::indices{d0}));
  float m = -__builtin_inff();
  float l = 0.0f;
  Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

  if (base_pos <= Index{16}) {
    // Predictor fast path (70/98 decode launches per frame): zero clamped loads.
    for (Index j = split; j < base_pos; j = j + Index{4}) {
      loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
      BFloat4 krow = loom::vector::load<BFloat4>(
          kv_ro, loom::type::indices{Index{0}, kv_head, j, d0});
      BFloat4 vrow = loom::vector::load<BFloat4>(
          kv_ro, loom::type::indices{Index{1}, kv_head, j, d0});
      Float4 kf = loom::convert<Float4>(krow);
      float dot = loom::kernel::subgroup::reduce::addf(
          loom::vector::reduce::addf(qf * kf, 0.0f));
      float score = r3_bf16_round(r3_bf16_round(dot) * 0.08838834764831845f);
      ATTN_ONLINE_UPDATE(score, vrow, m, l, acc);
    }
  } else {
    constexpr int kAhead = 4;
    for (Index first = split; first < base_pos;
         first = first + Index{4 * kAhead}) {
      Index last = base_pos - Index{1};
      loom::assume(loom::predicate::range(last, 0, kContextCapacity - 1));
      BFloat4 krows[kAhead];
      BFloat4 vrows[kAhead];
      [[loom::unroll]] for (int t = 0; t < kAhead; ++t) {
        Index j = loom::index::min(first + Index{4 * t}, last);
        loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
        krows[t] = loom::vector::load<BFloat4>(
            kv_ro, loom::type::indices{Index{0}, kv_head, j, d0});
        vrows[t] = loom::vector::load<BFloat4>(
            kv_ro, loom::type::indices{Index{1}, kv_head, j, d0});
      }
      [[loom::unroll]] for (int t = 0; t < kAhead; ++t) {
        if (first + Index{4 * t} < base_pos) {
          Float4 kf = loom::convert<Float4>(krows[t]);
          float dot = loom::kernel::subgroup::reduce::addf(
              loom::vector::reduce::addf(qf * kf, 0.0f));
          float score = r3_bf16_round(r3_bf16_round(dot) * 0.08838834764831845f);
          ATTN_ONLINE_UPDATE(score, vrows[t], m, l, acc);
        }
      }
    }
  }

  // Handle j == base_pos from LDS (no global fence needed).
  if ((base_pos % Index{4}) == split) {
    BFloat4 kraw = loom::vector::load<BFloat4>(k_cur, loom::type::indices{d0});
    BFloat4 vraw = loom::vector::load<BFloat4>(v_cur, loom::type::indices{d0});
    Float4 kf = loom::convert<Float4>(kraw);
    float dot = loom::kernel::subgroup::reduce::addf(
        loom::vector::reduce::addf(qf * kf, 0.0f));
    float score = r3_bf16_round(r3_bf16_round(dot) * 0.08838834764831845f);
    ATTN_ONLINE_UPDATE(score, vraw, m, l, acc);
  }

  loom::vector::store(acc, s_out, loom::type::indices{split, d0});
  if (sub_lane == Index{0}) {
    loom::view::store(m, s_max, split);
    loom::view::store(l, s_sum, split);
  }
  r3_lds_wg_barrier();

  // Phase 3: Wave 0 merges the 4 splits identically to baseline.
  if (split == Index{0}) {
    float m0 = loom::view::load(s_max, Index{0});
    float m1 = loom::view::load(s_max, Index{1});
    float m2 = loom::view::load(s_max, Index{2});
    float m3 = loom::view::load(s_max, Index{3});
    float l0 = loom::view::load(s_sum, Index{0});
    float l1 = loom::view::load(s_sum, Index{1});
    float l2 = loom::view::load(s_sum, Index{2});
    float l3 = loom::view::load(s_sum, Index{3});
    float gmax01 = m0 > m1 ? m0 : m1;
    float gmax23 = m2 > m3 ? m2 : m3;
    float gmax = gmax01 > gmax23 ? gmax01 : gmax23;
    float w0 = (l0 > 0.0f)
                   ? ((m0 == gmax) ? 1.0f : loom::scalar::expf(m0 - gmax))
                   : 0.0f;
    float w1 = (l1 > 0.0f)
                   ? ((m1 == gmax) ? 1.0f : loom::scalar::expf(m1 - gmax))
                   : 0.0f;
    float w2 = (l2 > 0.0f)
                   ? ((m2 == gmax) ? 1.0f : loom::scalar::expf(m2 - gmax))
                   : 0.0f;
    float w3 = (l3 > 0.0f)
                   ? ((m3 == gmax) ? 1.0f : loom::scalar::expf(m3 - gmax))
                   : 0.0f;
    float denom = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3;
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    Float4 o0 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{0}, d0});
    Float4 o1 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{1}, d0});
    Float4 o2 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{2}, d0});
    Float4 o3 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{3}, d0});
    Float4 w0v = w0;
    Float4 w1v = w1;
    Float4 w2v = w2;
    Float4 w3v = w3;
    Float4 invv = inv_denom;
    Float4 numer = r3_vector_fmaf(
        o3, w3v,
        r3_vector_fmaf(o2, w2v, r3_vector_fmaf(o1, w1v, o0 * w0v)));
    BFloat4 out_bf = loom::convert<BFloat4>(numer * invv);
    Index obase = qhead * Index{kDecoderHeadDim};
    loom::vector::store(out_bf, ov, loom::type::indices{Index{0}, obase + d0});
  }
}

#undef ATTN_ONLINE_UPDATE
