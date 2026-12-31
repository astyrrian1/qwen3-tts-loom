// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Load-time planar Q4_1-32 weight quantization (unsigned 4-bit nibbles + f16
// scale + f16 min per 32 contiguous elements along Cols) and fused wave32
// K-staggered decode GEMV / WMMA prefill kernels for Qwen3-TTS-12Hz 1.7B Talker
// linears (tts.weight_quant == 2).
//
// Code Predictor 5L and talker.codec_head remain Q8-32; codec convs remain F32;
// embeddings and norms remain BF16.
//
// Single-buffer layout for a [Rows, Cols] weight matrix (Cols % 32 == 0):
//   [0, Rows*Cols/2):                     unsigned int qwords[Rows][Cols/8]
//       (little-endian: byte b holds col 2*b in low nibble, 2*b+1 in high)
//   [Rows*Cols/2, Rows*Cols*9/16):        Half scales[Rows][Cols/32]
//   [Rows*Cols*9/16, Rows*Cols*5/8):      Half mins[Rows][Cols/32]
//
// Exact size: 20 bytes per 32 weights = 5/8 of BF16 (0.625 B/weight vs
// 1.0625 B/weight for Q8-32; -41.2% bytes vs Q8-32).
// For 1.7B Talker linears (Cols in {2048, 6144}), every plane base and every
// row start is aligned to >= 128 bytes.

#ifndef QWEN3_TTS_LOOM_Q4_CXX_
#define QWEN3_TTS_LOOM_Q4_CXX_

template <loom::type::size_type RowsN, int Epilogue>
[[loom::inline]] void wmma_q4_publish_tile(
    Index tokens, Index tok_target, Index row_base, Index origin,
    loom::type::buffer<const BFloat> aux,
    loom::type::view<loom::type::shape<16, 16>, float> c_lds,
    loom::type::view<loom::type::shape<loom::type::dynamic, RowsN>, BFloat> ov,
    Index lane) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  auto av = loom::buffer::view<loom::type::dynamic, RowsN>(
      aux, loom::type::indices{tokens});
  for (Index i = lane; i < Index{256}; i = i + Index{32}) {
    loom::assume(loom::predicate::range(i, 0, 255));
    Index tr = i >> Index{4};
    Index tc = i & Index{15};
    Index global_row = origin + tr;
    if (global_row >= tok_target && global_row < tokens) {
      loom::assume(loom::predicate::range(global_row, 0, kMaxPromptTokens - 1));
      Index global_col = row_base + tc;
      loom::assume(loom::predicate::range(global_col, 0, kRowsV - 1));
      float sum = loom::view::load(c_lds, tr, tc);
      float a = 0.0f;
      if constexpr (Epilogue != 0) {
        a = static_cast<float>(loom::view::load(av, global_row, global_col));
      }
      loom::view::store(linear_epilogue<false, Epilogue>(sum, 0.0f, a),
                        ov, global_row, global_col);
    }
  }
}

template <loom::type::size_type RowsN>
[[loom::inline]] void wmma_q4_gateup_publish_tile(
    Index tokens, Index tok_target, Index row_base, Index origin,
    loom::type::view<loom::type::shape<16, 16>, float> g_lds,
    loom::type::view<loom::type::shape<16, 16>, float> u_lds,
    loom::type::view<loom::type::shape<loom::type::dynamic, RowsN>, BFloat> ov,
    Index lane) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  for (Index i = lane; i < Index{256}; i = i + Index{32}) {
    loom::assume(loom::predicate::range(i, 0, 255));
    Index tr = i >> Index{4};
    Index tc = i & Index{15};
    Index global_row = origin + tr;
    if (global_row >= tok_target && global_row < tokens) {
      loom::assume(loom::predicate::range(global_row, 0, kMaxPromptTokens - 1));
      Index global_col = row_base + tc;
      loom::assume(loom::predicate::range(global_col, 0, kRowsV - 1));
      float gv = loom::view::load(g_lds, tr, tc);
      float uv = loom::view::load(u_lds, tr, tc);
      loom::view::store(swiglu_pair_epilogue(gv, uv), ov, global_row, global_col);
    }
  }
}

template <loom::type::size_type RowsN, int NTiles>
static loom::kernel::configuration config_q4_prefill() {
  unsigned wg = loom::target::subgroup::size();
  constexpr unsigned kNTiles = static_cast<unsigned>(RowsN / (NTiles * 16));
  constexpr unsigned kGroups = (kNTiles * 3u > 512u) ? 512u : (kNTiles * 3u);
  return {{kGroups, 1u, 1u}, {wg, 1u, 1u}};
}


using Q4Half16 = Half __attribute__((ext_vector_type(16)));
using Q4Float16 = float __attribute__((ext_vector_type(16)));

// --- Scalar/vector helpers -----------------------------------------------

[[loom::inline]] unsigned int quantize_f32_to_u4(float v, float mn,
                                                 float inv_scale) {
  float r = loom::scalar::roundevenf((v - mn) * inv_scale);
  if (r > 15.0f) r = 15.0f;
  if (r < 0.0f) r = 0.0f;
  return static_cast<unsigned int>(r);
}

[[loom::inline]] unsigned int pack_f8_to_u32_q4(Float8 v, float mn,
                                                float inv_scale) {
  unsigned int q0 = quantize_f32_to_u4(v[0], mn, inv_scale);
  unsigned int q1 = quantize_f32_to_u4(v[1], mn, inv_scale);
  unsigned int q2 = quantize_f32_to_u4(v[2], mn, inv_scale);
  unsigned int q3 = quantize_f32_to_u4(v[3], mn, inv_scale);
  unsigned int q4 = quantize_f32_to_u4(v[4], mn, inv_scale);
  unsigned int q5 = quantize_f32_to_u4(v[5], mn, inv_scale);
  unsigned int q6 = quantize_f32_to_u4(v[6], mn, inv_scale);
  unsigned int q7 = quantize_f32_to_u4(v[7], mn, inv_scale);
  return q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u) |
         (q4 << 16u) | (q5 << 20u) | (q6 << 24u) | (q7 << 28u);
}

[[loom::inline]] float min_f8(Float8 v, float acc) {
  float m = acc;
  m = loom::scalar::minnumf(m, v[0]);
  m = loom::scalar::minnumf(m, v[1]);
  m = loom::scalar::minnumf(m, v[2]);
  m = loom::scalar::minnumf(m, v[3]);
  m = loom::scalar::minnumf(m, v[4]);
  m = loom::scalar::minnumf(m, v[5]);
  m = loom::scalar::minnumf(m, v[6]);
  m = loom::scalar::minnumf(m, v[7]);
  return m;
}

[[loom::inline]] float max_f8(Float8 v, float acc) {
  float m = acc;
  m = loom::scalar::maxnumf(m, v[0]);
  m = loom::scalar::maxnumf(m, v[1]);
  m = loom::scalar::maxnumf(m, v[2]);
  m = loom::scalar::maxnumf(m, v[3]);
  m = loom::scalar::maxnumf(m, v[4]);
  m = loom::scalar::maxnumf(m, v[5]);
  m = loom::scalar::maxnumf(m, v[6]);
  m = loom::scalar::maxnumf(m, v[7]);
  return m;
}

// --- Load-time planar Q4_1-32 packer -------------------------------------

static loom::kernel::configuration config_pack_q4() {
  unsigned wg = loom::target::subgroup::size();
  return {{1024u, 1u, 1u}, {wg, 1u, 1u}};
}

template <loom::type::size_type TotalElems>
[[loom::inline]] void pack_q4_32_body(
    loom::type::buffer<const BFloat> src,
    loom::type::buffer<unsigned char> dst) {
  constexpr long long kElems = static_cast<long long>(TotalElems);
  constexpr long long kBlocks = kElems / 32;
  constexpr long long kWords = kElems / 8;
  constexpr long long kQBytes = kElems / 2;
  constexpr long long kMinBytes = kQBytes + kBlocks * 2;
  static_assert(kElems % 32 == 0, "TotalElems must be a multiple of 32");
  auto sv = loom::buffer::view<TotalElems>(src, {});
  auto qwords = loom::buffer::view<TotalElems / 8>(
      loom::buffer::cast<unsigned int>(dst), {});
  auto scales = loom::buffer::view<TotalElems / 32>(
      loom::buffer::cast<Half>(dst),
      Offset{static_cast<unsigned long long>(kQBytes)}, {});
  auto mins = loom::buffer::view<TotalElems / 32>(
      loom::buffer::cast<Half>(dst),
      Offset{static_cast<unsigned long long>(kMinBytes)}, {});
  Index total_blocks = Index{kBlocks};
  for (Index b = grid_index(); b < total_blocks; b = b + grid_stride()) {
    loom::assume(loom::predicate::range(b, 0, kBlocks - 1));
    Index base = b * Index{32};
    Index wbase = b * Index{4};
    loom::assume(loom::predicate::range(base, 0, kElems - 32));
    loom::assume(loom::predicate::range(wbase, 0, kWords - 4));
    Float8 v0 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base}));
    Float8 v1 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base + Index{8}}));
    Float8 v2 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base + Index{16}}));
    Float8 v3 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base + Index{24}}));
    float mn = min_f8(v0, v0[0]);
    mn = min_f8(v1, mn);
    mn = min_f8(v2, mn);
    mn = min_f8(v3, mn);
    float mx = max_f8(v0, v0[0]);
    mx = max_f8(v1, mx);
    mx = max_f8(v2, mx);
    mx = max_f8(v3, mx);
    Half mh = static_cast<Half>(mn);
    float mf = static_cast<float>(mh);
    Half sh = static_cast<Half>((mx - mf) / 15.0f);
    float sf = static_cast<float>(sh);
    float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    loom::view::store(pack_f8_to_u32_q4(v0, mf, inv), qwords, wbase);
    loom::view::store(pack_f8_to_u32_q4(v1, mf, inv), qwords, wbase + Index{1});
    loom::view::store(pack_f8_to_u32_q4(v2, mf, inv), qwords, wbase + Index{2});
    loom::view::store(pack_f8_to_u32_q4(v3, mf, inv), qwords, wbase + Index{3});
    loom::view::store(sh, scales, b);
    loom::view::store(mh, mins, b);
  }
}

#define TTS_DEFINE_PACK_Q4_KERNEL(NAME, ELEMS)                                 \
  [[loom::kernel(config_pack_q4), loom::symbol(#NAME)]]                        \
  void NAME(loom::type::buffer<unsigned char> output,                          \
            loom::type::buffer<const BFloat> input) {                          \
    pack_q4_32_body<ELEMS>(input, output);                                     \
  }

TTS_DEFINE_PACK_Q4_KERNEL(qwen_tts_pack_q4_kernel_1048576, 1048576)
TTS_DEFINE_PACK_Q4_KERNEL(qwen_tts_pack_q4_kernel_2097152, 2097152)
TTS_DEFINE_PACK_Q4_KERNEL(qwen_tts_pack_q4_kernel_3145728, 3145728)
TTS_DEFINE_PACK_Q4_KERNEL(qwen_tts_pack_q4_kernel_4194304, 4194304)
TTS_DEFINE_PACK_Q4_KERNEL(qwen_tts_pack_q4_kernel_12582912, 12582912)

// --- Views & dequant helpers ---------------------------------------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] auto q4_words_view(loom::type::buffer<const unsigned char> w) {
  return loom::buffer::view<RowsN, ColsN / 8>(
      loom::buffer::cast<const unsigned int>(w), {});
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] auto q4_scales_view(loom::type::buffer<const unsigned char> w) {
  constexpr long long kQBytes =
      (static_cast<long long>(RowsN) * static_cast<long long>(ColsN)) / 2;
  return loom::buffer::view<RowsN, ColsN / 32>(
      loom::buffer::cast<const Half>(w),
      Offset{static_cast<unsigned long long>(kQBytes)}, {});
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] auto q4_mins_view(loom::type::buffer<const unsigned char> w) {
  constexpr long long kMinBytes =
      (static_cast<long long>(RowsN) * static_cast<long long>(ColsN) * 9) / 16;
  return loom::buffer::view<RowsN, ColsN / 32>(
      loom::buffer::cast<const Half>(w),
      Offset{static_cast<unsigned long long>(kMinBytes)}, {});
}

[[loom::inline]] Float8 unpack_u32_to_f8(unsigned int u) {
  Float8 out = {
      static_cast<float>(u & 0xFu),
      static_cast<float>((u >> 4u) & 0xFu),
      static_cast<float>((u >> 8u) & 0xFu),
      static_cast<float>((u >> 12u) & 0xFu),
      static_cast<float>((u >> 16u) & 0xFu),
      static_cast<float>((u >> 20u) & 0xFu),
      static_cast<float>((u >> 24u) & 0xFu),
      static_cast<float>((u >> 28u) & 0xFu),
  };
  return out;
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] Float8 load_q4_dequant8(
    loom::type::view<loom::type::shape<RowsN, ColsN / 8>, const unsigned int> ww,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> ws,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> wm,
    Index row, Index col) {
  unsigned int u = loom::view::load(ww, row, col >> Index{3});
  Index blk = col >> Index{5};
  float s = static_cast<float>(loom::view::load(ws, row, blk));
  float m = static_cast<float>(loom::view::load(wm, row, blk));
  Float8 qf = unpack_u32_to_f8(u);
  Float8 sv = s;
  Float8 mv = m;
  return vector_fmaf(qf, sv, mv);
}

// --- Portable scalar fallbacks -------------------------------------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void linear_q4_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  (void)HasBias;
  (void)bias;
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto ww = q4_words_view<RowsN, ColsN>(weight);
  auto ws = q4_scales_view<RowsN, ColsN>(weight);
  auto wm = q4_mins_view<RowsN, ColsN>(weight);
  auto av = loom::buffer::view<loom::type::dynamic, RowsN>(
      aux, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index wg_id = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index total = tokens * Index{kRowsV};
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index idx = wg_id; idx < total; idx = idx + wg_stride) {
    loom::assume(loom::predicate::lt(idx, total));
    Index t = idx / Index{kRowsV};
    Index r = idx % Index{kRowsV};
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 acc = zero;
    for (Index c = lane * Index{8}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsV - 8));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{t, c}));
      acc = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r, c), xf, acc);
    }
    float sum = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc, 0.0f));
    if (lane == Index{0}) {
      float a = 0.0f;
      if constexpr (Epilogue != 0) {
        a = static_cast<float>(loom::view::load(av, t, r));
      }
      loom::view::store(linear_epilogue<false, Epilogue>(sum, 0.0f, a), ov, t, r);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue>
[[loom::inline]] void linear_q4_single_token_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output) {
  linear_q4_body<RowsN, ColsN, false, Epilogue>(input, weight, aux, aux, output,
                                                Index{1});
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q4_norm_plain_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto ww = q4_words_view<RowsN, ColsN>(weight);
  auto ws = q4_scales_view<RowsN, ColsN>(weight);
  auto wm = q4_mins_view<RowsN, ColsN>(weight);
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  float sq = 0.0f;
  for (Index c = Index{0}; c < Index{kColsV}; c = c + Index{8}) {
    loom::assume(loom::predicate::range(c, 0, kColsV - 8));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
    sq = sq + loom::vector::reduce::addf(xf * xf, 0.0f);
  }
  float inv = loom::scalar::rsqrtf(sq / static_cast<float>(kColsV) + 1.0e-6f);
  Float8 inv_v = inv;
  Index stride = grid_stride();
  for (Index r = grid_index(); r < Index{kRowsV}; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index c = Index{0}; c < Index{kColsV}; c = c + Index{8}) {
      loom::assume(loom::predicate::range(c, 0, kColsV - 8));
      Float8 xf = apply_inline_rmsnorm8(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
          loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_v);
      acc = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r, c), xf, acc);
    }
    loom::view::store(static_cast<BFloat>(loom::vector::reduce::addf(acc, 0.0f)),
                      ov, Index{0}, r);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q4_norm_gateup_swiglu_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto gww = q4_words_view<RowsN, ColsN>(gw);
  auto gs = q4_scales_view<RowsN, ColsN>(gw);
  auto gm = q4_mins_view<RowsN, ColsN>(gw);
  auto uww = q4_words_view<RowsN, ColsN>(uw);
  auto us = q4_scales_view<RowsN, ColsN>(uw);
  auto um = q4_mins_view<RowsN, ColsN>(uw);
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  float sq = 0.0f;
  for (Index c = Index{0}; c < Index{kColsV}; c = c + Index{8}) {
    loom::assume(loom::predicate::range(c, 0, kColsV - 8));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
    sq = sq + loom::vector::reduce::addf(xf * xf, 0.0f);
  }
  float inv = loom::scalar::rsqrtf(sq / static_cast<float>(kColsV) + 1.0e-6f);
  Float8 inv_v = inv;
  Index stride = grid_stride();
  for (Index r = grid_index(); r < Index{kRowsV}; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sg = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Float8 su = sg;
    for (Index c = Index{0}; c < Index{kColsV}; c = c + Index{8}) {
      loom::assume(loom::predicate::range(c, 0, kColsV - 8));
      Float8 xf = apply_inline_rmsnorm8(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
          loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_v);
      sg = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(gww, gs, gm, r, c), xf, sg);
      su = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(uww, us, um, r, c), xf, su);
    }
    loom::view::store(
        swiglu_pair_epilogue(loom::vector::reduce::addf(sg, 0.0f),
                             loom::vector::reduce::addf(su, 0.0f)),
        ov, Index{0}, r);
  }
}

// --- Wave32 K-staggered Talker decode kernels ----------------------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials>
[[loom::inline]] void linear_q4_residual_sq_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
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
  auto ww = q4_words_view<RowsN, ColsN>(weight);
  auto ws = q4_scales_view<RowsN, ColsN>(weight);
  auto wm = q4_mins_view<RowsN, ColsN>(weight);
  auto rv = loom::buffer::view<1, RowsN>(aux, {});
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  auto sqv = loom::buffer::view<NPartials>(sq_partials, {});
  auto* wg_sq_mem =
      loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{4});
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
  Float8 s0 = zero, s1 = zero;
  for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
    Index step = ks + k_off;
    if (step >= Index{kSteps}) step = step - Index{kSteps};
    Index c = step * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c, 0, kColsVecMax));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
    s0 = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r0, c), xf, s0);
    s1 = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r1, c), xf, s1);
  }
  float res0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
  float res1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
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

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void q4_dot8_pair_loop(
    loom::type::view<loom::type::shape<1, ColsN>, const BFloat> iv,
    loom::type::view<loom::type::shape<RowsN, ColsN / 8>, const unsigned int> ww,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> ws,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> wm,
    loom::type::view<loom::type::shape<1, RowsN>, BFloat> ov,
    Index r0, Index k_off, Index sub_lane) {
  constexpr long long kR = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kSteps = kColsV / 256;
  constexpr long long kColsVecMax = kColsV - 8;
  Index r1 = r0 + Index{1};
  loom::assume(loom::predicate::range(r0, 0, kR - 2));
  loom::assume(loom::predicate::range(r1, 1, kR - 1));
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Float8 s0 = zero, s1 = zero;
  for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
    Index step = ks + k_off;
    if (step >= Index{kSteps}) step = step - Index{kSteps};
    Index c = step * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c, 0, kColsVecMax));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
    s0 = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r0, c), xf, s0);
    s1 = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r1, c), xf, s1);
  }
  float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
  float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
  if (sub_lane == Index{0}) {
    loom::view::store(static_cast<BFloat>(a0), ov, Index{0}, r0);
    loom::view::store(static_cast<BFloat>(a1), ov, Index{0}, r1);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN, int NPartials>
[[loom::inline]] void q4_norm_dot8_pair_loop(
    loom::type::view<loom::type::shape<1, ColsN>, const BFloat> iv,
    loom::type::view<loom::type::shape<ColsN>, const BFloat> lnv,
    loom::type::buffer<const float> sq_partials,
    loom::type::view<loom::type::shape<RowsN, ColsN / 8>, const unsigned int> ww,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> ws,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> wm,
    loom::type::view<loom::type::shape<1, RowsN>, BFloat> ov,
    Index r0, Index k_off, Index sub_lane) {
  constexpr long long kR = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kSteps = kColsV / 256;
  constexpr long long kColsVecMax = kColsV - 8;
  Index r1 = r0 + Index{1};
  loom::assume(loom::predicate::range(r0, 0, kR - 2));
  loom::assume(loom::predicate::range(r1, 1, kR - 1));
  Float8 inv_vec = load_inv_rms_from_partials_w32<NPartials, kColsV>(sq_partials, sub_lane);
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Float8 s0 = zero, s1 = zero;
  for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
    Index step = ks + k_off;
    if (step >= Index{kSteps}) step = step - Index{kSteps};
    Index c = step * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c, 0, kColsVecMax));
    Float8 xf = apply_inline_rmsnorm8(
        loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
        loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_vec);
    s0 = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r0, c), xf, s0);
    s1 = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r1, c), xf, s1);
  }
  float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
  float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
  if (sub_lane == Index{0}) {
    loom::view::store(static_cast<BFloat>(a0), ov, Index{0}, r0);
    loom::view::store(static_cast<BFloat>(a1), ov, Index{0}, r1);
  }
}

template <loom::type::size_type QRowsN, loom::type::size_type KVRowsN,
          loom::type::size_type ColsN, int RowsPerWave>
[[loom::inline]] void linear_q4_qkv_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  (void)RowsPerWave;
  constexpr long long kQ = static_cast<long long>(QRowsN);
  constexpr long long kKV = static_cast<long long>(KVRowsN);
  constexpr long long kTotal = kQ + 2 * kKV;
  constexpr long long kSteps = static_cast<long long>(ColsN) / 256;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto qww = q4_words_view<QRowsN, ColsN>(qw);
  auto qs = q4_scales_view<QRowsN, ColsN>(qw);
  auto qm = q4_mins_view<QRowsN, ColsN>(qw);
  auto kww = q4_words_view<KVRowsN, ColsN>(kw);
  auto ks_v = q4_scales_view<KVRowsN, ColsN>(kw);
  auto km = q4_mins_view<KVRowsN, ColsN>(kw);
  auto vww = q4_words_view<KVRowsN, ColsN>(vw);
  auto vs = q4_scales_view<KVRowsN, ColsN>(vw);
  auto vm = q4_mins_view<KVRowsN, ColsN>(vw);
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
  Index k_off = global_wave % Index{kSteps};
  for (Index row_base = global_wave * Index{2}; row_base < Index{kTotal};
       row_base = row_base + wave_stride * Index{2}) {
    if (row_base < Index{kQ}) {
      q4_dot8_pair_loop<QRowsN, ColsN>(iv, qww, qs, qm, qo, row_base, k_off, sub_lane);
    } else if (row_base < Index{kQ + kKV}) {
      q4_dot8_pair_loop<KVRowsN, ColsN>(iv, kww, ks_v, km, ko, row_base - Index{kQ}, k_off, sub_lane);
    } else {
      q4_dot8_pair_loop<KVRowsN, ColsN>(iv, vww, vs, vm, vo, row_base - Index{kQ + kKV}, k_off, sub_lane);
    }
  }
}

template <loom::type::size_type QRowsN, loom::type::size_type KVRowsN,
          loom::type::size_type ColsN, int RowsPerWave, int NPartials>
[[loom::inline]] void linear_q4_norm_qkv_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  (void)RowsPerWave;
  constexpr long long kQ = static_cast<long long>(QRowsN);
  constexpr long long kKV = static_cast<long long>(KVRowsN);
  constexpr long long kTotal = kQ + 2 * kKV;
  constexpr long long kSteps = static_cast<long long>(ColsN) / 256;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto qww = q4_words_view<QRowsN, ColsN>(qw);
  auto qs = q4_scales_view<QRowsN, ColsN>(qw);
  auto qm = q4_mins_view<QRowsN, ColsN>(qw);
  auto kww = q4_words_view<KVRowsN, ColsN>(kw);
  auto ks_v = q4_scales_view<KVRowsN, ColsN>(kw);
  auto km = q4_mins_view<KVRowsN, ColsN>(kw);
  auto vww = q4_words_view<KVRowsN, ColsN>(vw);
  auto vs = q4_scales_view<KVRowsN, ColsN>(vw);
  auto vm = q4_mins_view<KVRowsN, ColsN>(vw);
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
  Index k_off = global_wave % Index{kSteps};
  for (Index row_base = global_wave * Index{2}; row_base < Index{kTotal};
       row_base = row_base + wave_stride * Index{2}) {
    if (row_base < Index{kQ}) {
      q4_norm_dot8_pair_loop<QRowsN, ColsN, NPartials>(
          iv, lnv, sq_partials, qww, qs, qm, qo, row_base, k_off, sub_lane);
    } else if (row_base < Index{kQ + kKV}) {
      q4_norm_dot8_pair_loop<KVRowsN, ColsN, NPartials>(
          iv, lnv, sq_partials, kww, ks_v, km, ko, row_base - Index{kQ}, k_off, sub_lane);
    } else {
      q4_norm_dot8_pair_loop<KVRowsN, ColsN, NPartials>(
          iv, lnv, sq_partials, vww, vs, vm, vo, row_base - Index{kQ + kKV}, k_off, sub_lane);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials>
[[loom::inline]] void linear_q4_norm_gateup_swiglu_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  constexpr long long kSteps = kColsV / 256;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto gww = q4_words_view<RowsN, ColsN>(gw);
  auto gs = q4_scales_view<RowsN, ColsN>(gw);
  auto gm = q4_mins_view<RowsN, ColsN>(gw);
  auto uww = q4_words_view<RowsN, ColsN>(uw);
  auto us = q4_scales_view<RowsN, ColsN>(uw);
  auto um = q4_mins_view<RowsN, ColsN>(uw);
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index k_off = global_wave % Index{kSteps};
  float inv = load_inv_rms_from_partials_w32<NPartials, kColsV>(sq_partials, sub_lane);
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = global_wave; r < Index{kRowsV}; r = r + wave_stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sg = zero, su = zero;
    for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
      Index step = ks + k_off;
      if (step >= Index{kSteps}) step = step - Index{kSteps};
      Index c = step * Index{256} + sub_lane * Index{8};
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c})) *
          loom::convert<Float8>(
              loom::vector::load<BFloat8>(lnv, loom::type::indices{c}));
      sg = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(gww, gs, gm, r, c), xf, sg);
      su = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(uww, us, um, r, c), xf, su);
    }
    float rg = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg, 0.0f)) * inv;
    float ru = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su, 0.0f)) * inv;
    if (sub_lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, r);
    }
  }
}

#define TTS_Q4_RESIDUAL_SQ_KERNEL(sym, RowsN, ColsN, Waves, NPartials)         \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const unsigned char> weight,              \
                  loom::type::buffer<const BFloat> aux,                        \
                  loom::type::buffer<BFloat> output,                           \
                  loom::type::buffer<float> sq_partials);                      \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const unsigned char> weight,                \
                loom::type::buffer<const BFloat> aux,                          \
                loom::type::buffer<BFloat> output,                             \
                loom::type::buffer<float> sq_partials) {                       \
    (void)sq_partials;                                                         \
    linear_q4_single_token_fallback_body<RowsN, ColsN, 2>(input, weight, aux,  \
                                                          output);             \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const unsigned char> weight,               \
                 loom::type::buffer<const BFloat> aux,                         \
                 loom::type::buffer<BFloat> output,                            \
                 loom::type::buffer<float> sq_partials)                        \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    linear_q4_residual_sq_wave32_body<RowsN, ColsN, NPartials>(                \
        input, weight, aux, output, sq_partials);                              \
  }                                                                            \
  [[loom::kernel(config_decode_gemv<Waves, 2, RowsN>), loom::symbol(#sym)]]    \
  void sym(loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> weight,                     \
           loom::type::buffer<const BFloat> aux,                               \
           loom::type::buffer<BFloat> output,                                  \
           loom::type::buffer<float> sq_partials) {                            \
    loom::template_apply<sym##_impl>(input, weight, aux, output, sq_partials); \
  }

TTS_Q4_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q4_o_decode_sq, 2048, 2048, 4, 256)
TTS_Q4_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q4_down_decode_sq, 2048, 6144, 4, 256)

#define TTS_Q4_QKV_KERNEL(sym, QRowsN, KVRowsN, ColsN, Waves, Rpw)             \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const unsigned char> qw,                  \
                  loom::type::buffer<const unsigned char> kw,                  \
                  loom::type::buffer<const unsigned char> vw,                  \
                  loom::type::buffer<BFloat> qo,                               \
                  loom::type::buffer<BFloat> ko,                               \
                  loom::type::buffer<BFloat> vo);                              \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const unsigned char> qw,                    \
                loom::type::buffer<const unsigned char> kw,                    \
                loom::type::buffer<const unsigned char> vw,                    \
                loom::type::buffer<BFloat> qo,                                 \
                loom::type::buffer<BFloat> ko,                                 \
                loom::type::buffer<BFloat> vo) {                               \
    linear_q4_single_token_fallback_body<QRowsN, ColsN, 0>(input, qw, input, qo); \
    linear_q4_single_token_fallback_body<KVRowsN, ColsN, 0>(input, kw, input, ko); \
    linear_q4_single_token_fallback_body<KVRowsN, ColsN, 0>(input, vw, input, vo); \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const unsigned char> qw,                   \
                 loom::type::buffer<const unsigned char> kw,                   \
                 loom::type::buffer<const unsigned char> vw,                   \
                 loom::type::buffer<BFloat> qo,                                \
                 loom::type::buffer<BFloat> ko,                                \
                 loom::type::buffer<BFloat> vo)                                \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    linear_q4_qkv_wave32_body<QRowsN, KVRowsN, ColsN, Rpw>(                    \
        input, qw, kw, vw, qo, ko, vo);                                        \
  }                                                                            \
  [[loom::kernel(config_decode_gemv<Waves, Rpw, (QRowsN) + 2 * (KVRowsN)>),    \
    loom::symbol(#sym)]]                                                       \
  void sym(loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> qw,                         \
           loom::type::buffer<const unsigned char> kw,                         \
           loom::type::buffer<const unsigned char> vw,                         \
           loom::type::buffer<BFloat> qo,                                      \
           loom::type::buffer<BFloat> ko,                                      \
           loom::type::buffer<BFloat> vo) {                                    \
    loom::template_apply<sym##_impl>(input, qw, kw, vw, qo, ko, vo);           \
  }

TTS_Q4_QKV_KERNEL(qwen_tts_lin_q4_talker_qkv, 2048, 1024, 2048, 4, 2)

#define TTS_Q4_NORM_QKV_KERNEL(sym, QRowsN, KVRowsN, ColsN, Waves, Rpw, NP)    \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const BFloat> ln_w,                       \
                  loom::type::buffer<const float> sq_partials,                 \
                  loom::type::buffer<const unsigned char> qw,                  \
                  loom::type::buffer<const unsigned char> kw,                  \
                  loom::type::buffer<const unsigned char> vw,                  \
                  loom::type::buffer<BFloat> qo,                               \
                  loom::type::buffer<BFloat> ko,                               \
                  loom::type::buffer<BFloat> vo);                              \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const BFloat> ln_w,                         \
                loom::type::buffer<const float> sq_partials,                   \
                loom::type::buffer<const unsigned char> qw,                    \
                loom::type::buffer<const unsigned char> kw,                    \
                loom::type::buffer<const unsigned char> vw,                    \
                loom::type::buffer<BFloat> qo,                                 \
                loom::type::buffer<BFloat> ko,                                 \
                loom::type::buffer<BFloat> vo) {                               \
    (void)sq_partials;                                                         \
    linear_q4_norm_plain_fallback_body<QRowsN, ColsN>(input, ln_w, qw, qo);    \
    linear_q4_norm_plain_fallback_body<KVRowsN, ColsN>(input, ln_w, kw, ko);   \
    linear_q4_norm_plain_fallback_body<KVRowsN, ColsN>(input, ln_w, vw, vo);   \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const BFloat> ln_w,                        \
                 loom::type::buffer<const float> sq_partials,                  \
                 loom::type::buffer<const unsigned char> qw,                   \
                 loom::type::buffer<const unsigned char> kw,                   \
                 loom::type::buffer<const unsigned char> vw,                   \
                 loom::type::buffer<BFloat> qo,                                \
                 loom::type::buffer<BFloat> ko,                                \
                 loom::type::buffer<BFloat> vo)                                \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    linear_q4_norm_qkv_wave32_body<QRowsN, KVRowsN, ColsN, Rpw, NP>(           \
        input, ln_w, sq_partials, qw, kw, vw, qo, ko, vo);                     \
  }                                                                            \
  [[loom::kernel(config_decode_gemv<Waves, Rpw, (QRowsN) + 2 * (KVRowsN)>),    \
    loom::symbol(#sym)]]                                                       \
  void sym(loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const BFloat> ln_w,                              \
           loom::type::buffer<const float> sq_partials,                        \
           loom::type::buffer<const unsigned char> qw,                         \
           loom::type::buffer<const unsigned char> kw,                         \
           loom::type::buffer<const unsigned char> vw,                         \
           loom::type::buffer<BFloat> qo,                                      \
           loom::type::buffer<BFloat> ko,                                      \
           loom::type::buffer<BFloat> vo) {                                    \
    loom::template_apply<sym##_impl>(input, ln_w, sq_partials, qw, kw, vw, qo, \
                                     ko, vo);                                  \
  }

TTS_Q4_NORM_QKV_KERNEL(qwen_tts_lin_q4_talker_qkv_norm, 2048, 1024, 2048, 4, 2, 256)

#define TTS_Q4_NORM_GATEUP_SWIGLU_KERNEL(sym, RowsN, ColsN, Waves, Rpw, NP)    \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const BFloat> ln_w,                       \
                  loom::type::buffer<const float> sq_partials,                 \
                  loom::type::buffer<const unsigned char> gw,                  \
                  loom::type::buffer<const unsigned char> uw,                  \
                  loom::type::buffer<BFloat> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const BFloat> ln_w,                         \
                loom::type::buffer<const float> sq_partials,                   \
                loom::type::buffer<const unsigned char> gw,                    \
                loom::type::buffer<const unsigned char> uw,                    \
                loom::type::buffer<BFloat> output) {                           \
    (void)sq_partials;                                                         \
    linear_q4_norm_gateup_swiglu_fallback_body<RowsN, ColsN>(                  \
        input, ln_w, gw, uw, output);                                          \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const BFloat> ln_w,                        \
                 loom::type::buffer<const float> sq_partials,                  \
                 loom::type::buffer<const unsigned char> gw,                   \
                 loom::type::buffer<const unsigned char> uw,                   \
                 loom::type::buffer<BFloat> output)                            \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    linear_q4_norm_gateup_swiglu_wave32_body<RowsN, ColsN, NP>(                \
        input, ln_w, sq_partials, gw, uw, output);                             \
  }                                                                            \
  [[loom::kernel(config_decode_gemv<Waves, Rpw, RowsN>), loom::symbol(#sym)]]  \
  void sym(loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const BFloat> ln_w,                              \
           loom::type::buffer<const float> sq_partials,                        \
           loom::type::buffer<const unsigned char> gw,                         \
           loom::type::buffer<const unsigned char> uw,                         \
           loom::type::buffer<BFloat> output) {                                \
    loom::template_apply<sym##_impl>(input, ln_w, sq_partials, gw, uw, output);\
  }

TTS_Q4_NORM_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_q4_talker_gateup_swiglu_norm, 6144, 2048, 4, 1, 256)

// --- WMMA f16 prefill kernels (M >= 16) ----------------------------------

[[loom::inline]] Q4Half16 unpack_u32x2_to_h16(unsigned int u0, unsigned int u1,
                                              Half sc, Half mn) {
  Q4Half16 q = {
      static_cast<Half>(u0 & 0xFu),
      static_cast<Half>((u0 >> 4u) & 0xFu),
      static_cast<Half>((u0 >> 8u) & 0xFu),
      static_cast<Half>((u0 >> 12u) & 0xFu),
      static_cast<Half>((u0 >> 16u) & 0xFu),
      static_cast<Half>((u0 >> 20u) & 0xFu),
      static_cast<Half>((u0 >> 24u) & 0xFu),
      static_cast<Half>((u0 >> 28u) & 0xFu),
      static_cast<Half>(u1 & 0xFu),
      static_cast<Half>((u1 >> 4u) & 0xFu),
      static_cast<Half>((u1 >> 8u) & 0xFu),
      static_cast<Half>((u1 >> 12u) & 0xFu),
      static_cast<Half>((u1 >> 16u) & 0xFu),
      static_cast<Half>((u1 >> 20u) & 0xFu),
      static_cast<Half>((u1 >> 24u) & 0xFu),
      static_cast<Half>((u1 >> 28u) & 0xFu),
  };
  Q4Half16 sv = sc;
  Q4Half16 mv = mn;
  return q * sv + mv;
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int NTiles, int MTiles>
[[loom::inline]] void wmma_q4_prefill_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kBM = static_cast<long long>(MTiles) * 16;
  constexpr long long kBN = static_cast<long long>(NTiles) * 16;
  constexpr long long kWords = kColsV / 8;
  static_assert(kRowsV % kBN == 0, "RowsN must be divisible by NTiles*16");
  static_assert(kColsV % 32 == 0, "ColsN must be divisible by 32");
  static_assert(NTiles == 1 || NTiles == 2, "NTiles must be 1 or 2");
  static_assert(MTiles == 2 || MTiles == 4, "MTiles must be 2 or 4");

  loom::assume(loom::predicate::range(tokens, 16, kMaxPromptTokens));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto ww = q4_words_view<RowsN, ColsN>(weight);
  auto ws = q4_scales_view<RowsN, ColsN>(weight);
  auto wm = q4_mins_view<RowsN, ColsN>(weight);
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});

  constexpr long long kLdsPitch = 40;
  auto* a_lds_p = loom::buffer::alloca<Half, loom::memory_space::workgroup, 16>(
      Index{kBM * kLdsPitch});
  auto* b_lds_p = loom::buffer::alloca<Half, loom::memory_space::workgroup, 16>(
      Index{kBN * kLdsPitch});
  auto a_lds_st = loom::buffer::view<MTiles * 16, kLdsPitch>(a_lds_p, {});
  auto a_layout = loom::encoding::layout::strided(Index{kLdsPitch}, 1u);
  auto a_lds = loom::buffer::view<MTiles * 16, 32>(a_lds_p, {}, a_layout);
  auto b_lds_st = loom::buffer::view<NTiles * 16, kLdsPitch>(b_lds_p, {});
  auto b_layout = loom::encoding::layout::strided(1u, Index{kLdsPitch});
  auto b_lds = loom::buffer::view<32, NTiles * 16>(b_lds_p, {}, b_layout);
  auto* c_lds_p = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto c_lds = loom::buffer::view<16, 16>(c_lds_p, {});

  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index r_loc = lane >> Index{1};
  Index kh = (lane & Index{1}) << Index{4};
  loom::assume(loom::predicate::range(r_loc, 0, 15));
  loom::assume(loom::predicate::range(kh, 0, 16));

  Index m_tiles = (tokens + Index{kBM - 1}) / Index{kBM};
  Index n_tiles = Index{kRowsV / kBN};
  Index total = m_tiles * n_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index last_start = tokens - Index{16};
  auto shape16 = loom::vector::fragment::shape<Index, Index>{Index{16}, Index{16}};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index n_tile = task / m_tiles;
    Index m_group = task % m_tiles;
    Index row_base = n_tile * Index{kBN};
    Index tok_base = m_group * Index{kBM};
    loom::assume(loom::predicate::range(row_base, 0, kRowsV - kBN));

    Index orig0 = loom::index::min(tok_base, last_start);
    Index orig1 = loom::index::min(tok_base + Index{16}, last_start);
    Index orig2 = loom::index::min(tok_base + Index{32}, last_start);
    Index orig3 = loom::index::min(tok_base + Index{48}, last_start);
    loom::assume(loom::predicate::range(orig0, 0, kMaxPromptTokens - 16));
    loom::assume(loom::predicate::range(orig1, 0, kMaxPromptTokens - 16));
    loom::assume(loom::predicate::range(orig2, 0, kMaxPromptTokens - 16));
    loom::assume(loom::predicate::range(orig3, 0, kMaxPromptTokens - 16));

    auto acc00 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto acc10 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto acc20 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto acc30 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto acc01 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto acc11 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto acc21 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto acc31 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);

    for (Index k = Index{0}; k < Index{kColsV}; k = k + Index{32}) {
      loom::assume(loom::predicate::range(k, 0, kColsV - 32));
      Index k_blk = k >> Index{5};
      loom::assume(loom::predicate::range(k_blk, 0, kColsV / 32 - 1));
      Index kc = k + kh;
      Index kw_idx = kc >> Index{3};
      loom::assume(loom::predicate::range(kc, 0, kColsV - 16));
      loom::assume(loom::predicate::range(kw_idx, 0, kWords - 2));

      [[loom::unroll]] for (int n = 0; n < NTiles; ++n) {
        Index wr = row_base + Index{n * 16} + r_loc;
        loom::assume(loom::predicate::range(wr, 0, kRowsV - 1));
        unsigned int u0 = loom::view::load(ww, wr, kw_idx);
        unsigned int u1 = loom::view::load(ww, wr, kw_idx + Index{1});
        Half sc = loom::view::load(ws, wr, k_blk);
        Half mn = loom::view::load(wm, wr, k_blk);
        Q4Half16 bh = unpack_u32x2_to_h16(u0, u1, sc, mn);
        loom::vector::store(bh, b_lds_st, loom::type::indices{Index{n * 16} + r_loc, kh});
      }

      {
        Index ar0 = orig0 + r_loc;
        loom::assume(loom::predicate::range(ar0, 0, kMaxPromptTokens - 1));
        Q4Half16 ah0 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
            loom::vector::load<BFloat16>(iv, loom::type::indices{ar0, kc})));
        loom::vector::store(ah0, a_lds_st, loom::type::indices{r_loc, kh});
        Index ar1 = orig1 + r_loc;
        loom::assume(loom::predicate::range(ar1, 0, kMaxPromptTokens - 1));
        Q4Half16 ah1 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
            loom::vector::load<BFloat16>(iv, loom::type::indices{ar1, kc})));
        loom::vector::store(ah1, a_lds_st, loom::type::indices{Index{16} + r_loc, kh});
        if constexpr (MTiles == 4) {
          Index ar2 = orig2 + r_loc;
          loom::assume(loom::predicate::range(ar2, 0, kMaxPromptTokens - 1));
          Q4Half16 ah2 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
              loom::vector::load<BFloat16>(iv, loom::type::indices{ar2, kc})));
          loom::vector::store(ah2, a_lds_st, loom::type::indices{Index{32} + r_loc, kh});
          Index ar3 = orig3 + r_loc;
          loom::assume(loom::predicate::range(ar3, 0, kMaxPromptTokens - 1));
          Q4Half16 ah3 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
              loom::vector::load<BFloat16>(iv, loom::type::indices{ar3, kc})));
          loom::vector::store(ah3, a_lds_st, loom::type::indices{Index{48} + r_loc, kh});
        }
      }

      lds_wave_fence();
      [[loom::unroll]] for (int ks = 0; ks < 2; ++ks) {
        Index k_sub = Index{ks * 16};
        auto rhs0 = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q4Half16>(
            b_lds, loom::type::indices{k_sub, Index{0}}, shape16);
        auto lhs0 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
            a_lds, loom::type::indices{Index{0}, k_sub}, shape16);
        auto lhs1 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
            a_lds, loom::type::indices{Index{16}, k_sub}, shape16);
        acc00 = loom::vector::mma(lhs0, rhs0, acc00);
        acc10 = loom::vector::mma(lhs1, rhs0, acc10);
        if constexpr (NTiles == 2) {
          auto rhs1 = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q4Half16>(
              b_lds, loom::type::indices{k_sub, Index{16}}, shape16);
          acc01 = loom::vector::mma(lhs0, rhs1, acc01);
          acc11 = loom::vector::mma(lhs1, rhs1, acc11);
          if constexpr (MTiles == 4) {
            auto lhs2 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
                a_lds, loom::type::indices{Index{32}, k_sub}, shape16);
            auto lhs3 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
                a_lds, loom::type::indices{Index{48}, k_sub}, shape16);
            acc20 = loom::vector::mma(lhs2, rhs0, acc20);
            acc30 = loom::vector::mma(lhs3, rhs0, acc30);
            acc21 = loom::vector::mma(lhs2, rhs1, acc21);
            acc31 = loom::vector::mma(lhs3, rhs1, acc31);
          }
        } else if constexpr (MTiles == 4) {
          auto lhs2 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
              a_lds, loom::type::indices{Index{32}, k_sub}, shape16);
          auto lhs3 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
              a_lds, loom::type::indices{Index{48}, k_sub}, shape16);
          acc20 = loom::vector::mma(lhs2, rhs0, acc20);
          acc30 = loom::vector::mma(lhs3, rhs0, acc30);
        }
      }
      lds_wave_fence();
    }

#define TTS_Q4_PUB(ACC, TOK_T, ROW_OFF, ORIG)                                  \
  do {                                                                         \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(       \
        ACC, c_lds, loom::type::indices{Index{0}, Index{0}}, shape16);         \
    lds_wave_fence();                                                          \
    wmma_q4_publish_tile<RowsN, Epilogue>(                                     \
        tokens, TOK_T, row_base + ROW_OFF, ORIG, aux, c_lds, ov, lane);        \
    lds_wave_fence();                                                          \
  } while (0)
    TTS_Q4_PUB(acc00, tok_base, Index{0}, orig0);
    if (tok_base + Index{16} < tokens)
      TTS_Q4_PUB(acc10, tok_base + Index{16}, Index{0}, orig1);
    if constexpr (MTiles == 4) {
      if (tok_base + Index{32} < tokens)
        TTS_Q4_PUB(acc20, tok_base + Index{32}, Index{0}, orig2);
      if (tok_base + Index{48} < tokens)
        TTS_Q4_PUB(acc30, tok_base + Index{48}, Index{0}, orig3);
    }
    if constexpr (NTiles == 2) {
      TTS_Q4_PUB(acc01, tok_base, Index{16}, orig0);
      if (tok_base + Index{16} < tokens)
        TTS_Q4_PUB(acc11, tok_base + Index{16}, Index{16}, orig1);
      if constexpr (MTiles == 4) {
        if (tok_base + Index{32} < tokens)
          TTS_Q4_PUB(acc21, tok_base + Index{32}, Index{16}, orig2);
        if (tok_base + Index{48} < tokens)
          TTS_Q4_PUB(acc31, tok_base + Index{48}, Index{16}, orig3);
      }
    }
#undef TTS_Q4_PUB
    (void)acc21; (void)acc31; (void)acc01; (void)acc11; (void)acc20; (void)acc30;
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int NTiles>
[[loom::inline]] void wmma_q4_prefill_dispatch(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  if (tokens < Index{16}) {
    linear_q4_body<RowsN, ColsN, false, Epilogue>(input, weight, aux, aux,
                                                  output, tokens);
  } else {
    wmma_q4_prefill_wave32_body<RowsN, ColsN, Epilogue, NTiles, 4>(
        input, weight, aux, output, tokens);
  }
}

#define TTS_Q4_PREFILL_KERNEL(sym, RowsN, ColsN, Epilogue, NTiles)             \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<unsigned char> work,                      \
                  loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const unsigned char> weight,              \
                  loom::type::buffer<const BFloat> aux,                        \
                  loom::type::buffer<BFloat> output, int token_arg);           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<unsigned char> work,                        \
                loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const unsigned char> weight,                \
                loom::type::buffer<const BFloat> aux,                          \
                loom::type::buffer<BFloat> output, int token_arg) {            \
    Index tokens = resolve_tokens(token_arg, work);                            \
    linear_q4_body<RowsN, ColsN, false, Epilogue>(input, weight, aux, aux,     \
                                                  output, tokens);             \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<unsigned char> work,                       \
                 loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const unsigned char> weight,               \
                 loom::type::buffer<const BFloat> aux,                         \
                 loom::type::buffer<BFloat> output, int token_arg)             \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    Index tokens = resolve_tokens(token_arg, work);                            \
    wmma_q4_prefill_dispatch<RowsN, ColsN, Epilogue, NTiles>(                  \
        input, weight, aux, output, tokens);                                   \
  }                                                                            \
  [[loom::kernel(config_q4_prefill<RowsN, NTiles>), loom::symbol(#sym)]]       \
  void sym(loom::type::buffer<unsigned char> work,                             \
           loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> weight,                     \
           loom::type::buffer<const BFloat> aux,                               \
           loom::type::buffer<BFloat> output, int token_arg) {                 \
    loom::template_apply<sym##_impl>(work, input, weight, aux, output,         \
                                     token_arg);                               \
  }

TTS_Q4_PREFILL_KERNEL(qwen_tts_lin_q4_q, 2048, 2048, 0, 2)
TTS_Q4_PREFILL_KERNEL(qwen_tts_lin_q4_kv, 1024, 2048, 0, 1)
TTS_Q4_PREFILL_KERNEL(qwen_tts_lin_q4_o, 2048, 2048, 2, 2)
TTS_Q4_PREFILL_KERNEL(qwen_tts_lin_q4_down, 2048, 6144, 2, 2)

// --- Fused Gate+Up+SwiGLU Q4 f16 WMMA prefill ----------------------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q4_gateup_swiglu_prefill_fb_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output, Index tokens) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto gww = q4_words_view<RowsN, ColsN>(gw);
  auto gs = q4_scales_view<RowsN, ColsN>(gw);
  auto gm = q4_mins_view<RowsN, ColsN>(gw);
  auto uww = q4_words_view<RowsN, ColsN>(uw);
  auto us = q4_scales_view<RowsN, ColsN>(uw);
  auto um = q4_mins_view<RowsN, ColsN>(uw);
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index wg_id = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index total = tokens * Index{kRowsV};
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index idx = wg_id; idx < total; idx = idx + wg_stride) {
    loom::assume(loom::predicate::lt(idx, total));
    Index t = idx / Index{kRowsV};
    Index r = idx % Index{kRowsV};
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sg = zero;
    Float8 su = zero;
    for (Index c = lane * Index{8}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsV - 8));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{t, c}));
      sg = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(gww, gs, gm, r, c), xf, sg);
      su = vector_fmaf(load_q4_dequant8<RowsN, ColsN>(uww, us, um, r, c), xf, su);
    }
    float res_g = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(sg, 0.0f));
    float res_u = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(su, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(res_g, res_u), ov, t, r);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void wmma_q4_gateup_swiglu_prefill_w32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output, Index tokens) {
  if (tokens < Index{16}) {
    linear_q4_gateup_swiglu_prefill_fb_body<RowsN, ColsN>(input, gw, uw, output, tokens);
    return;
  }
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kWords = kColsV / 8;
  constexpr long long kLdsPitch = 40;
  static_assert(kRowsV % 16 == 0, "RowsN must be divisible by 16");
  static_assert(kColsV % 32 == 0, "ColsN must be divisible by 32");

  loom::assume(loom::predicate::range(tokens, 16, kMaxPromptTokens));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto gww = q4_words_view<RowsN, ColsN>(gw);
  auto gs = q4_scales_view<RowsN, ColsN>(gw);
  auto gm = q4_mins_view<RowsN, ColsN>(gw);
  auto uww = q4_words_view<RowsN, ColsN>(uw);
  auto us = q4_scales_view<RowsN, ColsN>(uw);
  auto um = q4_mins_view<RowsN, ColsN>(uw);
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});

  auto* a_lds_p = loom::buffer::alloca<Half, loom::memory_space::workgroup, 16>(
      Index{64 * kLdsPitch});
  auto* b_lds_p = loom::buffer::alloca<Half, loom::memory_space::workgroup, 16>(
      Index{32 * kLdsPitch});
  auto* c_lds_p = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto* cu_lds_p = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto a_lds_st = loom::buffer::view<64, kLdsPitch>(a_lds_p, {});
  auto a_layout = loom::encoding::layout::strided(Index{kLdsPitch}, 1u);
  auto a_lds = loom::buffer::view<64, 32>(a_lds_p, {}, a_layout);
  auto b_lds_st = loom::buffer::view<32, kLdsPitch>(b_lds_p, {});
  auto b_layout = loom::encoding::layout::strided(1u, Index{kLdsPitch});
  auto b_lds = loom::buffer::view<32, 32>(b_lds_p, {}, b_layout);
  auto c_lds = loom::buffer::view<16, 16>(c_lds_p, {});
  auto cu_lds = loom::buffer::view<16, 16>(cu_lds_p, {});

  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index r_loc = lane >> Index{1};
  Index kh = (lane & Index{1}) << Index{4};
  loom::assume(loom::predicate::range(r_loc, 0, 15));
  loom::assume(loom::predicate::range(kh, 0, 16));

  Index m_tiles = (tokens + Index{63}) / Index{64};
  Index n_tiles = Index{kRowsV / 16};
  Index total = m_tiles * n_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index last_start = tokens - Index{16};
  auto shape16 = loom::vector::fragment::shape<Index, Index>{Index{16}, Index{16}};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index n_tile = task / m_tiles;
    Index m_group = task % m_tiles;
    Index row_base = n_tile * Index{16};
    Index tok_base = m_group * Index{64};
    loom::assume(loom::predicate::range(row_base, 0, kRowsV - 16));

    Index orig0 = loom::index::min(tok_base, last_start);
    Index orig1 = loom::index::min(tok_base + Index{16}, last_start);
    Index orig2 = loom::index::min(tok_base + Index{32}, last_start);
    Index orig3 = loom::index::min(tok_base + Index{48}, last_start);
    loom::assume(loom::predicate::range(orig0, 0, kMaxPromptTokens - 16));
    loom::assume(loom::predicate::range(orig1, 0, kMaxPromptTokens - 16));
    loom::assume(loom::predicate::range(orig2, 0, kMaxPromptTokens - 16));
    loom::assume(loom::predicate::range(orig3, 0, kMaxPromptTokens - 16));

    auto g0 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto g1 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto g2 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto g3 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto u0 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto u1 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto u2 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);
    auto u3 = loom::vector::fragment::attach<loom::vector::fragment::role::init>(zero, shape16);

    for (Index k = Index{0}; k < Index{kColsV}; k = k + Index{32}) {
      loom::assume(loom::predicate::range(k, 0, kColsV - 32));
      Index k_blk = k >> Index{5};
      loom::assume(loom::predicate::range(k_blk, 0, kColsV / 32 - 1));
      Index kc = k + kh;
      Index kw_idx = kc >> Index{3};
      loom::assume(loom::predicate::range(kc, 0, kColsV - 16));
      loom::assume(loom::predicate::range(kw_idx, 0, kWords - 2));

      Index wr = row_base + r_loc;
      loom::assume(loom::predicate::range(wr, 0, kRowsV - 1));
      Q4Half16 bhg = unpack_u32x2_to_h16(
          loom::view::load(gww, wr, kw_idx),
          loom::view::load(gww, wr, kw_idx + Index{1}),
          loom::view::load(gs, wr, k_blk),
          loom::view::load(gm, wr, k_blk));
      loom::vector::store(bhg, b_lds_st, loom::type::indices{r_loc, kh});
      Q4Half16 bhu = unpack_u32x2_to_h16(
          loom::view::load(uww, wr, kw_idx),
          loom::view::load(uww, wr, kw_idx + Index{1}),
          loom::view::load(us, wr, k_blk),
          loom::view::load(um, wr, k_blk));
      loom::vector::store(bhu, b_lds_st, loom::type::indices{Index{16} + r_loc, kh});

      Index ar0 = orig0 + r_loc;
      loom::assume(loom::predicate::range(ar0, 0, kMaxPromptTokens - 1));
      Q4Half16 ah0 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar0, kc})));
      loom::vector::store(ah0, a_lds_st, loom::type::indices{r_loc, kh});
      Index ar1 = orig1 + r_loc;
      loom::assume(loom::predicate::range(ar1, 0, kMaxPromptTokens - 1));
      Q4Half16 ah1 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar1, kc})));
      loom::vector::store(ah1, a_lds_st, loom::type::indices{Index{16} + r_loc, kh});
      Index ar2 = orig2 + r_loc;
      loom::assume(loom::predicate::range(ar2, 0, kMaxPromptTokens - 1));
      Q4Half16 ah2 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar2, kc})));
      loom::vector::store(ah2, a_lds_st, loom::type::indices{Index{32} + r_loc, kh});
      Index ar3 = orig3 + r_loc;
      loom::assume(loom::predicate::range(ar3, 0, kMaxPromptTokens - 1));
      Q4Half16 ah3 = loom::convert<Q4Half16>(loom::convert<Q4Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar3, kc})));
      loom::vector::store(ah3, a_lds_st, loom::type::indices{Index{48} + r_loc, kh});

      lds_wave_fence();
      [[loom::unroll]] for (int ks = 0; ks < 2; ++ks) {
        Index k_sub = Index{ks * 16};
        auto rhsg = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q4Half16>(
            b_lds, loom::type::indices{k_sub, Index{0}}, shape16);
        auto rhsu = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q4Half16>(
            b_lds, loom::type::indices{k_sub, Index{16}}, shape16);
        auto lhs0 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
            a_lds, loom::type::indices{Index{0}, k_sub}, shape16);
        auto lhs1 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
            a_lds, loom::type::indices{Index{16}, k_sub}, shape16);
        auto lhs2 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
            a_lds, loom::type::indices{Index{32}, k_sub}, shape16);
        auto lhs3 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q4Half16>(
            a_lds, loom::type::indices{Index{48}, k_sub}, shape16);
        g0 = loom::vector::mma(lhs0, rhsg, g0);
        u0 = loom::vector::mma(lhs0, rhsu, u0);
        g1 = loom::vector::mma(lhs1, rhsg, g1);
        u1 = loom::vector::mma(lhs1, rhsu, u1);
        g2 = loom::vector::mma(lhs2, rhsg, g2);
        u2 = loom::vector::mma(lhs2, rhsu, u2);
        g3 = loom::vector::mma(lhs3, rhsg, g3);
        u3 = loom::vector::mma(lhs3, rhsu, u3);
      }
      lds_wave_fence();
    }

#define TTS_Q4_GU_PUB(GA, UA, TOK_T, ORIG)                                     \
  do {                                                                         \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(       \
        GA, c_lds, loom::type::indices{Index{0}, Index{0}}, shape16);          \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(       \
        UA, cu_lds, loom::type::indices{Index{0}, Index{0}}, shape16);         \
    lds_wave_fence();                                                          \
    wmma_q4_gateup_publish_tile<RowsN>(                                        \
        tokens, TOK_T, row_base, ORIG, c_lds, cu_lds, ov, lane);               \
    lds_wave_fence();                                                          \
  } while (0)
    TTS_Q4_GU_PUB(g0, u0, tok_base, orig0);
    if (tok_base + Index{16} < tokens)
      TTS_Q4_GU_PUB(g1, u1, tok_base + Index{16}, orig1);
    if (tok_base + Index{32} < tokens)
      TTS_Q4_GU_PUB(g2, u2, tok_base + Index{32}, orig2);
    if (tok_base + Index{48} < tokens)
      TTS_Q4_GU_PUB(g3, u3, tok_base + Index{48}, orig3);
#undef TTS_Q4_GU_PUB
  }
}

#define TTS_Q4_GATEUP_PREFILL_KERNEL(sym, RowsN, ColsN)                        \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<unsigned char> work,                      \
                  loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const unsigned char> gw,                  \
                  loom::type::buffer<const unsigned char> uw,                  \
                  loom::type::buffer<BFloat> output, int token_arg);           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<unsigned char> work,                        \
                loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const unsigned char> gw,                    \
                loom::type::buffer<const unsigned char> uw,                    \
                loom::type::buffer<BFloat> output, int token_arg) {            \
    Index tokens = resolve_tokens(token_arg, work);                            \
    linear_q4_gateup_swiglu_prefill_fb_body<RowsN, ColsN>(                     \
        input, gw, uw, output, tokens);                                        \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<unsigned char> work,                       \
                 loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const unsigned char> gw,                   \
                 loom::type::buffer<const unsigned char> uw,                   \
                 loom::type::buffer<BFloat> output, int token_arg)             \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    Index tokens = resolve_tokens(token_arg, work);                            \
    wmma_q4_gateup_swiglu_prefill_w32_body<RowsN, ColsN>(                      \
        input, gw, uw, output, tokens);                                        \
  }                                                                            \
  [[loom::kernel(config_q4_prefill<RowsN, 1>), loom::symbol(#sym)]]            \
  void sym(loom::type::buffer<unsigned char> work,                             \
           loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> gw,                         \
           loom::type::buffer<const unsigned char> uw,                         \
           loom::type::buffer<BFloat> output, int token_arg) {                 \
    loom::template_apply<sym##_impl>(work, input, gw, uw, output, token_arg);  \
  }

TTS_Q4_GATEUP_PREFILL_KERNEL(qwen_tts_lin_q4_gateup_swiglu, 6144, 2048)

#endif  // QWEN3_TTS_LOOM_Q4_CXX_

#ifdef TTS_PRED_Q4
// --- Code Predictor 5L Q4_1-32 kernels (tts.weight_quant == 4) -----------
// Talker lm_head, code_predictor.lm_head.*, small_to_mtp_projection, and codec_head remain Q8-32.

TTS_Q4_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q4_po_decode_sq, 1024, 2048, 4, 128)
TTS_Q4_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q4_pdown_decode_sq, 1024, 3072, 4, 128)
TTS_Q4_NORM_QKV_KERNEL(qwen_tts_lin_q4_pred_qkv_norm, 2048, 1024, 1024, 4, 2, 128)
TTS_Q4_NORM_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_q4_pred_gateup_swiglu_norm, 3072, 1024, 4, 1, 128)

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q4_residual_m2_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  constexpr long long kSteps = kColsV / 256;
  auto iv = loom::buffer::view<2, ColsN>(input, {});
  auto ww = q4_words_view<RowsN, ColsN>(weight);
  auto ws = q4_scales_view<RowsN, ColsN>(weight);
  auto wm = q4_mins_view<RowsN, ColsN>(weight);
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
      Float8 x0 = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
      Float8 x1 = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c}));
      Float8 w0 = load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r0, c);
      Float8 w1 = load_q4_dequant8<RowsN, ColsN>(ww, ws, wm, r1, c);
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

#define TTS_Q4_RESIDUAL_M2_KERNEL(sym, RowsN, ColsN, Waves)                    \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const unsigned char> weight,              \
                  loom::type::buffer<const BFloat> aux,                        \
                  loom::type::buffer<BFloat> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const unsigned char> weight,                \
                loom::type::buffer<const BFloat> aux,                          \
                loom::type::buffer<BFloat> output) {                           \
    linear_q4_body<RowsN, ColsN, false, 2>(input, weight, aux, aux, output,    \
                                           Index{2});                          \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const unsigned char> weight,               \
                 loom::type::buffer<const BFloat> aux,                         \
                 loom::type::buffer<BFloat> output)                            \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    linear_q4_residual_m2_wave32_body<RowsN, ColsN>(input, weight, aux, output); \
  }                                                                            \
  [[loom::kernel(config_decode_gemv<Waves, 2, RowsN>), loom::symbol(#sym)]]    \
  void sym(loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> weight,                     \
           loom::type::buffer<const BFloat> aux,                               \
           loom::type::buffer<BFloat> output) {                                \
    loom::template_apply<sym##_impl>(input, weight, aux, output);              \
  }

TTS_Q4_RESIDUAL_M2_KERNEL(qwen_tts_lin_q4_po_m2, 1024, 2048, 2)
TTS_Q4_RESIDUAL_M2_KERNEL(qwen_tts_lin_q4_pdown_m2, 1024, 3072, 2)

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_q4_pred_qkv_m2")
void qwen_tts_lin_q4_pred_qkv_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q4_pred_qkv_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_q4_pred_qkv_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo) {
  linear_q4_body<2048, 1024, false, 0>(input, qw, input, input, qo, Index{2});
  linear_q4_body<1024, 1024, false, 0>(input, kw, input, input, ko, Index{2});
  linear_q4_body<1024, 1024, false, 0>(input, vw, input, input, vo, Index{2});
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q4_pred_qkv_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_q4_pred_qkv_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto qww = q4_words_view<2048, 1024>(qw);
  auto qs = q4_scales_view<2048, 1024>(qw);
  auto qm = q4_mins_view<2048, 1024>(qw);
  auto kww = q4_words_view<1024, 1024>(kw);
  auto ks_v = q4_scales_view<1024, 1024>(kw);
  auto km = q4_mins_view<1024, 1024>(kw);
  auto vww = q4_words_view<1024, 1024>(vw);
  auto vs = q4_scales_view<1024, 1024>(vw);
  auto vm = q4_mins_view<1024, 1024>(vw);
  auto qo_v = loom::buffer::view<2, 2048>(qo, {});
  auto ko_v = loom::buffer::view<2, 1024>(ko, {});
  auto vo_v = loom::buffer::view<2, 1024>(vo, {});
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
    Float8 s00 = zero, s01 = zero, s10 = zero, s11 = zero;
    if (row_base < Index{2048}) {
      Index r0 = row_base, r1 = row_base + Index{1};
      loom::assume(loom::predicate::range(r0, 0, 2046));
      loom::assume(loom::predicate::range(r1, 1, 2047));
      Float8 w0, w1;
      w0 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r0, c0);
      w1 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r1, c0);
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r0, c1);
      w1 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r1, c1);
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r0, c2);
      w1 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r1, c2);
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r0, c3);
      w1 = load_q4_dequant8<2048, 1024>(qww, qs, qm, r1, c3);
      s00 = vector_fmaf(w0, x03, s00); s01 = vector_fmaf(w0, x13, s01);
      s10 = vector_fmaf(w1, x03, s10); s11 = vector_fmaf(w1, x13, s11);
      float a00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
      float a01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
      float a10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
      float a11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a00), qo_v, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a01), qo_v, Index{1}, r0);
        loom::view::store(static_cast<BFloat>(a10), qo_v, Index{0}, r1);
        loom::view::store(static_cast<BFloat>(a11), qo_v, Index{1}, r1);
      }
    } else if (row_base < Index{3072}) {
      Index r0 = row_base - Index{2048}, r1 = r0 + Index{1};
      loom::assume(loom::predicate::range(r0, 0, 1022));
      loom::assume(loom::predicate::range(r1, 1, 1023));
      Float8 w0, w1;
      w0 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r0, c0);
      w1 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r1, c0);
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r0, c1);
      w1 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r1, c1);
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r0, c2);
      w1 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r1, c2);
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r0, c3);
      w1 = load_q4_dequant8<1024, 1024>(kww, ks_v, km, r1, c3);
      s00 = vector_fmaf(w0, x03, s00); s01 = vector_fmaf(w0, x13, s01);
      s10 = vector_fmaf(w1, x03, s10); s11 = vector_fmaf(w1, x13, s11);
      float a00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
      float a01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
      float a10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
      float a11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a00), ko_v, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a01), ko_v, Index{1}, r0);
        loom::view::store(static_cast<BFloat>(a10), ko_v, Index{0}, r1);
        loom::view::store(static_cast<BFloat>(a11), ko_v, Index{1}, r1);
      }
    } else {
      Index r0 = row_base - Index{3072}, r1 = r0 + Index{1};
      loom::assume(loom::predicate::range(r0, 0, 1022));
      loom::assume(loom::predicate::range(r1, 1, 1023));
      Float8 w0, w1;
      w0 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r0, c0);
      w1 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r1, c0);
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r0, c1);
      w1 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r1, c1);
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r0, c2);
      w1 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r1, c2);
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r0, c3);
      w1 = load_q4_dequant8<1024, 1024>(vww, vs, vm, r1, c3);
      s00 = vector_fmaf(w0, x03, s00); s01 = vector_fmaf(w0, x13, s01);
      s10 = vector_fmaf(w1, x03, s10); s11 = vector_fmaf(w1, x13, s11);
      float a00 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s00, 0.0f));
      float a01 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s01, 0.0f));
      float a10 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s10, 0.0f));
      float a11 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s11, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a00), vo_v, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a01), vo_v, Index{1}, r0);
        loom::view::store(static_cast<BFloat>(a10), vo_v, Index{0}, r1);
        loom::view::store(static_cast<BFloat>(a11), vo_v, Index{1}, r1);
      }
    }
  }
}

[[loom::kernel(config_decode_gemv<4, 2, 4096>),
  loom::symbol("qwen_tts_lin_q4_pred_qkv_m2")]]
void qwen_tts_lin_q4_pred_qkv_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo) {
  loom::template_apply<qwen_tts_lin_q4_pred_qkv_m2_impl>(
      input, qw, kw, vw, qo, ko, vo);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_q4_pred_gateup_swiglu_m2")
void qwen_tts_lin_q4_pred_gateup_swiglu_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q4_pred_gateup_swiglu_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_q4_pred_gateup_swiglu_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto gww = q4_words_view<3072, 1024>(gw);
  auto gs = q4_scales_view<3072, 1024>(gw);
  auto gm = q4_mins_view<3072, 1024>(gw);
  auto uww = q4_words_view<3072, 1024>(uw);
  auto us = q4_scales_view<3072, 1024>(uw);
  auto um = q4_mins_view<3072, 1024>(uw);
  auto ov = loom::buffer::view<2, 3072>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index wg_size = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index wg_id = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = wg_id; r < Index{3072}; r = r + wg_stride) {
    Float8 sg0 = zero, sg1 = zero, su0 = zero, su1 = zero;
    for (Index c = lane * Index{8}; c < Index{1024}; c = c + wg_size * Index{8}) {
      Float8 x0 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
      Float8 x1 = loom::convert<Float8>(loom::vector::load<BFloat8>(iv, loom::type::indices{Index{1}, c}));
      Float8 wg = load_q4_dequant8<3072, 1024>(gww, gs, gm, r, c);
      Float8 wu = load_q4_dequant8<3072, 1024>(uww, us, um, r, c);
      sg0 = vector_fmaf(wg, x0, sg0); sg1 = vector_fmaf(wg, x1, sg1);
      su0 = vector_fmaf(wu, x0, su0); su1 = vector_fmaf(wu, x1, su1);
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

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q4_pred_gateup_swiglu_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_q4_pred_gateup_swiglu_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto gww = q4_words_view<3072, 1024>(gw);
  auto gs = q4_scales_view<3072, 1024>(gw);
  auto gm = q4_mins_view<3072, 1024>(gw);
  auto uww = q4_words_view<3072, 1024>(uw);
  auto us = q4_scales_view<3072, 1024>(uw);
  auto um = q4_mins_view<3072, 1024>(uw);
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
    wg = load_q4_dequant8<3072, 1024>(gww, gs, gm, r, c0);
    wu = load_q4_dequant8<3072, 1024>(uww, us, um, r, c0);
    sg0 = vector_fmaf(wg, x00, sg0); sg1 = vector_fmaf(wg, x10, sg1);
    su0 = vector_fmaf(wu, x00, su0); su1 = vector_fmaf(wu, x10, su1);
    wg = load_q4_dequant8<3072, 1024>(gww, gs, gm, r, c1);
    wu = load_q4_dequant8<3072, 1024>(uww, us, um, r, c1);
    sg0 = vector_fmaf(wg, x01, sg0); sg1 = vector_fmaf(wg, x11, sg1);
    su0 = vector_fmaf(wu, x01, su0); su1 = vector_fmaf(wu, x11, su1);
    wg = load_q4_dequant8<3072, 1024>(gww, gs, gm, r, c2);
    wu = load_q4_dequant8<3072, 1024>(uww, us, um, r, c2);
    sg0 = vector_fmaf(wg, x02, sg0); sg1 = vector_fmaf(wg, x12, sg1);
    su0 = vector_fmaf(wu, x02, su0); su1 = vector_fmaf(wu, x12, su1);
    wg = load_q4_dequant8<3072, 1024>(gww, gs, gm, r, c3);
    wu = load_q4_dequant8<3072, 1024>(uww, us, um, r, c3);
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
  loom::symbol("qwen_tts_lin_q4_pred_gateup_swiglu_m2")]]
void qwen_tts_lin_q4_pred_gateup_swiglu_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_tts_lin_q4_pred_gateup_swiglu_m2_impl>(
      input, gw, uw, output);
}
#endif
