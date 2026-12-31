// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Load-time planar Q8-32 weight quantization (signed int8 codes + f16 scale
// per 32 contiguous elements along Cols) and fused wave32 K-staggered decode
// GEMV / prefill kernels for Qwen3-TTS-12Hz Talker + Code Predictor linears.
//
// Single-buffer layout for a [Rows, Cols] weight matrix (Cols % 32 == 0):
//   [0, Rows*Cols):                   signed char codes[Rows][Cols]
//   [Rows*Cols, Rows*Cols*17/16):     std::float16_t scales[Rows][Cols/32]
//
// Because every Cols in 1.7B and 0.6B is a multiple of 1024, both the codes
// base and the scales base (and every row start in both planes) are aligned
// to >= 64 bytes for fully coalesced wave32 loads on gfx1151.

#ifndef QWEN3_TTS_LOOM_Q8_CXX_
#define QWEN3_TTS_LOOM_Q8_CXX_

// --- Scalar/vector helpers -----------------------------------------------

[[loom::inline]] signed char quantize_f32_to_i8(float v, float inv_scale) {
  float r = loom::scalar::roundevenf(v * inv_scale);
  if (r > 127.0f) r = 127.0f;
  if (r < -127.0f) r = -127.0f;
  return static_cast<signed char>(r);
}

[[loom::inline]] Int8x8 quantize_f8_to_i8(Float8 v, float inv_scale) {
  Int8x8 out = {
      quantize_f32_to_i8(v[0], inv_scale),
      quantize_f32_to_i8(v[1], inv_scale),
      quantize_f32_to_i8(v[2], inv_scale),
      quantize_f32_to_i8(v[3], inv_scale),
      quantize_f32_to_i8(v[4], inv_scale),
      quantize_f32_to_i8(v[5], inv_scale),
      quantize_f32_to_i8(v[6], inv_scale),
      quantize_f32_to_i8(v[7], inv_scale),
  };
  return out;
}

[[loom::inline]] float max_abs_f8(Float8 v, float acc) {
  float m = acc;
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[0]));
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[1]));
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[2]));
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[3]));
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[4]));
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[5]));
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[6]));
  m = loom::scalar::maxnumf(m, loom::scalar::absf(v[7]));
  return m;
}

// --- Load-time planar Q8-32 packer ---------------------------------------

static loom::kernel::configuration config_pack_q8() {
  unsigned wg = loom::target::subgroup::size();
  return {{1024u, 1u, 1u}, {wg, 1u, 1u}};
}

template <loom::type::size_type TotalElems>
[[loom::inline]] void pack_q8_32_body(
    loom::type::buffer<const BFloat> src,
    loom::type::buffer<unsigned char> dst) {
  constexpr long long kElems = static_cast<long long>(TotalElems);
  constexpr long long kBlocks = kElems / 32;
  static_assert(kElems % 32 == 0, "TotalElems must be a multiple of 32");
  auto sv = loom::buffer::view<TotalElems>(src, {});
  auto codes = loom::buffer::view<TotalElems>(
      loom::buffer::cast<signed char>(dst), {});
  auto scales = loom::buffer::view<TotalElems / 32>(
      loom::buffer::cast<Half>(dst),
      Offset{static_cast<unsigned long long>(kElems)}, {});
  Index total_blocks = Index{kBlocks};
  for (Index b = grid_index(); b < total_blocks; b = b + grid_stride()) {
    loom::assume(loom::predicate::range(b, 0, kBlocks - 1));
    Index base = b * Index{32};
    loom::assume(loom::predicate::range(base, 0, kElems - 32));
    Float8 v0 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base}));
    Float8 v1 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base + Index{8}}));
    Float8 v2 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base + Index{16}}));
    Float8 v3 = loom::convert<Float8>(
        loom::vector::load<BFloat8>(sv, loom::type::indices{base + Index{24}}));
    float max_abs = max_abs_f8(v0, 0.0f);
    max_abs = max_abs_f8(v1, max_abs);
    max_abs = max_abs_f8(v2, max_abs);
    max_abs = max_abs_f8(v3, max_abs);
    Half sh = static_cast<Half>(max_abs / 127.0f);
    float sf = static_cast<float>(sh);
    float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    loom::vector::store(quantize_f8_to_i8(v0, inv), codes,
                        loom::type::indices{base});
    loom::vector::store(quantize_f8_to_i8(v1, inv), codes,
                        loom::type::indices{base + Index{8}});
    loom::vector::store(quantize_f8_to_i8(v2, inv), codes,
                        loom::type::indices{base + Index{16}});
    loom::vector::store(quantize_f8_to_i8(v3, inv), codes,
                        loom::type::indices{base + Index{24}});
    loom::view::store(sh, scales, b);
  }
}

#define TTS_DEFINE_PACK_Q8_KERNEL(NAME, ELEMS)                                 \
  [[loom::kernel(config_pack_q8), loom::symbol(#NAME)]]                        \
  void NAME(loom::type::buffer<unsigned char> output,                          \
            loom::type::buffer<const BFloat> input) {                          \
    pack_q8_32_body<ELEMS>(input, output);                                     \
  }

TTS_DEFINE_PACK_Q8_KERNEL(qwen_tts_pack_q8_kernel_1048576, 1048576)
TTS_DEFINE_PACK_Q8_KERNEL(qwen_tts_pack_q8_kernel_2097152, 2097152)
TTS_DEFINE_PACK_Q8_KERNEL(qwen_tts_pack_q8_kernel_3145728, 3145728)
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_DEFINE_PACK_Q8_KERNEL(qwen_tts_pack_q8_kernel_4194304, 4194304)
#endif
TTS_DEFINE_PACK_Q8_KERNEL(qwen_tts_pack_q8_kernel_6291456, 6291456)
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_DEFINE_PACK_Q8_KERNEL(qwen_tts_pack_q8_kernel_12582912, 12582912)
#endif

// --- Portable Q8 dequantized dot helpers ---------------------------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] Float8 load_q8_dequant8(
    loom::type::view<loom::type::shape<RowsN, ColsN>, const signed char> wc,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> ws,
    Index row, Index col) {
  Float8 wf = loom::convert<Float8>(
      loom::vector::load<Int8x8>(wc, loom::type::indices{row, col}));
  float s = static_cast<float>(loom::view::load(ws, row, col >> Index{5}));
  Float8 sv = s;
  return wf * sv;
}

using Q8DotFloat16 = float __attribute__((ext_vector_type(16)));

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] float load_q8_dot16_scaled(
    loom::type::view<loom::type::shape<RowsN, ColsN>, const signed char> wc,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> ws,
    Index row, Index col, Float8 xlo, Float8 xhi) {
  Q8DotFloat16 qf = loom::convert<Q8DotFloat16>(
      loom::vector::load<Int8x16>(wc, loom::type::indices{row, col}));
  float s = static_cast<float>(loom::view::load(ws, row, col >> Index{5}));
  Float8 qlo = {qf[0], qf[1], qf[2], qf[3], qf[4], qf[5], qf[6], qf[7]};
  Float8 qhi = {qf[8], qf[9], qf[10], qf[11], qf[12], qf[13], qf[14], qf[15]};
  Float8 p = vector_fmaf(qlo, xlo, qhi * xhi);
  return loom::vector::reduce::addf(p, 0.0f) * s;
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] auto q8_codes_view(loom::type::buffer<const unsigned char> w) {
  return loom::buffer::view<RowsN, ColsN>(
      loom::buffer::cast<const signed char>(w), {});
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] auto q8_scales_view(loom::type::buffer<const unsigned char> w) {
  constexpr long long kElems =
      static_cast<long long>(RowsN) * static_cast<long long>(ColsN);
  return loom::buffer::view<RowsN, ColsN / 32>(
      loom::buffer::cast<const Half>(w),
      Offset{static_cast<unsigned long long>(kElems)}, {});
}

// --- Portable Q8 fallback bodies (x86:avx2 / non-wave32) -----------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void linear_q8_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  static_assert(kColsV % 32 == 0, "ColsN must be a multiple of 32 for Q8");
  loom::assume(loom::predicate::range(tokens, 1, kMaxPromptTokens));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto wc = q8_codes_view<RowsN, ColsN>(weight);
  auto ws = q8_scales_view<RowsN, ColsN>(weight);
  auto bv = loom::buffer::view<RowsN>(bias, {});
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
    Index t = idx / Index{kRowsV};
    Index r = idx % Index{kRowsV};
    loom::assume(loom::predicate::range(t, 0, kMaxPromptTokens - 1));
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sum = zero;
    for (Index c = lane * Index{8}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{t, c}));
      Float8 wf = load_q8_dequant8<RowsN, ColsN>(wc, ws, r, c);
      sum = vector_fmaf(wf, xf, sum);
    }
    float res = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(sum, 0.0f));
    if (lane == Index{0}) {
      float bval = HasBias ? static_cast<float>(loom::view::load(bv, r)) : 0.0f;
      float aval = (Epilogue == 2)
                       ? static_cast<float>(loom::view::load(av, t, r))
                       : 0.0f;
      loom::view::store(linear_epilogue<HasBias, Epilogue>(res, bval, aval),
                        ov, t, r);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue>
[[loom::inline]] void linear_q8_single_token_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output) {
  linear_q8_body<RowsN, ColsN, false, Epilogue>(input, weight, aux, aux, output,
                                                Index{1});
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q8_norm_plain_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  float inv = compute_inv_rms_fallback<ColsN>(input);
  Float8 inv_vec = inv;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto wc = q8_codes_view<RowsN, ColsN>(weight);
  auto ws = q8_scales_view<RowsN, ColsN>(weight);
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < Index{kRowsV}; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sum = zero;
    for (Index c = lane * Index{8}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      Float8 xf = apply_inline_rmsnorm8(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
          loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_vec);
      Float8 wf = load_q8_dequant8<RowsN, ColsN>(wc, ws, r, c);
      sum = vector_fmaf(wf, xf, sum);
    }
    float res = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(sum, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(static_cast<BFloat>(res), ov, Index{0}, r);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q8_norm_gateup_swiglu_fallback_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  float inv = compute_inv_rms_fallback<ColsN>(input);
  Float8 inv_vec = inv;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto gc = q8_codes_view<RowsN, ColsN>(gw);
  auto gs = q8_scales_view<RowsN, ColsN>(gw);
  auto uc = q8_codes_view<RowsN, ColsN>(uw);
  auto us = q8_scales_view<RowsN, ColsN>(uw);
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < Index{kRowsV}; r = r + stride) {
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sg = zero, su = zero;
    for (Index c = lane * Index{8}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      Float8 xf = apply_inline_rmsnorm8(
          loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}),
          loom::vector::load<BFloat8>(lnv, loom::type::indices{c}), inv_vec);
      sg = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(gc, gs, r, c), xf, sg);
      su = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(uc, us, r, c), xf, su);
    }
    float rg = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(sg, 0.0f));
    float ru = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(su, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, r);
    }
  }
}

// --- Wave32 K-staggered Q8 decode GEMV bodies ----------------------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int RowsPerWave>
[[loom::inline]] void linear_q8_plain_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  constexpr long long kSteps = kColsV / 256;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto wc = q8_codes_view<RowsN, ColsN>(weight);
  auto ws = q8_scales_view<RowsN, ColsN>(weight);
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
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (RowsPerWave == 4) {
    for (Index row_base = global_wave * Index{4}; row_base < Index{kRowsV};
         row_base = row_base + wave_stride * Index{4}) {
      Index r0 = row_base, r1 = row_base + Index{1},
            r2 = row_base + Index{2}, r3 = row_base + Index{3};
      loom::assume(loom::predicate::range(r0, 0, kRowsV - 4));
      loom::assume(loom::predicate::range(r1, 1, kRowsV - 3));
      loom::assume(loom::predicate::range(r2, 2, kRowsV - 2));
      loom::assume(loom::predicate::range(r3, 3, kRowsV - 1));
      Float8 s0 = zero, s1 = zero, s2 = zero, s3 = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        Float8 xf = loom::convert<Float8>(
            loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
        s0 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r0, c), xf, s0);
        s1 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r1, c), xf, s1);
        s2 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r2, c), xf, s2);
        s3 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r3, c), xf, s3);
      }
      float res0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
      float res1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
      float res2 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s2, 0.0f));
      float res3 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s3, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(res0), ov, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(res1), ov, Index{0}, r1);
        loom::view::store(static_cast<BFloat>(res2), ov, Index{0}, r2);
        loom::view::store(static_cast<BFloat>(res3), ov, Index{0}, r3);
      }
    }
  } else {
    for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
         row_base = row_base + wave_stride * Index{2}) {
      Index r0 = row_base, r1 = row_base + Index{1};
      loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
      loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
      Float8 s0 = zero, s1 = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        Float8 xf = loom::convert<Float8>(
            loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
        s0 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r0, c), xf, s0);
        s1 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r1, c), xf, s1);
      }
      float res0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
      float res1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(res0), ov, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(res1), ov, Index{0}, r1);
      }
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials>
[[loom::inline]] void linear_q8_residual_sq_wave32_body(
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
  auto wc = q8_codes_view<RowsN, ColsN>(weight);
  auto ws = q8_scales_view<RowsN, ColsN>(weight);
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
    s0 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r0, c), xf, s0);
    s1 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r1, c), xf, s1);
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

template <loom::type::size_type QRowsN, loom::type::size_type KVRowsN,
          loom::type::size_type ColsN, int RowsPerWave>
[[loom::inline]] void linear_q8_qkv_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  constexpr long long kQ = static_cast<long long>(QRowsN);
  constexpr long long kKV = static_cast<long long>(KVRowsN);
  constexpr long long kTotal = kQ + 2 * kKV;
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  constexpr long long kSteps = kColsV / 256;
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto qc = q8_codes_view<QRowsN, ColsN>(qw);
  auto qs = q8_scales_view<QRowsN, ColsN>(qw);
  auto kc = q8_codes_view<KVRowsN, ColsN>(kw);
  auto ks_v = q8_scales_view<KVRowsN, ColsN>(kw);
  auto vc = q8_codes_view<KVRowsN, ColsN>(vw);
  auto vs = q8_scales_view<KVRowsN, ColsN>(vw);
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
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  (void)RowsPerWave;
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
        Float8 xf = loom::convert<Float8>(
            loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
        s0 = vector_fmaf(load_q8_dequant8<QRowsN, ColsN>(qc, qs, r0, c), xf, s0);
        s1 = vector_fmaf(load_q8_dequant8<QRowsN, ColsN>(qc, qs, r1, c), xf, s1);
      }
      float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
      float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a0), qo, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a1), qo, Index{0}, r1);
      }
    } else if (row_base < Index{kQ + kKV}) {
      Index r0 = row_base - Index{kQ}, r1 = r0 + Index{1};
      loom::assume(loom::predicate::range(r0, 0, kKV - 2));
      loom::assume(loom::predicate::range(r1, 1, kKV - 1));
      Float8 s0 = zero, s1 = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        Float8 xf = loom::convert<Float8>(
            loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
        s0 = vector_fmaf(load_q8_dequant8<KVRowsN, ColsN>(kc, ks_v, r0, c), xf, s0);
        s1 = vector_fmaf(load_q8_dequant8<KVRowsN, ColsN>(kc, ks_v, r1, c), xf, s1);
      }
      float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
      float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
      if (sub_lane == Index{0}) {
        loom::view::store(static_cast<BFloat>(a0), ko, Index{0}, r0);
        loom::view::store(static_cast<BFloat>(a1), ko, Index{0}, r1);
      }
    } else {
      Index r0 = row_base - Index{kQ + kKV}, r1 = r0 + Index{1};
      loom::assume(loom::predicate::range(r0, 0, kKV - 2));
      loom::assume(loom::predicate::range(r1, 1, kKV - 1));
      Float8 s0 = zero, s1 = zero;
      for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
        Index step = ks + k_off;
        if (step >= Index{kSteps}) step = step - Index{kSteps};
        Index c = step * Index{256} + sub_lane * Index{8};
        loom::assume(loom::predicate::range(c, 0, kColsVecMax));
        Float8 xf = loom::convert<Float8>(
            loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c}));
        s0 = vector_fmaf(load_q8_dequant8<KVRowsN, ColsN>(vc, vs, r0, c), xf, s0);
        s1 = vector_fmaf(load_q8_dequant8<KVRowsN, ColsN>(vc, vs, r1, c), xf, s1);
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

template <loom::type::size_type RowsN, loom::type::size_type ColsN, int NPartials>
[[loom::inline]] void q8_norm_dot16_pair_1024(
    loom::type::view<loom::type::shape<RowsN, ColsN>, const signed char> wc,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> ws,
    loom::type::view<loom::type::shape<1, RowsN>, BFloat> ov,
    Index r0, Index c0, Index c1, Float8 x0l, Float8 x0h, Float8 x1l, Float8 x1h,
    float inv, Index sub_lane) {
  constexpr long long kR = static_cast<long long>(RowsN);
  Index r1 = r0 + Index{1};
  loom::assume(loom::predicate::range(r0, 0, kR - 2));
  loom::assume(loom::predicate::range(r1, 1, kR - 1));
  float s0 = load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r0, c0, x0l, x0h) +
             load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r0, c1, x1l, x1h);
  float s1 = load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r1, c0, x0l, x0h) +
             load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r1, c1, x1l, x1h);
  float a0 = loom::kernel::subgroup::reduce::addf(s0) * inv;
  float a1 = loom::kernel::subgroup::reduce::addf(s1) * inv;
  if (sub_lane == Index{0}) {
    loom::view::store(static_cast<BFloat>(a0), ov, Index{0}, r0);
    loom::view::store(static_cast<BFloat>(a1), ov, Index{0}, r1);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN, int NPartials>
[[loom::inline]] void q8_norm_dot16_pair_loop(
    loom::type::view<loom::type::shape<1, ColsN>, const BFloat> iv,
    loom::type::view<loom::type::shape<ColsN>, const BFloat> lnv,
    loom::type::buffer<const float> sq_partials,
    loom::type::view<loom::type::shape<RowsN, ColsN>, const signed char> wc,
    loom::type::view<loom::type::shape<RowsN, ColsN / 32>, const Half> ws,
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
    s0 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r0, c), xf, s0);
    s1 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(wc, ws, r1, c), xf, s1);
  }
  float a0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s0, 0.0f));
  float a1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(s1, 0.0f));
  if (sub_lane == Index{0}) {
    loom::view::store(static_cast<BFloat>(a0), ov, Index{0}, r0);
    loom::view::store(static_cast<BFloat>(a1), ov, Index{0}, r1);
  }
}

template <loom::type::size_type QRowsN, loom::type::size_type KVRowsN,
          loom::type::size_type ColsN, int RowsPerWave, int NPartials>
[[loom::inline]] void linear_q8_norm_qkv_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  constexpr long long kQ = static_cast<long long>(QRowsN);
  constexpr long long kKV = static_cast<long long>(KVRowsN);
  constexpr long long kTotal = kQ + 2 * kKV;
  constexpr long long kColsV = static_cast<long long>(ColsN);
  static_assert(kColsV % 512 == 0, "ColsN must be a multiple of 512");
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto qc = q8_codes_view<QRowsN, ColsN>(qw);
  auto qs = q8_scales_view<QRowsN, ColsN>(qw);
  auto kc = q8_codes_view<KVRowsN, ColsN>(kw);
  auto ks_v = q8_scales_view<KVRowsN, ColsN>(kw);
  auto vc = q8_codes_view<KVRowsN, ColsN>(vw);
  auto vs = q8_scales_view<KVRowsN, ColsN>(vw);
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
  (void)RowsPerWave;
  constexpr long long kSteps = (kColsV == 1024) ? 2 : (kColsV / 256);
  Index k_off = global_wave % Index{kSteps};
  if constexpr (kColsV == 1024) {
    Index c0 = k_off * Index{512} + sub_lane * Index{16};
    Index c1 = (Index{1} - k_off) * Index{512} + sub_lane * Index{16};
    loom::assume(loom::predicate::range(c0, 0, 1008));
    loom::assume(loom::predicate::range(c1, 0, 1008));
    Q8DotFloat16 xv0 = loom::convert<Q8DotFloat16>(
        loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c0})) *
        loom::convert<Q8DotFloat16>(
            loom::vector::load<BFloat16>(lnv, loom::type::indices{c0}));
    Q8DotFloat16 xv1 = loom::convert<Q8DotFloat16>(
        loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c1})) *
        loom::convert<Q8DotFloat16>(
            loom::vector::load<BFloat16>(lnv, loom::type::indices{c1}));
    Float8 x0l = {xv0[0], xv0[1], xv0[2], xv0[3], xv0[4], xv0[5], xv0[6], xv0[7]};
    Float8 x0h = {xv0[8], xv0[9], xv0[10], xv0[11], xv0[12], xv0[13], xv0[14], xv0[15]};
    Float8 x1l = {xv1[0], xv1[1], xv1[2], xv1[3], xv1[4], xv1[5], xv1[6], xv1[7]};
    Float8 x1h = {xv1[8], xv1[9], xv1[10], xv1[11], xv1[12], xv1[13], xv1[14], xv1[15]};
    float inv = load_inv_rms_from_partials_w32<NPartials, kColsV>(sq_partials, sub_lane);
    for (Index row_base = global_wave * Index{2}; row_base < Index{kTotal};
         row_base = row_base + wave_stride * Index{2}) {
      if (row_base < Index{kQ}) {
        q8_norm_dot16_pair_1024<QRowsN, ColsN, NPartials>(
            qc, qs, qo, row_base, c0, c1, x0l, x0h, x1l, x1h, inv, sub_lane);
      } else if (row_base < Index{kQ + kKV}) {
        q8_norm_dot16_pair_1024<KVRowsN, ColsN, NPartials>(
            kc, ks_v, ko, row_base - Index{kQ}, c0, c1, x0l, x0h, x1l, x1h, inv, sub_lane);
      } else {
        q8_norm_dot16_pair_1024<KVRowsN, ColsN, NPartials>(
            vc, vs, vo, row_base - Index{kQ + kKV}, c0, c1, x0l, x0h, x1l, x1h, inv, sub_lane);
      }
    }
  } else {
    for (Index row_base = global_wave * Index{2}; row_base < Index{kTotal};
         row_base = row_base + wave_stride * Index{2}) {
      if (row_base < Index{kQ}) {
        q8_norm_dot16_pair_loop<QRowsN, ColsN, NPartials>(
            iv, lnv, sq_partials, qc, qs, qo, row_base, k_off, sub_lane);
      } else if (row_base < Index{kQ + kKV}) {
        q8_norm_dot16_pair_loop<KVRowsN, ColsN, NPartials>(
            iv, lnv, sq_partials, kc, ks_v, ko, row_base - Index{kQ}, k_off, sub_lane);
      } else {
        q8_norm_dot16_pair_loop<KVRowsN, ColsN, NPartials>(
            iv, lnv, sq_partials, vc, vs, vo, row_base - Index{kQ + kKV}, k_off, sub_lane);
      }
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int RowsPerWave, int NPartials>
[[loom::inline]] void linear_q8_norm_gateup_swiglu_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto gc = q8_codes_view<RowsN, ColsN>(gw);
  auto gs = q8_scales_view<RowsN, ColsN>(gw);
  auto uc = q8_codes_view<RowsN, ColsN>(uw);
  auto us = q8_scales_view<RowsN, ColsN>(uw);
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  if constexpr (kColsV == 1024) {
    // Unrolled 2-step Int8x16 (ZERO loop!), matching pred_qkv/plm winner pattern.
    (void)RowsPerWave;
    Index k0 = global_wave % Index{2};
    Index k1 = Index{1} - k0;
    Index c0 = k0 * Index{512} + sub_lane * Index{16};
    Index c1 = k1 * Index{512} + sub_lane * Index{16};
    loom::assume(loom::predicate::range(c0, 0, 1008));
    loom::assume(loom::predicate::range(c1, 0, 1008));
    Q8DotFloat16 xv0 = loom::convert<Q8DotFloat16>(
        loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c0})) *
        loom::convert<Q8DotFloat16>(
            loom::vector::load<BFloat16>(lnv, loom::type::indices{c0}));
    Q8DotFloat16 xv1 = loom::convert<Q8DotFloat16>(
        loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c1})) *
        loom::convert<Q8DotFloat16>(
            loom::vector::load<BFloat16>(lnv, loom::type::indices{c1}));
    Float8 x0l = {xv0[0], xv0[1], xv0[2], xv0[3], xv0[4], xv0[5], xv0[6], xv0[7]};
    Float8 x0h = {xv0[8], xv0[9], xv0[10], xv0[11], xv0[12], xv0[13], xv0[14], xv0[15]};
    Float8 x1l = {xv1[0], xv1[1], xv1[2], xv1[3], xv1[4], xv1[5], xv1[6], xv1[7]};
    Float8 x1h = {xv1[8], xv1[9], xv1[10], xv1[11], xv1[12], xv1[13], xv1[14], xv1[15]};
    float inv = load_inv_rms_from_partials_w32<NPartials, kColsV>(sq_partials, sub_lane);
    for (Index r = global_wave; r < Index{kRowsV}; r = r + wave_stride) {
      loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
      float sg = load_q8_dot16_scaled<RowsN, ColsN>(gc, gs, r, c0, x0l, x0h) +
                 load_q8_dot16_scaled<RowsN, ColsN>(gc, gs, r, c1, x1l, x1h);
      float su = load_q8_dot16_scaled<RowsN, ColsN>(uc, us, r, c0, x0l, x0h) +
                 load_q8_dot16_scaled<RowsN, ColsN>(uc, us, r, c1, x1l, x1h);
      float rg = loom::kernel::subgroup::reduce::addf(sg) * inv;
      float ru = loom::kernel::subgroup::reduce::addf(su) * inv;
      if (sub_lane == Index{0}) {
        loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, r);
      }
    }
  } else {
    // Talker (ColsN=2048): dequant8 + hoisted inv_rms + 2 row pairs sharing iv/lnv!
    constexpr long long kColsVecMax = kColsV - 8;
    constexpr long long kSteps = kColsV / 256;
    Index k_off = global_wave % Index{kSteps};
    Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (RowsPerWave == 2) {
      for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
           row_base = row_base + wave_stride * Index{2}) {
        Index r0 = row_base, r1 = row_base + Index{1};
        loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
        loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
        Float8 sg0 = zero, su0 = zero, sg1 = zero, su1 = zero;
        for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
          Index step = ks + k_off;
          if (step >= Index{kSteps}) step = step - Index{kSteps};
          Index c = step * Index{256} + sub_lane * Index{8};
          loom::assume(loom::predicate::range(c, 0, kColsVecMax));
          Float8 xf = loom::convert<Float8>(
              loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, c})) *
              loom::convert<Float8>(
                  loom::vector::load<BFloat8>(lnv, loom::type::indices{c}));
          sg0 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(gc, gs, r0, c), xf, sg0);
          su0 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(uc, us, r0, c), xf, su0);
          sg1 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(gc, gs, r1, c), xf, sg1);
          su1 = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(uc, us, r1, c), xf, su1);
        }
        float inv = load_inv_rms_from_partials_w32<NPartials, kColsV>(sq_partials, sub_lane);
        float rg0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg0, 0.0f)) * inv;
        float ru0 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su0, 0.0f)) * inv;
        float rg1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(sg1, 0.0f)) * inv;
        float ru1 = loom::kernel::subgroup::reduce::addf(loom::vector::reduce::addf(su1, 0.0f)) * inv;
        if (sub_lane == Index{0}) {
          loom::view::store(swiglu_pair_epilogue(rg0, ru0), ov, Index{0}, r0);
          loom::view::store(swiglu_pair_epilogue(rg1, ru1), ov, Index{0}, r1);
        }
      }
    } else if constexpr (kColsV == 2048) {
      Index k0 = global_wave % Index{4};
      Index k1 = (k0 + Index{1}) & Index{3};
      Index k2 = (k0 + Index{2}) & Index{3};
      Index k3 = (k0 + Index{3}) & Index{3};
      Index c0 = k0 * Index{512} + sub_lane * Index{16};
      Index c1 = k1 * Index{512} + sub_lane * Index{16};
      Index c2 = k2 * Index{512} + sub_lane * Index{16};
      Index c3 = k3 * Index{512} + sub_lane * Index{16};
      loom::assume(loom::predicate::range(c0, 0, 2032));
      loom::assume(loom::predicate::range(c1, 0, 2032));
      loom::assume(loom::predicate::range(c2, 0, 2032));
      loom::assume(loom::predicate::range(c3, 0, 2032));
      Q8DotFloat16 xv0 = loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c0})) * loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(lnv, loom::type::indices{c0}));
      Q8DotFloat16 xv1 = loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c1})) * loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(lnv, loom::type::indices{c1}));
      Q8DotFloat16 xv2 = loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c2})) * loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(lnv, loom::type::indices{c2}));
      Q8DotFloat16 xv3 = loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c3})) * loom::convert<Q8DotFloat16>(loom::vector::load<BFloat16>(lnv, loom::type::indices{c3}));
      Float8 x0l = {xv0[0], xv0[1], xv0[2], xv0[3], xv0[4], xv0[5], xv0[6], xv0[7]};
      Float8 x0h = {xv0[8], xv0[9], xv0[10], xv0[11], xv0[12], xv0[13], xv0[14], xv0[15]};
      Float8 x1l = {xv1[0], xv1[1], xv1[2], xv1[3], xv1[4], xv1[5], xv1[6], xv1[7]};
      Float8 x1h = {xv1[8], xv1[9], xv1[10], xv1[11], xv1[12], xv1[13], xv1[14], xv1[15]};
      Float8 x2l = {xv2[0], xv2[1], xv2[2], xv2[3], xv2[4], xv2[5], xv2[6], xv2[7]};
      Float8 x2h = {xv2[8], xv2[9], xv2[10], xv2[11], xv2[12], xv2[13], xv2[14], xv2[15]};
      Float8 x3l = {xv3[0], xv3[1], xv3[2], xv3[3], xv3[4], xv3[5], xv3[6], xv3[7]};
      Float8 x3h = {xv3[8], xv3[9], xv3[10], xv3[11], xv3[12], xv3[13], xv3[14], xv3[15]};
      float inv = load_inv_rms_from_partials_w32<NPartials, kColsV>(sq_partials, sub_lane);
      for (Index r = global_wave; r < Index{kRowsV}; r = r + wave_stride) {
        loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
        float sg = load_q8_dot16_scaled<RowsN, ColsN>(gc, gs, r, c0, x0l, x0h) +
                   load_q8_dot16_scaled<RowsN, ColsN>(gc, gs, r, c1, x1l, x1h) +
                   load_q8_dot16_scaled<RowsN, ColsN>(gc, gs, r, c2, x2l, x2h) +
                   load_q8_dot16_scaled<RowsN, ColsN>(gc, gs, r, c3, x3l, x3h);
        float su = load_q8_dot16_scaled<RowsN, ColsN>(uc, us, r, c0, x0l, x0h) +
                   load_q8_dot16_scaled<RowsN, ColsN>(uc, us, r, c1, x1l, x1h) +
                   load_q8_dot16_scaled<RowsN, ColsN>(uc, us, r, c2, x2l, x2h) +
                   load_q8_dot16_scaled<RowsN, ColsN>(uc, us, r, c3, x3l, x3h);
        float rg = loom::kernel::subgroup::reduce::addf(sg) * inv;
        float ru = loom::kernel::subgroup::reduce::addf(su) * inv;
        if (sub_lane == Index{0}) {
          loom::view::store(swiglu_pair_epilogue(rg, ru), ov, Index{0}, r);
        }
      }
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int NPartials>
[[loom::inline]] void linear_q8_norm_plain_1024_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  static_assert(kColsV == 1024, "Expected ColsN == 1024");
  auto iv = loom::buffer::view<1, ColsN>(input, {});
  auto lnv = loom::buffer::view<ColsN>(ln_w, {});
  auto wc = q8_codes_view<RowsN, ColsN>(weight);
  auto ws = q8_scales_view<RowsN, ColsN>(weight);
  auto ov = loom::buffer::view<1, RowsN>(output, {});
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves_per_wg = static_cast<Index>(loom::kernel::subgroup::count());
  Index global_wave =
      static_cast<Index>(loom::kernel::workgroup::id.x) * waves_per_wg + wid;
  Index wave_stride =
      static_cast<Index>(loom::kernel::workgroup::count.x) * waves_per_wg;
  loom::assume(loom::predicate::range(sub_lane, 0, 31));
  Index k0 = global_wave % Index{2};
  Index k1 = Index{1} - k0;
  Index c0 = k0 * Index{512} + sub_lane * Index{16};
  Index c1 = k1 * Index{512} + sub_lane * Index{16};
  loom::assume(loom::predicate::range(c0, 0, 1008));
  loom::assume(loom::predicate::range(c1, 0, 1008));
  Q8DotFloat16 xv0 = loom::convert<Q8DotFloat16>(
      loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c0})) *
      loom::convert<Q8DotFloat16>(
          loom::vector::load<BFloat16>(lnv, loom::type::indices{c0}));
  Q8DotFloat16 xv1 = loom::convert<Q8DotFloat16>(
      loom::vector::load<BFloat16>(iv, loom::type::indices{Index{0}, c1})) *
      loom::convert<Q8DotFloat16>(
          loom::vector::load<BFloat16>(lnv, loom::type::indices{c1}));
  Float8 x0l = {xv0[0], xv0[1], xv0[2], xv0[3], xv0[4], xv0[5], xv0[6], xv0[7]};
  Float8 x0h = {xv0[8], xv0[9], xv0[10], xv0[11], xv0[12], xv0[13], xv0[14], xv0[15]};
  Float8 x1l = {xv1[0], xv1[1], xv1[2], xv1[3], xv1[4], xv1[5], xv1[6], xv1[7]};
  Float8 x1h = {xv1[8], xv1[9], xv1[10], xv1[11], xv1[12], xv1[13], xv1[14], xv1[15]};
  for (Index row_base = global_wave * Index{2}; row_base < Index{kRowsV};
       row_base = row_base + wave_stride * Index{2}) {
    Index r0 = row_base, r1 = row_base + Index{1};
    loom::assume(loom::predicate::range(r0, 0, kRowsV - 2));
    loom::assume(loom::predicate::range(r1, 1, kRowsV - 1));
    float s0 = load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r0, c0, x0l, x0h) +
               load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r0, c1, x1l, x1h);
    float s1 = load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r1, c0, x0l, x0h) +
               load_q8_dot16_scaled<RowsN, ColsN>(wc, ws, r1, c1, x1l, x1h);
    float inv = load_inv_rms_from_partials_w32<NPartials, kColsV>(sq_partials, sub_lane);
    float a0 = loom::kernel::subgroup::reduce::addf(s0) * inv;
    float a1 = loom::kernel::subgroup::reduce::addf(s1) * inv;
    if (sub_lane == Index{0}) {
      loom::view::store(static_cast<BFloat>(a0), ov, Index{0}, r0);
      loom::view::store(static_cast<BFloat>(a1), ov, Index{0}, r1);
    }
  }
}

// --- M=2 Predictor Prefill Q8 bodies -------------------------------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q8_residual_m2_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  constexpr long long kSteps = kColsV / 256;
  auto iv = loom::buffer::view<2, ColsN>(input, {});
  auto wc = q8_codes_view<RowsN, ColsN>(weight);
  auto ws = q8_scales_view<RowsN, ColsN>(weight);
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
      Float8 w0 = load_q8_dequant8<RowsN, ColsN>(wc, ws, r0, c);
      Float8 w1 = load_q8_dequant8<RowsN, ColsN>(wc, ws, r1, c);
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

// --- Kernel macro instantiations -----------------------------------------

#define TTS_Q8_PLAIN_KERNEL(sym, RowsN, ColsN, Waves, Rpw)                     \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                  \
  void sym##_impl(loom::type::buffer<const BFloat> input,                      \
                  loom::type::buffer<const unsigned char> weight,              \
                  loom::type::buffer<BFloat> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::priority(1)]]                                                        \
  void sym##_fb(loom::type::buffer<const BFloat> input,                        \
                loom::type::buffer<const unsigned char> weight,                \
                loom::type::buffer<BFloat> output) {                           \
    linear_q8_single_token_fallback_body<RowsN, ColsN, 0>(input, weight,       \
                                                          input, output);      \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const unsigned char> weight,               \
                 loom::type::buffer<BFloat> output)                            \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    linear_q8_plain_wave32_body<RowsN, ColsN, Rpw>(input, weight, output);     \
  }                                                                            \
  [[loom::kernel(config_decode_gemv<Waves, Rpw, RowsN>), loom::symbol(#sym)]]  \
  void sym(loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> weight,                     \
           loom::type::buffer<BFloat> output) {                                \
    loom::template_apply<sym##_impl>(input, weight, output);                   \
  }

TTS_Q8_PLAIN_KERNEL(qwen_tts_lin_q8_plm_decode, 2048, 1024, 4, 4)
TTS_Q8_PLAIN_KERNEL(qwen_tts_lin_q8_codec_head_decode, 3072, 2048, 4, 2)
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_PLAIN_KERNEL(qwen_tts_lin_q8_codec_head_06b_decode, 3072, 1024, 4, 4)
#endif

#define TTS_Q8_RESIDUAL_SQ_KERNEL(sym, RowsN, ColsN, Waves, NPartials)         \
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
    linear_q8_single_token_fallback_body<RowsN, ColsN, 2>(input, weight, aux,  \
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
    linear_q8_residual_sq_wave32_body<RowsN, ColsN, NPartials>(                \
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

#ifndef TTS_PRED_Q4
TTS_Q8_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q8_po_decode_sq, 1024, 2048, 4, 128)
#endif
#ifndef TTS_PRED_Q4
TTS_Q8_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q8_pdown_decode_sq, 1024, 3072, 4, 128)
#endif
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q8_o_decode_sq, 2048, 2048, 4, 256)
#endif
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_RESIDUAL_SQ_KERNEL(qwen_tts_lin_q8_down_decode_sq, 2048, 6144, 4, 256)
#endif

#define TTS_Q8_QKV_KERNEL(sym, QRowsN, KVRowsN, ColsN, Waves, Rpw)             \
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
    linear_q8_single_token_fallback_body<QRowsN, ColsN, 0>(input, qw, input, qo); \
    linear_q8_single_token_fallback_body<KVRowsN, ColsN, 0>(input, kw, input, ko); \
    linear_q8_single_token_fallback_body<KVRowsN, ColsN, 0>(input, vw, input, vo); \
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
    linear_q8_qkv_wave32_body<QRowsN, KVRowsN, ColsN, Rpw>(                    \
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

#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_QKV_KERNEL(qwen_tts_lin_q8_talker_qkv, 2048, 1024, 2048, 4, 2)
#endif
#ifndef TTS_PRED_Q4
TTS_Q8_QKV_KERNEL(qwen_tts_lin_q8_pred_qkv, 2048, 1024, 1024, 4, 2)
#endif

#define TTS_Q8_NORM_QKV_KERNEL(sym, QRowsN, KVRowsN, ColsN, Waves, Rpw, NP)    \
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
    linear_q8_norm_plain_fallback_body<QRowsN, ColsN>(input, ln_w, qw, qo);    \
    linear_q8_norm_plain_fallback_body<KVRowsN, ColsN>(input, ln_w, kw, ko);   \
    linear_q8_norm_plain_fallback_body<KVRowsN, ColsN>(input, ln_w, vw, vo);   \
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
    linear_q8_norm_qkv_wave32_body<QRowsN, KVRowsN, ColsN, Rpw, NP>(           \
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
    loom::template_apply<sym##_impl>(input, ln_w, sq_partials, qw, kw, vw,     \
                                     qo, ko, vo);                              \
  }

#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_NORM_QKV_KERNEL(qwen_tts_lin_q8_talker_qkv_norm, 2048, 1024, 2048, 4, 2, 256)
#endif
#ifndef TTS_PRED_Q4
TTS_Q8_NORM_QKV_KERNEL(qwen_tts_lin_q8_pred_qkv_norm, 2048, 1024, 1024, 4, 2, 128)
#endif

#define TTS_Q8_NORM_GATEUP_SWIGLU_KERNEL(sym, RowsN, ColsN, Waves, Rpw, NP)    \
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
    linear_q8_norm_gateup_swiglu_fallback_body<RowsN, ColsN>(input, ln_w, gw,  \
                                                             uw, output);      \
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
    linear_q8_norm_gateup_swiglu_wave32_body<RowsN, ColsN, Rpw, NP>(           \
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

#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_NORM_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_q8_talker_gateup_swiglu_norm, 6144, 2048, 4, 1, 256)
#endif
#ifndef TTS_PRED_Q4
TTS_Q8_NORM_GATEUP_SWIGLU_KERNEL(qwen_tts_lin_q8_pred_gateup_swiglu_norm, 3072, 1024, 4, 1, 128)
#endif

// Inline-RMSNorm PLM decode (2048 x 1024, Q8)
LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_q8_plm_decode_norm")
void qwen_tts_lin_q8_plm_decode_norm_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_plm_decode_norm_impl)
[[loom::priority(1)]]
void qwen_tts_lin_q8_plm_decode_norm_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output) {
  (void)sq_partials;
  linear_q8_norm_plain_fallback_body<2048, 1024>(input, ln_w, weight, output);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_plm_decode_norm_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_q8_plm_decode_norm_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  linear_q8_norm_plain_1024_wave32_body<2048, 1024, 128>(
      input, ln_w, sq_partials, weight, output);
}

[[loom::kernel(config_decode_gemv<4, 2, 2048>),
  loom::symbol("qwen_tts_lin_q8_plm_decode_norm")]]
void qwen_tts_lin_q8_plm_decode_norm(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> ln_w,
    loom::type::buffer<const float> sq_partials,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_tts_lin_q8_plm_decode_norm_impl>(
      input, ln_w, sq_partials, weight, output);
}

// Fused pred_embed + Q8 MTP projection + sq_partials (1.7B steps 1..14)
LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_pred_embed_mtp_decode_sq_q8")
void qwen_tts_pred_embed_mtp_decode_sq_q8_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const unsigned char> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials, int code_slot);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_pred_embed_mtp_decode_sq_q8_impl)
[[loom::priority(1)]]
void qwen_tts_pred_embed_mtp_decode_sq_q8_fb(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const unsigned char> mtp_w,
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
  Index code_index = frame * Index{kCodebooks} + loom::index::cast(code_slot);
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  auto ev = loom::buffer::view<kCodecVocab, 2048>(codec_weight, {});
  auto wc = q8_codes_view<1024, 2048>(mtp_w);
  auto ws = q8_scales_view<1024, 2048>(mtp_w);
  auto bv = loom::buffer::view<1024>(mtp_b, {});
  auto ov = loom::buffer::view<1, 1024>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < Index{1024}; r = r + wg_stride) {
    loom::assume(loom::predicate::range(r, 0, 1023));
    Float8 s = zero;
    for (Index c = lane * Index{8}; c < Index{2048}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, 2040));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(ev, loom::type::indices{token_i, c}));
      s = vector_fmaf(load_q8_dequant8<1024, 2048>(wc, ws, r, c), xf, s);
    }
    float res = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(s, 0.0f));
    if (lane == Index{0}) {
      float b = static_cast<float>(loom::view::load(bv, r));
      loom::view::store(linear_epilogue<true, 0>(res, b, 0.0f), ov, Index{0}, r);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_pred_embed_mtp_decode_sq_q8_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_pred_embed_mtp_decode_sq_q8_w32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const unsigned char> mtp_w,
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
  Index code_index = frame * Index{kCodebooks} + loom::index::cast(code_slot);
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));
  auto ev = loom::buffer::view<kCodecVocab, 2048>(codec_weight, {});
  auto wc = q8_codes_view<1024, 2048>(mtp_w);
  auto ws = q8_scales_view<1024, 2048>(mtp_w);
  auto bv = loom::buffer::view<1024>(mtp_b, {});
  auto ov = loom::buffer::view<1, 1024>(output, {});
  auto sqv = loom::buffer::view<128>(sq_partials, {});
  auto* wg_sq_mem =
      loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{4});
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
  Float8 s0 = zero, s1 = zero;
  for (Index ks = Index{0}; ks < Index{kSteps}; ks = ks + Index{1}) {
    Index step = ks + k_off;
    if (step >= Index{kSteps}) step = step - Index{kSteps};
    Index c = step * Index{256} + sub_lane * Index{8};
    loom::assume(loom::predicate::range(c, 0, 2040));
    Float8 xf = loom::convert<Float8>(
        loom::vector::load<BFloat8>(ev, loom::type::indices{token_i, c}));
    s0 = vector_fmaf(load_q8_dequant8<1024, 2048>(wc, ws, r0, c), xf, s0);
    s1 = vector_fmaf(load_q8_dequant8<1024, 2048>(wc, ws, r1, c), xf, s1);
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
  loom::symbol("qwen_tts_pred_embed_mtp_decode_sq_q8")]]
void qwen_tts_pred_embed_mtp_decode_sq_q8(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> codec_weight,
    loom::type::buffer<const unsigned char> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output,
    loom::type::buffer<float> sq_partials, int code_slot) {
  loom::template_apply<qwen_tts_pred_embed_mtp_decode_sq_q8_impl>(
      work, streams, codec_weight, mtp_w, mtp_b, output, sq_partials, code_slot);
}

// --- M=2 Predictor Prefill Q8 kernels ------------------------------------

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_q8_mtp_m2")
void qwen_tts_lin_q8_mtp_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_mtp_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_q8_mtp_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output) {
  linear_q8_body<1024, 2048, true, 0>(input, mtp_w, mtp_b, input, output,
                                      Index{2});
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_mtp_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_q8_mtp_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 2048>(input, {});
  auto wc = q8_codes_view<1024, 2048>(mtp_w);
  auto ws = q8_scales_view<1024, 2048>(mtp_w);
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
    Index r0 = row_base, r1 = row_base + Index{1};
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
      Float8 w0 = load_q8_dequant8<1024, 2048>(wc, ws, r0, c);
      Float8 w1 = load_q8_dequant8<1024, 2048>(wc, ws, r1, c);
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
  loom::symbol("qwen_tts_lin_q8_mtp_m2")]]
void qwen_tts_lin_q8_mtp_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> mtp_w,
    loom::type::buffer<const BFloat> mtp_b,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_tts_lin_q8_mtp_m2_impl>(input, mtp_w, mtp_b, output);
}

#define TTS_Q8_RESIDUAL_M2_KERNEL(sym, RowsN, ColsN, Waves)                    \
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
    linear_q8_body<RowsN, ColsN, false, 2>(input, weight, aux, aux, output,    \
                                           Index{2});                          \
  }                                                                            \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                    \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                  \
  void sym##_w32(loom::type::buffer<const BFloat> input,                       \
                 loom::type::buffer<const unsigned char> weight,               \
                 loom::type::buffer<const BFloat> aux,                         \
                 loom::type::buffer<BFloat> output)                            \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                 \
    linear_q8_residual_m2_wave32_body<RowsN, ColsN>(input, weight, aux, output); \
  }                                                                            \
  [[loom::kernel(config_decode_gemv<Waves, 2, RowsN>), loom::symbol(#sym)]]    \
  void sym(loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> weight,                     \
           loom::type::buffer<const BFloat> aux,                               \
           loom::type::buffer<BFloat> output) {                                \
    loom::template_apply<sym##_impl>(input, weight, aux, output);              \
  }

#ifndef TTS_PRED_Q4
TTS_Q8_RESIDUAL_M2_KERNEL(qwen_tts_lin_q8_po_m2, 1024, 2048, 2)
#endif
#ifndef TTS_PRED_Q4
TTS_Q8_RESIDUAL_M2_KERNEL(qwen_tts_lin_q8_pdown_m2, 1024, 3072, 2)
#endif

#ifndef TTS_PRED_Q4
LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_q8_pred_qkv_m2")
void qwen_tts_lin_q8_pred_qkv_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_pred_qkv_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_q8_pred_qkv_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo) {
  linear_q8_body<2048, 1024, false, 0>(input, qw, input, input, qo, Index{2});
  linear_q8_body<1024, 1024, false, 0>(input, kw, input, input, ko, Index{2});
  linear_q8_body<1024, 1024, false, 0>(input, vw, input, input, vo, Index{2});
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_pred_qkv_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_q8_pred_qkv_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto qc = q8_codes_view<2048, 1024>(qw);
  auto qs = q8_scales_view<2048, 1024>(qw);
  auto kc = q8_codes_view<1024, 1024>(kw);
  auto ks_v = q8_scales_view<1024, 1024>(kw);
  auto vc = q8_codes_view<1024, 1024>(vw);
  auto vs = q8_scales_view<1024, 1024>(vw);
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
      w0 = load_q8_dequant8<2048, 1024>(qc, qs, r0, c0);
      w1 = load_q8_dequant8<2048, 1024>(qc, qs, r1, c0);
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = load_q8_dequant8<2048, 1024>(qc, qs, r0, c1);
      w1 = load_q8_dequant8<2048, 1024>(qc, qs, r1, c1);
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = load_q8_dequant8<2048, 1024>(qc, qs, r0, c2);
      w1 = load_q8_dequant8<2048, 1024>(qc, qs, r1, c2);
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = load_q8_dequant8<2048, 1024>(qc, qs, r0, c3);
      w1 = load_q8_dequant8<2048, 1024>(qc, qs, r1, c3);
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
      w0 = load_q8_dequant8<1024, 1024>(kc, ks_v, r0, c0);
      w1 = load_q8_dequant8<1024, 1024>(kc, ks_v, r1, c0);
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = load_q8_dequant8<1024, 1024>(kc, ks_v, r0, c1);
      w1 = load_q8_dequant8<1024, 1024>(kc, ks_v, r1, c1);
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = load_q8_dequant8<1024, 1024>(kc, ks_v, r0, c2);
      w1 = load_q8_dequant8<1024, 1024>(kc, ks_v, r1, c2);
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = load_q8_dequant8<1024, 1024>(kc, ks_v, r0, c3);
      w1 = load_q8_dequant8<1024, 1024>(kc, ks_v, r1, c3);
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
      w0 = load_q8_dequant8<1024, 1024>(vc, vs, r0, c0);
      w1 = load_q8_dequant8<1024, 1024>(vc, vs, r1, c0);
      s00 = vector_fmaf(w0, x00, s00); s01 = vector_fmaf(w0, x10, s01);
      s10 = vector_fmaf(w1, x00, s10); s11 = vector_fmaf(w1, x10, s11);
      w0 = load_q8_dequant8<1024, 1024>(vc, vs, r0, c1);
      w1 = load_q8_dequant8<1024, 1024>(vc, vs, r1, c1);
      s00 = vector_fmaf(w0, x01, s00); s01 = vector_fmaf(w0, x11, s01);
      s10 = vector_fmaf(w1, x01, s10); s11 = vector_fmaf(w1, x11, s11);
      w0 = load_q8_dequant8<1024, 1024>(vc, vs, r0, c2);
      w1 = load_q8_dequant8<1024, 1024>(vc, vs, r1, c2);
      s00 = vector_fmaf(w0, x02, s00); s01 = vector_fmaf(w0, x12, s01);
      s10 = vector_fmaf(w1, x02, s10); s11 = vector_fmaf(w1, x12, s11);
      w0 = load_q8_dequant8<1024, 1024>(vc, vs, r0, c3);
      w1 = load_q8_dequant8<1024, 1024>(vc, vs, r1, c3);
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
  loom::symbol("qwen_tts_lin_q8_pred_qkv_m2")]]
void qwen_tts_lin_q8_pred_qkv_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> qw,
    loom::type::buffer<const unsigned char> kw,
    loom::type::buffer<const unsigned char> vw,
    loom::type::buffer<BFloat> qo,
    loom::type::buffer<BFloat> ko,
    loom::type::buffer<BFloat> vo) {
  loom::template_apply<qwen_tts_lin_q8_pred_qkv_m2_impl>(
      input, qw, kw, vw, qo, ko, vo);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.qwen_tts_lin_q8_pred_gateup_swiglu_m2")
void qwen_tts_lin_q8_pred_gateup_swiglu_m2_impl(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_pred_gateup_swiglu_m2_impl)
[[loom::priority(1)]]
void qwen_tts_lin_q8_pred_gateup_swiglu_m2_fb(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto gc = q8_codes_view<3072, 1024>(gw);
  auto gs = q8_scales_view<3072, 1024>(gw);
  auto uc = q8_codes_view<3072, 1024>(uw);
  auto us = q8_scales_view<3072, 1024>(uw);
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
      Float8 wg = load_q8_dequant8<3072, 1024>(gc, gs, r, c);
      Float8 wu = load_q8_dequant8<3072, 1024>(uc, us, r, c);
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

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_lin_q8_pred_gateup_swiglu_m2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_lin_q8_pred_gateup_swiglu_m2_w32(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto gc = q8_codes_view<3072, 1024>(gw);
  auto gs = q8_scales_view<3072, 1024>(gw);
  auto uc = q8_codes_view<3072, 1024>(uw);
  auto us = q8_scales_view<3072, 1024>(uw);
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
    wg = load_q8_dequant8<3072, 1024>(gc, gs, r, c0);
    wu = load_q8_dequant8<3072, 1024>(uc, us, r, c0);
    sg0 = vector_fmaf(wg, x00, sg0); sg1 = vector_fmaf(wg, x10, sg1);
    su0 = vector_fmaf(wu, x00, su0); su1 = vector_fmaf(wu, x10, su1);
    wg = load_q8_dequant8<3072, 1024>(gc, gs, r, c1);
    wu = load_q8_dequant8<3072, 1024>(uc, us, r, c1);
    sg0 = vector_fmaf(wg, x01, sg0); sg1 = vector_fmaf(wg, x11, sg1);
    su0 = vector_fmaf(wu, x01, su0); su1 = vector_fmaf(wu, x11, su1);
    wg = load_q8_dequant8<3072, 1024>(gc, gs, r, c2);
    wu = load_q8_dequant8<3072, 1024>(uc, us, r, c2);
    sg0 = vector_fmaf(wg, x02, sg0); sg1 = vector_fmaf(wg, x12, sg1);
    su0 = vector_fmaf(wu, x02, su0); su1 = vector_fmaf(wu, x12, su1);
    wg = load_q8_dequant8<3072, 1024>(gc, gs, r, c3);
    wu = load_q8_dequant8<3072, 1024>(uc, us, r, c3);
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
  loom::symbol("qwen_tts_lin_q8_pred_gateup_swiglu_m2")]]
void qwen_tts_lin_q8_pred_gateup_swiglu_m2(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output) {
  loom::template_apply<qwen_tts_lin_q8_pred_gateup_swiglu_m2_impl>(
      input, gw, uw, output);
}
#endif


// --- Prefill Q8 f16 WMMA command kernels (wave32 gfx11, dynamic tokens) --

using Q8Half16 = std::float16_t __attribute__((ext_vector_type(16)));
using Q8Float16 = float __attribute__((ext_vector_type(16)));

template <loom::type::size_type RowsN, int Epilogue>
[[loom::inline]] void wmma_q8_publish_tile(
    Index tokens, Index tok_target, Index row_base, Index origin,
    loom::type::buffer<const BFloat> aux,
    loom::type::view<loom::type::shape<16, 16>, float> scratch,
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
      float acc = loom::view::load(scratch, tr, tc);
      float aval = (Epilogue == 2)
                       ? static_cast<float>(loom::view::load(av, global_row, global_col))
                       : 0.0f;
      loom::view::store(linear_epilogue<false, Epilogue>(acc, 0.0f, aval),
                        ov, global_row, global_col);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int NTiles, int MTiles>
[[loom::inline]] void wmma_q8_prefill_wave32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kBM = static_cast<long long>(MTiles) * 16;
  constexpr long long kBN = static_cast<long long>(NTiles) * 16;
  static_assert(kRowsV % kBN == 0, "RowsN must be divisible by NTiles*16");
  static_assert(kColsV % 32 == 0, "ColsN must be divisible by 32");
  static_assert(NTiles == 1 || NTiles == 2, "NTiles must be 1 or 2");
  static_assert(MTiles == 2 || MTiles == 4, "MTiles must be 2 or 4");

  loom::assume(loom::predicate::range(tokens, 16, kMaxPromptTokens));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto wc = q8_codes_view<RowsN, ColsN>(weight);
  auto ws = q8_scales_view<RowsN, ColsN>(weight);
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
    // M-fastest traversal: concurrent WGs share B weight rows in L2/MALL.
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
      loom::assume(loom::predicate::range(kc, 0, kColsV - 16));

      // Stage dequantized Q8 weight tile [NTiles*16, 32] in f16 (int8 -> f16 exact mul).
      [[loom::unroll]] for (int n = 0; n < NTiles; ++n) {
        Index wr = row_base + Index{n * 16} + r_loc;
        loom::assume(loom::predicate::range(wr, 0, kRowsV - 1));
        Int8x16 q = loom::vector::load<Int8x16>(wc, loom::type::indices{wr, kc});
        Half sc = loom::view::load(ws, wr, k_blk);
        Q8Half16 sv = sc;
        Q8Half16 bh = loom::convert<Q8Half16>(q) * sv;
        loom::vector::store(bh, b_lds_st, loom::type::indices{Index{n * 16} + r_loc, kh});
      }

      // Stage converted activation tile [MTiles*16, 32] in f16.
      {
        Index ar0 = orig0 + r_loc;
        loom::assume(loom::predicate::range(ar0, 0, kMaxPromptTokens - 1));
        Q8Half16 ah0 = loom::convert<Q8Half16>(loom::convert<Q8Float16>(
            loom::vector::load<BFloat16>(iv, loom::type::indices{ar0, kc})));
        loom::vector::store(ah0, a_lds_st, loom::type::indices{r_loc, kh});
        Index ar1 = orig1 + r_loc;
        loom::assume(loom::predicate::range(ar1, 0, kMaxPromptTokens - 1));
        Q8Half16 ah1 = loom::convert<Q8Half16>(loom::convert<Q8Float16>(
            loom::vector::load<BFloat16>(iv, loom::type::indices{ar1, kc})));
        loom::vector::store(ah1, a_lds_st, loom::type::indices{Index{16} + r_loc, kh});
        if constexpr (MTiles == 4) {
          Index ar2 = orig2 + r_loc;
          loom::assume(loom::predicate::range(ar2, 0, kMaxPromptTokens - 1));
          Q8Half16 ah2 = loom::convert<Q8Half16>(loom::convert<Q8Float16>(
              loom::vector::load<BFloat16>(iv, loom::type::indices{ar2, kc})));
          loom::vector::store(ah2, a_lds_st, loom::type::indices{Index{32} + r_loc, kh});
          Index ar3 = orig3 + r_loc;
          loom::assume(loom::predicate::range(ar3, 0, kMaxPromptTokens - 1));
          Q8Half16 ah3 = loom::convert<Q8Half16>(loom::convert<Q8Float16>(
              loom::vector::load<BFloat16>(iv, loom::type::indices{ar3, kc})));
          loom::vector::store(ah3, a_lds_st, loom::type::indices{Index{48} + r_loc, kh});
        }
      }

      lds_wave_fence();

      // 2 K-substeps (16 each) x NTiles x MTiles WMMA.
      [[loom::unroll]] for (int kk = 0; kk < 2; ++kk) {
        Index k_sub = Index{kk * 16};
        auto rhs0 = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q8Half16>(
            b_lds, loom::type::indices{k_sub, Index{0}}, shape16);
        auto lhs0 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
            a_lds, loom::type::indices{Index{0}, k_sub}, shape16);
        auto lhs1 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
            a_lds, loom::type::indices{Index{16}, k_sub}, shape16);
        acc00 = loom::vector::mma(lhs0, rhs0, acc00);
        acc10 = loom::vector::mma(lhs1, rhs0, acc10);
        if constexpr (NTiles == 2) {
          auto rhs1 = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q8Half16>(
              b_lds, loom::type::indices{k_sub, Index{16}}, shape16);
          acc01 = loom::vector::mma(lhs0, rhs1, acc01);
          acc11 = loom::vector::mma(lhs1, rhs1, acc11);
          if constexpr (MTiles == 4) {
            auto lhs2 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
                a_lds, loom::type::indices{Index{32}, k_sub}, shape16);
            auto lhs3 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
                a_lds, loom::type::indices{Index{48}, k_sub}, shape16);
            acc20 = loom::vector::mma(lhs2, rhs0, acc20);
            acc30 = loom::vector::mma(lhs3, rhs0, acc30);
            acc21 = loom::vector::mma(lhs2, rhs1, acc21);
            acc31 = loom::vector::mma(lhs3, rhs1, acc31);
          }
        } else if constexpr (MTiles == 4) {
          auto lhs2 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
              a_lds, loom::type::indices{Index{32}, k_sub}, shape16);
          auto lhs3 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
              a_lds, loom::type::indices{Index{48}, k_sub}, shape16);
          acc20 = loom::vector::mma(lhs2, rhs0, acc20);
          acc30 = loom::vector::mma(lhs3, rhs0, acc30);
        }
      }

      lds_wave_fence();
    }

    // Store tiles with race-free row guards for clamped tail tiles.
#define TTS_Q8_PUB(ACC, TOK_T, ROW_OFF, ORIG)                                  \
  do {                                                                         \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(       \
        ACC, c_lds, loom::type::indices{Index{0}, Index{0}}, shape16);         \
    lds_wave_fence();                                                          \
    wmma_q8_publish_tile<RowsN, Epilogue>(                                     \
        tokens, TOK_T, row_base + ROW_OFF, ORIG, aux, c_lds, ov, lane);        \
    lds_wave_fence();                                                          \
  } while (0)
    TTS_Q8_PUB(acc00, tok_base, Index{0}, orig0);
    if (tok_base + Index{16} < tokens)
      TTS_Q8_PUB(acc10, tok_base + Index{16}, Index{0}, orig1);
    if constexpr (MTiles == 4) {
      if (tok_base + Index{32} < tokens)
        TTS_Q8_PUB(acc20, tok_base + Index{32}, Index{0}, orig2);
      if (tok_base + Index{48} < tokens)
        TTS_Q8_PUB(acc30, tok_base + Index{48}, Index{0}, orig3);
    }
    if constexpr (NTiles == 2) {
      TTS_Q8_PUB(acc01, tok_base, Index{16}, orig0);
      if (tok_base + Index{16} < tokens)
        TTS_Q8_PUB(acc11, tok_base + Index{16}, Index{16}, orig1);
      if constexpr (MTiles == 4) {
        if (tok_base + Index{32} < tokens)
          TTS_Q8_PUB(acc21, tok_base + Index{32}, Index{16}, orig2);
        if (tok_base + Index{48} < tokens)
          TTS_Q8_PUB(acc31, tok_base + Index{48}, Index{16}, orig3);
      }
    }
#undef TTS_Q8_PUB
    (void)acc21;
    (void)acc31;
    (void)acc01;
    (void)acc11;
    (void)acc20;
    (void)acc30;
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int NTiles>
[[loom::inline]] void wmma_q8_prefill_dispatch(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  if (tokens < Index{16}) {
    linear_q8_body<RowsN, ColsN, false, Epilogue>(input, weight, aux, aux,
                                                  output, tokens);
  } else {
    wmma_q8_prefill_wave32_body<RowsN, ColsN, Epilogue, NTiles, 4>(
        input, weight, aux, output, tokens);
  }
}

template <loom::type::size_type RowsN, int NTiles>
static loom::kernel::configuration config_q8_prefill() {
  unsigned wg = loom::target::subgroup::size();
  constexpr unsigned kNTiles = static_cast<unsigned>(RowsN / (NTiles * 16));
  constexpr unsigned kGroups = (kNTiles * 3u > 512u) ? 512u : (kNTiles * 3u);
  return {{kGroups, 1u, 1u}, {wg, 1u, 1u}};
}

#define TTS_Q8_PREFILL_KERNEL(sym, RowsN, ColsN, Epilogue, NTiles)             \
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
    linear_q8_body<RowsN, ColsN, false, Epilogue>(input, weight, aux, aux,     \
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
    wmma_q8_prefill_dispatch<RowsN, ColsN, Epilogue, NTiles>(                  \
        input, weight, aux, output, tokens);                                   \
  }                                                                            \
  [[loom::kernel(config_q8_prefill<RowsN, NTiles>), loom::symbol(#sym)]]       \
  void sym(loom::type::buffer<unsigned char> work,                             \
           loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> weight,                     \
           loom::type::buffer<const BFloat> aux,                               \
           loom::type::buffer<BFloat> output, int token_arg) {                 \
    loom::template_apply<sym##_impl>(work, input, weight, aux, output,         \
                                     token_arg);                               \
  }

#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_q, 2048, 2048, 0, 2)
#endif
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_kv, 1024, 2048, 0, 1)
#endif
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_o, 2048, 2048, 2, 2)
#endif
#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_down, 2048, 6144, 2, 2)
#endif
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_pq, 2048, 1024, 0, 2)
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_pkv, 1024, 1024, 0, 1)
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_po, 1024, 2048, 2, 1)
TTS_Q8_PREFILL_KERNEL(qwen_tts_lin_q8_pdown, 1024, 3072, 2, 1)

// --- Fused Gate+Up+SwiGLU Q8 f16 WMMA prefill (1 launch instead of 3!) ---
// Stages normed input A [64, 32] ONCE in LDS and computes 16 gate rows +
// 16 up rows together using the exact same 8 Float8 accumulators & 7 KB LDS.

template <loom::type::size_type RowsN>
[[loom::inline]] void wmma_q8_gateup_publish_tile(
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

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_q8_gateup_swiglu_prefill_fb_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output, Index tokens) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsVecMax = kColsV - 8;
  loom::assume(loom::predicate::range(tokens, 1, kMaxPromptTokens));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto gc = q8_codes_view<RowsN, ColsN>(gw);
  auto gs = q8_scales_view<RowsN, ColsN>(gw);
  auto uc = q8_codes_view<RowsN, ColsN>(uw);
  auto us = q8_scales_view<RowsN, ColsN>(uw);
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
    Index t = idx / Index{kRowsV};
    Index r = idx % Index{kRowsV};
    loom::assume(loom::predicate::range(t, 0, kMaxPromptTokens - 1));
    loom::assume(loom::predicate::range(r, 0, kRowsV - 1));
    Float8 sg = zero, su = zero;
    for (Index c = lane * Index{8}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsVecMax));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{t, c}));
      sg = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(gc, gs, r, c), xf, sg);
      su = vector_fmaf(load_q8_dequant8<RowsN, ColsN>(uc, us, r, c), xf, su);
    }
    float rg = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(sg, 0.0f));
    float ru = loom::kernel::workgroup::reduce::addf(loom::vector::reduce::addf(su, 0.0f));
    if (lane == Index{0}) {
      loom::view::store(swiglu_pair_epilogue(rg, ru), ov, t, r);
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void wmma_q8_gateup_swiglu_prefill_w32_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const unsigned char> gw,
    loom::type::buffer<const unsigned char> uw,
    loom::type::buffer<BFloat> output, Index tokens) {
  if (tokens < Index{16}) {
    linear_q8_gateup_swiglu_prefill_fb_body<RowsN, ColsN>(input, gw, uw, output, tokens);
    return;
  }
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kLdsPitch = 40;
  static_assert(kRowsV % 16 == 0, "RowsN must be divisible by 16");
  static_assert(kColsV % 32 == 0, "ColsN must be divisible by 32");

  loom::assume(loom::predicate::range(tokens, 16, kMaxPromptTokens));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto gc = q8_codes_view<RowsN, ColsN>(gw);
  auto gs = q8_scales_view<RowsN, ColsN>(gw);
  auto uc = q8_codes_view<RowsN, ColsN>(uw);
  auto us = q8_scales_view<RowsN, ColsN>(uw);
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
    // M-fastest: concurrent WGs share gate/up weight rows in L2/MALL.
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
      loom::assume(loom::predicate::range(kc, 0, kColsV - 16));

      Index wr = row_base + r_loc;
      loom::assume(loom::predicate::range(wr, 0, kRowsV - 1));
      Half scg = loom::view::load(gs, wr, k_blk);
      Q8Half16 svg = scg;
      Q8Half16 bhg = loom::convert<Q8Half16>(
          loom::vector::load<Int8x16>(gc, loom::type::indices{wr, kc})) * svg;
      loom::vector::store(bhg, b_lds_st, loom::type::indices{r_loc, kh});
      Half scu = loom::view::load(us, wr, k_blk);
      Q8Half16 svu = scu;
      Q8Half16 bhu = loom::convert<Q8Half16>(
          loom::vector::load<Int8x16>(uc, loom::type::indices{wr, kc})) * svu;
      loom::vector::store(bhu, b_lds_st, loom::type::indices{Index{16} + r_loc, kh});

      // Stage normed A [64, 32] ONCE for both gate and up!
      Index ar0 = orig0 + r_loc;
      Index ar1 = orig1 + r_loc;
      Index ar2 = orig2 + r_loc;
      Index ar3 = orig3 + r_loc;
      loom::assume(loom::predicate::range(ar0, 0, kMaxPromptTokens - 1));
      loom::assume(loom::predicate::range(ar1, 0, kMaxPromptTokens - 1));
      loom::assume(loom::predicate::range(ar2, 0, kMaxPromptTokens - 1));
      loom::assume(loom::predicate::range(ar3, 0, kMaxPromptTokens - 1));
      loom::vector::store(loom::convert<Q8Half16>(loom::convert<Q8Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar0, kc}))),
          a_lds_st, loom::type::indices{r_loc, kh});
      loom::vector::store(loom::convert<Q8Half16>(loom::convert<Q8Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar1, kc}))),
          a_lds_st, loom::type::indices{Index{16} + r_loc, kh});
      loom::vector::store(loom::convert<Q8Half16>(loom::convert<Q8Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar2, kc}))),
          a_lds_st, loom::type::indices{Index{32} + r_loc, kh});
      loom::vector::store(loom::convert<Q8Half16>(loom::convert<Q8Float16>(
          loom::vector::load<BFloat16>(iv, loom::type::indices{ar3, kc}))),
          a_lds_st, loom::type::indices{Index{48} + r_loc, kh});

      lds_wave_fence();

      [[loom::unroll]] for (int kk = 0; kk < 2; ++kk) {
        Index k_sub = Index{kk * 16};
        auto rhsg = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q8Half16>(
            b_lds, loom::type::indices{k_sub, Index{0}}, shape16);
        auto rhsu = loom::vector::fragment::load<loom::vector::fragment::role::rhs, Q8Half16>(
            b_lds, loom::type::indices{k_sub, Index{16}}, shape16);
        auto lhs0 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
            a_lds, loom::type::indices{Index{0}, k_sub}, shape16);
        auto lhs1 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
            a_lds, loom::type::indices{Index{16}, k_sub}, shape16);
        auto lhs2 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
            a_lds, loom::type::indices{Index{32}, k_sub}, shape16);
        auto lhs3 = loom::vector::fragment::load<loom::vector::fragment::role::lhs, Q8Half16>(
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

#define TTS_Q8_GU_PUB(GA, UA, TOK_T, ORIG)                                     \
  do {                                                                         \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(       \
        GA, c_lds, loom::type::indices{Index{0}, Index{0}}, shape16);          \
    loom::vector::fragment::store<loom::vector::fragment::role::result>(       \
        UA, cu_lds, loom::type::indices{Index{0}, Index{0}}, shape16);         \
    lds_wave_fence();                                                          \
    wmma_q8_gateup_publish_tile<RowsN>(                                        \
        tokens, TOK_T, row_base, ORIG, c_lds, cu_lds, ov, lane);               \
    lds_wave_fence();                                                          \
  } while (0)
    TTS_Q8_GU_PUB(g0, u0, tok_base, orig0);
    if (tok_base + Index{16} < tokens)
      TTS_Q8_GU_PUB(g1, u1, tok_base + Index{16}, orig1);
    if (tok_base + Index{32} < tokens)
      TTS_Q8_GU_PUB(g2, u2, tok_base + Index{32}, orig2);
    if (tok_base + Index{48} < tokens)
      TTS_Q8_GU_PUB(g3, u3, tok_base + Index{48}, orig3);
#undef TTS_Q8_GU_PUB
  }
}

#define TTS_Q8_GATEUP_PREFILL_KERNEL(sym, RowsN, ColsN)                        \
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
    linear_q8_gateup_swiglu_prefill_fb_body<RowsN, ColsN>(                     \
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
    wmma_q8_gateup_swiglu_prefill_w32_body<RowsN, ColsN>(                      \
        input, gw, uw, output, tokens);                                        \
  }                                                                            \
  [[loom::kernel(config_q8_prefill<RowsN, 1>), loom::symbol(#sym)]]            \
  void sym(loom::type::buffer<unsigned char> work,                             \
           loom::type::buffer<const BFloat> input,                             \
           loom::type::buffer<const unsigned char> gw,                         \
           loom::type::buffer<const unsigned char> uw,                         \
           loom::type::buffer<BFloat> output, int token_arg) {                 \
    loom::template_apply<sym##_impl>(work, input, gw, uw, output, token_arg);  \
  }

#ifndef QWEN_TTS_OMIT_Q8_TALKER
TTS_Q8_GATEUP_PREFILL_KERNEL(qwen_tts_lin_q8_gateup_swiglu, 6144, 2048)
#endif
TTS_Q8_GATEUP_PREFILL_KERNEL(qwen_tts_lin_q8_pgateup_swiglu, 3072, 1024)

#endif  // QWEN3_TTS_LOOM_Q8_CXX_
