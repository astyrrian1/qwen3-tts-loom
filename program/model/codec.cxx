// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS-12Hz speech tokenizer decoder (F32 checkpoint precision):
// residual-vector-quantizer decode, sliding-window transformer, causal
// ConvNeXt upsampling, SnakeBeta residual decoder stack, and PCM readout.

#include "model_math.h"

static loom::kernel::configuration config_tts_codec() {
  QWEN_TTS_LAUNCH_1024();
}

template <typename WeightT, typename ViewT>
[[loom::inline]] Float4 codec_load_w4(ViewT wv, Index row, Index col) {
  if constexpr (sizeof(WeightT) == 2) {
    Half4 wh = loom::vector::load<Half4>(wv, loom::type::indices{row, col});
    return {static_cast<float>(wh[0]), static_cast<float>(wh[1]),
            static_cast<float>(wh[2]), static_cast<float>(wh[3])};
  } else {
    return loom::vector::load<Float4>(wv, loom::type::indices{row, col});
  }
}

[[loom::inline]] Index codec_window(loom::type::buffer<unsigned char> work) {
  int w = work_word(work, kWorkDecodeWindow);
  loom::assume(loom::predicate::range(w, 1, kDecodeMaxWindow));
  return loom::index::cast(w);
}

// Compact window used after the pre-transformer: the quantizer, pre-conv and
// pre-transformer still run on the full streaming context window, then the
// upsampled decoder sub-stack runs only on the new frames plus the causal
// receptive-field context (kDecodeCompactContext latent frames).
[[loom::inline]] Index codec_decode_window(
    loom::type::buffer<unsigned char> work) {
  int w = work_word(work, kWorkDecodeWindow);
  int slice = work_word(work, kWorkDecodeSlice);
  loom::assume(loom::predicate::range(w, 1, kDecodeMaxWindow));
  loom::assume(loom::predicate::range(slice, 0, kDecodeMaxWindow - 1));
  int reduced = w - slice;
  loom::assume(loom::predicate::range(reduced, 1, kDecodeCompactMax));
  return loom::index::cast(reduced);
}

// First token of a layer that has to be computed. The PCM of the context frames
// is thrown away, so a layer only needs what later layers look back to: Reach
// tokens before the first new sample. The tiled bodies start at the tile that
// holds this token. What lies before it is left as it was and is never used.
//
// The distances, from the PCM back: seven taps with dilation d look back 6 * d
// tokens, a transposed convolution one input token. kB1Reach to kB4Reach are
// those of the outputs of the four blocks. Within a block, the units with
// dilation 9, 3 and 1 and the upsampling need 0, 54, 72 and 78 tokens more.
inline constexpr int kB4Reach = 6;
inline constexpr int kB3Reach = (kB4Reach + 78 + 2) / 3 + 1;
inline constexpr int kB2Reach = (kB3Reach + 78 + 3) / 4 + 1;
inline constexpr int kB1Reach = (kB2Reach + 78 + 4) / 5 + 1;
inline constexpr int kDec0Reach = (kB1Reach + 78 + 7) / 8 + 1;
inline constexpr int kUp1Reach = kDec0Reach + 6 + 6;
inline constexpr int kUp0Reach = (kUp1Reach + 1) / 2 + 6;

template <int Scale, int Reach>
[[loom::inline]] Index codec_first_token(
    loom::type::buffer<unsigned char> work) {
  int context = work_word(work, kWorkDecodeStart) -
                work_word(work, kWorkDecodeCtxStart) -
                work_word(work, kWorkDecodeSlice);
  int first = context * Scale - Reach;
  return loom::index::cast(first > 0 ? first : 0);
}

[[loom::inline]] float codec_snake_value(float x, float alpha_raw,
                                         float beta_raw) {
  float a = loom::scalar::approximate::expf(alpha_raw);
  float b = loom::scalar::approximate::expf(beta_raw);
  float s = loom::scalar::approximate::sinf(x * a);
  return x + (s * s) / (b + 1.0e-9f);
}

// --- F32 linear projections (tokens = window_frames * Scale) -------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int Scale, bool HasBias, typename WeightT = float>
[[loom::inline]] void f32_linear_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const WeightT> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsMax = kColsV - 4;
  Index tokens = (Scale == 1 ? codec_window(work)
                             : codec_decode_window(work)) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});
  auto bv = loom::buffer::view<RowsN>(bias, {});
  Index token_tiles = (tokens + Index{3}) / Index{4};
  Index total = token_tiles * Index{kRowsV};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{4};
  Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % Index{kRowsV};
    Index tile = task / Index{kRowsV};
    Index t0 = tile * Index{4};
    bool v0 = t0 < tokens;
    bool v1 = t0 + Index{1} < tokens;
    bool v2 = t0 + Index{2} < tokens;
    bool v3 = t0 + Index{3} < tokens;
    Index last = tokens - Index{1};
    Index i0 = loom::index::min(t0, last);
    Index i1 = loom::index::min(t0 + Index{1}, last);
    Index i2 = loom::index::min(t0 + Index{2}, last);
    Index i3 = loom::index::min(t0 + Index{3}, last);
    loom::assume(loom::predicate::range(row, 0, kRowsV - 1));
    Float4 acc0 = zero;
    Float4 acc1 = zero;
    Float4 acc2 = zero;
    Float4 acc3 = zero;
    for (Index c = lane * Index{4}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsMax));
      Float4 w = codec_load_w4<WeightT>(wv, row, c);
      Float4 x0 = loom::vector::load<Float4>(
          iv, loom::type::indices{i0, c});
      Float4 x1 = loom::vector::load<Float4>(
          iv, loom::type::indices{i1, c});
      Float4 x2 = loom::vector::load<Float4>(
          iv, loom::type::indices{i2, c});
      Float4 x3 = loom::vector::load<Float4>(
          iv, loom::type::indices{i3, c});
      acc0 = vector_fmaf(w, x0, acc0);
      acc1 = vector_fmaf(w, x1, acc1);
      acc2 = vector_fmaf(w, x2, acc2);
      acc3 = vector_fmaf(w, x3, acc3);
    }
    float r0 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc0, 0.0f));
    float r1 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc1, 0.0f));
    float r2 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc2, 0.0f));
    float r3 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc3, 0.0f));
    if (lane == Index{0}) {
      float b = HasBias ? loom::view::load(bv, row) : 0.0f;
      if (v0) {
        float y = r0 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0, row);
      }
      if (v1) {
        float y = r1 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0 + Index{1}, row);
      }
      if (v2) {
        float y = r2 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0 + Index{2}, row);
      }
      if (v3) {
        float y = r3 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0 + Index{3}, row);
      }
    }
  }
}

#define TTS_F32_LINEAR_KERNEL(sym, Rows, Cols, Epi, Scale, HasBias)        \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<float> output) {                             \
    f32_linear_body<Rows, Cols, Epi, Scale, HasBias>(                      \
        work, input, weight, bias, output);                                \
  }

// Pre-transformer projection linears (hidden 512, qk dim 1024, ffn 1024).
TTS_F32_LINEAR_KERNEL(tts_codec_in_proj, 512, 1024, 0, 1, true)
TTS_F32_LINEAR_KERNEL(tts_codec_q, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_k, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_v, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_o, 512, 1024, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_gate, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_up, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_down, 512, 1024, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_out_proj, 1024, 512, 0, 1, true)
// ConvNeXt pointwise projections operate at the 4x (2x2) rate.
#ifndef TTS_CODEC_F16
TTS_F32_LINEAR_KERNEL(tts_codec_cn_pw1, 4096, 1024, 1, 4, true)
#endif
TTS_F32_LINEAR_KERNEL(tts_codec_cn_pw2, 1024, 4096, 0, 4, true)
// ConvNeXt kernels at the first 2x upsample rate.
#ifndef TTS_CODEC_F16
TTS_F32_LINEAR_KERNEL(tts_codec_cn2_pw1, 4096, 1024, 1, 2, true)
#endif
TTS_F32_LINEAR_KERNEL(tts_codec_cn2_pw2, 1024, 4096, 0, 2, true)

#ifdef TTS_CODEC_F16
#define TTS_F16W_LINEAR_KERNEL(sym, Rows, Cols, Epi, Scale, HasBias)       \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const Half> weight,                          \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<float> output) {                             \
    f32_linear_body<Rows, Cols, Epi, Scale, HasBias, Half>(                \
        work, input, weight, bias, output);                                \
  }

TTS_F16W_LINEAR_KERNEL(tts_codec_cn_pw1_f16w, 4096, 1024, 1, 4, true)
TTS_F16W_LINEAR_KERNEL(tts_codec_cn2_pw1_f16w, 4096, 1024, 1, 2, true)
#endif
// Quantizer residual projections (codebook dim 256 -> codebook dim 512).
TTS_F32_LINEAR_KERNEL(tts_codec_rvq_first_proj, 512, 256, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_rvq_rest_proj, 512, 256, 0, 1, false)

// Copy the last (window - slice) rows of the pre-transformer output into a
// compact buffer for the reduced-window decoder sub-stack.
[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_slice_rows")]]
void tts_codec_slice_rows(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const float> input,
                          loom::type::buffer<float> output) {
  int window_i = work_word(work, kWorkDecodeWindow);
  int slice_i = work_word(work, kWorkDecodeSlice);
  loom::assume(loom::predicate::range(window_i, 1, kDecodeMaxWindow));
  loom::assume(loom::predicate::range(slice_i, 0, kDecodeMaxWindow - 1));
  loom::assume(loom::predicate::lt(slice_i, window_i));
  Index window = loom::index::cast(window_i);
  Index slice = loom::index::cast(slice_i);
  Index rows = window - slice;
  loom::assume(loom::predicate::range(rows, 1, kDecodeCompactMax));
  constexpr Index kCols = Index{kCodecLatentDim};
  auto iv = loom::buffer::view<loom::type::dynamic, kCodecLatentDim>(
      input, loom::type::indices{window});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecLatentDim>(
      output, loom::type::indices{rows});
  Index total = rows * kCols;
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index row = i / kCols;
    Index col = i - row * kCols;
    loom::assume(loom::predicate::lt(row, rows));
    loom::assume(loom::predicate::range(col, 0, kCodecLatentDim - 1));
    float v = loom::view::load(iv, slice + row, col);
    loom::view::store(v, ov, row, col);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN, int Scale,
          typename WeightT = float>
[[loom::inline]] void f32_linear_resadd_scale_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const WeightT> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> gamma,
    loom::type::buffer<float> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsMax = kColsV - 4;
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});
  auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<RowsN>(bias, {});
  auto gv = loom::buffer::view<RowsN>(gamma, {});
  Index token_tiles = (tokens + Index{3}) / Index{4};
  Index total = token_tiles * Index{kRowsV};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{4};
  Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % Index{kRowsV};
    Index tile = task / Index{kRowsV};
    Index t0 = tile * Index{4};
    bool v0 = t0 < tokens;
    bool v1 = t0 + Index{1} < tokens;
    bool v2 = t0 + Index{2} < tokens;
    bool v3 = t0 + Index{3} < tokens;
    Index last = tokens - Index{1};
    Index i0 = loom::index::min(t0, last);
    Index i1 = loom::index::min(t0 + Index{1}, last);
    Index i2 = loom::index::min(t0 + Index{2}, last);
    Index i3 = loom::index::min(t0 + Index{3}, last);
    loom::assume(loom::predicate::range(row, 0, kRowsV - 1));
    Float4 acc0 = zero;
    Float4 acc1 = zero;
    Float4 acc2 = zero;
    Float4 acc3 = zero;
    for (Index c = lane * Index{4}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsMax));
      Float4 w = codec_load_w4<WeightT>(wv, row, c);
      Float4 x0 = loom::vector::load<Float4>(
          iv, loom::type::indices{i0, c});
      Float4 x1 = loom::vector::load<Float4>(
          iv, loom::type::indices{i1, c});
      Float4 x2 = loom::vector::load<Float4>(
          iv, loom::type::indices{i2, c});
      Float4 x3 = loom::vector::load<Float4>(
          iv, loom::type::indices{i3, c});
      acc0 = vector_fmaf(w, x0, acc0);
      acc1 = vector_fmaf(w, x1, acc1);
      acc2 = vector_fmaf(w, x2, acc2);
      acc3 = vector_fmaf(w, x3, acc3);
    }
    float r0 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc0, 0.0f));
    float r1 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc1, 0.0f));
    float r2 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc2, 0.0f));
    float r3 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc3, 0.0f));
    if (lane == Index{0}) {
      float b = loom::view::load(bv, row);
      float g = loom::view::load(gv, row);
      if (v0) {
        float y = r0 + b;
        loom::view::store(loom::view::load(rv, t0, row) + y * g, ov, t0, row);
      }
      if (v1) {
        float y = r1 + b;
        loom::view::store(loom::view::load(rv, t0 + Index{1}, row) + y * g,
                          ov, t0 + Index{1}, row);
      }
      if (v2) {
        float y = r2 + b;
        loom::view::store(loom::view::load(rv, t0 + Index{2}, row) + y * g,
                          ov, t0 + Index{2}, row);
      }
      if (v3) {
        float y = r3 + b;
        loom::view::store(loom::view::load(rv, t0 + Index{3}, row) + y * g,
                          ov, t0 + Index{3}, row);
      }
    }
  }
}

#define TTS_LINEAR_ADD_KERNEL(sym, Rows, Cols, Scale)                      \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<const float> gamma,                          \
           loom::type::buffer<float> output) {                             \
    f32_linear_resadd_scale_body<Rows, Cols, Scale>(                       \
        work, input, weight, bias, residual, gamma, output);               \
  }

#ifndef TTS_CODEC_F16
TTS_LINEAR_ADD_KERNEL(tts_codec_cn_pw2_add, 1024, 4096, 4)
#endif
#ifndef TTS_CODEC_F16
TTS_LINEAR_ADD_KERNEL(tts_codec_cn2_pw2_add, 1024, 4096, 2)
#endif

#ifdef TTS_CODEC_F16
#define TTS_F16W_LINEAR_ADD_KERNEL(sym, Rows, Cols, Scale)                 \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const Half> weight,                          \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<const float> gamma,                          \
           loom::type::buffer<float> output) {                             \
    f32_linear_resadd_scale_body<Rows, Cols, Scale, Half>(                 \
        work, input, weight, bias, residual, gamma, output);               \
  }

TTS_F16W_LINEAR_ADD_KERNEL(tts_codec_cn_pw2_add_f16w, 1024, 4096, 4)
TTS_F16W_LINEAR_ADD_KERNEL(tts_codec_cn2_pw2_add_f16w, 1024, 4096, 2)
#endif

// --- F32 SwiGLU (codec transformer MLP) ---------------------------------

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_swiglu")]]
void tts_codec_swiglu(loom::type::buffer<unsigned char> work,
                      loom::type::buffer<const float> gate,
                      loom::type::buffer<const float> up,
                      loom::type::buffer<float> output) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  Index total = tokens * Index{kCodecFfn};
  auto gv = loom::buffer::view<loom::type::dynamic>(
      gate, loom::type::indices{total});
  auto uv = loom::buffer::view<loom::type::dynamic>(
      up, loom::type::indices{total});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{total});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    float g = loom::view::load(gv, i);
    float silu = g / (1.0f + loom::scalar::approximate::expf(-g));
    float y = silu * loom::view::load(uv, i);
    loom::view::store(y, ov, i);
  }
}

// --- F32 RMSNorm / LayerNorm / residual-layer-scale ----------------------

template <loom::type::size_type DimN, int Scale>
[[loom::inline]] void f32_rmsnorm_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<float> output) {
  Index tokens = codec_window(work) * Index{Scale};
  constexpr long long kDimV = static_cast<long long>(DimN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, DimN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, DimN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<DimN>(weight, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    float sq = 0.0f;
    for (Index d = lane; d < Index{kDimV}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDimV - 1));
      float x = loom::view::load(iv, token, d);
      sq = sq + x * x;
    }
    float total = loom::kernel::workgroup::reduce::addf(sq);
    float inv = loom::scalar::approximate::rsqrtf(
        total / static_cast<float>(kDimV) + 1.0e-5f);
    for (Index d = lane; d < Index{kDimV}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDimV - 1));
      float x = loom::view::load(iv, token, d);
      float w = loom::view::load(wv, d);
      loom::view::store(x * inv * w, ov, token, d);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_rmsnorm")]]
void tts_codec_rmsnorm(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<const float> input,
                       loom::type::buffer<const float> weight,
                       loom::type::buffer<float> output) {
  f32_rmsnorm_body<512, 1>(work, input, weight, output);
}

template <int Scale>
[[loom::inline]] void f32_layernorm_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, 1024>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, 1024>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<1024>(weight, {});
  auto bv = loom::buffer::view<1024>(bias, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    float sum = 0.0f;
    float sq = 0.0f;
    for (Index d = lane; d < Index{1024}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, 1023));
      float x = loom::view::load(iv, token, d);
      sum = sum + x;
      sq = sq + x * x;
    }
    float total = loom::kernel::workgroup::reduce::addf(sum);
    float total_sq = loom::kernel::workgroup::reduce::addf(sq);
    constexpr float kInv = 1.0f / 1024.0f;
    float mean = total * kInv;
    float var = total_sq * kInv - mean * mean;
    float inv = loom::scalar::approximate::rsqrtf(var + 1.0e-6f);
    for (Index d = lane; d < Index{1024}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, 1023));
      float x = loom::view::load(iv, token, d);
      float w = loom::view::load(wv, d);
      float b = loom::view::load(bv, d);
      loom::view::store((x - mean) * inv * w + b, ov, token, d);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_layernorm")]]
void tts_codec_layernorm(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const float> input,
                         loom::type::buffer<const float> weight,
                         loom::type::buffer<const float> bias,
                         loom::type::buffer<float> output) {
  f32_layernorm_body<4>(work, input, weight, bias, output);
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_cn2_layernorm")]]
void tts_codec_cn2_layernorm(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const float> input,
                             loom::type::buffer<const float> weight,
                             loom::type::buffer<const float> bias,
                             loom::type::buffer<float> output) {
  f32_layernorm_body<2>(work, input, weight, bias, output);
}

[[loom::inline]] void f32_residual_scale_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> branch,
    loom::type::buffer<const float> scale,
    loom::type::buffer<float> output, int scale_factor) {
  Index tokens = codec_window(work) * loom::index::cast(scale_factor);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto rv = loom::buffer::view<loom::type::dynamic, 512>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<loom::type::dynamic, 512>(
      branch, loom::type::indices{tokens});
  auto sv = loom::buffer::view<512>(scale, {});
  auto ov = loom::buffer::view<loom::type::dynamic, 512>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{512};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{512};
    Index d = i - token * Index{512};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(d, 0, 511));
    float y = loom::view::load(rv, token, d) +
              loom::view::load(bv, token, d) * loom::view::load(sv, d);
    loom::view::store(y, ov, token, d);
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_residual_scale")]]
void tts_codec_residual_scale(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const float> residual,
                              loom::type::buffer<const float> branch,
                              loom::type::buffer<const float> scale,
                              loom::type::buffer<float> output) {
  f32_residual_scale_body(work, residual, branch, scale, output, 1);
}

template <int Scale>
[[loom::inline]] void f32_convnext_scale_add_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> branch,
    loom::type::buffer<const float> gamma,
    loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto rv = loom::buffer::view<loom::type::dynamic, 1024>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<loom::type::dynamic, 1024>(
      branch, loom::type::indices{tokens});
  auto gv = loom::buffer::view<1024>(gamma, {});
  auto ov = loom::buffer::view<loom::type::dynamic, 1024>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{1024};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{1024};
    Index d = i - token * Index{1024};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(d, 0, 1023));
    float y = loom::view::load(rv, token, d) +
              loom::view::load(bv, token, d) * loom::view::load(gv, d);
    loom::view::store(y, ov, token, d);
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_convnext_add")]]
void tts_codec_convnext_add(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const float> residual,
                            loom::type::buffer<const float> branch,
                            loom::type::buffer<const float> gamma,
                            loom::type::buffer<float> output) {
  f32_convnext_scale_add_body<4>(work, residual, branch, gamma, output);
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_cn2_add")]]
void tts_codec_cn2_add(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<const float> residual,
                       loom::type::buffer<const float> branch,
                       loom::type::buffer<const float> gamma,
                       loom::type::buffer<float> output) {
  f32_convnext_scale_add_body<2>(work, residual, branch, gamma, output);
}

// --- F32 causal 1D convolutions (channels-last [T, C]) -------------------

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          bool HasBias, int Scale, bool PostSnake>
[[loom::inline]] void f32_conv_tiled_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  constexpr long long kOffMax = (kKV - 1) * kDV;
  constexpr long long kMT = 32;       // output time tokens per tile (4/lane)
  constexpr long long kNT = 4;        // output channels per tile
  constexpr long long kCinTile = 16;  // input channels staged per chunk
  constexpr long long kXStride = kCinTile + 1;
  constexpr long long kXSize = (kMT + kOffMax) * kXStride;
  constexpr long long kWStride = kCinTile * kKV + 1;
  constexpr long long kWSize = kNT * kWStride;
  Index tokens = (Scale == 1 ? codec_window(work)
                             : codec_decode_window(work)) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wvg = loom::buffer::view<CoutN, CinN, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto av = loom::buffer::view<CoutN>(alpha, {});
  auto betav = loom::buffer::view<CoutN>(beta, {});
  auto* x_storage = loom::buffer::alloca<float,
                                          loom::memory_space::workgroup, 16>(
      Index{kXSize});
  auto x_lds = loom::buffer::view<kXSize>(x_storage, {});
  auto* w_storage = loom::buffer::alloca<float,
                                          loom::memory_space::workgroup, 16>(
      Index{kWSize});
  auto w_lds = loom::buffer::view<kWSize>(w_storage, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index n_tiles = (tokens + Index{kMT - 1}) / Index{kMT};
  Index c_tiles = (Index{kCoutV} + Index{kNT - 1}) / Index{kNT};
  Index total_tiles = n_tiles * c_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane_t = lane / Index{kNT};
  Index local_co = lane % Index{kNT};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total_tiles; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total_tiles));
    Index c_tile = task % c_tiles;
    Index t_tile = task / c_tiles;
    Index base_t = t_tile * Index{kMT};
    Index base_co = c_tile * Index{kNT};
    Index co = base_co + local_co;
    bool valid_co = co < Index{kCoutV};
    float acc0 = 0.0f;
    if (valid_co && HasBias) {
      acc0 = loom::view::load(bv, co);
    }
    float acc1 = acc0;
    float acc2 = acc0;
    float acc3 = acc0;
    for (Index ci0 = Index{0}; ci0 < Index{kCinV};
         ci0 = ci0 + Index{kCinTile}) {
      for (Index idx = lane; idx < Index{kNT * kCinTile * kKV};
           idx = idx + lanes) {
        loom::assume(loom::predicate::lt(idx, kNT * kCinTile * kKV));
        Index co_l = idx / Index{kCinTile * kKV};
        Index rem = idx - co_l * Index{kCinTile * kKV};
        Index ci_l = rem / Index{kKV};
        Index kk = rem - ci_l * Index{kKV};
        Index cg = base_co + co_l;
        Index cgin = ci0 + ci_l;
        float wv = 0.0f;
        if (cg < Index{kCoutV} && cgin < Index{kCinV}) {
          wv = loom::view::load(wvg, cg, cgin, kk);
        }
        loom::view::store(
            wv, w_lds,
            co_l * Index{kWStride} + ci_l * Index{kKV} + kk);
      }
      for (Index idx = lane; idx < Index{(kMT + kOffMax) * kCinTile};
           idx = idx + lanes) {
        loom::assume(loom::predicate::lt(
            idx, (kMT + kOffMax) * kCinTile));
        Index r = idx / Index{kCinTile};
        Index ci_l = idx - r * Index{kCinTile};
        Index cgin = ci0 + ci_l;
        float xv = 0.0f;
        Index shifted = base_t + r;
        if (shifted >= Index{kOffMax} && cgin < Index{kCinV}) {
          Index src_t = shifted - Index{kOffMax};
          if (src_t < tokens) {
            xv = loom::view::load(iv, src_t, cgin);
          }
        }
        loom::view::store(xv, x_lds,
                          r * Index{kXStride} + ci_l);
      }
      loom::kernel::workgroup::barrier();
      if (valid_co) {
        if (base_t >= Index{kOffMax}) {
          for (Index ci_l = Index{0}; ci_l < Index{kCinTile};
               ci_l = ci_l + Index{1}) {
            for (Index kk = Index{0}; kk < Index{kKV};
                 kk = kk + Index{1}) {
              Index off = (Index{kKV - 1} - kk) * Index{kDV};
              Index row0 = lane_t + Index{kOffMax} - off;
              float w = loom::view::load(
                  w_lds,
                  local_co * Index{kWStride} + ci_l * Index{kKV} + kk);
              float x0 = loom::view::load(
                  x_lds, row0 * Index{kXStride} + ci_l);
              acc0 = acc0 + x0 * w;
              float x1 = loom::view::load(
                  x_lds, (row0 + Index{8}) * Index{kXStride} + ci_l);
              acc1 = acc1 + x1 * w;
              float x2 = loom::view::load(
                  x_lds, (row0 + Index{16}) * Index{kXStride} + ci_l);
              acc2 = acc2 + x2 * w;
              float x3 = loom::view::load(
                  x_lds, (row0 + Index{24}) * Index{kXStride} + ci_l);
              acc3 = acc3 + x3 * w;
            }
          }
        } else {
          Index t0 = base_t + lane_t;
          Index t1 = t0 + Index{8};
          Index t2 = t0 + Index{16};
          Index t3 = t0 + Index{24};
          for (Index ci_l = Index{0}; ci_l < Index{kCinTile};
               ci_l = ci_l + Index{1}) {
            for (Index kk = Index{0}; kk < Index{kKV};
                 kk = kk + Index{1}) {
              Index off = (Index{kKV - 1} - kk) * Index{kDV};
              Index row0 = lane_t + Index{kOffMax} - off;
              float w = loom::view::load(
                  w_lds,
                  local_co * Index{kWStride} + ci_l * Index{kKV} + kk);
              if (t0 >= off) {
                float x0 = loom::view::load(
                    x_lds, row0 * Index{kXStride} + ci_l);
                acc0 = acc0 + x0 * w;
              }
              if (t1 >= off) {
                float x1 = loom::view::load(
                    x_lds, (row0 + Index{8}) * Index{kXStride} + ci_l);
                acc1 = acc1 + x1 * w;
              }
              if (t2 >= off) {
                float x2 = loom::view::load(
                    x_lds, (row0 + Index{16}) * Index{kXStride} + ci_l);
                acc2 = acc2 + x2 * w;
              }
              if (t3 >= off) {
                float x3 = loom::view::load(
                    x_lds, (row0 + Index{24}) * Index{kXStride} + ci_l);
                acc3 = acc3 + x3 * w;
              }
            }
          }
        }
      }
      loom::kernel::workgroup::barrier();
    }
    if (valid_co) {
      float a = 0.0f;
      float b = 0.0f;
      if constexpr (PostSnake) {
        a = loom::view::load(av, co);
        b = loom::view::load(betav, co);
      }
      Index t0 = base_t + lane_t;
      if (t0 < tokens) {
        float y = acc0;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t0, co);
      }
      Index t1 = t0 + Index{8};
      if (t1 < tokens) {
        float y = acc1;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t1, co);
      }
      Index t2 = t0 + Index{16};
      if (t2 < tokens) {
        float y = acc2;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t2, co);
      }
      Index t3 = t0 + Index{24};
      if (t3 < tokens) {
        float y = acc3;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t3, co);
      }
    }
  }
}

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          loom::type::size_type GroupsN, bool HasBias, int Scale>
[[loom::inline]] void f32_conv_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  constexpr long long kGV = static_cast<long long>(GroupsN);
  constexpr long long kCinLocal = kCinV / kGV;
  constexpr long long kPad = (kKV - 1) * kDV;
  Index tokens = (Scale == 1 ? codec_window(work)
                             : codec_decode_window(work)) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, kCinLocal, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  if (GroupsN == 1 && lanes == Index{32}) {
    f32_conv_tiled_body<CinN, CoutN, KernelN, DilationN, HasBias, Scale,
                        false>(work, input, weight, bias, bias, bias, output);
  } else {
    Index blocks = (tokens + lanes - Index{1}) / lanes;
    Index total = blocks * Index{kCoutV};
    Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total; task = task + task_stride) {
      loom::assume(loom::predicate::lt(task, total));
      Index co = task % Index{kCoutV};
      Index block = task / Index{kCoutV};
      loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
      loom::assume(loom::predicate::lt(block, blocks));
      Index t = block * lanes + lane;
      if (t < tokens) {
        loom::assume(loom::predicate::lt(t, tokens));
        Index group = co / Index{kCoutV / kGV};
        float acc = HasBias ? loom::view::load(bv, co) : 0.0f;
        for (Index cl = Index{0}; cl < Index{kCinLocal}; cl = cl + Index{1}) {
          Index ci = group * Index{kCinLocal} + cl;
          loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
          for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
            Index off = (Index{kKV} - Index{1} - kk) * Index{kDV};
            Index src_t = t - off;
            if (t >= off && src_t < tokens) {
              loom::assume(loom::predicate::range(
                  src_t, 0, kDecodeMaxWindow * 1920 - 1));
              float x = loom::view::load(iv, src_t, ci);
              float w = loom::view::load(wv, co, cl, kk);
              acc = acc + x * w;
            }
          }
        }
        loom::view::store(acc, ov, t, co);
      }
    }
  }
}

#define TTS_CONV_KERNEL(sym, Cin, Cout, K, Dil, Groups, HasBias, Scale)    \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<float> output) {                             \
    f32_conv_body<Cin, Cout, K, Dil, Groups, HasBias, Scale>(              \
        work, input, weight, bias, output);                                \
  }

// Pre-conv 512 -> 1024, k3 (scale 1).
TTS_CONV_KERNEL(tts_codec_pre_conv, 512, 1024, 3, 1, 1, true, 1)
// ConvNeXt depthwise k7 at scale 2 and 4.
TTS_CONV_KERNEL(tts_codec_cn2_dw, 1024, 1024, 7, 1, 1024, true, 2)
TTS_CONV_KERNEL(tts_codec_cn_dw, 1024, 1024, 7, 1, 1024, true, 4)
// Pointwise conv2 kernels for the residual units.
TTS_CONV_KERNEL(tts_codec_b1_r_c2, 768, 768, 1, 1, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b2_r_c2, 384, 384, 1, 1, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b3_r_c2, 192, 192, 1, 1, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b4_r_c2, 96, 96, 1, 1, 1, true, 1920)

// --- Fused conv epilogues (SnakeBeta / residual add) ---------------------

static loom::kernel::configuration config_tts_codec_wg128() {
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

// Load-time weight packer for causal k=7 decoder convolutions:
// [Cout, Cin, K] F32 -> [K, Cout, Cin] F32 with identical byte length so the
// 4-wave tiled GEMM performs coalesced Float4 loads along Cin.
template <loom::type::size_type CoutN, loom::type::size_type CinN,
          loom::type::size_type KernelN>
[[loom::inline]] void pack_conv7_f32_body(
    loom::type::buffer<const float> src, loom::type::buffer<float> dst) {
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  auto sv = loom::buffer::view<CoutN, CinN, KernelN>(src, {});
  auto dv = loom::buffer::view<KernelN, CoutN, CinN>(dst, {});
  Index total = Index{kKV * kCoutV * kCinV};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    // No %, for the reason given in pack_transconv_f32_body.
    Index rem = idx / Index{kCinV};
    Index ci = idx - rem * Index{kCinV};
    Index kk = rem / Index{kCoutV};
    Index co = rem - kk * Index{kCoutV};
    loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(kk, 0, kKV - 1));
    float v = loom::view::load(sv, co, ci, kk);
    loom::view::store(v, dv, kk, co, ci);
  }
}

#define TTS_DEFINE_PACK_CONV7_KERNEL(NAME, COUT, CIN, K)                      \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#NAME)]]               \
  void NAME(loom::type::buffer<float> output,                                 \
            loom::type::buffer<const float> input) {                          \
    pack_conv7_f32_body<COUT, CIN, K>(input, output);                         \
  }

#ifndef TTS_CODEC_F16
TTS_DEFINE_PACK_CONV7_KERNEL(qwen_tts_pack_c7_kernel_1536x1024x7, 1536, 1024, 7)
TTS_DEFINE_PACK_CONV7_KERNEL(qwen_tts_pack_c7_kernel_768x768x7, 768, 768, 7)
TTS_DEFINE_PACK_CONV7_KERNEL(qwen_tts_pack_c7_kernel_384x384x7, 384, 384, 7)
TTS_DEFINE_PACK_CONV7_KERNEL(qwen_tts_pack_c7_kernel_192x192x7, 192, 192, 7)
TTS_DEFINE_PACK_CONV7_KERNEL(qwen_tts_pack_c7_kernel_96x96x7, 96, 96, 7)
#endif

#ifdef TTS_CODEC_F16
template <loom::type::size_type CoutN, loom::type::size_type CinN,
          loom::type::size_type KernelN>
[[loom::inline]] void pack_conv7_f16_body(
    loom::type::buffer<const float> src, loom::type::buffer<Half> dst) {
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  auto sv = loom::buffer::view<CoutN, CinN, KernelN>(src, {});
  auto dv = loom::buffer::view<KernelN, CoutN, CinN>(dst, {});
  Index total = Index{kKV * kCoutV * kCinV};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    // No %, for the reason given in pack_transconv_f32_body.
    Index rem = idx / Index{kCinV};
    Index ci = idx - rem * Index{kCinV};
    Index kk = rem / Index{kCoutV};
    Index co = rem - kk * Index{kCoutV};
    loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(kk, 0, kKV - 1));
    float v = loom::view::load(sv, co, ci, kk);
    loom::view::store(static_cast<Half>(v), dv, kk, co, ci);
  }
}

#define TTS_DEFINE_PACK_CONV7_F16_KERNEL(NAME, COUT, CIN, K)                  \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#NAME)]]               \
  void NAME(loom::type::buffer<Half> output,                                  \
            loom::type::buffer<const float> input) {                          \
    pack_conv7_f16_body<COUT, CIN, K>(input, output);                         \
  }

TTS_DEFINE_PACK_CONV7_F16_KERNEL(qwen_tts_pack_c7_f16_kernel_1536x1024x7, 1536, 1024, 7)
TTS_DEFINE_PACK_CONV7_F16_KERNEL(qwen_tts_pack_c7_f16_kernel_768x768x7, 768, 768, 7)
TTS_DEFINE_PACK_CONV7_F16_KERNEL(qwen_tts_pack_c7_f16_kernel_384x384x7, 384, 384, 7)
TTS_DEFINE_PACK_CONV7_F16_KERNEL(qwen_tts_pack_c7_f16_kernel_192x192x7, 192, 192, 7)
TTS_DEFINE_PACK_CONV7_F16_KERNEL(qwen_tts_pack_c7_f16_kernel_96x96x7, 96, 96, 7)

template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void pack_linear_f16_body(
    loom::type::buffer<const float> src, loom::type::buffer<Half> dst) {
  constexpr long long kTotal = static_cast<long long>(RowsN) * static_cast<long long>(ColsN);
  auto sv = loom::buffer::view<kTotal>(src, {});
  auto dv = loom::buffer::view<kTotal>(dst, {});
  Index total = Index{kTotal};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    float v = loom::view::load(sv, idx);
    loom::view::store(static_cast<Half>(v), dv, idx);
  }
}

#define TTS_DEFINE_PACK_LINEAR_F16_KERNEL(NAME, ROWS, COLS)                   \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#NAME)]]               \
  void NAME(loom::type::buffer<Half> output,                                  \
            loom::type::buffer<const float> input) {                          \
    pack_linear_f16_body<ROWS, COLS>(input, output);                          \
  }

TTS_DEFINE_PACK_LINEAR_F16_KERNEL(qwen_tts_pack_f16_kernel_4096x1024, 4096, 1024)
TTS_DEFINE_PACK_LINEAR_F16_KERNEL(qwen_tts_pack_f16_kernel_1024x4096, 1024, 4096)
#endif

[[loom::inline]] float codec_snake_hoisted(float x, float a_exp, float inv_b) {
  float s = loom::scalar::approximate::sinf(x * a_exp);
  return x + (s * s) * inv_b;
}

// Portable fallback for packed [K, Cout, Cin] dilated causal conv + SnakeBeta.
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          typename WeightT = float>
[[loom::inline]] void f32_conv7_snake_fallback_body(
    Index tokens,
    Index first,
    loom::type::buffer<const float> input,
    loom::type::buffer<const WeightT> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  loom::assume(loom::predicate::range(first, 0, kDecodeMaxWindow * 1920));
  if (first >= tokens) return;
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<KernelN, CoutN, CinN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto av = loom::buffer::view<CoutN>(alpha, {});
  auto betav = loom::buffer::view<CoutN>(beta, {});
  Index total = tokens * Index{kCoutV};
  for (Index i = first * Index{kCoutV} + grid_index(); i < total;
       i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, total));
    Index co = i % Index{kCoutV};
    Index t = i / Index{kCoutV};
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::ge(t, Index{0}));
    loom::assume(loom::predicate::lt(t, tokens));
    float acc = loom::view::load(bv, co);
    for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
      Index off = (Index{kKV - 1} - kk) * Index{kDV};
      if (t >= off) {
        Index src_t = t - off;
        if (src_t < tokens) {
          loom::assume(loom::predicate::ge(src_t, Index{0}));
          loom::assume(loom::predicate::lt(src_t, tokens));
          for (Index ci = Index{0}; ci < Index{kCinV}; ci = ci + Index{1}) {
            loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
            acc = loom::scalar::fmaf(
                loom::view::load(iv, src_t, ci),
                static_cast<float>(loom::view::load(wv, kk, co, ci)), acc);
          }
        }
      }
    }
    float y = codec_snake_value(acc, loom::view::load(av, co),
                                loom::view::load(betav, co));
    loom::view::store(y, ov, t, co);
  }
}

// 4-wave (128-thread) 64x32x16 register-blocked F32 GEMM for causal dilated
// conv7 + hoisted SnakeBeta on gfx11 wave32.
// Loops kk = 0..K-1 OUTSIDE ci0 = 0..Cin step 16 so x_lds is always 64x17
// (4.35 KB) regardless of dilation (d=1, 3, or 9), preserving 6.4 KB total LDS
// and 100% occupancy with coalesced Float4 loads and zero global barriers.
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          typename WeightT = float>
[[loom::inline]] void f32_conv7_snake_tiled_body(
    Index tokens,
    Index first,
    loom::type::buffer<const float> input,
    loom::type::buffer<const WeightT> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  static_assert(kCinV % 16 == 0, "CinN must be a multiple of 16");
  static_assert(kCoutV % 32 == 0, "CoutN must be a multiple of 32");
  constexpr long long kTM = 64;
  constexpr long long kTN = 32;
  constexpr long long kTK = 16;
  constexpr long long kLdsStride = 17;
  constexpr long long kNTiles = kCoutV / kTN;

  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<KernelN * CoutN, CinN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto av = loom::buffer::view<CoutN>(alpha, {});
  auto betav = loom::buffer::view<CoutN>(beta, {});

  auto* x_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kTM * kLdsStride});
  auto x_lds = loom::buffer::view<kTM * kLdsStride>(x_lds_storage, {});
  auto* w_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kTN * kLdsStride});
  auto w_lds = loom::buffer::view<kTN * kLdsStride>(w_lds_storage, {});

  Index tid = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(tid, 0, 127));
  Index tn = tid % Index{8};
  Index tm = tid / Index{8};
  Index ld_row = tid / Index{4};
  Index ld_k4 = (tid % Index{4}) * Index{4};
  loom::assume(loom::predicate::range(tn, 0, 7));
  loom::assume(loom::predicate::range(tm, 0, 15));
  loom::assume(loom::predicate::range(ld_row, 0, 31));
  loom::assume(loom::predicate::range(ld_k4, 0, 12));

  Index xm0 = tm * Index{kLdsStride};
  Index xm1 = (tm + Index{16}) * Index{kLdsStride};
  Index xm2 = (tm + Index{32}) * Index{kLdsStride};
  Index xm3 = (tm + Index{48}) * Index{kLdsStride};
  Index wn0 = tn * Index{kLdsStride};
  Index wn1 = (tn + Index{8}) * Index{kLdsStride};
  Index wn2 = (tn + Index{16}) * Index{kLdsStride};
  Index wn3 = (tn + Index{24}) * Index{kLdsStride};
  Index x_off0 = ld_row * Index{kLdsStride} + ld_k4;
  Index x_off1 = (ld_row + Index{32}) * Index{kLdsStride} + ld_k4;
  Index w_off = ld_row * Index{kLdsStride} + ld_k4;

  Index m_tiles = (tokens + Index{kTM - 1}) / Index{kTM};
  Index total_tiles = m_tiles * Index{kNTiles};
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index first_tile = first / Index{kTM} * Index{kNTiles};

  for (Index tile =
           first_tile + static_cast<Index>(loom::kernel::workgroup::id.x);
       tile < total_tiles; tile = tile + wg_stride) {
    loom::assume(loom::predicate::lt(tile, total_tiles));
    Index n_tile = tile % Index{kNTiles};
    Index m_tile = tile / Index{kNTiles};
    loom::assume(loom::predicate::range(n_tile, 0, kNTiles - 1));
    loom::assume(loom::predicate::lt(m_tile, m_tiles));

    Index t_base = m_tile * Index{kTM};
    Index co_base = n_tile * Index{kTN};

    Index co0 = co_base + tn;
    Index co1 = co0 + Index{8};
    Index co2 = co0 + Index{16};
    Index co3 = co0 + Index{24};
    loom::assume(loom::predicate::range(co0, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co1, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co2, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co3, 0, kCoutV - 1));

    float b0 = loom::view::load(bv, co0);
    float b1 = loom::view::load(bv, co1);
    float b2 = loom::view::load(bv, co2);
    float b3 = loom::view::load(bv, co3);

    float acc00 = b0, acc01 = b1, acc02 = b2, acc03 = b3;
    float acc10 = b0, acc11 = b1, acc12 = b2, acc13 = b3;
    float acc20 = b0, acc21 = b1, acc22 = b2, acc23 = b3;
    float acc30 = b0, acc31 = b1, acc32 = b2, acc33 = b3;

    Index w_co = co_base + ld_row;
    loom::assume(loom::predicate::range(w_co, 0, kCoutV - 1));

    for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
      Index off = (Index{kKV - 1} - kk) * Index{kDV};
      Index w_row = kk * Index{kCoutV} + w_co;
      loom::assume(loom::predicate::range(w_row, 0, kKV * kCoutV - 1));

      Index t0 = t_base + ld_row;
      Index t1 = t0 + Index{32};
      bool valid0 = (t0 >= off) && ((t0 - off) < tokens);
      bool valid1 = (t1 >= off) && ((t1 - off) < tokens);
      Index src0 = valid0 ? (t0 - off) : Index{0};
      Index src1 = valid1 ? (t1 - off) : Index{0};

      for (Index ci0 = Index{0}; ci0 < Index{kCinV}; ci0 = ci0 + Index{kTK}) {
        Index k_idx = ci0 + ld_k4;
        loom::assume(loom::predicate::range(k_idx, 0, kCinV - 4));

        Float4 xv0 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (valid0) {
          loom::assume(loom::predicate::ge(src0, Index{0}));
          loom::assume(loom::predicate::lt(src0, tokens));
          xv0 = loom::vector::load<Float4>(iv, loom::type::indices{src0, k_idx});
        }
        Float4 xv1 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (valid1) {
          loom::assume(loom::predicate::ge(src1, Index{0}));
          loom::assume(loom::predicate::lt(src1, tokens));
          xv1 = loom::vector::load<Float4>(iv, loom::type::indices{src1, k_idx});
        }
        loom::view::store(xv0[0], x_lds, x_off0);
        loom::view::store(xv0[1], x_lds, x_off0 + Index{1});
        loom::view::store(xv0[2], x_lds, x_off0 + Index{2});
        loom::view::store(xv0[3], x_lds, x_off0 + Index{3});
        loom::view::store(xv1[0], x_lds, x_off1);
        loom::view::store(xv1[1], x_lds, x_off1 + Index{1});
        loom::view::store(xv1[2], x_lds, x_off1 + Index{2});
        loom::view::store(xv1[3], x_lds, x_off1 + Index{3});

        Float4 wv4 = codec_load_w4<WeightT>(wv, w_row, k_idx);
        loom::view::store(wv4[0], w_lds, w_off);
        loom::view::store(wv4[1], w_lds, w_off + Index{1});
        loom::view::store(wv4[2], w_lds, w_off + Index{2});
        loom::view::store(wv4[3], w_lds, w_off + Index{3});

        lds_wg_barrier();

        [[loom::unroll]]
        for (int k = 0; k < 16; ++k) {
          Index ki = Index{k};
          float a0 = loom::view::load(x_lds, xm0 + ki);
          float a1 = loom::view::load(x_lds, xm1 + ki);
          float a2 = loom::view::load(x_lds, xm2 + ki);
          float a3 = loom::view::load(x_lds, xm3 + ki);
          float w0 = loom::view::load(w_lds, wn0 + ki);
          float w1 = loom::view::load(w_lds, wn1 + ki);
          float w2 = loom::view::load(w_lds, wn2 + ki);
          float w3 = loom::view::load(w_lds, wn3 + ki);
          acc00 = loom::scalar::fmaf(a0, w0, acc00);
          acc01 = loom::scalar::fmaf(a0, w1, acc01);
          acc02 = loom::scalar::fmaf(a0, w2, acc02);
          acc03 = loom::scalar::fmaf(a0, w3, acc03);
          acc10 = loom::scalar::fmaf(a1, w0, acc10);
          acc11 = loom::scalar::fmaf(a1, w1, acc11);
          acc12 = loom::scalar::fmaf(a1, w2, acc12);
          acc13 = loom::scalar::fmaf(a1, w3, acc13);
          acc20 = loom::scalar::fmaf(a2, w0, acc20);
          acc21 = loom::scalar::fmaf(a2, w1, acc21);
          acc22 = loom::scalar::fmaf(a2, w2, acc22);
          acc23 = loom::scalar::fmaf(a2, w3, acc23);
          acc30 = loom::scalar::fmaf(a3, w0, acc30);
          acc31 = loom::scalar::fmaf(a3, w1, acc31);
          acc32 = loom::scalar::fmaf(a3, w2, acc32);
          acc33 = loom::scalar::fmaf(a3, w3, acc33);
        }

        lds_wg_barrier();
      }
    }

    // Hoisted SnakeBeta channel parameters (expf + rcp once per output channel).
    float ae0 = loom::scalar::approximate::expf(loom::view::load(av, co0));
    float ae1 = loom::scalar::approximate::expf(loom::view::load(av, co1));
    float ae2 = loom::scalar::approximate::expf(loom::view::load(av, co2));
    float ae3 = loom::scalar::approximate::expf(loom::view::load(av, co3));
    float ib0 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co0)) + 1.0e-9f);
    float ib1 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co1)) + 1.0e-9f);
    float ib2 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co2)) + 1.0e-9f);
    float ib3 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co3)) + 1.0e-9f);

    Index ot0 = t_base + tm;
    if (ot0 >= first && ot0 < tokens) {
      loom::assume(loom::predicate::ge(ot0, Index{0}));
      loom::assume(loom::predicate::lt(ot0, tokens));
      loom::view::store(codec_snake_hoisted(acc00, ae0, ib0), ov, ot0, co0);
      loom::view::store(codec_snake_hoisted(acc01, ae1, ib1), ov, ot0, co1);
      loom::view::store(codec_snake_hoisted(acc02, ae2, ib2), ov, ot0, co2);
      loom::view::store(codec_snake_hoisted(acc03, ae3, ib3), ov, ot0, co3);
    }
    Index ot1 = ot0 + Index{16};
    if (ot1 >= first && ot1 < tokens) {
      loom::assume(loom::predicate::ge(ot1, Index{0}));
      loom::assume(loom::predicate::lt(ot1, tokens));
      loom::view::store(codec_snake_hoisted(acc10, ae0, ib0), ov, ot1, co0);
      loom::view::store(codec_snake_hoisted(acc11, ae1, ib1), ov, ot1, co1);
      loom::view::store(codec_snake_hoisted(acc12, ae2, ib2), ov, ot1, co2);
      loom::view::store(codec_snake_hoisted(acc13, ae3, ib3), ov, ot1, co3);
    }
    Index ot2 = ot0 + Index{32};
    if (ot2 >= first && ot2 < tokens) {
      loom::assume(loom::predicate::ge(ot2, Index{0}));
      loom::assume(loom::predicate::lt(ot2, tokens));
      loom::view::store(codec_snake_hoisted(acc20, ae0, ib0), ov, ot2, co0);
      loom::view::store(codec_snake_hoisted(acc21, ae1, ib1), ov, ot2, co1);
      loom::view::store(codec_snake_hoisted(acc22, ae2, ib2), ov, ot2, co2);
      loom::view::store(codec_snake_hoisted(acc23, ae3, ib3), ov, ot2, co3);
    }
    Index ot3 = ot0 + Index{48};
    if (ot3 >= first && ot3 < tokens) {
      loom::assume(loom::predicate::ge(ot3, Index{0}));
      loom::assume(loom::predicate::lt(ot3, tokens));
      loom::view::store(codec_snake_hoisted(acc30, ae0, ib0), ov, ot3, co0);
      loom::view::store(codec_snake_hoisted(acc31, ae1, ib1), ov, ot3, co1);
      loom::view::store(codec_snake_hoisted(acc32, ae2, ib2), ov, ot3, co2);
      loom::view::store(codec_snake_hoisted(acc33, ae3, ib3), ov, ot3, co3);
    }
  }
}

// Portable fallback for pointwise conv1 + residual add [+ SnakeBeta].
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          bool PostSnake>
[[loom::inline]] void f32_conv1_resadd_fallback_body(
    Index tokens,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto rv = loom::buffer::view<loom::type::dynamic, CoutN>(
      residual, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, CinN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto av = loom::buffer::view<CoutN>(alpha, {});
  auto betav = loom::buffer::view<CoutN>(beta, {});
  Index total = tokens * Index{kCoutV};
  for (Index i = grid_index(); i < total; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, total));
    Index co = i % Index{kCoutV};
    Index t = i / Index{kCoutV};
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::ge(t, Index{0}));
    loom::assume(loom::predicate::lt(t, tokens));
    float acc = loom::view::load(bv, co);
    for (Index ci = Index{0}; ci < Index{kCinV}; ci = ci + Index{1}) {
      loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
      acc = loom::scalar::fmaf(loom::view::load(iv, t, ci),
                               loom::view::load(wv, co, ci), acc);
    }
    float y = loom::view::load(rv, t, co) + acc;
    if constexpr (PostSnake) {
      y = codec_snake_value(y, loom::view::load(av, co),
                            loom::view::load(betav, co));
    }
    loom::view::store(y, ov, t, co);
  }
}

// 4-wave (128-thread) 64x32x16 register-blocked F32 GEMM for pointwise conv1 +
// residual add [+ hoisted SnakeBeta] on gfx11 wave32.
// Weights are canonical [Cout, Cin, 1] = already contiguous [Cout, Cin].
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          bool PostSnake>
[[loom::inline]] void f32_conv1_resadd_tiled_body(
    Index tokens,
    Index first,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  static_assert(kCinV % 16 == 0, "CinN must be a multiple of 16");
  static_assert(kCoutV % 32 == 0, "CoutN must be a multiple of 32");
  constexpr long long kTM = 64;
  constexpr long long kTN = 32;
  constexpr long long kTK = 16;
  constexpr long long kLdsStride = 17;
  constexpr long long kNTiles = kCoutV / kTN;

  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto rv = loom::buffer::view<loom::type::dynamic, CoutN>(
      residual, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, CinN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto av = loom::buffer::view<CoutN>(alpha, {});
  auto betav = loom::buffer::view<CoutN>(beta, {});

  auto* x_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kTM * kLdsStride});
  auto x_lds = loom::buffer::view<kTM * kLdsStride>(x_lds_storage, {});
  auto* w_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kTN * kLdsStride});
  auto w_lds = loom::buffer::view<kTN * kLdsStride>(w_lds_storage, {});

  Index tid = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(tid, 0, 127));
  Index tn = tid % Index{8};
  Index tm = tid / Index{8};
  Index ld_row = tid / Index{4};
  Index ld_k4 = (tid % Index{4}) * Index{4};
  loom::assume(loom::predicate::range(tn, 0, 7));
  loom::assume(loom::predicate::range(tm, 0, 15));
  loom::assume(loom::predicate::range(ld_row, 0, 31));
  loom::assume(loom::predicate::range(ld_k4, 0, 12));

  Index xm0 = tm * Index{kLdsStride};
  Index xm1 = (tm + Index{16}) * Index{kLdsStride};
  Index xm2 = (tm + Index{32}) * Index{kLdsStride};
  Index xm3 = (tm + Index{48}) * Index{kLdsStride};
  Index wn0 = tn * Index{kLdsStride};
  Index wn1 = (tn + Index{8}) * Index{kLdsStride};
  Index wn2 = (tn + Index{16}) * Index{kLdsStride};
  Index wn3 = (tn + Index{24}) * Index{kLdsStride};
  Index x_off0 = ld_row * Index{kLdsStride} + ld_k4;
  Index x_off1 = (ld_row + Index{32}) * Index{kLdsStride} + ld_k4;
  Index w_off = ld_row * Index{kLdsStride} + ld_k4;

  Index m_tiles = (tokens + Index{kTM - 1}) / Index{kTM};
  Index total_tiles = m_tiles * Index{kNTiles};
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index first_tile = first / Index{kTM} * Index{kNTiles};

  for (Index tile =
           first_tile + static_cast<Index>(loom::kernel::workgroup::id.x);
       tile < total_tiles; tile = tile + wg_stride) {
    loom::assume(loom::predicate::lt(tile, total_tiles));
    Index n_tile = tile % Index{kNTiles};
    Index m_tile = tile / Index{kNTiles};
    loom::assume(loom::predicate::range(n_tile, 0, kNTiles - 1));
    loom::assume(loom::predicate::lt(m_tile, m_tiles));

    Index t_base = m_tile * Index{kTM};
    Index co_base = n_tile * Index{kTN};

    Index co0 = co_base + tn;
    Index co1 = co0 + Index{8};
    Index co2 = co0 + Index{16};
    Index co3 = co0 + Index{24};
    loom::assume(loom::predicate::range(co0, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co1, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co2, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co3, 0, kCoutV - 1));

    float b0 = loom::view::load(bv, co0);
    float b1 = loom::view::load(bv, co1);
    float b2 = loom::view::load(bv, co2);
    float b3 = loom::view::load(bv, co3);

    float acc00 = b0, acc01 = b1, acc02 = b2, acc03 = b3;
    float acc10 = b0, acc11 = b1, acc12 = b2, acc13 = b3;
    float acc20 = b0, acc21 = b1, acc22 = b2, acc23 = b3;
    float acc30 = b0, acc31 = b1, acc32 = b2, acc33 = b3;

    Index w_co = co_base + ld_row;
    loom::assume(loom::predicate::range(w_co, 0, kCoutV - 1));

    Index t0 = t_base + ld_row;
    Index t1 = t0 + Index{32};
    bool valid0 = t0 < tokens;
    bool valid1 = t1 < tokens;

    for (Index ci0 = Index{0}; ci0 < Index{kCinV}; ci0 = ci0 + Index{kTK}) {
      Index k_idx = ci0 + ld_k4;
      loom::assume(loom::predicate::range(k_idx, 0, kCinV - 4));

      Float4 xv0 = {0.0f, 0.0f, 0.0f, 0.0f};
      if (valid0) {
        loom::assume(loom::predicate::ge(t0, Index{0}));
        loom::assume(loom::predicate::lt(t0, tokens));
        xv0 = loom::vector::load<Float4>(iv, loom::type::indices{t0, k_idx});
      }
      Float4 xv1 = {0.0f, 0.0f, 0.0f, 0.0f};
      if (valid1) {
        loom::assume(loom::predicate::ge(t1, Index{0}));
        loom::assume(loom::predicate::lt(t1, tokens));
        xv1 = loom::vector::load<Float4>(iv, loom::type::indices{t1, k_idx});
      }
      loom::view::store(xv0[0], x_lds, x_off0);
      loom::view::store(xv0[1], x_lds, x_off0 + Index{1});
      loom::view::store(xv0[2], x_lds, x_off0 + Index{2});
      loom::view::store(xv0[3], x_lds, x_off0 + Index{3});
      loom::view::store(xv1[0], x_lds, x_off1);
      loom::view::store(xv1[1], x_lds, x_off1 + Index{1});
      loom::view::store(xv1[2], x_lds, x_off1 + Index{2});
      loom::view::store(xv1[3], x_lds, x_off1 + Index{3});

      Float4 wv4 = loom::vector::load<Float4>(
          wv, loom::type::indices{w_co, k_idx});
      loom::view::store(wv4[0], w_lds, w_off);
      loom::view::store(wv4[1], w_lds, w_off + Index{1});
      loom::view::store(wv4[2], w_lds, w_off + Index{2});
      loom::view::store(wv4[3], w_lds, w_off + Index{3});

      lds_wg_barrier();

      [[loom::unroll]]
      for (int k = 0; k < 16; ++k) {
        Index ki = Index{k};
        float a0 = loom::view::load(x_lds, xm0 + ki);
        float a1 = loom::view::load(x_lds, xm1 + ki);
        float a2 = loom::view::load(x_lds, xm2 + ki);
        float a3 = loom::view::load(x_lds, xm3 + ki);
        float w0 = loom::view::load(w_lds, wn0 + ki);
        float w1 = loom::view::load(w_lds, wn1 + ki);
        float w2 = loom::view::load(w_lds, wn2 + ki);
        float w3 = loom::view::load(w_lds, wn3 + ki);
        acc00 = loom::scalar::fmaf(a0, w0, acc00);
        acc01 = loom::scalar::fmaf(a0, w1, acc01);
        acc02 = loom::scalar::fmaf(a0, w2, acc02);
        acc03 = loom::scalar::fmaf(a0, w3, acc03);
        acc10 = loom::scalar::fmaf(a1, w0, acc10);
        acc11 = loom::scalar::fmaf(a1, w1, acc11);
        acc12 = loom::scalar::fmaf(a1, w2, acc12);
        acc13 = loom::scalar::fmaf(a1, w3, acc13);
        acc20 = loom::scalar::fmaf(a2, w0, acc20);
        acc21 = loom::scalar::fmaf(a2, w1, acc21);
        acc22 = loom::scalar::fmaf(a2, w2, acc22);
        acc23 = loom::scalar::fmaf(a2, w3, acc23);
        acc30 = loom::scalar::fmaf(a3, w0, acc30);
        acc31 = loom::scalar::fmaf(a3, w1, acc31);
        acc32 = loom::scalar::fmaf(a3, w2, acc32);
        acc33 = loom::scalar::fmaf(a3, w3, acc33);
      }

      lds_wg_barrier();
    }

    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
    float ib0 = 0.0f, ib1 = 0.0f, ib2 = 0.0f, ib3 = 0.0f;
    if constexpr (PostSnake) {
      ae0 = loom::scalar::approximate::expf(loom::view::load(av, co0));
      ae1 = loom::scalar::approximate::expf(loom::view::load(av, co1));
      ae2 = loom::scalar::approximate::expf(loom::view::load(av, co2));
      ae3 = loom::scalar::approximate::expf(loom::view::load(av, co3));
      ib0 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co0)) + 1.0e-9f);
      ib1 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co1)) + 1.0e-9f);
      ib2 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co2)) + 1.0e-9f);
      ib3 = 1.0f / (loom::scalar::approximate::expf(loom::view::load(betav, co3)) + 1.0e-9f);
    }

    Index ot0 = t_base + tm;
    if (ot0 < tokens) {
      loom::assume(loom::predicate::ge(ot0, Index{0}));
      loom::assume(loom::predicate::lt(ot0, tokens));
      float y0 = loom::view::load(rv, ot0, co0) + acc00;
      float y1 = loom::view::load(rv, ot0, co1) + acc01;
      float y2 = loom::view::load(rv, ot0, co2) + acc02;
      float y3 = loom::view::load(rv, ot0, co3) + acc03;
      if constexpr (PostSnake) {
        y0 = codec_snake_hoisted(y0, ae0, ib0);
        y1 = codec_snake_hoisted(y1, ae1, ib1);
        y2 = codec_snake_hoisted(y2, ae2, ib2);
        y3 = codec_snake_hoisted(y3, ae3, ib3);
      }
      loom::view::store(y0, ov, ot0, co0);
      loom::view::store(y1, ov, ot0, co1);
      loom::view::store(y2, ov, ot0, co2);
      loom::view::store(y3, ov, ot0, co3);
    }
    Index ot1 = ot0 + Index{16};
    if (ot1 < tokens) {
      loom::assume(loom::predicate::ge(ot1, Index{0}));
      loom::assume(loom::predicate::lt(ot1, tokens));
      float y0 = loom::view::load(rv, ot1, co0) + acc10;
      float y1 = loom::view::load(rv, ot1, co1) + acc11;
      float y2 = loom::view::load(rv, ot1, co2) + acc12;
      float y3 = loom::view::load(rv, ot1, co3) + acc13;
      if constexpr (PostSnake) {
        y0 = codec_snake_hoisted(y0, ae0, ib0);
        y1 = codec_snake_hoisted(y1, ae1, ib1);
        y2 = codec_snake_hoisted(y2, ae2, ib2);
        y3 = codec_snake_hoisted(y3, ae3, ib3);
      }
      loom::view::store(y0, ov, ot1, co0);
      loom::view::store(y1, ov, ot1, co1);
      loom::view::store(y2, ov, ot1, co2);
      loom::view::store(y3, ov, ot1, co3);
    }
    Index ot2 = ot0 + Index{32};
    if (ot2 < tokens) {
      loom::assume(loom::predicate::ge(ot2, Index{0}));
      loom::assume(loom::predicate::lt(ot2, tokens));
      float y0 = loom::view::load(rv, ot2, co0) + acc20;
      float y1 = loom::view::load(rv, ot2, co1) + acc21;
      float y2 = loom::view::load(rv, ot2, co2) + acc22;
      float y3 = loom::view::load(rv, ot2, co3) + acc23;
      if constexpr (PostSnake) {
        y0 = codec_snake_hoisted(y0, ae0, ib0);
        y1 = codec_snake_hoisted(y1, ae1, ib1);
        y2 = codec_snake_hoisted(y2, ae2, ib2);
        y3 = codec_snake_hoisted(y3, ae3, ib3);
      }
      loom::view::store(y0, ov, ot2, co0);
      loom::view::store(y1, ov, ot2, co1);
      loom::view::store(y2, ov, ot2, co2);
      loom::view::store(y3, ov, ot2, co3);
    }
    Index ot3 = ot0 + Index{48};
    if (ot3 < tokens) {
      loom::assume(loom::predicate::ge(ot3, Index{0}));
      loom::assume(loom::predicate::lt(ot3, tokens));
      float y0 = loom::view::load(rv, ot3, co0) + acc30;
      float y1 = loom::view::load(rv, ot3, co1) + acc31;
      float y2 = loom::view::load(rv, ot3, co2) + acc32;
      float y3 = loom::view::load(rv, ot3, co3) + acc33;
      if constexpr (PostSnake) {
        y0 = codec_snake_hoisted(y0, ae0, ib0);
        y1 = codec_snake_hoisted(y1, ae1, ib1);
        y2 = codec_snake_hoisted(y2, ae2, ib2);
        y3 = codec_snake_hoisted(y3, ae3, ib3);
      }
      loom::view::store(y0, ov, ot3, co0);
      loom::view::store(y1, ov, ot3, co1);
      loom::view::store(y2, ov, ot3, co2);
      loom::view::store(y3, ov, ot3, co3);
    }
  }
}

#define TTS_CONV_SNAKE_KERNEL(sym, Cin, Cout, K, Dil, Scale, Reach)           \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index tokens, Index first,                                  \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const float> weight,                     \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<const float> alpha,                      \
                  loom::type::buffer<const float> beta,                       \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fallback(Index tokens, Index first,                              \
                      loom::type::buffer<const float> input,                  \
                      loom::type::buffer<const float> weight,                 \
                      loom::type::buffer<const float> bias,                   \
                      loom::type::buffer<const float> alpha,                  \
                      loom::type::buffer<const float> beta,                   \
                      loom::type::buffer<float> output) {                     \
    f32_conv7_snake_fallback_body<Cin, Cout, K, Dil>(                         \
        tokens, first, input, weight, bias, alpha, beta, output);             \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index tokens, Index first,                                 \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const float> weight,                    \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<const float> alpha,                     \
                   loom::type::buffer<const float> beta,                      \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_conv7_snake_tiled_body<Cin, Cout, K, Dil>(                            \
        tokens, first, input, weight, bias, alpha, beta, output);             \
  }                                                                           \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#sym)]]                \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> alpha,                             \
           loom::type::buffer<const float> beta,                              \
           loom::type::buffer<float> output) {                                \
    Index tokens = (Scale == 1 ? codec_window(work)                           \
                               : codec_decode_window(work)) * Index{Scale};   \
    Index first = codec_first_token<Scale, Reach>(work);                      \
    loom::template_apply<sym##_impl>(tokens, first, input, weight, bias,      \
                                     alpha, beta, output);                    \
  }

#define TTS_CONV1_RESADD_KERNEL(sym, C, Scale, Reach)                         \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index tokens, Index first,                                  \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const float> weight,                     \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<const float> residual,                   \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fallback(Index tokens, Index first,                              \
                      loom::type::buffer<const float> input,                  \
                      loom::type::buffer<const float> weight,                 \
                      loom::type::buffer<const float> bias,                   \
                      loom::type::buffer<const float> residual,               \
                      loom::type::buffer<float> output) {                     \
    (void)first;                                                              \
    f32_conv1_resadd_fallback_body<C, C, false>(                              \
        tokens, input, weight, bias, residual, bias, bias, output);           \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index tokens, Index first,                                 \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const float> weight,                    \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<const float> residual,                  \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_conv1_resadd_tiled_body<C, C, false>(                                 \
        tokens, first, input, weight, bias, residual, bias, bias, output);    \
  }                                                                           \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#sym)]]                \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> residual,                          \
           loom::type::buffer<float> output) {                                \
    Index tokens = codec_decode_window(work) * Index{Scale};                  \
    Index first = codec_first_token<Scale, Reach>(work);                      \
    loom::template_apply<sym##_impl>(tokens, first, input, weight, bias,      \
                                     residual, output);                       \
  }

#define TTS_CONV1_RESADD_SNAKE_KERNEL(sym, C, Scale, Reach)                   \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index tokens, Index first,                                  \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const float> weight,                     \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<const float> residual,                   \
                  loom::type::buffer<const float> alpha,                      \
                  loom::type::buffer<const float> beta,                       \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fallback(Index tokens, Index first,                              \
                      loom::type::buffer<const float> input,                  \
                      loom::type::buffer<const float> weight,                 \
                      loom::type::buffer<const float> bias,                   \
                      loom::type::buffer<const float> residual,               \
                      loom::type::buffer<const float> alpha,                  \
                      loom::type::buffer<const float> beta,                   \
                      loom::type::buffer<float> output) {                     \
    (void)first;                                                              \
    f32_conv1_resadd_fallback_body<C, C, true>(                               \
        tokens, input, weight, bias, residual, alpha, beta, output);          \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index tokens, Index first,                                 \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const float> weight,                    \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<const float> residual,                  \
                   loom::type::buffer<const float> alpha,                     \
                   loom::type::buffer<const float> beta,                      \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_conv1_resadd_tiled_body<C, C, true>(                                  \
        tokens, first, input, weight, bias, residual, alpha, beta, output);   \
  }                                                                           \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#sym)]]                \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> residual,                          \
           loom::type::buffer<const float> alpha,                             \
           loom::type::buffer<const float> beta,                              \
           loom::type::buffer<float> output) {                                \
    Index tokens = codec_decode_window(work) * Index{Scale};                  \
    Index first = codec_first_token<Scale, Reach>(work);                      \
    loom::template_apply<sym##_impl>(tokens, first, input, weight, bias,      \
                                     residual, alpha, beta, output);          \
  }

// Fused dec0 + SnakeBeta(1536), conv7 + SnakeBeta(d1/d3/d9), and conv1 +
// residual add (+ optional next-block SnakeBeta for the final unit).
#ifndef TTS_CODEC_F16
TTS_CONV_SNAKE_KERNEL(tts_codec_dec0_snake, 1024, 1536, 7, 1, 4, kDec0Reach)
TTS_CONV_SNAKE_KERNEL(tts_codec_b1_r_d1_c1_snake, 768, 768, 7, 1, 32, kB1Reach + 72)
TTS_CONV_SNAKE_KERNEL(tts_codec_b1_r_d3_c1_snake, 768, 768, 7, 3, 32, kB1Reach + 54)
TTS_CONV_SNAKE_KERNEL(tts_codec_b1_r_d9_c1_snake, 768, 768, 7, 9, 32, kB1Reach)
TTS_CONV_SNAKE_KERNEL(tts_codec_b2_r_d1_c1_snake, 384, 384, 7, 1, 160, kB2Reach + 72)
TTS_CONV_SNAKE_KERNEL(tts_codec_b2_r_d3_c1_snake, 384, 384, 7, 3, 160, kB2Reach + 54)
TTS_CONV_SNAKE_KERNEL(tts_codec_b2_r_d9_c1_snake, 384, 384, 7, 9, 160, kB2Reach)
TTS_CONV_SNAKE_KERNEL(tts_codec_b3_r_d1_c1_snake, 192, 192, 7, 1, 640, kB3Reach + 72)
TTS_CONV_SNAKE_KERNEL(tts_codec_b3_r_d3_c1_snake, 192, 192, 7, 3, 640, kB3Reach + 54)
TTS_CONV_SNAKE_KERNEL(tts_codec_b3_r_d9_c1_snake, 192, 192, 7, 9, 640, kB3Reach)
TTS_CONV_SNAKE_KERNEL(tts_codec_b4_r_d1_c1_snake, 96, 96, 7, 1, 1920, kB4Reach + 72)
TTS_CONV_SNAKE_KERNEL(tts_codec_b4_r_d3_c1_snake, 96, 96, 7, 3, 1920, kB4Reach + 54)
TTS_CONV_SNAKE_KERNEL(tts_codec_b4_r_d9_c1_snake, 96, 96, 7, 9, 1920, kB4Reach)
#endif

#ifdef TTS_CODEC_F16
#define TTS_CONV_SNAKE_F16W_KERNEL(sym, Cin, Cout, K, Dil, Scale, Reach)      \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index tokens, Index first,                                  \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const Half> weight,                      \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<const float> alpha,                      \
                  loom::type::buffer<const float> beta,                       \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fallback(Index tokens, Index first,                              \
                      loom::type::buffer<const float> input,                  \
                      loom::type::buffer<const Half> weight,                  \
                      loom::type::buffer<const float> bias,                   \
                      loom::type::buffer<const float> alpha,                  \
                      loom::type::buffer<const float> beta,                   \
                      loom::type::buffer<float> output) {                     \
    f32_conv7_snake_fallback_body<Cin, Cout, K, Dil, Half>(                   \
        tokens, first, input, weight, bias, alpha, beta, output);             \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index tokens, Index first,                                 \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const Half> weight,                     \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<const float> alpha,                     \
                   loom::type::buffer<const float> beta,                      \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_conv7_snake_tiled_body<Cin, Cout, K, Dil, Half>(                      \
        tokens, first, input, weight, bias, alpha, beta, output);             \
  }                                                                           \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#sym)]]                \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const Half> weight,                             \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> alpha,                             \
           loom::type::buffer<const float> beta,                              \
           loom::type::buffer<float> output) {                                \
    Index tokens = (Scale == 1 ? codec_window(work)                           \
                               : codec_decode_window(work)) * Index{Scale};   \
    Index first = codec_first_token<Scale, Reach>(work);                      \
    loom::template_apply<sym##_impl>(tokens, first, input, weight, bias,      \
                                     alpha, beta, output);                    \
  }

TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_dec0_snake_f16w, 1024, 1536, 7, 1, 4, kDec0Reach)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b1_r_d1_c1_snake_f16w, 768, 768, 7, 1, 32, kB1Reach + 72)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b1_r_d3_c1_snake_f16w, 768, 768, 7, 3, 32, kB1Reach + 54)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b1_r_d9_c1_snake_f16w, 768, 768, 7, 9, 32, kB1Reach)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b2_r_d1_c1_snake_f16w, 384, 384, 7, 1, 160, kB2Reach + 72)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b2_r_d3_c1_snake_f16w, 384, 384, 7, 3, 160, kB2Reach + 54)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b2_r_d9_c1_snake_f16w, 384, 384, 7, 9, 160, kB2Reach)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b3_r_d1_c1_snake_f16w, 192, 192, 7, 1, 640, kB3Reach + 72)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b3_r_d3_c1_snake_f16w, 192, 192, 7, 3, 640, kB3Reach + 54)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b3_r_d9_c1_snake_f16w, 192, 192, 7, 9, 640, kB3Reach)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b4_r_d1_c1_snake_f16w, 96, 96, 7, 1, 1920, kB4Reach + 72)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b4_r_d3_c1_snake_f16w, 96, 96, 7, 3, 1920, kB4Reach + 54)
TTS_CONV_SNAKE_F16W_KERNEL(tts_codec_b4_r_d9_c1_snake_f16w, 96, 96, 7, 9, 1920, kB4Reach)
#endif
TTS_CONV1_RESADD_KERNEL(tts_codec_b1_r_c2_add, 768, 32, kB1Reach + 72)
TTS_CONV1_RESADD_KERNEL(tts_codec_b2_r_c2_add, 384, 160, kB2Reach + 72)
TTS_CONV1_RESADD_KERNEL(tts_codec_b3_r_c2_add, 192, 640, kB3Reach + 72)
TTS_CONV1_RESADD_KERNEL(tts_codec_b4_r_c2_add, 96, 1920, kB4Reach + 72)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b1_r_c2_add_snake, 768, 32, kB1Reach)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b2_r_c2_add_snake, 384, 160, kB2Reach)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b3_r_c2_add_snake, 192, 640, kB3Reach)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b4_r_c2_add_snake, 96, 1920, kB4Reach)

// --- F32 causal transposed convolutions --------------------------------

// Load-time weight packer for causal transposed 1D convolutions:
// [Cin, Cout, K] F32 -> [K, Cout, Cin] F32 with identical byte length so the
// phase-decomposed tiled GEMM performs coalesced Float4 loads along Cin.
static loom::kernel::configuration config_pack_transconv() {
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN>
[[loom::inline]] void pack_transconv_f32_body(
    loom::type::buffer<const float> src, loom::type::buffer<float> dst) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  auto sv = loom::buffer::view<CinN, CoutN, KernelN>(src, {});
  auto dv = loom::buffer::view<KernelN, CoutN, CinN>(dst, {});
  Index total = Index{kKV * kCoutV * kCinV};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    // No %: with it, loom-serve could not compile this kernel for a CPU with
    // AVX-512 (BACKEND/005, no free rax).
    Index rem = idx / Index{kCinV};
    Index ci = idx - rem * Index{kCinV};
    Index kk = rem / Index{kCoutV};
    Index co = rem - kk * Index{kCoutV};
    loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(kk, 0, kKV - 1));
    float v = loom::view::load(sv, ci, co, kk);
    loom::view::store(v, dv, kk, co, ci);
  }
}

#define TTS_DEFINE_PACK_TRANSCONV_KERNEL(NAME, CIN, COUT, K)                  \
  [[loom::kernel(config_pack_transconv), loom::symbol(#NAME)]]                \
  void NAME(loom::type::buffer<float> output,                                 \
            loom::type::buffer<const float> input) {                          \
    pack_transconv_f32_body<CIN, COUT, K>(input, output);                     \
  }

#ifndef TTS_CODEC_F16
TTS_DEFINE_PACK_TRANSCONV_KERNEL(qwen_tts_pack_tc_kernel_1024x1024x2,
                                 1024, 1024, 2)
TTS_DEFINE_PACK_TRANSCONV_KERNEL(qwen_tts_pack_tc_kernel_1536x768x16,
                                 1536, 768, 16)
TTS_DEFINE_PACK_TRANSCONV_KERNEL(qwen_tts_pack_tc_kernel_768x384x10,
                                 768, 384, 10)
TTS_DEFINE_PACK_TRANSCONV_KERNEL(qwen_tts_pack_tc_kernel_384x192x8,
                                 384, 192, 8)
TTS_DEFINE_PACK_TRANSCONV_KERNEL(qwen_tts_pack_tc_kernel_192x96x6,
                                 192, 96, 6)
#endif

#ifdef TTS_CODEC_F16
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN>
[[loom::inline]] void pack_transconv_f16_body(
    loom::type::buffer<const float> src, loom::type::buffer<Half> dst) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  auto sv = loom::buffer::view<CinN, CoutN, KernelN>(src, {});
  auto dv = loom::buffer::view<KernelN, CoutN, CinN>(dst, {});
  Index total = Index{kKV * kCoutV * kCinV};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    // No %, for the reason given in pack_transconv_f32_body.
    Index rem = idx / Index{kCinV};
    Index ci = idx - rem * Index{kCinV};
    Index kk = rem / Index{kCoutV};
    Index co = rem - kk * Index{kCoutV};
    loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(kk, 0, kKV - 1));
    float v = loom::view::load(sv, ci, co, kk);
    loom::view::store(static_cast<Half>(v), dv, kk, co, ci);
  }
}

#define TTS_DEFINE_PACK_TRANSCONV_F16_KERNEL(NAME, CIN, COUT, K)              \
  [[loom::kernel(config_tts_codec_wg128), loom::symbol(#NAME)]]               \
  void NAME(loom::type::buffer<Half> output,                                  \
            loom::type::buffer<const float> input) {                          \
    pack_transconv_f16_body<CIN, COUT, K>(input, output);                     \
  }

TTS_DEFINE_PACK_TRANSCONV_F16_KERNEL(qwen_tts_pack_tc_f16_kernel_1024x1024x2, 1024, 1024, 2)
TTS_DEFINE_PACK_TRANSCONV_F16_KERNEL(qwen_tts_pack_tc_f16_kernel_1536x768x16, 1536, 768, 16)
TTS_DEFINE_PACK_TRANSCONV_F16_KERNEL(qwen_tts_pack_tc_f16_kernel_768x384x10, 768, 384, 10)
TTS_DEFINE_PACK_TRANSCONV_F16_KERNEL(qwen_tts_pack_tc_f16_kernel_384x192x8, 384, 192, 8)
TTS_DEFINE_PACK_TRANSCONV_F16_KERNEL(qwen_tts_pack_tc_f16_kernel_192x96x6, 192, 96, 6)
#endif

static loom::kernel::configuration config_tts_transconv() {
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

// Portable fallback reading packed [K, Cout, Cin] weights.
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type StrideN,
          typename WeightT = float>
[[loom::inline]] void f32_transconv_fallback_body(
    Index in_tokens,
    Index first,
    loom::type::buffer<const float> input,
    loom::type::buffer<const WeightT> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kSV = static_cast<long long>(StrideN);
  static_assert(kKV % kSV == 0, "KernelN must be a multiple of StrideN");
  constexpr long long kTaps = kKV / kSV;
  Index out_tokens = in_tokens * Index{kSV};
  loom::assume(loom::predicate::range(in_tokens, 1, kDecodeMaxWindow * 1920));
  loom::assume(loom::predicate::range(first, 0, kDecodeMaxWindow * 1920 * kSV));
  if (first >= out_tokens) return;
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{in_tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{out_tokens});
  auto wv = loom::buffer::view<KernelN, CoutN, CinN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index blocks = (out_tokens + lanes - Index{1}) / lanes;
  Index total = blocks * Index{kCoutV};
  Index first_task = (first / lanes) * Index{kCoutV};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index task = first_task + static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index co = task % Index{kCoutV};
    Index block = task / Index{kCoutV};
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::lt(block, blocks));
    Index o = block * lanes + lane;
    if (o >= first && o < out_tokens) {
      loom::assume(loom::predicate::ge(o, Index{0}));
      loom::assume(loom::predicate::lt(o, out_tokens));
      Index t = o / Index{kSV};
      Index phase = o - t * Index{kSV};
      loom::assume(loom::predicate::ge(t, Index{0}));
      loom::assume(loom::predicate::lt(t, in_tokens));
      loom::assume(loom::predicate::range(phase, 0, kSV - 1));
      float acc = loom::view::load(bv, co);
      for (Index tap = Index{0}; tap < Index{kTaps}; tap = tap + Index{1}) {
        if (t >= tap) {
          Index src = t - tap;
          Index kk = phase + tap * Index{kSV};
          loom::assume(loom::predicate::ge(src, Index{0}));
          loom::assume(loom::predicate::lt(src, in_tokens));
          loom::assume(loom::predicate::range(kk, 0, kKV - 1));
          for (Index ci = Index{0}; ci < Index{kCinV}; ci = ci + Index{1}) {
            loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
            acc = loom::scalar::fmaf(
                loom::view::load(iv, src, ci),
                static_cast<float>(loom::view::load(wv, kk, co, ci)), acc);
          }
        }
      }
      loom::view::store(acc, ov, o, co);
    }
  }
}

// Phase-decomposed 4-wave (128-thread) register-blocked tiled F32 GEMM for
// causal transposed 1D convolutions on gfx11 wave32.
// Decomposes output positions o = t * Stride + phase (phase in [0, Stride)).
// Each workgroup computes a 64 (time) x 32 (Cout) tile for one phase using
// 4x4 register accumulators per thread (16 FMAs / 8 LDS loads, zero read bank
// conflicts with stride-17 LDS, coalesced Float4 global loads and Y stores).
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type StrideN,
          typename WeightT = float>
[[loom::inline]] void f32_transconv_tiled_body(
    Index in_tokens,
    Index first,
    loom::type::buffer<const float> input,
    loom::type::buffer<const WeightT> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kSV = static_cast<long long>(StrideN);
  static_assert(kCinV % 16 == 0, "CinN must be a multiple of 16");
  static_assert(kCoutV % 32 == 0, "CoutN must be a multiple of 32");
  static_assert(kKV % kSV == 0, "KernelN must be a multiple of StrideN");
  constexpr long long kTaps = kKV / kSV;
  constexpr long long kTM = 64;
  constexpr long long kTN = 32;
  constexpr long long kTK = 16;
  constexpr long long kLdsStride = 17;
  constexpr long long kNTiles = kCoutV / kTN;

  Index out_tokens = in_tokens * Index{kSV};
  loom::assume(loom::predicate::range(in_tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{in_tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{out_tokens});
  auto wv = loom::buffer::view<KernelN * CoutN, CinN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});

  auto* x_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kTM * kLdsStride});
  auto x_lds = loom::buffer::view<kTM * kLdsStride>(x_lds_storage, {});
  auto* w_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kTN * kLdsStride});
  auto w_lds = loom::buffer::view<kTN * kLdsStride>(w_lds_storage, {});

  Index tid = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(tid, 0, 127));
  Index tn = tid % Index{8};
  Index tm = tid / Index{8};
  Index ld_row = tid / Index{4};
  Index ld_k4 = (tid % Index{4}) * Index{4};
  loom::assume(loom::predicate::range(tn, 0, 7));
  loom::assume(loom::predicate::range(tm, 0, 15));
  loom::assume(loom::predicate::range(ld_row, 0, 31));
  loom::assume(loom::predicate::range(ld_k4, 0, 12));

  Index m_tiles = (in_tokens + Index{kTM - 1}) / Index{kTM};
  Index total_tiles = m_tiles * Index{kNTiles * kSV};
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  // first counts output tokens, the tiles count input tokens.
  Index first_tile = first / Index{kSV * kTM} * Index{kNTiles * kSV};

  for (Index tile =
           first_tile + static_cast<Index>(loom::kernel::workgroup::id.x);
       tile < total_tiles; tile = tile + wg_stride) {
    loom::assume(loom::predicate::lt(tile, total_tiles));
    Index phase = tile % Index{kSV};
    Index rem = tile / Index{kSV};
    Index n_tile = rem % Index{kNTiles};
    Index m_tile = rem / Index{kNTiles};
    loom::assume(loom::predicate::range(phase, 0, kSV - 1));
    loom::assume(loom::predicate::range(n_tile, 0, kNTiles - 1));
    loom::assume(loom::predicate::lt(m_tile, m_tiles));

    Index t_base = m_tile * Index{kTM};
    Index co_base = n_tile * Index{kTN};

    Index co0 = co_base + tn;
    Index co1 = co0 + Index{8};
    Index co2 = co0 + Index{16};
    Index co3 = co0 + Index{24};
    loom::assume(loom::predicate::range(co0, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co1, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co2, 0, kCoutV - 1));
    loom::assume(loom::predicate::range(co3, 0, kCoutV - 1));

    float b0 = loom::view::load(bv, co0);
    float b1 = loom::view::load(bv, co1);
    float b2 = loom::view::load(bv, co2);
    float b3 = loom::view::load(bv, co3);

    float acc00 = b0, acc01 = b1, acc02 = b2, acc03 = b3;
    float acc10 = b0, acc11 = b1, acc12 = b2, acc13 = b3;
    float acc20 = b0, acc21 = b1, acc22 = b2, acc23 = b3;
    float acc30 = b0, acc31 = b1, acc32 = b2, acc33 = b3;

    Index w_co = co_base + ld_row;
    loom::assume(loom::predicate::range(w_co, 0, kCoutV - 1));

    Index xm0 = tm * Index{kLdsStride};
    Index xm1 = (tm + Index{16}) * Index{kLdsStride};
    Index xm2 = (tm + Index{32}) * Index{kLdsStride};
    Index xm3 = (tm + Index{48}) * Index{kLdsStride};
    Index wn0 = tn * Index{kLdsStride};
    Index wn1 = (tn + Index{8}) * Index{kLdsStride};
    Index wn2 = (tn + Index{16}) * Index{kLdsStride};
    Index wn3 = (tn + Index{24}) * Index{kLdsStride};
    Index x_off0 = ld_row * Index{kLdsStride} + ld_k4;
    Index x_off1 = (ld_row + Index{32}) * Index{kLdsStride} + ld_k4;
    Index w_off = ld_row * Index{kLdsStride} + ld_k4;

    for (Index tap = Index{0}; tap < Index{kTaps}; tap = tap + Index{1}) {
      Index kk = phase + tap * Index{kSV};
      loom::assume(loom::predicate::range(kk, 0, kKV - 1));
      Index w_row = kk * Index{kCoutV} + w_co;
      loom::assume(loom::predicate::range(w_row, 0, kKV * kCoutV - 1));

      Index t0 = t_base + ld_row;
      Index t1 = t0 + Index{32};
      bool valid0 = (t0 >= tap) && ((t0 - tap) < in_tokens);
      bool valid1 = (t1 >= tap) && ((t1 - tap) < in_tokens);
      Index src0 = valid0 ? (t0 - tap) : Index{0};
      Index src1 = valid1 ? (t1 - tap) : Index{0};

      for (Index ci0 = Index{0}; ci0 < Index{kCinV}; ci0 = ci0 + Index{kTK}) {
        Index k_idx = ci0 + ld_k4;
        loom::assume(loom::predicate::range(k_idx, 0, kCinV - 4));

        Float4 xv0 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (valid0) {
          loom::assume(loom::predicate::lt(src0, in_tokens));
          xv0 = loom::vector::load<Float4>(iv, loom::type::indices{src0, k_idx});
        }
        Float4 xv1 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (valid1) {
          loom::assume(loom::predicate::lt(src1, in_tokens));
          xv1 = loom::vector::load<Float4>(iv, loom::type::indices{src1, k_idx});
        }
        loom::view::store(xv0[0], x_lds, x_off0);
        loom::view::store(xv0[1], x_lds, x_off0 + Index{1});
        loom::view::store(xv0[2], x_lds, x_off0 + Index{2});
        loom::view::store(xv0[3], x_lds, x_off0 + Index{3});
        loom::view::store(xv1[0], x_lds, x_off1);
        loom::view::store(xv1[1], x_lds, x_off1 + Index{1});
        loom::view::store(xv1[2], x_lds, x_off1 + Index{2});
        loom::view::store(xv1[3], x_lds, x_off1 + Index{3});

        Float4 wv4 = codec_load_w4<WeightT>(wv, w_row, k_idx);
        loom::view::store(wv4[0], w_lds, w_off);
        loom::view::store(wv4[1], w_lds, w_off + Index{1});
        loom::view::store(wv4[2], w_lds, w_off + Index{2});
        loom::view::store(wv4[3], w_lds, w_off + Index{3});

        lds_wg_barrier();

        [[loom::unroll]]
        for (int k = 0; k < 16; ++k) {
          Index ki = Index{k};
          float a0 = loom::view::load(x_lds, xm0 + ki);
          float a1 = loom::view::load(x_lds, xm1 + ki);
          float a2 = loom::view::load(x_lds, xm2 + ki);
          float a3 = loom::view::load(x_lds, xm3 + ki);
          float w0 = loom::view::load(w_lds, wn0 + ki);
          float w1 = loom::view::load(w_lds, wn1 + ki);
          float w2 = loom::view::load(w_lds, wn2 + ki);
          float w3 = loom::view::load(w_lds, wn3 + ki);
          acc00 = loom::scalar::fmaf(a0, w0, acc00);
          acc01 = loom::scalar::fmaf(a0, w1, acc01);
          acc02 = loom::scalar::fmaf(a0, w2, acc02);
          acc03 = loom::scalar::fmaf(a0, w3, acc03);
          acc10 = loom::scalar::fmaf(a1, w0, acc10);
          acc11 = loom::scalar::fmaf(a1, w1, acc11);
          acc12 = loom::scalar::fmaf(a1, w2, acc12);
          acc13 = loom::scalar::fmaf(a1, w3, acc13);
          acc20 = loom::scalar::fmaf(a2, w0, acc20);
          acc21 = loom::scalar::fmaf(a2, w1, acc21);
          acc22 = loom::scalar::fmaf(a2, w2, acc22);
          acc23 = loom::scalar::fmaf(a2, w3, acc23);
          acc30 = loom::scalar::fmaf(a3, w0, acc30);
          acc31 = loom::scalar::fmaf(a3, w1, acc31);
          acc32 = loom::scalar::fmaf(a3, w2, acc32);
          acc33 = loom::scalar::fmaf(a3, w3, acc33);
        }

        lds_wg_barrier();
      }
    }

    Index ot0 = t_base + tm;
    if (ot0 < in_tokens) {
      Index o0 = ot0 * Index{kSV} + phase;
      if (o0 >= first) {
        loom::assume(loom::predicate::lt(o0, out_tokens));
        loom::view::store(acc00, ov, o0, co0);
        loom::view::store(acc01, ov, o0, co1);
        loom::view::store(acc02, ov, o0, co2);
        loom::view::store(acc03, ov, o0, co3);
      }
    }
    Index ot1 = ot0 + Index{16};
    if (ot1 < in_tokens) {
      Index o1 = ot1 * Index{kSV} + phase;
      if (o1 >= first) {
        loom::assume(loom::predicate::lt(o1, out_tokens));
        loom::view::store(acc10, ov, o1, co0);
        loom::view::store(acc11, ov, o1, co1);
        loom::view::store(acc12, ov, o1, co2);
        loom::view::store(acc13, ov, o1, co3);
      }
    }
    Index ot2 = ot0 + Index{32};
    if (ot2 < in_tokens) {
      Index o2 = ot2 * Index{kSV} + phase;
      if (o2 >= first) {
        loom::assume(loom::predicate::lt(o2, out_tokens));
        loom::view::store(acc20, ov, o2, co0);
        loom::view::store(acc21, ov, o2, co1);
        loom::view::store(acc22, ov, o2, co2);
        loom::view::store(acc23, ov, o2, co3);
      }
    }
    Index ot3 = ot0 + Index{48};
    if (ot3 < in_tokens) {
      Index o3 = ot3 * Index{kSV} + phase;
      if (o3 >= first) {
        loom::assume(loom::predicate::lt(o3, out_tokens));
        loom::view::store(acc30, ov, o3, co0);
        loom::view::store(acc31, ov, o3, co1);
        loom::view::store(acc32, ov, o3, co2);
        loom::view::store(acc33, ov, o3, co3);
      }
    }
  }
}

#define TTS_TRANSCONV_KERNEL(sym, Cin, Cout, K, Stride, Scale, Reach)         \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index in_tokens, Index first,                               \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const float> weight,                     \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fallback(Index in_tokens, Index first,                           \
                      loom::type::buffer<const float> input,                  \
                      loom::type::buffer<const float> weight,                 \
                      loom::type::buffer<const float> bias,                   \
                      loom::type::buffer<float> output) {                     \
    f32_transconv_fallback_body<Cin, Cout, K, Stride>(in_tokens, first, input,\
                                                      weight, bias, output);  \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index in_tokens, Index first,                              \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const float> weight,                    \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_transconv_tiled_body<Cin, Cout, K, Stride>(in_tokens, first, input,   \
                                                   weight, bias, output);     \
  }                                                                           \
  [[loom::kernel(config_tts_transconv), loom::symbol(#sym)]]                  \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<float> output) {                                \
    Index in_tokens = codec_decode_window(work) * Index{Scale};               \
    Index first = codec_first_token<Scale * Stride, Reach>(work);             \
    loom::template_apply<sym##_impl>(in_tokens, first, input, weight, bias,   \
                                     output);                                 \
  }

// Latent upsampling ratio 2 (split into two ratio-2 stages at scale 1/2).
#ifndef TTS_CODEC_F16
TTS_TRANSCONV_KERNEL(tts_codec_up0, 1024, 1024, 2, 2, 1, kUp0Reach)
TTS_TRANSCONV_KERNEL(tts_codec_up1, 1024, 1024, 2, 2, 2, kUp1Reach)
// Decoder blocks.
TTS_TRANSCONV_KERNEL(tts_codec_b1_tc, 1536, 768, 16, 8, 4, kB1Reach + 78)
TTS_TRANSCONV_KERNEL(tts_codec_b2_tc, 768, 384, 10, 5, 32, kB2Reach + 78)
TTS_TRANSCONV_KERNEL(tts_codec_b3_tc, 384, 192, 8, 4, 160, kB3Reach + 78)
TTS_TRANSCONV_KERNEL(tts_codec_b4_tc, 192, 96, 6, 3, 640, kB4Reach + 78)
#endif

#ifdef TTS_CODEC_F16
#define TTS_TRANSCONV_F16W_KERNEL(sym, Cin, Cout, K, Stride, Scale, Reach)    \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index in_tokens, Index first,                               \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const Half> weight,                      \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fallback(Index in_tokens, Index first,                           \
                      loom::type::buffer<const float> input,                  \
                      loom::type::buffer<const Half> weight,                  \
                      loom::type::buffer<const float> bias,                   \
                      loom::type::buffer<float> output) {                     \
    f32_transconv_fallback_body<Cin, Cout, K, Stride, Half>(                  \
        in_tokens, first, input, weight, bias, output);                       \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index in_tokens, Index first,                              \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const Half> weight,                     \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_transconv_tiled_body<Cin, Cout, K, Stride, Half>(                     \
        in_tokens, first, input, weight, bias, output);                       \
  }                                                                           \
  [[loom::kernel(config_tts_transconv), loom::symbol(#sym)]]                  \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const Half> weight,                             \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<float> output) {                                \
    Index in_tokens = codec_decode_window(work) * Index{Scale};               \
    Index first = codec_first_token<Scale * Stride, Reach>(work);             \
    loom::template_apply<sym##_impl>(in_tokens, first, input, weight, bias,   \
                                     output);                                 \
  }

TTS_TRANSCONV_F16W_KERNEL(tts_codec_up0_f16w, 1024, 1024, 2, 2, 1, kUp0Reach)
TTS_TRANSCONV_F16W_KERNEL(tts_codec_up1_f16w, 1024, 1024, 2, 2, 2, kUp1Reach)
TTS_TRANSCONV_F16W_KERNEL(tts_codec_b1_tc_f16w, 1536, 768, 16, 8, 4, kB1Reach + 78)
TTS_TRANSCONV_F16W_KERNEL(tts_codec_b2_tc_f16w, 768, 384, 10, 5, 32, kB2Reach + 78)
TTS_TRANSCONV_F16W_KERNEL(tts_codec_b3_tc_f16w, 384, 192, 8, 4, 160, kB3Reach + 78)
TTS_TRANSCONV_F16W_KERNEL(tts_codec_b4_tc_f16w, 192, 96, 6, 3, 640, kB4Reach + 78)
#endif

// --- SnakeBeta activation ------------------------------------------------

template <loom::type::size_type ChannelN, int Scale, int Reach>
[[loom::inline]] void snake_body(loom::type::buffer<unsigned char> work,
                                 loom::type::buffer<const float> input,
                                 loom::type::buffer<const float> alpha,
                                 loom::type::buffer<const float> beta,
                                 loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  constexpr long long kC = static_cast<long long>(ChannelN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, ChannelN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, ChannelN>(
      output, loom::type::indices{tokens});
  auto av = loom::buffer::view<ChannelN>(alpha, {});
  auto bv = loom::buffer::view<ChannelN>(beta, {});
  Index total = tokens * Index{kC};
  Index i = codec_first_token<Scale, Reach>(work) * Index{kC} + grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{kC};
    Index c = i - token * Index{kC};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(c, 0, kC - 1));
    float x = loom::view::load(iv, token, c);
    float a = loom::scalar::approximate::expf(loom::view::load(av, c));
    float b = loom::scalar::approximate::expf(loom::view::load(bv, c));
    float s = loom::scalar::approximate::sinf(x * a);
    float y = x + (s * s) / (b + 1.0e-9f);
    loom::view::store(y, ov, token, c);
  }
}

#define TTS_SNAKE_KERNEL(sym, C, Scale, Reach)                             \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> alpha,                          \
           loom::type::buffer<const float> beta,                           \
           loom::type::buffer<float> output) {                             \
    snake_body<C, Scale, Reach>(work, input, alpha, beta, output);         \
  }

TTS_SNAKE_KERNEL(tts_codec_snake_1536, 1536, 4, kDec0Reach)
TTS_SNAKE_KERNEL(tts_codec_snake_768, 768, 32, kB1Reach + 78)
TTS_SNAKE_KERNEL(tts_codec_snake_384, 384, 160, kB2Reach + 78)
TTS_SNAKE_KERNEL(tts_codec_snake_192, 192, 640, kB3Reach + 78)
TTS_SNAKE_KERNEL(tts_codec_snake_96, 96, 1920, kB4Reach + 78)

// Residual unit add: output = residual + conv2_out.
template <loom::type::size_type ChannelN, int Scale>
[[loom::inline]] void residual_add_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> branch,
    loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  constexpr long long kC = static_cast<long long>(ChannelN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto rv = loom::buffer::view<loom::type::dynamic, ChannelN>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<loom::type::dynamic, ChannelN>(
      branch, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, ChannelN>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kC};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{kC};
    Index c = i - token * Index{kC};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(c, 0, kC - 1));
    float y = loom::view::load(rv, token, c) + loom::view::load(bv, token, c);
    loom::view::store(y, ov, token, c);
  }
}

#define TTS_RESADD_KERNEL(sym, C, Scale)                                   \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<const float> branch,                         \
           loom::type::buffer<float> output) {                             \
    residual_add_body<C, Scale>(work, residual, branch, output);           \
  }

TTS_RESADD_KERNEL(tts_codec_b1_resadd, 768, 32)
TTS_RESADD_KERNEL(tts_codec_b2_resadd, 384, 160)
TTS_RESADD_KERNEL(tts_codec_b3_resadd, 192, 640)
TTS_RESADD_KERNEL(tts_codec_b4_resadd, 96, 1920)

// --- Quantizer codebook decode ------------------------------------------

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_codebook_acc")]]
void tts_codec_codebook_acc(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<unsigned char> streams,
                            loom::type::buffer<const float> embedding_sum,
                            loom::type::buffer<const float> cluster_usage,
                            loom::type::buffer<float> output,
                            int codebook_index, int set_mode) {
  Index row = work_row(work);
  int ctx_start_i = work_word(work, kWorkDecodeCtxStart);
  int window_i = work_word(work, kWorkDecodeWindow);
  Index ctx_start = loom::index::cast(ctx_start_i);
  Index window = loom::index::cast(window_i);
  loom::assume(loom::predicate::range(window, 1, kDecodeMaxWindow));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto ev = loom::buffer::view<kCodecVocab, kCodecCodebookEntryDim>(
      embedding_sum, {});
  auto uv = loom::buffer::view<kCodecVocab>(cluster_usage, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecCodebookEntryDim>(
      output, loom::type::indices{window});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index t = static_cast<Index>(loom::kernel::workgroup::id.x);
       t < window; t = t + task_stride) {
    loom::assume(loom::predicate::lt(t, window));
    Index frame = ctx_start + t;
    loom::assume(loom::predicate::lt(frame, Index{kMaxFrames}));
    loom::assume(loom::predicate::lt(t, window));
    Index code_pos = frame * Index{kCodebooks} + loom::index::cast(codebook_index);
    loom::assume(loom::predicate::range(code_pos, 0,
                                        kMaxFrames * kCodebooks - 1));
    int code = loom::view::load(codes, code_pos);
    loom::assume(loom::predicate::range(code, 0, kCodecVocab - 1));
    Index code_i = loom::index::cast(code);
    loom::assume(loom::predicate::range(code_i, 0, kCodecVocab - 1));
    float usage = loom::view::load(uv, code_i);
    float denom = usage < 1.0e-5f ? 1.0e-5f : usage;
    for (Index d = lane; d < Index{kCodecCodebookEntryDim};
         d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kCodecCodebookEntryDim - 1));
      float value = loom::view::load(ev, code_i, d) / denom;
      if (set_mode == 0) {
        loom::view::store(value, ov, t, d);
      } else {
        float prior = loom::view::load(ov, t, d);
        loom::view::store(prior + value, ov, t, d);
      }
    }
  }
}

// Zero a [window, 256] buffer.
[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_zero256")]]
void tts_codec_zero256(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<float> buffer) {
  Index window = codec_window(work);
  Index total = window * Index{kCodecCodebookEntryDim};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    auto view = loom::buffer::view<loom::type::dynamic>(
        buffer, loom::type::indices{total});
    loom::view::store(0.0f, view, i);
  }
}

// First/rest output projections summed into the decoder latent stream.
[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_quantizer_out")]]
void tts_codec_quantizer_out(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const float> first_acc,
                             loom::type::buffer<const float> rest_acc,
                             loom::type::buffer<const float> w_first,
                             loom::type::buffer<const float> w_rest,
                             loom::type::buffer<float> output) {
  Index window = codec_window(work);
  loom::assume(loom::predicate::range(window, 1, kDecodeMaxWindow));
  auto fv = loom::buffer::view<loom::type::dynamic, kCodecCodebookEntryDim>(
      first_acc, loom::type::indices{window});
  auto rv = loom::buffer::view<loom::type::dynamic, kCodecCodebookEntryDim>(
      rest_acc, loom::type::indices{window});
  auto wf = loom::buffer::view<kCodecCodebookDim, kCodecCodebookEntryDim>(
      w_first, {});
  auto wr = loom::buffer::view<kCodecCodebookDim, kCodecCodebookEntryDim>(
      w_rest, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecCodebookDim>(
      output, loom::type::indices{window});
  Index total = window * Index{kCodecCodebookDim};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index co = task % Index{kCodecCodebookDim};
    Index t = task / Index{kCodecCodebookDim};
    loom::assume(loom::predicate::range(co, 0, kCodecCodebookDim - 1));
    loom::assume(loom::predicate::lt(t, window));
    float acc = 0.0f;
    for (Index d = lane; d < Index{kCodecCodebookEntryDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kCodecCodebookEntryDim - 1));
      acc = acc + loom::view::load(wf, co, d) * loom::view::load(fv, t, d) +
            loom::view::load(wr, co, d) * loom::view::load(rv, t, d);
    }
    float sum = loom::kernel::workgroup::reduce::addf(acc);
    if (lane == Index{0}) {
      loom::view::store(sum, ov, t, co);
    }
  }
}

// --- Transformer RoPE + attention ---------------------------------------

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_rope")]]
void tts_codec_rope(loom::type::buffer<unsigned char> work,
                    loom::type::buffer<const float> input,
                    loom::type::buffer<float> output) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto iv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kCodecHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{kCodecHeads};
    Index head = task % Index{kCodecHeads};
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index base = head * Index{kCodecHeadDim};
    for (Index i = lane; i < Index{kCodecHeadDim / 2}; i = i + lanes) {
      loom::assume(loom::predicate::range(i, 0, kCodecHeadDim / 2 - 1));
      Index c1 = base + i;
      Index c2 = base + i + Index{kCodecHeadDim / 2};
      float x1 = loom::view::load(iv, t, c1);
      float x2 = loom::view::load(iv, t, c2);
      // theta = 10000 over head_dim 64.
      float freq = loom::scalar::approximate::expf(
          -0.28782313662425575f *
          static_cast<float>(loom::index::cast<int>(i)));
      float angle = static_cast<float>(loom::index::cast<int>(t)) * freq;
      float c = loom::scalar::approximate::cosf(angle);
      float s = loom::scalar::approximate::sinf(angle);
      loom::view::store(x1 * c - x2 * s, ov, t, c1);
      loom::view::store(x2 * c + x1 * s, ov, t, c2);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_attn_scores")]]
void tts_codec_attn_scores(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const float> q,
                           loom::type::buffer<const float> k,
                           loom::type::buffer<float> scores) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto qv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      k, loom::type::indices{tokens});
  auto sv = loom::buffer::view<loom::type::dynamic, kCodecHeads,
                               loom::type::dynamic>(
      scores, loom::type::indices{tokens, tokens});
  Index window_n = Index{kCodecSlidingWindow};
  Index total = tokens * Index{kCodecHeads} * window_n;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index offset = task % window_n;
    Index th = task / window_n;
    Index head = th % Index{kCodecHeads};
    Index t = th / Index{kCodecHeads};
    loom::assume(loom::predicate::range(t, 0, kDecodeMaxWindow - 1));
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index j_start = t >= Index{kCodecSlidingWindow - 1}
                        ? t - Index{kCodecSlidingWindow - 1}
                        : Index{0};
    Index j = j_start + offset;
    if (j <= t) {
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      Index head_base = head * Index{kCodecHeadDim};
      float acc = 0.0f;
      for (Index d = lane; d < Index{kCodecHeadDim}; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kCodecHeadDim - 1));
        Index c = head_base + d;
        loom::assume(loom::predicate::range(c, 0,
                                            kCodecHeads * kCodecHeadDim - 1));
        acc = acc + loom::view::load(qv, t, c) * loom::view::load(kv, j, c);
      }
      float dot = loom::kernel::workgroup::reduce::addf(acc);
      if (lane == Index{0}) {
        loom::view::store(dot * 0.125f, sv, t, head, j);
      }
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_attn_softmax")]]
void tts_codec_attn_softmax(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<float> weights) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto wv = loom::buffer::view<loom::type::dynamic, kCodecHeads,
                               loom::type::dynamic>(
      weights, loom::type::indices{tokens, tokens});
  Index total = tokens * Index{kCodecHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{kCodecHeads};
    Index head = task % Index{kCodecHeads};
    loom::assume(loom::predicate::range(t, 0, kDecodeMaxWindow - 1));
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index j_start = t >= Index{kCodecSlidingWindow - 1}
                        ? t - Index{kCodecSlidingWindow - 1}
                        : Index{0};
    Index count = t - j_start + Index{1};
    float local_max = -3.0e38f;
    for (Index jj = lane; jj < count; jj = jj + lanes) {
      loom::assume(loom::predicate::lt(jj, count));
      Index j = j_start + jj;
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      float v = loom::view::load(wv, t, head, j);
      if (v > local_max) local_max = v;
    }
    float max_score = loom::kernel::workgroup::reduce::maxnumf(local_max);
    float local_sum = 0.0f;
    for (Index jj = lane; jj < count; jj = jj + lanes) {
      loom::assume(loom::predicate::lt(jj, count));
      Index j = j_start + jj;
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      float v = loom::view::load(wv, t, head, j);
      local_sum = local_sum +
                  loom::scalar::approximate::expf(v - max_score);
    }
    float sum_exp = loom::kernel::workgroup::reduce::addf(local_sum);
    float inv = 1.0f / sum_exp;
    for (Index jj = lane; jj < count; jj = jj + lanes) {
      loom::assume(loom::predicate::lt(jj, count));
      Index j = j_start + jj;
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      float v = loom::view::load(wv, t, head, j);
      float p = loom::scalar::approximate::expf(v - max_score) * inv;
      loom::view::store(p, wv, t, head, j);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_attn_values")]]
void tts_codec_attn_values(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const float> weights,
                           loom::type::buffer<const float> v,
                           loom::type::buffer<float> output) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto vv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      v, loom::type::indices{tokens});
  auto wv = loom::buffer::view<loom::type::dynamic, kCodecHeads,
                               loom::type::dynamic>(
      weights, loom::type::indices{tokens, tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kCodecHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{kCodecHeads};
    Index head = task % Index{kCodecHeads};
    loom::assume(loom::predicate::range(t, 0, kDecodeMaxWindow - 1));
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index head_base = head * Index{kCodecHeadDim};
    Index j_start = t >= Index{kCodecSlidingWindow - 1}
                        ? t - Index{kCodecSlidingWindow - 1}
                        : Index{0};
    for (Index d = lane; d < Index{kCodecHeadDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kCodecHeadDim - 1));
      float acc = 0.0f;
      for (Index j = j_start; j <= t; j = j + Index{1}) {
        loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
        loom::assume(loom::predicate::lt(j, tokens));
        float p = loom::view::load(wv, t, head, j);
        Index c = head_base + d;
        loom::assume(loom::predicate::range(c, 0,
                                            kCodecHeads * kCodecHeadDim - 1));
        acc = acc + p * loom::view::load(vv, j, c);
      }
      Index out_c = head_base + d;
      loom::assume(loom::predicate::range(out_c, 0,
                                          kCodecHeads * kCodecHeadDim - 1));
      loom::view::store(acc, ov, t, out_c);
    }
  }
}

// --- Final waveform readout ---------------------------------------------

[[loom::inline]] void tts_codec_readout_fallback_core(
    Index tokens, Index skip_samples, Index out_samples,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> conv_weight,
    loom::type::buffer<const float> conv_bias,
    loom::type::buffer<float> output, Offset out_offset) {
  loom::assume(loom::predicate::range(
      tokens, 1, kDecodeCompactMax * kCodecSamplesPerFrame));
  loom::assume(loom::predicate::range(
      out_samples, 1, kDecodeChunkFrames * kCodecSamplesPerFrame));
  auto iv = loom::buffer::view<loom::type::dynamic, 96>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<1, 96, 7>(conv_weight, {});
  auto bv = loom::buffer::view<1>(conv_bias, {});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, out_offset, loom::type::indices{out_samples});
  for (Index i = grid_index(); i < out_samples; i = i + grid_stride()) {
    loom::assume(loom::predicate::ge(i, Index{0}));
    loom::assume(loom::predicate::lt(i, out_samples));
    Index o = skip_samples + i;
    loom::assume(loom::predicate::ge(o, Index{0}));
    loom::assume(loom::predicate::lt(o, tokens));
    float acc = loom::view::load(bv, Index{0});
    for (Index kk = Index{0}; kk < Index{7}; kk = kk + Index{1}) {
      Index off = Index{6} - kk;
      if (o >= off) {
        Index tt = o - off;
        loom::assume(loom::predicate::ge(tt, Index{0}));
        loom::assume(loom::predicate::lt(tt, tokens));
        for (Index c = Index{0}; c < Index{96}; c = c + Index{1}) {
          loom::assume(loom::predicate::range(c, 0, 95));
          acc = loom::scalar::fmaf(loom::view::load(iv, tt, c),
                                   loom::view::load(wv, Index{0}, c, kk), acc);
        }
      }
    }
    if (acc > 1.0f) acc = 1.0f;
    if (acc < -1.0f) acc = -1.0f;
    loom::view::store(acc, ov, i);
  }
}

// 4-wave (128-thread) coalesced LDS-staged waveform readout (96 -> 1, k=7).
// Stages all 672 weights (2.69 KB) once in LDS, loads 38x96 input tiles via
// coalesced Float4 global reads (14.6 KB LDS), computes 32 output samples per
// tile (4 threads/sample x 24 channels), and reduces with 4-lane hardware
// subgroup::reduce::addf<4>.
[[loom::inline]] void tts_codec_readout_tiled_core(
    Index tokens, Index skip_samples, Index out_samples,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> conv_weight,
    loom::type::buffer<const float> conv_bias,
    loom::type::buffer<float> output, Offset out_offset) {
  loom::assume(loom::predicate::range(
      tokens, 1, kDecodeCompactMax * kCodecSamplesPerFrame));
  loom::assume(loom::predicate::range(
      out_samples, 1, kDecodeChunkFrames * kCodecSamplesPerFrame));
  auto iv = loom::buffer::view<loom::type::dynamic, 96>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<1, 96, 7>(conv_weight, {});
  auto bv = loom::buffer::view<1>(conv_bias, {});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, out_offset, loom::type::indices{out_samples});

  auto* w_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{7 * 96});
  auto w_lds = loom::buffer::view<7 * 96>(w_lds_storage, {});
  auto* x_lds_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{38 * 96});
  auto x_lds = loom::buffer::view<38 * 96>(x_lds_storage, {});

  Index tid = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(tid, 0, 127));
  Index s_local = tid / Index{4};
  Index c_part = tid % Index{4};
  Index c_start = c_part * Index{24};
  loom::assume(loom::predicate::range(s_local, 0, 31));
  loom::assume(loom::predicate::range(c_part, 0, 3));

  // Stage and transpose [1, 96, 7] -> w_lds[7, 96] once per workgroup.
  for (Index idx = tid; idx < Index{672}; idx = idx + Index{128}) {
    loom::assume(loom::predicate::range(idx, 0, 671));
    Index c = idx % Index{96};
    Index kk = idx / Index{96};
    loom::assume(loom::predicate::range(c, 0, 95));
    loom::assume(loom::predicate::range(kk, 0, 6));
    float w = loom::view::load(wv, Index{0}, c, kk);
    loom::view::store(w, w_lds, kk * Index{96} + c);
  }
  float bias_val = loom::view::load(bv, Index{0});
  lds_wg_barrier();

  Index n_tiles = (out_samples + Index{31}) / Index{32};
  Index wg_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index tile = static_cast<Index>(loom::kernel::workgroup::id.x);
       tile < n_tiles; tile = tile + wg_stride) {
    loom::assume(loom::predicate::lt(tile, n_tiles));
    Index base_i = tile * Index{32};
    Index base_o = skip_samples + base_i;

    // Coalesced Float4 load of 38 frames x 96 channels (912 Float4 vectors).
    for (Index v = tid; v < Index{912}; v = v + Index{128}) {
      loom::assume(loom::predicate::range(v, 0, 911));
      Index r = v / Index{24};
      Index c4 = (v % Index{24}) * Index{4};
      loom::assume(loom::predicate::range(r, 0, 37));
      loom::assume(loom::predicate::range(c4, 0, 92));
      bool valid = (base_o + r >= Index{6}) && ((base_o + r - Index{6}) < tokens);
      Float4 xv = {0.0f, 0.0f, 0.0f, 0.0f};
      if (valid) {
        Index tt = base_o + r - Index{6};
        loom::assume(loom::predicate::ge(tt, Index{0}));
        loom::assume(loom::predicate::lt(tt, tokens));
        xv = loom::vector::load<Float4>(iv, loom::type::indices{tt, c4});
      }
      Index x_off = r * Index{96} + c4;
      loom::view::store(xv[0], x_lds, x_off);
      loom::view::store(xv[1], x_lds, x_off + Index{1});
      loom::view::store(xv[2], x_lds, x_off + Index{2});
      loom::view::store(xv[3], x_lds, x_off + Index{3});
    }
    lds_wg_barrier();

    float acc = 0.0f;
    [[loom::unroll]]
    for (int kk = 0; kk < 7; ++kk) {
      Index x_row = (s_local + Index{kk}) * Index{96} + c_start;
      Index w_row = Index{kk * 96} + c_start;
      [[loom::unroll]]
      for (int cc = 0; cc < 24; ++cc) {
        Index cci = Index{cc};
        acc = loom::scalar::fmaf(loom::view::load(x_lds, x_row + cci),
                                 loom::view::load(w_lds, w_row + cci), acc);
      }
    }
    float sum = loom::kernel::subgroup::reduce::addf<4>(acc);
    if (c_part == Index{0}) {
      Index out_i = base_i + s_local;
      if (out_i < out_samples) {
        loom::assume(loom::predicate::ge(out_i, Index{0}));
        loom::assume(loom::predicate::lt(out_i, out_samples));
        float y = sum + bias_val;
        if (y > 1.0f) y = 1.0f;
        if (y < -1.0f) y = -1.0f;
        loom::view::store(y, ov, out_i);
      }
    }
    lds_wg_barrier();
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.codec_readout")
void tts_codec_readout_impl(Index tokens, Index skip_samples, Index out_samples,
                            loom::type::buffer<const float> input,
                            loom::type::buffer<const float> conv_weight,
                            loom::type::buffer<const float> conv_bias,
                            loom::type::buffer<float> output,
                            Offset out_offset);

LOOM_DEVICE LOOM_TEMPLATE_DEF(tts_codec_readout_impl)
[[loom::priority(1)]]
void tts_codec_readout_fb(Index tokens, Index skip_samples, Index out_samples,
                          loom::type::buffer<const float> input,
                          loom::type::buffer<const float> conv_weight,
                          loom::type::buffer<const float> conv_bias,
                          loom::type::buffer<float> output,
                          Offset out_offset) {
  tts_codec_readout_fallback_core(tokens, skip_samples, out_samples, input,
                                  conv_weight, conv_bias, output, out_offset);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(tts_codec_readout_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void tts_codec_readout_tiled(Index tokens, Index skip_samples,
                             Index out_samples,
                             loom::type::buffer<const float> input,
                             loom::type::buffer<const float> conv_weight,
                             loom::type::buffer<const float> conv_bias,
                             loom::type::buffer<float> output,
                             Offset out_offset)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  tts_codec_readout_tiled_core(tokens, skip_samples, out_samples, input,
                               conv_weight, conv_bias, output, out_offset);
}

[[loom::kernel(config_tts_codec_wg128), loom::symbol("tts_codec_readout")]]
void tts_codec_readout(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<const float> input,
                       loom::type::buffer<const float> conv_weight,
                       loom::type::buffer<const float> conv_bias,
                       loom::type::buffer<unsigned char> output) {
  int new_frames_i = work_word(work, kWorkDecodeNew);
  int ctx_start_i = work_word(work, kWorkDecodeCtxStart);
  int window_i = work_word(work, kWorkDecodeWindow);
  int slice_i = work_word(work, kWorkDecodeSlice);
  int start_i = work_word(work, kWorkDecodeStart);
  Index new_frames = loom::index::cast(new_frames_i);
  Index window = loom::index::cast(window_i);
  Index slice = loom::index::cast(slice_i);
  loom::assume(loom::predicate::range(window, 1, kDecodeMaxWindow));
  loom::assume(loom::predicate::range(slice, 0, kDecodeMaxWindow - 1));
  loom::assume(loom::predicate::range(new_frames, 1, kDecodeChunkFrames));
  int new_start_i = start_i - ctx_start_i;
  int skip_frames_i = new_start_i - slice_i;
  loom::assume(loom::predicate::range(skip_frames_i, 0, kDecodeCompactMax - 1));
  Index skip_samples =
      loom::index::cast(skip_frames_i) * Index{kCodecSamplesPerFrame};
  Index tokens = codec_decode_window(work) * Index{kCodecSamplesPerFrame};
  Index out_samples = new_frames * Index{kCodecSamplesPerFrame};
  loom::template_apply<tts_codec_readout_impl>(
      tokens, skip_samples, out_samples, input, conv_weight, conv_bias,
      loom::buffer::cast<float>(output), Offset{kOutputHeaderBytes});
}
