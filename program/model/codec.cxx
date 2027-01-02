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

// --- F32 linear projections (tokens = window_frames * Scale) -------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int Scale, bool HasBias>
[[loom::inline]] void f32_linear_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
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
      Float4 w = loom::vector::load<Float4>(
          wv, loom::type::indices{row, c});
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
TTS_F32_LINEAR_KERNEL(tts_codec_cn_pw1, 4096, 1024, 1, 4, true)
TTS_F32_LINEAR_KERNEL(tts_codec_cn_pw2, 1024, 4096, 0, 4, true)
// ConvNeXt kernels at the first 2x upsample rate.
TTS_F32_LINEAR_KERNEL(tts_codec_cn2_pw1, 4096, 1024, 1, 2, true)
TTS_F32_LINEAR_KERNEL(tts_codec_cn2_pw2, 1024, 4096, 0, 2, true)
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

template <loom::type::size_type RowsN, loom::type::size_type ColsN, int Scale>
[[loom::inline]] void f32_linear_resadd_scale_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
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
      Float4 w = loom::vector::load<Float4>(
          wv, loom::type::indices{row, c});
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

TTS_LINEAR_ADD_KERNEL(tts_codec_cn_pw2_add, 1024, 4096, 4)
TTS_LINEAR_ADD_KERNEL(tts_codec_cn2_pw2_add, 1024, 4096, 2)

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
          bool HasBias, int Scale>
[[loom::inline]] void f32_conv_tiled_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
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
      Index t0 = base_t + lane_t;
      if (t0 < tokens) {
        loom::view::store(acc0, ov, t0, co);
      }
      Index t1 = t0 + Index{8};
      if (t1 < tokens) {
        loom::view::store(acc1, ov, t1, co);
      }
      Index t2 = t0 + Index{16};
      if (t2 < tokens) {
        loom::view::store(acc2, ov, t2, co);
      }
      Index t3 = t0 + Index{24};
      if (t3 < tokens) {
        loom::view::store(acc3, ov, t3, co);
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
    f32_conv_tiled_body<CinN, CoutN, KernelN, DilationN, HasBias, Scale>(
        work, input, weight, bias, output);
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
// decoder.0: 1024 -> 1536, k7 (scale 4).
TTS_CONV_KERNEL(tts_codec_dec0, 1024, 1536, 7, 1, 1, true, 4)
// ConvNeXt depthwise k7 at scale 2 and 4.
TTS_CONV_KERNEL(tts_codec_cn2_dw, 1024, 1024, 7, 1, 1024, true, 2)
TTS_CONV_KERNEL(tts_codec_cn_dw, 1024, 1024, 7, 1, 1024, true, 4)
// Decoder residual units: conv1 k7 dilated and conv2 k1.
TTS_CONV_KERNEL(tts_codec_b1_r_d1_c1, 768, 768, 7, 1, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b1_r_d3_c1, 768, 768, 7, 3, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b1_r_d9_c1, 768, 768, 7, 9, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b2_r_d1_c1, 384, 384, 7, 1, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b2_r_d3_c1, 384, 384, 7, 3, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b2_r_d9_c1, 384, 384, 7, 9, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b3_r_d1_c1, 192, 192, 7, 1, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b3_r_d3_c1, 192, 192, 7, 3, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b3_r_d9_c1, 192, 192, 7, 9, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b4_r_d1_c1, 96, 96, 7, 1, 1, true, 1920)
TTS_CONV_KERNEL(tts_codec_b4_r_d3_c1, 96, 96, 7, 3, 1, true, 1920)
TTS_CONV_KERNEL(tts_codec_b4_r_d9_c1, 96, 96, 7, 9, 1, true, 1920)
// Pointwise conv2 kernels for the residual units.
TTS_CONV_KERNEL(tts_codec_b1_r_c2, 768, 768, 1, 1, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b2_r_c2, 384, 384, 1, 1, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b3_r_c2, 192, 192, 1, 1, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b4_r_c2, 96, 96, 1, 1, 1, true, 1920)

// --- Fused conv epilogues (SnakeBeta / residual add) ---------------------

// The order of the additions is part of the contract, because it decides the
// last bit: bias, then the input channels in ascending order, and the taps of
// each channel in ascending order. Multiply and add round separately. Both
// bodies below keep it.

// Four waves per workgroup where a wave has 32 lanes.
static loom::kernel::configuration config_tts_codec_tiles() {
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

// What follows a sum: the residual, SnakeBeta with a = exp(alpha) and
// d = exp(beta) + 1e-9, and the store.
template <bool HasResidual, bool PostSnake, typename OutputView>
[[loom::inline]] void store_conv_sample(OutputView output, Index t, Index co,
                                        float sum, float residual, float a,
                                        float d) {
  float y = sum;
  if constexpr (HasResidual) {
    y = residual + y;
  }
  if constexpr (PostSnake) {
    float s = loom::scalar::approximate::sinf(y * a);
    y = y + (s * s) / d;
  }
  loom::view::store(y, output, t, co);
}

// Portable body: one lane per output sample.
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          bool HasResidual, bool PostSnake>
[[loom::inline]] void f32_conv_fused_fallback_body(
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
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, CinN, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  Index total = tokens * Index{kCoutV};
  for (Index i = grid_index(); i < total; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, total));
    Index t = i / Index{kCoutV};
    Index co = i - t * Index{kCoutV};
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    float acc = loom::view::load(bv, co);
    for (Index ci = Index{0}; ci < Index{kCinV}; ci = ci + Index{1}) {
      loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
      for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
        Index off = (Index{kKV - 1} - kk) * Index{kDV};
        if (t >= off) {
          Index src = t - off;
          loom::assume(loom::predicate::ge(src, Index{0}));
          loom::assume(loom::predicate::lt(src, tokens));
          acc = acc + loom::view::load(iv, src, ci) *
                          loom::view::load(wv, co, ci, kk);
        }
      }
    }
    float r = 0.0f;
    if constexpr (HasResidual) {
      auto rv = loom::buffer::view<loom::type::dynamic, CoutN>(
          residual, loom::type::indices{tokens});
      r = loom::view::load(rv, t, co);
    }
    float a = 0.0f;
    float d = 0.0f;
    if constexpr (PostSnake) {
      auto av = loom::buffer::view<CoutN>(alpha, {});
      auto betav = loom::buffer::view<CoutN>(beta, {});
      a = loom::scalar::approximate::expf(loom::view::load(av, co));
      d = loom::scalar::approximate::expf(loom::view::load(betav, co)) +
          1.0e-9f;
    }
    store_conv_sample<HasResidual, PostSnake>(ov, t, co, acc, r, a, d);
  }
}

// Four input channels of one time, or zeros for a time outside the input.
template <typename InputView>
[[loom::inline]] Float4 load_conv_input(InputView input, Index tokens,
                                        bool valid, Index t, Index channel) {
  Float4 x = {0.0f, 0.0f, 0.0f, 0.0f};
  if (valid) {
    loom::assume(loom::predicate::ge(t, Index{0}));
    loom::assume(loom::predicate::lt(t, tokens));
    x = loom::vector::load<Float4>(input, loom::type::indices{t, channel});
  }
  return x;
}

// Copies four values to workgroup memory.
template <typename StagedView>
[[loom::inline]] void stage_float4(Float4 values, StagedView staged,
                                   Index offset) {
  loom::view::store(values[0], staged, offset);
  loom::view::store(values[1], staged, offset + Index{1});
  loom::view::store(values[2], staged, offset + Index{2});
  loom::view::store(values[3], staged, offset + Index{3});
}

// gfx11 wave32 body. A workgroup of four waves computes 64 times x 32 output
// channels, 16 sums per lane. It copies 16 input channels at a time to
// workgroup memory, with all their taps, because the taps of a channel are
// added before the next channel. The rows there are one element longer than
// their data, so that the reads of a wave fall into different banks.
// A tap before the first input adds 0 * w. Precondition: weights are finite
// and biases are non-zero (so 0 * w cannot produce NaN or -0.0f).
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          bool HasResidual, bool PostSnake>
[[loom::inline]] void f32_conv_fused_tiled_body(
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
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  constexpr long long kPad = (kKV - 1) * kDV;
  static_assert(kCinV % 16 == 0, "CinN must be a multiple of 16");
  static_assert(kCoutV % 32 == 0, "CoutN must be a multiple of 32");
  static_assert(kKV == 1 || kKV == 7, "KernelN must be 1 or 7");
  static_assert(kPad <= 64, "the staged input has at most 128 rows");
  constexpr long long kTM = 64;
  constexpr long long kTN = 32;
  constexpr long long kTK = 16;
  constexpr long long kRows = kTM + kPad;
  constexpr long long kLdsRows = (kRows + 31) / 32 * 32;
  constexpr long long kXStride = kTK + 1;
  constexpr long long kWStride = kTK * kKV + 1;
  constexpr long long kNTiles = kCoutV / kTN;
  // The inner loop is unrolled over the 16 channels if there is one tap, else
  // over the taps of one channel.
  constexpr long long kStepChannels = kKV == 1 ? kTK : 1;
  constexpr int kSteps = static_cast<int>(kStepChannels * kKV);
  constexpr int kTaps = static_cast<int>(kKV);

  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, CinN * KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});

  auto* x_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kLdsRows * kXStride});
  auto x_lds = loom::buffer::view<kLdsRows * kXStride>(x_storage, {});
  auto* w_storage = loom::buffer::alloca<
      float, loom::memory_space::workgroup, 16>(Index{kTN * kWStride});
  auto w_lds = loom::buffer::view<kTN * kWStride>(w_storage, {});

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
  Index xm = tm * Index{kXStride};
  Index wn = tn * Index{kWStride};
  Index x_off = ld_row * Index{kXStride} + ld_k4;
  Index w_off = ld_row * Index{kWStride} + ld_k4;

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
    Index ot0 = t_base + tm;
    Index ot1 = ot0 + Index{16};
    Index ot2 = ot0 + Index{32};
    Index ot3 = ot0 + Index{48};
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

    // The end of the tile needs these. They are loaded here, so that the sums
    // hide the latency. The residual may be the output buffer: a lane reads
    // and writes the same samples there, and no other lane does.
    float alpha0 = 0.0f, alpha1 = 0.0f, alpha2 = 0.0f, alpha3 = 0.0f;
    float beta0 = 0.0f, beta1 = 0.0f, beta2 = 0.0f, beta3 = 0.0f;
    if constexpr (PostSnake) {
      auto av = loom::buffer::view<CoutN>(alpha, {});
      auto betav = loom::buffer::view<CoutN>(beta, {});
      alpha0 = loom::view::load(av, co0);
      alpha1 = loom::view::load(av, co1);
      alpha2 = loom::view::load(av, co2);
      alpha3 = loom::view::load(av, co3);
      beta0 = loom::view::load(betav, co0);
      beta1 = loom::view::load(betav, co1);
      beta2 = loom::view::load(betav, co2);
      beta3 = loom::view::load(betav, co3);
    }
    float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
    float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f, r23 = 0.0f;
    float r30 = 0.0f, r31 = 0.0f, r32 = 0.0f, r33 = 0.0f;
    if constexpr (HasResidual) {
      auto rv = loom::buffer::view<loom::type::dynamic, CoutN>(
          residual, loom::type::indices{tokens});
      if (ot0 < tokens) {
        loom::assume(loom::predicate::lt(ot0, tokens));
        r00 = loom::view::load(rv, ot0, co0);
        r01 = loom::view::load(rv, ot0, co1);
        r02 = loom::view::load(rv, ot0, co2);
        r03 = loom::view::load(rv, ot0, co3);
      }
      if (ot1 < tokens) {
        loom::assume(loom::predicate::lt(ot1, tokens));
        r10 = loom::view::load(rv, ot1, co0);
        r11 = loom::view::load(rv, ot1, co1);
        r12 = loom::view::load(rv, ot1, co2);
        r13 = loom::view::load(rv, ot1, co3);
      }
      if (ot2 < tokens) {
        loom::assume(loom::predicate::lt(ot2, tokens));
        r20 = loom::view::load(rv, ot2, co0);
        r21 = loom::view::load(rv, ot2, co1);
        r22 = loom::view::load(rv, ot2, co2);
        r23 = loom::view::load(rv, ot2, co3);
      }
      if (ot3 < tokens) {
        loom::assume(loom::predicate::lt(ot3, tokens));
        r30 = loom::view::load(rv, ot3, co0);
        r31 = loom::view::load(rv, ot3, co1);
        r32 = loom::view::load(rv, ot3, co2);
        r33 = loom::view::load(rv, ot3, co3);
      }
    }

    float acc00 = b0, acc01 = b1, acc02 = b2, acc03 = b3;
    float acc10 = b0, acc11 = b1, acc12 = b2, acc13 = b3;
    float acc20 = b0, acc21 = b1, acc22 = b2, acc23 = b3;
    float acc30 = b0, acc31 = b1, acc32 = b2, acc33 = b3;

    // Row r of the staged input is time t_base + r - kPad. A lane copies the
    // rows ld_row, ld_row + 32 and so on.
    Index s0 = t_base + ld_row;
    Index s1 = s0 + Index{32};
    Index s2 = s0 + Index{64};
    Index s3 = s0 + Index{96};
    bool valid0 = (s0 >= Index{kPad}) && ((s0 - Index{kPad}) < tokens);
    bool valid1 = (s1 >= Index{kPad}) && ((s1 - Index{kPad}) < tokens);
    bool valid2 = (ld_row + Index{64} < Index{kRows}) &&
                  (s2 >= Index{kPad}) && ((s2 - Index{kPad}) < tokens);
    bool valid3 = (ld_row + Index{96} < Index{kRows}) &&
                  (s3 >= Index{kPad}) && ((s3 - Index{kPad}) < tokens);
    Index t0 = valid0 ? (s0 - Index{kPad}) : Index{0};
    Index t1 = valid1 ? (s1 - Index{kPad}) : Index{0};
    Index t2 = valid2 ? (s2 - Index{kPad}) : Index{0};
    Index t3 = valid3 ? (s3 - Index{kPad}) : Index{0};
    Index w_co = co_base + ld_row;
    loom::assume(loom::predicate::range(w_co, 0, kCoutV - 1));

    for (Index ci0 = Index{0}; ci0 < Index{kCinV}; ci0 = ci0 + Index{kTK}) {
      Index channel = ci0 + ld_k4;
      loom::assume(loom::predicate::range(channel, 0, kCinV - 4));
      Index w_col = ci0 * Index{kKV} + ld_k4;
      loom::assume(loom::predicate::range(
          w_col, 0, kCinV * kKV - 4 - (kKV - 1) * 16));

      // All loads come before the first store, so that they overlap.
      Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
      Float4 xs0 = load_conv_input(iv, tokens, valid0, t0, channel);
      Float4 xs1 = load_conv_input(iv, tokens, valid1, t1, channel);
      Float4 xs2 = zero;
      Float4 xs3 = zero;
      if constexpr (kLdsRows > 64) {
        xs2 = load_conv_input(iv, tokens, valid2, t2, channel);
      }
      if constexpr (kLdsRows > 96) {
        xs3 = load_conv_input(iv, tokens, valid3, t3, channel);
      }
      Float4 ws0 = loom::vector::load<Float4>(
          wv, loom::type::indices{w_co, w_col});
      Float4 ws1 = zero;
      Float4 ws2 = zero;
      Float4 ws3 = zero;
      Float4 ws4 = zero;
      Float4 ws5 = zero;
      Float4 ws6 = zero;
      if constexpr (kKV == 7) {
        ws1 = loom::vector::load<Float4>(
            wv, loom::type::indices{w_co, w_col + Index{16}});
        ws2 = loom::vector::load<Float4>(
            wv, loom::type::indices{w_co, w_col + Index{32}});
        ws3 = loom::vector::load<Float4>(
            wv, loom::type::indices{w_co, w_col + Index{48}});
        ws4 = loom::vector::load<Float4>(
            wv, loom::type::indices{w_co, w_col + Index{64}});
        ws5 = loom::vector::load<Float4>(
            wv, loom::type::indices{w_co, w_col + Index{80}});
        ws6 = loom::vector::load<Float4>(
            wv, loom::type::indices{w_co, w_col + Index{96}});
      }
      stage_float4(xs0, x_lds, x_off);
      stage_float4(xs1, x_lds, x_off + Index{32 * kXStride});
      if constexpr (kLdsRows > 64) {
        stage_float4(xs2, x_lds, x_off + Index{64 * kXStride});
      }
      if constexpr (kLdsRows > 96) {
        stage_float4(xs3, x_lds, x_off + Index{96 * kXStride});
      }
      stage_float4(ws0, w_lds, w_off);
      if constexpr (kKV == 7) {
        stage_float4(ws1, w_lds, w_off + Index{16});
        stage_float4(ws2, w_lds, w_off + Index{32});
        stage_float4(ws3, w_lds, w_off + Index{48});
        stage_float4(ws4, w_lds, w_off + Index{64});
        stage_float4(ws5, w_lds, w_off + Index{80});
        stage_float4(ws6, w_lds, w_off + Index{96});
      }

      lds_wg_barrier();

      for (Index c = Index{0}; c < Index{kTK}; c = c + Index{kStepChannels}) {
        Index x_first = xm + c;
        Index w_first = wn + c * Index{kKV};
        [[loom::unroll]]
        for (int step = 0; step < kSteps; ++step) {
          int ci = step / kTaps;
          int tap = step - ci * kTaps;
          Index xo = x_first + Index{ci} + Index{tap} * Index{kDV * kXStride};
          Index wo = w_first + Index{step};
          float x0 = loom::view::load(x_lds, xo);
          float x1 = loom::view::load(x_lds, xo + Index{16 * kXStride});
          float x2 = loom::view::load(x_lds, xo + Index{32 * kXStride});
          float x3 = loom::view::load(x_lds, xo + Index{48 * kXStride});
          float w0 = loom::view::load(w_lds, wo);
          float w1 = loom::view::load(w_lds, wo + Index{8 * kWStride});
          float w2 = loom::view::load(w_lds, wo + Index{16 * kWStride});
          float w3 = loom::view::load(w_lds, wo + Index{24 * kWStride});
          acc00 = acc00 + x0 * w0;
          acc01 = acc01 + x0 * w1;
          acc02 = acc02 + x0 * w2;
          acc03 = acc03 + x0 * w3;
          acc10 = acc10 + x1 * w0;
          acc11 = acc11 + x1 * w1;
          acc12 = acc12 + x1 * w2;
          acc13 = acc13 + x1 * w3;
          acc20 = acc20 + x2 * w0;
          acc21 = acc21 + x2 * w1;
          acc22 = acc22 + x2 * w2;
          acc23 = acc23 + x2 * w3;
          acc30 = acc30 + x3 * w0;
          acc31 = acc31 + x3 * w1;
          acc32 = acc32 + x3 * w2;
          acc33 = acc33 + x3 * w3;
        }
      }

      lds_wg_barrier();
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if constexpr (PostSnake) {
      a0 = loom::scalar::approximate::expf(alpha0);
      a1 = loom::scalar::approximate::expf(alpha1);
      a2 = loom::scalar::approximate::expf(alpha2);
      a3 = loom::scalar::approximate::expf(alpha3);
      d0 = loom::scalar::approximate::expf(beta0) + 1.0e-9f;
      d1 = loom::scalar::approximate::expf(beta1) + 1.0e-9f;
      d2 = loom::scalar::approximate::expf(beta2) + 1.0e-9f;
      d3 = loom::scalar::approximate::expf(beta3) + 1.0e-9f;
    }
    if (ot0 < tokens) {
      loom::assume(loom::predicate::lt(ot0, tokens));
      store_conv_sample<HasResidual, PostSnake>(ov, ot0, co0, acc00, r00, a0,
                                                d0);
      store_conv_sample<HasResidual, PostSnake>(ov, ot0, co1, acc01, r01, a1,
                                                d1);
      store_conv_sample<HasResidual, PostSnake>(ov, ot0, co2, acc02, r02, a2,
                                                d2);
      store_conv_sample<HasResidual, PostSnake>(ov, ot0, co3, acc03, r03, a3,
                                                d3);
    }
    if (ot1 < tokens) {
      loom::assume(loom::predicate::lt(ot1, tokens));
      store_conv_sample<HasResidual, PostSnake>(ov, ot1, co0, acc10, r10, a0,
                                                d0);
      store_conv_sample<HasResidual, PostSnake>(ov, ot1, co1, acc11, r11, a1,
                                                d1);
      store_conv_sample<HasResidual, PostSnake>(ov, ot1, co2, acc12, r12, a2,
                                                d2);
      store_conv_sample<HasResidual, PostSnake>(ov, ot1, co3, acc13, r13, a3,
                                                d3);
    }
    if (ot2 < tokens) {
      loom::assume(loom::predicate::lt(ot2, tokens));
      store_conv_sample<HasResidual, PostSnake>(ov, ot2, co0, acc20, r20, a0,
                                                d0);
      store_conv_sample<HasResidual, PostSnake>(ov, ot2, co1, acc21, r21, a1,
                                                d1);
      store_conv_sample<HasResidual, PostSnake>(ov, ot2, co2, acc22, r22, a2,
                                                d2);
      store_conv_sample<HasResidual, PostSnake>(ov, ot2, co3, acc23, r23, a3,
                                                d3);
    }
    if (ot3 < tokens) {
      loom::assume(loom::predicate::lt(ot3, tokens));
      store_conv_sample<HasResidual, PostSnake>(ov, ot3, co0, acc30, r30, a0,
                                                d0);
      store_conv_sample<HasResidual, PostSnake>(ov, ot3, co1, acc31, r31, a1,
                                                d1);
      store_conv_sample<HasResidual, PostSnake>(ov, ot3, co2, acc32, r32, a2,
                                                d2);
      store_conv_sample<HasResidual, PostSnake>(ov, ot3, co3, acc33, r33, a3,
                                                d3);
    }
  }
}

// Takes the tiled body on gfx11 and the portable body elsewhere.
#define TTS_CONV_FUSED_IMPL(sym, Cin, Cout, K, Dil, Residual, Snake)          \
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
    f32_conv_fused_fallback_body<Cin, Cout, K, Dil, Residual, Snake>(         \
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
    f32_conv_fused_tiled_body<Cin, Cout, K, Dil, Residual, Snake>(            \
        tokens, first, input, weight, bias, residual, alpha, beta, output);   \
  }

// A kernel passes its bias for each buffer that its body does not read.
#define TTS_CONV_SNAKE_KERNEL(sym, Cin, Cout, K, Dil, Scale, Reach)           \
  TTS_CONV_FUSED_IMPL(sym, Cin, Cout, K, Dil, false, true)                    \
  [[loom::kernel(config_tts_codec_tiles), loom::symbol(#sym)]]                \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> alpha,                             \
           loom::type::buffer<const float> beta,                              \
           loom::type::buffer<float> output) {                                \
    Index tokens = codec_decode_window(work) * Index{Scale};                  \
    Index first = codec_first_token<Scale, Reach>(work);                      \
    loom::template_apply<sym##_impl>(tokens, first, input, weight, bias,      \
                                     bias, alpha, beta, output);              \
  }

#define TTS_CONV1_RESADD_KERNEL(sym, C, Scale, Reach)                         \
  TTS_CONV_FUSED_IMPL(sym, C, C, 1, 1, true, false)                           \
  [[loom::kernel(config_tts_codec_tiles), loom::symbol(#sym)]]                \
  void sym(loom::type::buffer<unsigned char> work,                            \
           loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> residual,                          \
           loom::type::buffer<float> output) {                                \
    Index tokens = codec_decode_window(work) * Index{Scale};                  \
    Index first = codec_first_token<Scale, Reach>(work);                      \
    loom::template_apply<sym##_impl>(tokens, first, input, weight, bias,      \
                                     residual, bias, bias, output);           \
  }

#define TTS_CONV1_RESADD_SNAKE_KERNEL(sym, C, Scale, Reach)                   \
  TTS_CONV_FUSED_IMPL(sym, C, C, 1, 1, true, true)                            \
  [[loom::kernel(config_tts_codec_tiles), loom::symbol(#sym)]]                \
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
TTS_CONV1_RESADD_KERNEL(tts_codec_b1_r_c2_add, 768, 32, kB1Reach + 72)
TTS_CONV1_RESADD_KERNEL(tts_codec_b2_r_c2_add, 384, 160, kB2Reach + 72)
TTS_CONV1_RESADD_KERNEL(tts_codec_b3_r_c2_add, 192, 640, kB3Reach + 72)
TTS_CONV1_RESADD_KERNEL(tts_codec_b4_r_c2_add, 96, 1920, kB4Reach + 72)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b1_r_c2_add_snake, 768, 32, kB1Reach)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b2_r_c2_add_snake, 384, 160, kB2Reach)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b3_r_c2_add_snake, 192, 640, kB3Reach)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b4_r_c2_add_snake, 96, 1920, kB4Reach)

// --- F32 causal transposed convolutions --------------------------------

// The order of the additions is part of the contract, because it decides the
// last bit: bias, then the taps in ascending order, then the input channels of
// each tap in ascending order. Multiply and add round separately. Every body
// below keeps it.

// Load-time packer: [Cin, Cout, K] -> [K, Cout, Cin], same values and size. The
// input channels of one tap and output channel become one contiguous row.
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
  [[loom::kernel(config_tts_codec_tiles), loom::symbol(#NAME)]]               \
  void NAME(loom::type::buffer<float> output,                                 \
            loom::type::buffer<const float> input) {                          \
    pack_transconv_f32_body<CIN, COUT, K>(input, output);                     \
  }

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

// Portable body for the packed weights: one lane per output sample.
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type StrideN>
[[loom::inline]] void f32_transconv_fallback_body(
    Index in_tokens,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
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
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index co = task % Index{kCoutV};
    Index block = task / Index{kCoutV};
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::lt(block, blocks));
    Index o = block * lanes + lane;
    if (o < out_tokens) {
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
            acc = acc + loom::view::load(iv, src, ci) *
                        loom::view::load(wv, kk, co, ci);
          }
        }
      }
      loom::view::store(acc, ov, o, co);
    }
  }
}

// gfx11 wave32 body: output o = t * Stride + phase. A workgroup of four waves
// computes 64 times x 32 output channels of one phase, 16 sums per lane. It
// stages 16 input channels at a time in workgroup memory, with rows of 17 so
// that the reads of a wave fall into different banks.
// A tap before the first input adds 0 * w. Precondition: weights are finite
// and biases are non-zero (so 0 * w cannot produce NaN or -0.0f).
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type StrideN>
[[loom::inline]] void f32_transconv_tiled_body(
    Index in_tokens,
    Index first,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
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

        Float4 wv4 = loom::vector::load<Float4>(
            wv, loom::type::indices{w_row, k_idx});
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
          acc00 = acc00 + a0 * w0;
          acc01 = acc01 + a0 * w1;
          acc02 = acc02 + a0 * w2;
          acc03 = acc03 + a0 * w3;
          acc10 = acc10 + a1 * w0;
          acc11 = acc11 + a1 * w1;
          acc12 = acc12 + a1 * w2;
          acc13 = acc13 + a1 * w3;
          acc20 = acc20 + a2 * w0;
          acc21 = acc21 + a2 * w1;
          acc22 = acc22 + a2 * w2;
          acc23 = acc23 + a2 * w3;
          acc30 = acc30 + a3 * w0;
          acc31 = acc31 + a3 * w1;
          acc32 = acc32 + a3 * w2;
          acc33 = acc33 + a3 * w3;
        }

        lds_wg_barrier();
      }
    }

    Index ot0 = t_base + tm;
    if (ot0 < in_tokens) {
      Index o0 = ot0 * Index{kSV} + phase;
      loom::assume(loom::predicate::lt(o0, out_tokens));
      loom::view::store(acc00, ov, o0, co0);
      loom::view::store(acc01, ov, o0, co1);
      loom::view::store(acc02, ov, o0, co2);
      loom::view::store(acc03, ov, o0, co3);
    }
    Index ot1 = ot0 + Index{16};
    if (ot1 < in_tokens) {
      Index o1 = ot1 * Index{kSV} + phase;
      loom::assume(loom::predicate::lt(o1, out_tokens));
      loom::view::store(acc10, ov, o1, co0);
      loom::view::store(acc11, ov, o1, co1);
      loom::view::store(acc12, ov, o1, co2);
      loom::view::store(acc13, ov, o1, co3);
    }
    Index ot2 = ot0 + Index{32};
    if (ot2 < in_tokens) {
      Index o2 = ot2 * Index{kSV} + phase;
      loom::assume(loom::predicate::lt(o2, out_tokens));
      loom::view::store(acc20, ov, o2, co0);
      loom::view::store(acc21, ov, o2, co1);
      loom::view::store(acc22, ov, o2, co2);
      loom::view::store(acc23, ov, o2, co3);
    }
    Index ot3 = ot0 + Index{48};
    if (ot3 < in_tokens) {
      Index o3 = ot3 * Index{kSV} + phase;
      loom::assume(loom::predicate::lt(o3, out_tokens));
      loom::view::store(acc30, ov, o3, co0);
      loom::view::store(acc31, ov, o3, co1);
      loom::view::store(acc32, ov, o3, co2);
      loom::view::store(acc33, ov, o3, co3);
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
    (void)first;                                                              \
    f32_transconv_fallback_body<Cin, Cout, K, Stride>(in_tokens, input,       \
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
  [[loom::kernel(config_tts_codec_tiles), loom::symbol(#sym)]]                \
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
TTS_TRANSCONV_KERNEL(tts_codec_up0, 1024, 1024, 2, 2, 1, kUp0Reach)
TTS_TRANSCONV_KERNEL(tts_codec_up1, 1024, 1024, 2, 2, 2, kUp1Reach)
// Decoder blocks.
TTS_TRANSCONV_KERNEL(tts_codec_b1_tc, 1536, 768, 16, 8, 4, kB1Reach + 78)
TTS_TRANSCONV_KERNEL(tts_codec_b2_tc, 768, 384, 10, 5, 32, kB2Reach + 78)
TTS_TRANSCONV_KERNEL(tts_codec_b3_tc, 384, 192, 8, 4, 160, kB3Reach + 78)
TTS_TRANSCONV_KERNEL(tts_codec_b4_tc, 192, 96, 6, 3, 640, kB4Reach + 78)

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

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_readout")]]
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
  Index skip_frames = loom::index::cast(skip_frames_i);
  Index tokens = codec_decode_window(work) * Index{kCodecSamplesPerFrame};
  loom::assume(loom::predicate::range(tokens, 1,
                                      kDecodeCompactMax * kCodecSamplesPerFrame));
  auto iv = loom::buffer::view<loom::type::dynamic, 96>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<1, 96, 7>(conv_weight, {});
  auto bv = loom::buffer::view<1>(conv_bias, {});
  Index out_samples = new_frames * Index{kCodecSamplesPerFrame};
  auto ov = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<float>(output), Offset{kOutputHeaderBytes},
      loom::type::indices{out_samples});
  Index total = out_samples;
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index o = skip_frames * Index{kCodecSamplesPerFrame} + i;
    loom::assume(loom::predicate::lt(o, tokens));
    float acc = loom::view::load(bv, Index{0});
    for (Index c = Index{0}; c < Index{96}; c = c + Index{1}) {
      for (Index kk = Index{0}; kk < Index{7}; kk = kk + Index{1}) {
        Index off = Index{6} - kk;
        if (o >= off) {
          Index tt = o - off;
          loom::assume(loom::predicate::lt(tt, tokens));
          float x = loom::view::load(iv, tt, c);
          acc = acc + x * loom::view::load(wv, Index{0}, c, kk);
        }
      }
    }
    if (acc > 1.0f) acc = 1.0f;
    if (acc < -1.0f) acc = -1.0f;
    loom::view::store(acc, ov, i);
  }
}
