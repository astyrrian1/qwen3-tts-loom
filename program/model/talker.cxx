// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS talker/code-predictor attention primitives: RMSNorm, RoPE + KV
// cache preparation, GQA causal attention, SwiGLU, and last-row selection.
// Adapted from the validated Qwen3-ASR-1.7B Loom port with explicit runtime
// token/position arguments and resident-row stream offsets.

#include "linear.cxx"

// --- RMSNorm (2048 talker and 1024 code predictor) ----------------------

template <loom::type::size_type DimN>
[[loom::inline]] void dec_rmsnorm_body(loom::type::buffer<const BFloat> input,
                                       loom::type::buffer<const BFloat> weight,
                                       loom::type::buffer<BFloat> output,
                                       Index tokens) {
  constexpr Index kDim = Index{static_cast<long long>(DimN)};
  constexpr long long kDimMax = static_cast<long long>(DimN) - 1;
  constexpr float kEps = 1.0e-6f;
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  auto iv = loom::buffer::view<loom::type::dynamic, DimN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, DimN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<DimN>(loom::buffer::cast<const BFloat>(weight), {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  constexpr long long kDimVecMax = static_cast<long long>(DimN) - 8;
  Index vec_step = lanes * Index{8};
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    Float8 sq8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index channel = lane * Index{8}; channel < kDim;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{token, channel});
      Float8 xf = loom::convert<Float8>(xv);
      sq8 = vector_fmaf(xf, xf, sq8);
    }
    float partial = loom::vector::reduce::addf(sq8, 0.0f);
    float sq_sum = loom::kernel::workgroup::reduce::addf(partial);
    float inv = loom::scalar::rsqrtf(
        sq_sum / static_cast<float>(DimN) + kEps);
    Float8 inv_vec = inv;
    for (Index channel = lane * Index{8}; channel < kDim;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{token, channel});
      BFloat8 wraw = loom::vector::load<BFloat8>(
          wv, loom::type::indices{channel});
      Float8 xf = loom::convert<Float8>(xv);
      Float8 norm_raw = xf * inv_vec;
      BFloat8 norm_bf = loom::convert<BFloat8>(norm_raw);
      Float8 norm = loom::convert<Float8>(norm_bf);
      Float8 wf = loom::convert<Float8>(wraw);
      Float8 y_raw = norm * wf;
      BFloat8 packed = loom::convert<BFloat8>(y_raw);
      loom::vector::store(packed, ov, loom::type::indices{token, channel});
    }
  }
}


static loom::kernel::configuration config_dec_rmsnorm() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_dec_rmsnorm),
  loom::symbol("qwen_tts_dec_rmsnorm")]]
void qwen_tts_dec_rmsnorm(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<BFloat> output, int token_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  dec_rmsnorm_body<2048>(input, weight, output, tokens);
}

[[loom::kernel(config_dec_rmsnorm),
  loom::symbol("qwen_tts_pred_rmsnorm")]]
void qwen_tts_pred_rmsnorm(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const BFloat> input,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<BFloat> output, int token_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  dec_rmsnorm_body<1024>(input, weight, output, tokens);
}

static loom::kernel::configuration config_dec_rmsnorm_m1() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

template <loom::type::size_type DimN>
[[loom::inline]] void dec_rmsnorm_m1_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output) {
  constexpr Index kDim = Index{static_cast<long long>(DimN)};
  constexpr long long kDimVecMax = static_cast<long long>(DimN) - 8;
  constexpr float kEps = 1.0e-6f;
  auto iv = loom::buffer::view<1, DimN>(input, {});
  auto ov = loom::buffer::view<1, DimN>(output, {});
  auto wv = loom::buffer::view<DimN>(weight, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{8};
  Float8 sq8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (lanes == Index{32}) {
    // Wave32 fast path: hold entire row in registers (4xBFloat8 for 1024, 8xBFloat8 for 2048) -> single global read.
    constexpr int kChunks = static_cast<int>(DimN) / 256;
    Float8 xbuf[kChunks];
    [[loom::unroll]] for (int k = 0; k < kChunks; ++k) {
      Index ch = Index{k * 256} + lane * Index{8};
      loom::assume(loom::predicate::range(ch, 0, kDimVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, ch});
      Float8 xf = loom::convert<Float8>(xv);
      xbuf[k] = xf;
      sq8 = vector_fmaf(xf, xf, sq8);
    }
    float partial = loom::vector::reduce::addf(sq8, 0.0f);
    float sq_sum = loom::kernel::workgroup::reduce::addf(partial);
    float inv = loom::scalar::rsqrtf(sq_sum / static_cast<float>(DimN) + kEps);
    Float8 inv_vec = inv;
    [[loom::unroll]] for (int k = 0; k < kChunks; ++k) {
      Index ch = Index{k * 256} + lane * Index{8};
      loom::assume(loom::predicate::range(ch, 0, kDimVecMax));
      BFloat8 wraw = loom::vector::load<BFloat8>(wv, loom::type::indices{ch});
      BFloat8 norm_bf = loom::convert<BFloat8>(xbuf[k] * inv_vec);
      Float8 norm = loom::convert<Float8>(norm_bf);
      Float8 wf = loom::convert<Float8>(wraw);
      BFloat8 packed = loom::convert<BFloat8>(norm * wf);
      loom::vector::store(packed, ov, loom::type::indices{Index{0}, ch});
    }
  } else {
    for (Index ch = lane * Index{8}; ch < kDim; ch = ch + vec_step) {
      loom::assume(loom::predicate::range(ch, 0, kDimVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, ch});
      Float8 xf = loom::convert<Float8>(xv);
      sq8 = vector_fmaf(xf, xf, sq8);
    }
    float partial = loom::vector::reduce::addf(sq8, 0.0f);
    float sq_sum = loom::kernel::workgroup::reduce::addf(partial);
    float inv = loom::scalar::rsqrtf(sq_sum / static_cast<float>(DimN) + kEps);
    Float8 inv_vec = inv;
    for (Index ch = lane * Index{8}; ch < kDim; ch = ch + vec_step) {
      loom::assume(loom::predicate::range(ch, 0, kDimVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(iv, loom::type::indices{Index{0}, ch});
      BFloat8 wraw = loom::vector::load<BFloat8>(wv, loom::type::indices{ch});
      Float8 xf = loom::convert<Float8>(xv);
      BFloat8 norm_bf = loom::convert<BFloat8>(xf * inv_vec);
      Float8 norm = loom::convert<Float8>(norm_bf);
      Float8 wf = loom::convert<Float8>(wraw);
      BFloat8 packed = loom::convert<BFloat8>(norm * wf);
      loom::vector::store(packed, ov, loom::type::indices{Index{0}, ch});
    }
  }
}

[[loom::kernel(config_dec_rmsnorm_m1),
  loom::symbol("qwen_tts_dec_rmsnorm_m1")]]
void qwen_tts_dec_rmsnorm_m1(loom::type::buffer<const BFloat> input,
                             loom::type::buffer<const BFloat> weight,
                             loom::type::buffer<BFloat> output) {
  dec_rmsnorm_m1_body<2048>(input, weight, output);
}

[[loom::kernel(config_dec_rmsnorm_m1),
  loom::symbol("qwen_tts_pred_rmsnorm_m1")]]
void qwen_tts_pred_rmsnorm_m1(loom::type::buffer<const BFloat> input,
                              loom::type::buffer<const BFloat> weight,
                              loom::type::buffer<BFloat> output) {
  dec_rmsnorm_m1_body<1024>(input, weight, output);
}

static loom::kernel::configuration config_pred_rmsnorm_m2() {
  unsigned wg = loom::target::subgroup::size();
  return {{2u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_pred_rmsnorm_m2),
  loom::symbol("qwen_tts_pred_rmsnorm_m2")]]
void qwen_tts_pred_rmsnorm_m2(loom::type::buffer<const BFloat> input,
                              loom::type::buffer<const BFloat> weight,
                              loom::type::buffer<BFloat> output) {
  constexpr float kEps = 1.0e-6f;
  Index tok = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(tok, 0, 1));
  auto iv = loom::buffer::view<2, 1024>(input, {});
  auto ov = loom::buffer::view<2, 1024>(output, {});
  auto wv = loom::buffer::view<1024>(weight, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{8};
  Float8 sq8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (lanes == Index{32}) {
    Float8 xbuf[4];
    [[loom::unroll]] for (int k = 0; k < 4; ++k) {
      Index ch = Index{k * 256} + lane * Index{8};
      loom::assume(loom::predicate::range(ch, 0, 1016));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{tok, ch}));
      xbuf[k] = xf;
      sq8 = vector_fmaf(xf, xf, sq8);
    }
    float sq_sum = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(sq8, 0.0f));
    Float8 inv_vec = loom::scalar::rsqrtf(sq_sum / 1024.0f + kEps);
    [[loom::unroll]] for (int k = 0; k < 4; ++k) {
      Index ch = Index{k * 256} + lane * Index{8};
      loom::assume(loom::predicate::range(ch, 0, 1016));
      Float8 wf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(wv, loom::type::indices{ch}));
      BFloat8 packed = loom::convert<BFloat8>((xbuf[k] * inv_vec) * wf);
      loom::vector::store(packed, ov, loom::type::indices{tok, ch});
    }
  } else {
    for (Index ch = lane * Index{8}; ch < Index{1024}; ch = ch + vec_step) {
      loom::assume(loom::predicate::range(ch, 0, 1016));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{tok, ch}));
      sq8 = vector_fmaf(xf, xf, sq8);
    }
    float sq_sum = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(sq8, 0.0f));
    Float8 inv_vec = loom::scalar::rsqrtf(sq_sum / 1024.0f + kEps);
    for (Index ch = lane * Index{8}; ch < Index{1024}; ch = ch + vec_step) {
      loom::assume(loom::predicate::range(ch, 0, 1016));
      Float8 xf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(iv, loom::type::indices{tok, ch}));
      Float8 wf = loom::convert<Float8>(
          loom::vector::load<BFloat8>(wv, loom::type::indices{ch}));
      BFloat8 packed = loom::convert<BFloat8>((xf * inv_vec) * wf);
      loom::vector::store(packed, ov, loom::type::indices{tok, ch});
    }
  }
}

static loom::kernel::configuration config_dec_q_prepare() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_dec_q_prepare),
  loom::symbol("qwen_tts_dec_q_prepare")]]
void qwen_tts_dec_q_prepare(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const BFloat> q_in,
                            loom::type::buffer<const BFloat> q_norm_weight,
                            loom::type::buffer<BFloat> q_out,
                            int token_arg, int pos_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  Index base_pos = resolve_position(pos_arg, work);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto qv = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      q_in, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      q_out, loom::type::indices{tokens});
  auto nw = loom::buffer::view<kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(q_norm_weight), {});
  Index total = tokens * Index{kDecoderHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
  loom::assume(loom::predicate::lt(task, total));
  Index token = task / Index{kDecoderHeads};
  Index head = task % Index{kDecoderHeads};
  loom::assume(loom::predicate::lt(token, tokens));
  loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
  Index pos = base_pos + token;
  loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
  Index head_base = head * Index{kDecoderHeadDim};
  float local_sq = 0.0f;
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    Index ch = head_base + d;
    loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
    float x = static_cast<float>(loom::view::load(qv, token, ch));
    local_sq = local_sq + x * x;
  }
  float sq_sum = loom::kernel::workgroup::reduce::addf(local_sq);
  float inv = loom::scalar::rsqrtf(
      sq_sum / static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
  for (Index i = lane; i < Index{kDecoderHeadDim / 2}; i = i + lanes) {
    loom::assume(loom::predicate::range(i, 0, kDecoderHeadDim / 2 - 1));
    Index i2 = i + Index{kDecoderHeadDim / 2};
    loom::assume(loom::predicate::range(i2, 0, kDecoderHeadDim - 1));
    Index c1 = head_base + i;
    Index c2 = head_base + i2;
    loom::assume(loom::predicate::range(c1, 0, kDecoderDim - 1));
    loom::assume(loom::predicate::range(c2, 0, kDecoderDim - 1));
    float x1 = static_cast<float>(loom::view::load(qv, token, c1));
    float x2 = static_cast<float>(loom::view::load(qv, token, c2));
    float w1 = static_cast<float>(loom::view::load(nw, i));
    float w2 = static_cast<float>(loom::view::load(nw, i2));
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float freq = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(
                                    loom::index::cast<int>(i)));
    float angle = static_cast<float>(loom::index::cast<int>(pos)) * freq;
    float c = bf16_round(loom::scalar::cosf(angle));
    float s = bf16_round(loom::scalar::sinf(angle));
    float o1 = bf16_round(bf16_round(v1 * c) + bf16_round(-v2 * s));
    float o2 = bf16_round(bf16_round(v2 * c) + bf16_round(v1 * s));
    loom::view::store(static_cast<BFloat>(o1), ov, token, c1);
    loom::view::store(static_cast<BFloat>(o2), ov, token, c2);
  }
  }
}

static loom::kernel::configuration config_dec_kv_prepare() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_dec_kv_prepare),
  loom::symbol("qwen_tts_dec_kv_prepare")]]
void qwen_tts_dec_kv_prepare(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const BFloat> k_in,
                             loom::type::buffer<const BFloat> v_in,
                             loom::type::buffer<const BFloat> k_norm_weight,
                             loom::type::buffer<unsigned char> streams,
                             Offset layer_offset,
                             int token_arg, int pos_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  Index base_pos = resolve_position(pos_arg, work);
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
  Offset kv_offset = row_offset + layer_offset;
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto kv_in_k = loom::buffer::view<loom::type::dynamic, kDecoderKvHeads * kDecoderHeadDim>(
      k_in, loom::type::indices{tokens});
  auto kv_in_v = loom::buffer::view<loom::type::dynamic, kDecoderKvHeads * kDecoderHeadDim>(
      v_in, loom::type::indices{tokens});
  auto nw = loom::buffer::view<kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(k_norm_weight), {});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<BFloat>(streams), kv_offset, {});
  Index total = tokens * Index{kDecoderKvHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
  loom::assume(loom::predicate::lt(task, total));
  Index token = task / Index{kDecoderKvHeads};
  Index head = task % Index{kDecoderKvHeads};
  loom::assume(loom::predicate::lt(token, tokens));
  loom::assume(loom::predicate::range(head, 0, kDecoderKvHeads - 1));
  Index pos = base_pos + token;
  loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
  Index head_base = head * Index{kDecoderHeadDim};
  float local_sq = 0.0f;
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    Index ch = head_base + d;
    loom::assume(loom::predicate::range(ch, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    float x = static_cast<float>(loom::view::load(kv_in_k, token, ch));
    local_sq = local_sq + x * x;
  }
  float sq_sum = loom::kernel::workgroup::reduce::addf(local_sq);
  float inv = loom::scalar::rsqrtf(
      sq_sum / static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
  for (Index i = lane; i < Index{kDecoderHeadDim / 2}; i = i + lanes) {
    loom::assume(loom::predicate::range(i, 0, kDecoderHeadDim / 2 - 1));
    Index i2 = i + Index{kDecoderHeadDim / 2};
    loom::assume(loom::predicate::range(i2, 0, kDecoderHeadDim - 1));
    Index c1 = head_base + i;
    Index c2 = head_base + i2;
    loom::assume(loom::predicate::range(c1, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    loom::assume(loom::predicate::range(c2, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    float x1 = static_cast<float>(loom::view::load(kv_in_k, token, c1));
    float x2 = static_cast<float>(loom::view::load(kv_in_k, token, c2));
    float w1 = static_cast<float>(loom::view::load(nw, i));
    float w2 = static_cast<float>(loom::view::load(nw, i2));
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float freq = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(
                                    loom::index::cast<int>(i)));
    float angle = static_cast<float>(loom::index::cast<int>(pos)) * freq;
    float c = bf16_round(loom::scalar::cosf(angle));
    float s = bf16_round(loom::scalar::sinf(angle));
    float o1 = bf16_round(bf16_round(v1 * c) + bf16_round(-v2 * s));
    float o2 = bf16_round(bf16_round(v2 * c) + bf16_round(v1 * s));
    loom::view::store(static_cast<BFloat>(o1), kv, Index{0}, head, pos, i);
    loom::view::store(static_cast<BFloat>(o2), kv, Index{0}, head, pos, i2);
  }
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    Index ch = head_base + d;
    loom::assume(loom::predicate::range(ch, 0, kDecoderKvHeads * kDecoderHeadDim - 1));
    BFloat v = loom::view::load(kv_in_v, token, ch);
    loom::view::store(v, kv, Index{1}, head, pos, d);
  }
  }
}

// --- Causal GQA attention with BF16 KV cache ----------------------------

static loom::kernel::configuration config_dec_attn() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::inline]] void dec_attn_weights_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> weights, int token_arg, int pos_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  Index base_pos = resolve_position(pos_arg, work);
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto qv = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), row_offset + layer_offset, {});
  auto wv = loom::buffer::view<loom::type::dynamic, kDecoderHeads,
                               kContextCapacity>(
      weights, loom::type::indices{tokens});
  Index total = tokens * Index{kDecoderHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
  loom::assume(loom::predicate::lt(task, total));
  Index token = task / Index{kDecoderHeads};
  Index head = task % Index{kDecoderHeads};
  loom::assume(loom::predicate::lt(token, tokens));
  loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
  Index pos = base_pos + token;
  loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
  Index count = pos + Index{1};
  Index kv_head = head / Index{2};
  loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
  Index head_base = head * Index{kDecoderHeadDim};
  if (lanes == Index{32}) {
    Index d0 = lane * Index{4};
    loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
    Index ch = head_base + d0;
    loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 4));
    BFloat4 qraw = loom::vector::load<BFloat4>(
        qv, loom::type::indices{token, ch});
    Float4 qf = loom::convert<Float4>(qraw);
    [[loom::unroll(4)]] for (Index j = Index{0}; j < count; j = j + Index{1}) {
      loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
      BFloat4 kraw = loom::vector::load<BFloat4>(
          kv, loom::type::indices{Index{0}, kv_head, j, d0});
      Float4 kf = loom::convert<Float4>(kraw);
      Float4 prod = qf * kf;
      float partial = loom::vector::reduce::addf(prod, 0.0f);
      float dot = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        float prod = bf16_round(dot);
        float score = bf16_round(prod * 0.08838834764831845f);
        loom::view::store(score, wv, token, head, j);
      }
    }
  } else {
    Index dim_step = lanes * Index{4};
    for (Index j = Index{0}; j < count; j = j + Index{1}) {
      loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
      float partial = 0.0f;
      for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
           d0 = d0 + dim_step) {
        loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
        Index ch = head_base + d0;
        loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 4));
        BFloat4 qraw = loom::vector::load<BFloat4>(
            qv, loom::type::indices{token, ch});
        BFloat4 kraw = loom::vector::load<BFloat4>(
            kv, loom::type::indices{Index{0}, kv_head, j, d0});
        Float4 qf = loom::convert<Float4>(qraw);
        Float4 kf = loom::convert<Float4>(kraw);
        Float4 prod = qf * kf;
        partial = partial + loom::vector::reduce::addf(prod, 0.0f);
      }
      float dot = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        float prod = bf16_round(dot);
        float score = bf16_round(prod * 0.08838834764831845f);
        loom::view::store(score, wv, token, head, j);
      }
    }
  }
  float local_max = -1.0e30f;
  for (Index j = lane; j < count; j = j + lanes) {
    loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
    float s = loom::view::load(wv, token, head, j);
    local_max = s > local_max ? s : local_max;
  }
  float max_score = loom::kernel::workgroup::reduce::maxnumf(local_max);
  float local_sum = 0.0f;
  for (Index j = lane; j < count; j = j + lanes) {
    loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
    float s = loom::view::load(wv, token, head, j);
    local_sum = local_sum + loom::scalar::expf(s - max_score);
  }
  float sum_exp = loom::kernel::workgroup::reduce::addf(local_sum);
  for (Index j = lane; j < count; j = j + lanes) {
    loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
    float s = loom::view::load(wv, token, head, j);
    float p = bf16_round(
        loom::scalar::expf(s - max_score) / sum_exp);
    loom::view::store(p, wv, token, head, j);
  }
  }
}

[[loom::kernel(config_dec_attn),
  loom::symbol("qwen_tts_dec_attn_weights")]]
void qwen_tts_dec_attn_weights(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const BFloat> q,
                               loom::type::buffer<unsigned char> streams,
                               Offset layer_offset,
                               loom::type::buffer<float> weights,
                               int token_arg, int pos_arg) {
  dec_attn_weights_body(work, q, streams, layer_offset, weights,
                        token_arg, pos_arg);
}

[[loom::inline]] void dec_attn_values_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> weights,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output, int token_arg, int pos_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  Index base_pos = resolve_position(pos_arg, work);
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  auto wv = loom::buffer::view<loom::type::dynamic, kDecoderHeads,
                               kContextCapacity>(
      loom::buffer::cast<const float>(weights), loom::type::indices{tokens});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), row_offset + layer_offset, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kDecoderDim>(
      output, loom::type::indices{tokens});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  if (tokens == Index{1} && lanes == Index{32}) {
    Index total = Index{kDecoderHeads * 4};
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total; task = task + task_stride) {
      loom::assume(loom::predicate::lt(task, total));
      Index head = task / Index{4};
      Index part = task % Index{4};
      loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
      loom::assume(loom::predicate::range(part, 0, 3));
      Index pos = base_pos;
      loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
      Index count = pos + Index{1};
      Index kv_head = head / Index{2};
      loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
      Index d = part * Index{32} + lane;
      loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
      Index ch = head * Index{kDecoderHeadDim} + d;
      loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
      float acc = 0.0f;
      [[loom::unroll(8)]] for (Index j = Index{0}; j < count;
                               j = j + Index{1}) {
        loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
        float p = loom::view::load(wv, Index{0}, head, j);
        float v = static_cast<float>(
            loom::view::load(kv, Index{1}, kv_head, j, d));
        acc = acc + p * v;
      }
      loom::view::store(static_cast<BFloat>(acc), ov, Index{0}, ch);
    }
  } else {
    Index total = tokens * Index{kDecoderHeads};
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index token = task / Index{kDecoderHeads};
    Index head = task % Index{kDecoderHeads};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
    Index pos = base_pos + token;
    loom::assume(loom::predicate::range(pos, 0, kContextCapacity - 1));
    Index count = pos + Index{1};
    Index kv_head = head / Index{2};
    loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
    Index head_base = head * Index{kDecoderHeadDim};
    Index dim_step = lanes * Index{4};
    Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
    for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
         d0 = d0 + dim_step) {
      loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
      Index ch = head_base + d0;
      loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 4));
      Float4 acc = zero;
      [[loom::unroll(4)]] for (Index j = Index{0}; j < count; j = j + Index{1}) {
        loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
        float p = loom::view::load(wv, token, head, j);
        BFloat4 vraw = loom::vector::load<BFloat4>(
            kv, loom::type::indices{Index{1}, kv_head, j, d0});
        Float4 vf = loom::convert<Float4>(vraw);
        Float4 pv = p;
        acc = vector_fmaf(vf, pv, acc);
      }
      BFloat4 packed = loom::convert<BFloat4>(acc);
      loom::vector::store(packed, ov, loom::type::indices{token, ch});
    }
    }
  }
}

[[loom::kernel(config_dec_attn),
  loom::symbol("qwen_tts_dec_attn_values")]]
void qwen_tts_dec_attn_values(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const float> weights,
                              loom::type::buffer<unsigned char> streams,
                              Offset layer_offset,
                              loom::type::buffer<BFloat> output,
                              int token_arg, int pos_arg) {
  dec_attn_values_body(work, weights, streams, layer_offset, output,
                       token_arg, pos_arg);
}

// --- Decode flash attention (block-partial softmax + merge) ---------------

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_tts.decode_attn_stage1")
void qwen_tts_decode_attn_stage1_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights,
    int pos_arg);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_decode_attn_stage1_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_decode_attn_stage1_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights,
    int pos_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  (void)weights;
  int base_pos_i32 = loom::index::cast<int>(resolve_position(pos_arg, work));
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Index count = base_pos + Index{1};
  auto qv = loom::buffer::view<1, kDecoderDim>(
      loom::buffer::cast<const BFloat>(q), {});
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
  auto kv = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                               kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), row_offset + layer_offset, {});
  auto po = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks,
                               kDecoderHeadDim>(partial_out, {});
  auto pmax = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      partial_max, {});
  auto psum = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      partial_sum, {});
  auto* scores_storage = loom::buffer::alloca<float,
                                               loom::memory_space::workgroup,
                                               16>(Index{kDecoderAttnBlock});
  auto scores = loom::buffer::view<kDecoderAttnBlock>(scores_storage, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  constexpr Index kTotal = Index{kDecoderHeads * kDecoderAttnBlocks};
  Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = group; task < kTotal; task = task + groups) {
    loom::assume(loom::predicate::lt(task, kTotal));
    Index head = task / Index{kDecoderAttnBlocks};
    Index block = task % Index{kDecoderAttnBlocks};
    loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
    loom::assume(loom::predicate::range(block, 0, kDecoderAttnBlocks - 1));
    Index block_start = block * Index{kDecoderAttnBlock};
    if (block_start < count) {
      Index block_end = loom::index::min(
          block_start + Index{kDecoderAttnBlock}, count);
      Index block_len = block_end - block_start;
      loom::assume(loom::predicate::range(block_len, 1, kDecoderAttnBlock));
      Index head_base = head * Index{kDecoderHeadDim};
      Index kv_head = head / Index{2};
      loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
      if (lanes == Index{32}) {
        Index d0 = lane * Index{4};
        loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
        BFloat4 qraw = loom::vector::load<BFloat4>(
            qv, loom::type::indices{Index{0}, head_base + d0});
        Float4 qf = loom::convert<Float4>(qraw);
        for (Index j = block_start; j < block_end; j = j + Index{1}) {
          loom::assume(loom::predicate::lt(j, count));
          BFloat4 kraw = loom::vector::load<BFloat4>(
              kv, loom::type::indices{Index{0}, kv_head, j, d0});
          Float4 kf = loom::convert<Float4>(kraw);
          Float4 prod = qf * kf;
          float partial = loom::vector::reduce::addf(prod, 0.0f);
          float dot = loom::kernel::workgroup::reduce::addf(partial);
          if (lane == Index{0}) {
            Index s = j - block_start;
            loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
            float prod = bf16_round(dot);
            float score = bf16_round(prod * 0.08838834764831845f);
            loom::view::store(score, scores, s);
          }
        }
      } else {
        Index dim_step = lanes * Index{4};
        for (Index j = block_start; j < block_end; j = j + Index{1}) {
          loom::assume(loom::predicate::lt(j, count));
          float partial = 0.0f;
          for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
               d0 = d0 + dim_step) {
            loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
            BFloat4 qraw = loom::vector::load<BFloat4>(
                qv, loom::type::indices{Index{0}, head_base + d0});
            BFloat4 kraw = loom::vector::load<BFloat4>(
                kv, loom::type::indices{Index{0}, kv_head, j, d0});
            Float4 qf = loom::convert<Float4>(qraw);
            Float4 kf = loom::convert<Float4>(kraw);
            Float4 prod = qf * kf;
            partial = partial + loom::vector::reduce::addf(prod, 0.0f);
          }
          float dot = loom::kernel::workgroup::reduce::addf(partial);
          if (lane == Index{0}) {
            Index s = j - block_start;
            loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
            float prod = bf16_round(dot);
            float score = bf16_round(prod * 0.08838834764831845f);
            loom::view::store(score, scores, s);
          }
        }
      }
      loom::kernel::workgroup::barrier();
      float local_max = -1.0e30f;
      for (Index s = lane; s < block_len; s = s + lanes) {
        loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
        float v = loom::view::load(scores, s);
        if (v > local_max) {
          local_max = v;
        }
      }
      float block_max = loom::kernel::workgroup::reduce::maxnumf(local_max);
      float local_sum = 0.0f;
      for (Index s = lane; s < block_len; s = s + lanes) {
        loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
        float v = loom::view::load(scores, s);
        float w = loom::scalar::expf(v - block_max);
        local_sum = local_sum + w;
        loom::view::store(w, scores, s);
      }
      float block_sum = loom::kernel::workgroup::reduce::addf(local_sum);
      loom::kernel::workgroup::barrier();
      Index dim_step = lanes * Index{4};
      for (Index d0 = lane * Index{4}; d0 < Index{kDecoderHeadDim};
           d0 = d0 + dim_step) {
        loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
        Float4 acc = zero;
        Index full = block_len / Index{8};
        for (Index sb = Index{0}; sb < full; sb = sb + Index{1}) {
          Index sbase = sb * Index{8};
          [[loom::unroll]] for (Index t = Index{0}; t < Index{8};
                                t = t + Index{1}) {
            Index s = sbase + t;
            loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
            float p = loom::view::load(scores, s);
            BFloat4 vraw = loom::vector::load<BFloat4>(
                kv, loom::type::indices{Index{1}, kv_head, block_start + s,
                                        d0});
            Float4 vf = loom::convert<Float4>(vraw);
            Float4 pv = p;
            acc = vector_fmaf(vf, pv, acc);
          }
        }
        for (Index s = full * Index{8}; s < block_len; s = s + Index{1}) {
          loom::assume(loom::predicate::range(s, 0, kDecoderAttnBlock - 1));
          float p = loom::view::load(scores, s);
          BFloat4 vraw = loom::vector::load<BFloat4>(
              kv, loom::type::indices{Index{1}, kv_head, block_start + s, d0});
          Float4 vf = loom::convert<Float4>(vraw);
          Float4 pv = p;
          acc = vector_fmaf(vf, pv, acc);
        }
        loom::vector::store(acc, po,
                            loom::type::indices{head, block, d0});
      }
      if (lane == Index{0}) {
        loom::view::store(block_max, pmax, head, block);
        loom::view::store(block_sum, psum, head, block);
      }
      loom::kernel::workgroup::barrier();
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_decode_attn_stage1_impl)
[[loom::priority(1)]]
void qwen_tts_decode_attn_stage1_fallback(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights,
    int pos_arg) {
  (void)partial_out;
  (void)partial_max;
  (void)partial_sum;
  dec_attn_weights_body(work, q, streams, layer_offset, weights, -1, pos_arg);
}

static loom::kernel::configuration config_decode_attn_stage1() {
  unsigned wg = loom::target::subgroup::size();
  return {{256u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_decode_attn_stage1),
  loom::symbol("qwen_tts_dec_decode_attn_stage1")]]
void qwen_tts_dec_decode_attn_stage1(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<float> partial_out,
    loom::type::buffer<float> partial_max,
    loom::type::buffer<float> partial_sum,
    loom::type::buffer<float> weights,
    int pos_arg) {
  loom::template_apply<qwen_tts_decode_attn_stage1_impl>(
      work, q, streams, layer_offset, partial_out, partial_max, partial_sum,
      weights, pos_arg);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_tts.decode_attn_stage2")
void qwen_tts_decode_attn_stage2_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output,
    int pos_arg);

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_decode_attn_stage2_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_decode_attn_stage2_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output,
    int pos_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  (void)streams;
  (void)layer_offset;
  (void)weights;
  int base_pos_i32 = loom::index::cast<int>(resolve_position(pos_arg, work));
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Index count = base_pos + Index{1};
  auto po = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks,
                               kDecoderHeadDim>(
      loom::buffer::cast<const float>(partial_out), {});
  auto pmax = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      loom::buffer::cast<const float>(partial_max), {});
  auto psum = loom::buffer::view<kDecoderHeads, kDecoderAttnBlocks>(
      loom::buffer::cast<const float>(partial_sum), {});
  auto ov = loom::buffer::view<1, kDecoderDim>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index nblocks = (count + Index{kDecoderAttnBlock - 1}) /
                  Index{kDecoderAttnBlock};
  loom::assume(loom::predicate::range(nblocks, 1, kDecoderAttnBlocks));
  constexpr Index kTotal = Index{kDecoderHeads * 4};
  for (Index task = group; task < kTotal; task = task + groups) {
    loom::assume(loom::predicate::lt(task, kTotal));
    Index head = task / Index{4};
    Index part = task % Index{4};
    loom::assume(loom::predicate::range(head, 0, kDecoderHeads - 1));
    loom::assume(loom::predicate::range(part, 0, 3));
    Index end_d = part * Index{32} + Index{32};
    for (Index d = part * Index{32} + lane; d < end_d; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
      float gmax = -1.0e30f;
      for (Index b = Index{0}; b < nblocks; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, kDecoderAttnBlocks - 1));
        float m = loom::view::load(pmax, head, b);
        if (m > gmax) {
          gmax = m;
        }
      }
      float denom = 0.0f;
      float numer = 0.0f;
      for (Index b = Index{0}; b < nblocks; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, kDecoderAttnBlocks - 1));
        float m = loom::view::load(pmax, head, b);
        float s = loom::view::load(psum, head, b);
        float scale = loom::scalar::expf(m - gmax);
        denom = denom + scale * s;
        float o = loom::view::load(po, head, b, d);
        numer = numer + scale * o;
      }
      float value = numer / denom;
      Index ch = head * Index{kDecoderHeadDim} + d;
      loom::assume(loom::predicate::range(ch, 0, kDecoderDim - 1));
      loom::view::store(static_cast<BFloat>(value), ov, Index{0}, ch);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_decode_attn_stage2_impl)
[[loom::priority(1)]]
void qwen_tts_decode_attn_stage2_fallback(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output,
    int pos_arg) {
  (void)partial_out;
  (void)partial_max;
  (void)partial_sum;
  dec_attn_values_body(work, loom::buffer::cast<const float>(weights), streams,
                       layer_offset, output, -1, pos_arg);
}

static loom::kernel::configuration config_decode_attn_stage2() {
  unsigned wg = loom::target::subgroup::size();
  return {{64u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_decode_attn_stage2),
  loom::symbol("qwen_tts_dec_decode_attn_stage2")]]
void qwen_tts_dec_decode_attn_stage2(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<const float> partial_out,
    loom::type::buffer<const float> partial_max,
    loom::type::buffer<const float> partial_sum,
    loom::type::buffer<float> weights,
    loom::type::buffer<BFloat> output,
    int pos_arg) {
  loom::template_apply<qwen_tts_decode_attn_stage2_impl>(
      work, streams, layer_offset, partial_out, partial_max, partial_sum,
      weights, output, pos_arg);
}

// --- Fused single-token Q/KV RMSNorm + RoPE + KV-store + GQA Attention ---

#ifndef QWEN_TTS_ATTN_VARIANT
#define QWEN_TTS_ATTN_VARIANT 1
#endif

// Exact-split non-FMA Cody-Waite sin/cos for RoPE angles |x| < 1024.
// Verified 0 / 65,536 BF16 mismatches across all (pos in [0, 1023], i in [0, 63])
// against IEEE-754 float32 sinf/cosf, eliminating the out-of-line __loom_math_0
// call, global Payne-Hanek table loads, and callable_boundary vmcnt(0) drain.
[[loom::inline]] Float2 rope_sincos_cw(float ang) {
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
        (ACC_VAR) = vector_fmaf(_vf, _ev, (ACC_VAR));                         \
      }                                                                       \
    }                                                                         \
  } while (0)

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_tts.qkv_rope_attn_decode")
void qwen_tts_qkv_rope_attn_decode_impl(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q_in,
    loom::type::buffer<const BFloat> k_in,
    loom::type::buffer<const BFloat> v_in,
    loom::type::buffer<const BFloat> q_norm_weight,
    loom::type::buffer<const BFloat> k_norm_weight,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output, int pos_arg);

#if QWEN_TTS_ATTN_VARIANT == 1
LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_qkv_rope_attn_decode_impl)
[[loom::priority(20)]]
void qwen_tts_qkv_rope_attn_decode_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q_in,
    loom::type::buffer<const BFloat> k_in,
    loom::type::buffer<const BFloat> v_in,
    loom::type::buffer<const BFloat> q_norm_weight,
    loom::type::buffer<const BFloat> k_norm_weight,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output, int pos_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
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

  int base_pos_i32 = loom::index::cast<int>(resolve_position(pos_arg, work));
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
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
    float v0 = bf16_round(bf16_round(x0 * inv) * w0);
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float v3 = bf16_round(bf16_round(x3 * inv) * w3);

    float freq0 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i0)));
    Float2 sc0 = rope_sincos_cw(pos_f * freq0);
    float s0 = bf16_round(sc0[0]);
    float c0 = bf16_round(sc0[1]);
    BFloat ko0 = static_cast<BFloat>(
        bf16_round(bf16_round(v0 * c0) + bf16_round(-v2 * s0)));
    BFloat ko2 = static_cast<BFloat>(
        bf16_round(bf16_round(v2 * c0) + bf16_round(v0 * s0)));

    float freq1 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i1)));
    Float2 sc1 = rope_sincos_cw(pos_f * freq1);
    float s1 = bf16_round(sc1[0]);
    float c1 = bf16_round(sc1[1]);
    BFloat ko1 = static_cast<BFloat>(
        bf16_round(bf16_round(v1 * c1) + bf16_round(-v3 * s1)));
    BFloat ko3 = static_cast<BFloat>(
        bf16_round(bf16_round(v3 * c1) + bf16_round(v1 * s1)));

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
    float v0 = bf16_round(bf16_round(x0 * inv) * w0);
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float v3 = bf16_round(bf16_round(x3 * inv) * w3);

    float freq0 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i0)));
    Float2 sc0 = rope_sincos_cw(pos_f * freq0);
    float s0 = bf16_round(sc0[0]);
    float c0 = bf16_round(sc0[1]);
    BFloat qo0 = static_cast<BFloat>(
        bf16_round(bf16_round(v0 * c0) + bf16_round(-v2 * s0)));
    BFloat qo2 = static_cast<BFloat>(
        bf16_round(bf16_round(v2 * c0) + bf16_round(v0 * s0)));

    float freq1 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i1)));
    Float2 sc1 = rope_sincos_cw(pos_f * freq1);
    float s1 = bf16_round(sc1[0]);
    float c1 = bf16_round(sc1[1]);
    BFloat qo1 = static_cast<BFloat>(
        bf16_round(bf16_round(v1 * c1) + bf16_round(-v3 * s1)));
    BFloat qo3 = static_cast<BFloat>(
        bf16_round(bf16_round(v3 * c1) + bf16_round(v1 * s1)));

    loom::view::store(qo0, q_lds, i0);
    loom::view::store(qo1, q_lds, i1);
    loom::view::store(qo2, q_lds, i2);
    loom::view::store(qo3, q_lds, i3);
  }
  lds_wg_barrier();

  // Phase 2: 4 K-splits with single-expf uniform online softmax.
  Float4 qf = loom::convert<Float4>(
      loom::vector::load<BFloat4>(q_lds, loom::type::indices{d0}));
  float m = -1.0e30f;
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
      float score = bf16_round(bf16_round(dot) * 0.08838834764831845f);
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
          float score = bf16_round(bf16_round(dot) * 0.08838834764831845f);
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
    float score = bf16_round(bf16_round(dot) * 0.08838834764831845f);
    ATTN_ONLINE_UPDATE(score, vraw, m, l, acc);
  }

  loom::vector::store(acc, s_out, loom::type::indices{split, d0});
  if (sub_lane == Index{0}) {
    loom::view::store(m, s_max, split);
    loom::view::store(l, s_sum, split);
  }
  lds_wg_barrier();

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
    float w0 = (l0 > 0.0f) ? loom::scalar::expf(m0 - gmax) : 0.0f;
    float w1 = (l1 > 0.0f) ? loom::scalar::expf(m1 - gmax) : 0.0f;
    float w2 = (l2 > 0.0f) ? loom::scalar::expf(m2 - gmax) : 0.0f;
    float w3 = (l3 > 0.0f) ? loom::scalar::expf(m3 - gmax) : 0.0f;
    float denom = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3;
    float inv_denom = 1.0f / denom;
    Float4 o0 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{0}, d0});
    Float4 o1 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{1}, d0});
    Float4 o2 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{2}, d0});
    Float4 o3 = loom::vector::load<Float4>(s_out, loom::type::indices{Index{3}, d0});
    Float4 w0v = w0;
    Float4 w1v = w1;
    Float4 w2v = w2;
    Float4 w3v = w3;
    Float4 invv = inv_denom;
    Float4 numer = vector_fmaf(
        o3, w3v,
        vector_fmaf(o2, w2v, vector_fmaf(o1, w1v, o0 * w0v)));
    BFloat4 out_bf = loom::convert<BFloat4>(numer * invv);
    Index obase = qhead * Index{kDecoderHeadDim};
    loom::vector::store(out_bf, ov, loom::type::indices{Index{0}, obase + d0});
  }
}
#else
LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_qkv_rope_attn_decode_impl)
[[loom::priority(20)]]
void qwen_tts_qkv_rope_attn_decode_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q_in,
    loom::type::buffer<const BFloat> k_in,
    loom::type::buffer<const BFloat> v_in,
    loom::type::buffer<const BFloat> q_norm_weight,
    loom::type::buffer<const BFloat> k_norm_weight,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output, int pos_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  // 8 workgroups (1 per KV head), 8 waves/WG (256 threads = 2 Q heads x 4 K-splits).
  Index kv_head = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index sub_lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(wid, 0, 7));
  loom::assume(loom::predicate::range(sub_lane, 0, 31));

  int base_pos_i32 = loom::index::cast<int>(resolve_position(pos_arg, work));
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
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
      Index{2 * kDecoderHeadDim});
  auto q_lds = loom::buffer::view<2, kDecoderHeadDim>(q_lds_mem, {});
  auto* k_cur_mem = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{kDecoderHeadDim});
  auto k_cur = loom::buffer::view<kDecoderHeadDim>(k_cur_mem, {});
  auto* v_cur_mem = loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
      Index{kDecoderHeadDim});
  auto v_cur = loom::buffer::view<kDecoderHeadDim>(v_cur_mem, {});
  auto* s_out_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{2 * 4 * kDecoderHeadDim});
  auto s_out = loom::buffer::view<2, 4, kDecoderHeadDim>(s_out_mem, {});
  auto* s_max_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{2 * 4});
  auto s_max = loom::buffer::view<2, 4>(s_max_mem, {});
  auto* s_sum_mem = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{2 * 4});
  auto s_sum = loom::buffer::view<2, 4>(s_sum_mem, {});

  float pos_f = static_cast<float>(base_pos_i32);
  Index i0 = sub_lane;
  Index i1 = sub_lane + Index{32};
  Index i2 = sub_lane + Index{64};
  Index i3 = sub_lane + Index{96};
  loom::assume(loom::predicate::range(i0, 0, 31));
  loom::assume(loom::predicate::range(i1, 32, 63));
  loom::assume(loom::predicate::range(i2, 64, 95));
  loom::assume(loom::predicate::range(i3, 96, 127));

  // Phase 1: Wave 0 does K+V, Wave 1 does Q0, Wave 2 does Q1 in parallel.
  if (wid == Index{0}) {
    Index kbase = kv_head * Index{kDecoderHeadDim};
    float x0 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i0));
    float x1 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i1));
    float x2 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i2));
    float x3 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i3));
    // All inputs of this phase are requested together: one wait for memory.
    float w0 = static_cast<float>(loom::view::load(knw, i0));
    float w1 = static_cast<float>(loom::view::load(knw, i1));
    float w2 = static_cast<float>(loom::view::load(knw, i2));
    float w3 = static_cast<float>(loom::view::load(knw, i3));
    Index d0 = sub_lane * Index{4};
    loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));
    BFloat4 vv = loom::vector::load<BFloat4>(
        kv_in_v, loom::type::indices{Index{0}, kbase + d0});
    float sq_sum = loom::kernel::subgroup::reduce::addf(
        x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    float inv = loom::scalar::rsqrtf(
        sq_sum / static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
    float v0 = bf16_round(bf16_round(x0 * inv) * w0);
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float v3 = bf16_round(bf16_round(x3 * inv) * w3);

    float freq0 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i0)));
    float ang0 = pos_f * freq0;
    float c0 = bf16_round(loom::scalar::cosf(ang0));
    float s0 = bf16_round(loom::scalar::sinf(ang0));
    BFloat ko0 = static_cast<BFloat>(
        bf16_round(bf16_round(v0 * c0) + bf16_round(-v2 * s0)));
    BFloat ko2 = static_cast<BFloat>(
        bf16_round(bf16_round(v2 * c0) + bf16_round(v0 * s0)));

    float freq1 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i1)));
    float ang1 = pos_f * freq1;
    float c1 = bf16_round(loom::scalar::cosf(ang1));
    float s1 = bf16_round(loom::scalar::sinf(ang1));
    BFloat ko1 = static_cast<BFloat>(
        bf16_round(bf16_round(v1 * c1) + bf16_round(-v3 * s1)));
    BFloat ko3 = static_cast<BFloat>(
        bf16_round(bf16_round(v3 * c1) + bf16_round(v1 * s1)));

    loom::view::store(ko0, kv_rw, Index{0}, kv_head, base_pos, i0);
    loom::view::store(ko1, kv_rw, Index{0}, kv_head, base_pos, i1);
    loom::view::store(ko2, kv_rw, Index{0}, kv_head, base_pos, i2);
    loom::view::store(ko3, kv_rw, Index{0}, kv_head, base_pos, i3);
    loom::view::store(ko0, k_cur, i0);
    loom::view::store(ko1, k_cur, i1);
    loom::view::store(ko2, k_cur, i2);
    loom::view::store(ko3, k_cur, i3);

    loom::vector::store(vv, kv_rw,
                        loom::type::indices{Index{1}, kv_head, base_pos, d0});
    loom::vector::store(vv, v_cur, loom::type::indices{d0});
  } else if (wid == Index{1} || wid == Index{2}) {
    Index q_loc = wid - Index{1};
    loom::assume(loom::predicate::range(q_loc, 0, 1));
    Index qhead = kv_head * Index{2} + q_loc;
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
    float v0 = bf16_round(bf16_round(x0 * inv) * w0);
    float v1 = bf16_round(bf16_round(x1 * inv) * w1);
    float v2 = bf16_round(bf16_round(x2 * inv) * w2);
    float v3 = bf16_round(bf16_round(x3 * inv) * w3);

    float freq0 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i0)));
    float ang0 = pos_f * freq0;
    float c0 = bf16_round(loom::scalar::cosf(ang0));
    float s0 = bf16_round(loom::scalar::sinf(ang0));
    BFloat qo0 = static_cast<BFloat>(
        bf16_round(bf16_round(v0 * c0) + bf16_round(-v2 * s0)));
    BFloat qo2 = static_cast<BFloat>(
        bf16_round(bf16_round(v2 * c0) + bf16_round(v0 * s0)));

    float freq1 = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i1)));
    float ang1 = pos_f * freq1;
    float c1 = bf16_round(loom::scalar::cosf(ang1));
    float s1 = bf16_round(loom::scalar::sinf(ang1));
    BFloat qo1 = static_cast<BFloat>(
        bf16_round(bf16_round(v1 * c1) + bf16_round(-v3 * s1)));
    BFloat qo3 = static_cast<BFloat>(
        bf16_round(bf16_round(v3 * c1) + bf16_round(v1 * s1)));

    loom::view::store(qo0, q_lds, q_loc, i0);
    loom::view::store(qo1, q_lds, q_loc, i1);
    loom::view::store(qo2, q_lds, q_loc, i2);
    loom::view::store(qo3, q_lds, q_loc, i3);
  }
  lds_wg_barrier();

  // Phase 2: All 8 waves compute online-softmax GQA attention (2 Q heads x 4 splits).
  Index q_local = wid / Index{4};
  Index split = wid % Index{4};
  loom::assume(loom::predicate::range(q_local, 0, 1));
  loom::assume(loom::predicate::range(split, 0, 3));
  Index d0 = sub_lane * Index{4};
  loom::assume(loom::predicate::range(d0, 0, kDecoderHeadDim - 4));

  Float4 qf = loom::convert<Float4>(
      loom::vector::load<BFloat4>(q_lds, loom::type::indices{q_local, d0}));
  float m = -1.0e30f;
  float l = 0.0f;
  Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

  // A wave requests kAhead rows at once and waits for memory once per block
  // instead of once per row. It still takes the rows one by one in the same
  // order, so every sum keeps its bits.
  constexpr int kAhead = 8;
  for (Index first = split; first < base_pos;
       first = first + Index{4 * kAhead}) {
    Index last = base_pos - Index{1};
    loom::assume(loom::predicate::range(last, 0, kContextCapacity - 1));
    BFloat4 krows[kAhead];
    BFloat4 vrows[kAhead];
    [[loom::unroll]] for (int t = 0; t < kAhead; ++t) {
      // Past the end this loads the last row again; it is not used below.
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
        Float4 vf = loom::convert<Float4>(vrows[t]);
        float dot = loom::kernel::subgroup::reduce::addf(
            loom::vector::reduce::addf(qf * kf, 0.0f));
        float score = bf16_round(bf16_round(dot) * 0.08838834764831845f);
        float m_new = score > m ? score : m;
        float alpha = (l > 0.0f) ? loom::scalar::expf(m - m_new) : 0.0f;
        float p = loom::scalar::expf(score - m_new);
        l = l * alpha + p;
        Float4 av = alpha;
        Float4 pv = p;
        acc = vector_fmaf(vf, pv, acc * av);
        m = m_new;
      }
    }
  }

  // Handle j == base_pos from LDS (no global fence needed).
  if ((base_pos % Index{4}) == split) {
    BFloat4 kraw = loom::vector::load<BFloat4>(k_cur, loom::type::indices{d0});
    BFloat4 vraw = loom::vector::load<BFloat4>(v_cur, loom::type::indices{d0});
    Float4 kf = loom::convert<Float4>(kraw);
    Float4 vf = loom::convert<Float4>(vraw);
    float dot = loom::kernel::subgroup::reduce::addf(
        loom::vector::reduce::addf(qf * kf, 0.0f));
    float score = bf16_round(bf16_round(dot) * 0.08838834764831845f);
    float m_new = score > m ? score : m;
    float alpha = (l > 0.0f) ? loom::scalar::expf(m - m_new) : 0.0f;
    float p = loom::scalar::expf(score - m_new);
    l = l * alpha + p;
    Float4 av = alpha;
    Float4 pv = p;
    acc = vector_fmaf(vf, pv, acc * av);
    m = m_new;
  }

  loom::vector::store(acc, s_out, loom::type::indices{q_local, split, d0});
  if (sub_lane == Index{0}) {
    loom::view::store(m, s_max, q_local, split);
    loom::view::store(l, s_sum, q_local, split);
  }
  lds_wg_barrier();

  // Phase 3: Wave 0 (q_local=0) and Wave 4 (q_local=1) merge 4 splits.
  if (split == Index{0}) {
    float m0 = loom::view::load(s_max, q_local, Index{0});
    float m1 = loom::view::load(s_max, q_local, Index{1});
    float m2 = loom::view::load(s_max, q_local, Index{2});
    float m3 = loom::view::load(s_max, q_local, Index{3});
    float l0 = loom::view::load(s_sum, q_local, Index{0});
    float l1 = loom::view::load(s_sum, q_local, Index{1});
    float l2 = loom::view::load(s_sum, q_local, Index{2});
    float l3 = loom::view::load(s_sum, q_local, Index{3});
    float gmax01 = m0 > m1 ? m0 : m1;
    float gmax23 = m2 > m3 ? m2 : m3;
    float gmax = gmax01 > gmax23 ? gmax01 : gmax23;
    float w0 = (l0 > 0.0f) ? loom::scalar::expf(m0 - gmax) : 0.0f;
    float w1 = (l1 > 0.0f) ? loom::scalar::expf(m1 - gmax) : 0.0f;
    float w2 = (l2 > 0.0f) ? loom::scalar::expf(m2 - gmax) : 0.0f;
    float w3 = (l3 > 0.0f) ? loom::scalar::expf(m3 - gmax) : 0.0f;
    float denom = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3;
    float inv_denom = 1.0f / denom;
    Float4 o0 = loom::vector::load<Float4>(
        s_out, loom::type::indices{q_local, Index{0}, d0});
    Float4 o1 = loom::vector::load<Float4>(
        s_out, loom::type::indices{q_local, Index{1}, d0});
    Float4 o2 = loom::vector::load<Float4>(
        s_out, loom::type::indices{q_local, Index{2}, d0});
    Float4 o3 = loom::vector::load<Float4>(
        s_out, loom::type::indices{q_local, Index{3}, d0});
    Float4 w0v = w0;
    Float4 w1v = w1;
    Float4 w2v = w2;
    Float4 w3v = w3;
    Float4 invv = inv_denom;
    Float4 numer = vector_fmaf(
        o3, w3v,
        vector_fmaf(o2, w2v,
                           vector_fmaf(o1, w1v, o0 * w0v)));
    BFloat4 out_bf = loom::convert<BFloat4>(numer * invv);
    Index qhead = kv_head * Index{2} + q_local;
    Index obase = qhead * Index{kDecoderHeadDim};
    loom::vector::store(out_bf, ov, loom::type::indices{Index{0}, obase + d0});
  }
}
#endif

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_qkv_rope_attn_decode_impl)
[[loom::priority(1)]]
void qwen_tts_qkv_rope_attn_decode_fallback(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q_in,
    loom::type::buffer<const BFloat> k_in,
    loom::type::buffer<const BFloat> v_in,
    loom::type::buffer<const BFloat> q_norm_weight,
    loom::type::buffer<const BFloat> k_norm_weight,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output, int pos_arg) {
  // Portable single-subgroup fallback (works for any lanes >= 1, incl. x86 lanes=1).
  Index kv_head = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);

  int base_pos_i32 = loom::index::cast<int>(resolve_position(pos_arg, work));
  Index base_pos = loom::index::cast(base_pos_i32);
  loom::assume(loom::predicate::range(base_pos, 0, kContextCapacity - 1));
  Index count = base_pos + Index{1};
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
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

  float pos_f = static_cast<float>(base_pos_i32);
  Index kbase = kv_head * Index{kDecoderHeadDim};

  // K norm + RoPE + store to KV cache; V store to KV cache.
  float ksq_local = 0.0f;
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    float x = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + d));
    ksq_local = ksq_local + x * x;
  }
  float kinv = loom::scalar::rsqrtf(
      loom::kernel::workgroup::reduce::addf(ksq_local) /
          static_cast<float>(kDecoderHeadDim) + 1.0e-6f);
  for (Index i = lane; i < Index{kDecoderHeadDim / 2}; i = i + lanes) {
    loom::assume(loom::predicate::range(i, 0, kDecoderHeadDim / 2 - 1));
    Index i2 = i + Index{kDecoderHeadDim / 2};
    float x1 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i));
    float x2 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i2));
    float w1 = static_cast<float>(loom::view::load(knw, i));
    float w2 = static_cast<float>(loom::view::load(knw, i2));
    float v1 = bf16_round(bf16_round(x1 * kinv) * w1);
    float v2 = bf16_round(bf16_round(x2 * kinv) * w2);
    float freq = loom::scalar::expf(
        -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i)));
    float ang = pos_f * freq;
    float c = bf16_round(loom::scalar::cosf(ang));
    float s = bf16_round(loom::scalar::sinf(ang));
    BFloat o1 = static_cast<BFloat>(
        bf16_round(bf16_round(v1 * c) + bf16_round(-v2 * s)));
    BFloat o2 = static_cast<BFloat>(
        bf16_round(bf16_round(v2 * c) + bf16_round(v1 * s)));
    loom::view::store(o1, kv_rw, Index{0}, kv_head, base_pos, i);
    loom::view::store(o2, kv_rw, Index{0}, kv_head, base_pos, i2);
  }
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    BFloat vv = loom::view::load(kv_in_v, Index{0}, kbase + d);
    loom::view::store(vv, kv_rw, Index{1}, kv_head, base_pos, d);
  }

  // Two query heads per KV head, zero arrays, exact F32 accumulation for any lanes >= 1.
  for (Index q_loc = Index{0}; q_loc < Index{2}; q_loc = q_loc + Index{1}) {
    loom::assume(loom::predicate::range(q_loc, 0, 1));
    Index qhead = kv_head * Index{2} + q_loc;
    Index qbase = qhead * Index{kDecoderHeadDim};
    float qsq_local = 0.0f;
    for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
      float x = static_cast<float>(loom::view::load(qv, Index{0}, qbase + d));
      qsq_local = qsq_local + x * x;
    }
    float qinv = loom::scalar::rsqrtf(
        loom::kernel::workgroup::reduce::addf(qsq_local) /
            static_cast<float>(kDecoderHeadDim) + 1.0e-6f);

    // Compute per-dim output using online softmax over j = 0..count-1.
    for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
      float m = -1.0e30f;
      float l = 0.0f;
      float acc = 0.0f;
      for (Index j = Index{0}; j < count; j = j + Index{1}) {
        loom::assume(loom::predicate::range(j, 0, kContextCapacity - 1));
        float part = 0.0f;
        for (Index i = lane; i < Index{kDecoderHeadDim / 2}; i = i + lanes) {
          loom::assume(loom::predicate::range(i, 0, kDecoderHeadDim / 2 - 1));
          Index i2 = i + Index{kDecoderHeadDim / 2};
          float x1 = static_cast<float>(loom::view::load(qv, Index{0}, qbase + i));
          float x2 = static_cast<float>(loom::view::load(qv, Index{0}, qbase + i2));
          float w1 = static_cast<float>(loom::view::load(qnw, i));
          float w2 = static_cast<float>(loom::view::load(qnw, i2));
          float v1 = bf16_round(bf16_round(x1 * qinv) * w1);
          float v2 = bf16_round(bf16_round(x2 * qinv) * w2);
          float freq = loom::scalar::expf(
              -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i)));
          float ang = pos_f * freq;
          float c = bf16_round(loom::scalar::cosf(ang));
          float s = bf16_round(loom::scalar::sinf(ang));
          float q1 = bf16_round(bf16_round(v1 * c) + bf16_round(-v2 * s));
          float q2 = bf16_round(bf16_round(v2 * c) + bf16_round(v1 * s));
          float k1 = static_cast<float>(
              loom::view::load(kv_ro, Index{0}, kv_head, j, i));
          float k2 = static_cast<float>(
              loom::view::load(kv_ro, Index{0}, kv_head, j, i2));
          part = part + q1 * k1 + q2 * k2;
        }
        float dot = loom::kernel::workgroup::reduce::addf(part);
        float sc = bf16_round(bf16_round(dot) * 0.08838834764831845f);
        float m_new = sc > m ? sc : m;
        float alpha = (l > 0.0f) ? loom::scalar::expf(m - m_new) : 0.0f;
        float p = loom::scalar::expf(sc - m_new);
        l = l * alpha + p;
        float vf = static_cast<float>(
            loom::view::load(kv_ro, Index{1}, kv_head, j, d));
        acc = acc * alpha + p * vf;
        m = m_new;
      }
      loom::view::store(static_cast<BFloat>(acc / l), ov, Index{0}, qbase + d);
    }
  }
}

static loom::kernel::configuration config_qkv_rope_attn_decode() {
  unsigned wg = loom::target::subgroup::size();
  if (wg == 32u) {
#if QWEN_TTS_ATTN_VARIANT == 1
    return {{static_cast<unsigned>(kDecoderHeads), 1u, 1u}, {128u, 1u, 1u}};
#else
    return {{static_cast<unsigned>(kDecoderKvHeads), 1u, 1u}, {256u, 1u, 1u}};
#endif
  }
  return {{static_cast<unsigned>(kDecoderKvHeads), 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_qkv_rope_attn_decode),
  loom::symbol("qwen_tts_dec_qkv_rope_attn_decode")]]
void qwen_tts_dec_qkv_rope_attn_decode(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q_in,
    loom::type::buffer<const BFloat> k_in,
    loom::type::buffer<const BFloat> v_in,
    loom::type::buffer<const BFloat> q_norm_weight,
    loom::type::buffer<const BFloat> k_norm_weight,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output, int pos_arg) {
  loom::template_apply<qwen_tts_qkv_rope_attn_decode_impl>(
      work, q_in, k_in, v_in, q_norm_weight, k_norm_weight, streams,
      layer_offset, output, pos_arg);
}

// --- Pass 7: Fused 2-token causal Q/KV norm+RoPE+KV+GQA (pos=0,1) --------
// Token 0 attends to {0} -> output[0] = V[0]!
// Token 1 attends to {0, 1} -> 2-element softmax over K[0], K[1] -> output[1]!
static loom::kernel::configuration config_qkv_rope_attn_m2() {
  unsigned wg = loom::target::subgroup::size();
  return {{static_cast<unsigned>(kDecoderKvHeads), 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_qkv_rope_attn_m2),
  loom::symbol("qwen_tts_dec_qkv_rope_attn_m2")]]
void qwen_tts_dec_qkv_rope_attn_m2(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> q_in,
    loom::type::buffer<const BFloat> k_in,
    loom::type::buffer<const BFloat> v_in,
    loom::type::buffer<const BFloat> q_norm_weight,
    loom::type::buffer<const BFloat> k_norm_weight,
    loom::type::buffer<unsigned char> streams, Offset layer_offset,
    loom::type::buffer<BFloat> output) {
  Index kv_head = static_cast<Index>(loom::kernel::workgroup::id.x);
  loom::assume(loom::predicate::range(kv_head, 0, kDecoderKvHeads - 1));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Offset row_offset = loom::index::scale(work_row(work), Offset{kStreamBytes});
  Offset kv_offset = row_offset + layer_offset;

  auto qv = loom::buffer::view<2, kDecoderDim>(q_in, {});
  auto kv_in_k = loom::buffer::view<2, kDecoderKvHeads * kDecoderHeadDim>(k_in, {});
  auto kv_in_v = loom::buffer::view<2, kDecoderKvHeads * kDecoderHeadDim>(v_in, {});
  auto qnw = loom::buffer::view<kDecoderHeadDim>(q_norm_weight, {});
  auto knw = loom::buffer::view<kDecoderHeadDim>(k_norm_weight, {});
  auto kv_rw = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                                  kDecoderHeadDim>(
      loom::buffer::cast<BFloat>(streams), kv_offset, {});
  auto kv_ro = loom::buffer::view<2, kDecoderKvHeads, kContextCapacity,
                                  kDecoderHeadDim>(
      loom::buffer::cast<const BFloat>(streams), kv_offset, {});
  auto ov = loom::buffer::view<2, kDecoderDim>(output, {});

  Index kbase = kv_head * Index{kDecoderHeadDim};

  float k0sq = 0.0f, k1sq = 0.0f;
  for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
    float a0 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + d));
    float a1 = static_cast<float>(loom::view::load(kv_in_k, Index{1}, kbase + d));
    k0sq = k0sq + a0 * a0;
    k1sq = k1sq + a1 * a1;
  }
  float k0inv = loom::scalar::rsqrtf(
      loom::kernel::workgroup::reduce::addf(k0sq) / 128.0f + 1.0e-6f);
  float k1inv = loom::scalar::rsqrtf(
      loom::kernel::workgroup::reduce::addf(k1sq) / 128.0f + 1.0e-6f);

  if (lanes == Index{32}) {
    // Wave32 fast path: 2 RoPE pairs per lane in registers (zero KV reload).
    float k0_lo[2], k0_hi[2], k1_lo[2], k1_hi[2];
    float v0_lo[2], v0_hi[2], v1_lo[2], v1_hi[2];
    float c1_tab[2], s1_tab[2];
    [[loom::unroll]] for (int k = 0; k < 2; ++k) {
      Index i = lane + Index{k * 32};
      loom::assume(loom::predicate::range(i, 0, 63));
      Index i2 = i + Index{64};
      float w1 = static_cast<float>(loom::view::load(knw, i));
      float w2 = static_cast<float>(loom::view::load(knw, i2));
      float x01 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i));
      float x02 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i2));
      float ko01 = bf16_round(bf16_round(x01 * k0inv) * w1);
      float ko02 = bf16_round(bf16_round(x02 * k0inv) * w2);
      k0_lo[k] = ko01; k0_hi[k] = ko02;
      loom::view::store(static_cast<BFloat>(ko01), kv_rw, Index{0}, kv_head, Index{0}, i);
      loom::view::store(static_cast<BFloat>(ko02), kv_rw, Index{0}, kv_head, Index{0}, i2);
      float freq = loom::scalar::expf(
          -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i)));
      float c = bf16_round(loom::scalar::cosf(freq));
      float s = bf16_round(loom::scalar::sinf(freq));
      c1_tab[k] = c; s1_tab[k] = s;
      float x11 = static_cast<float>(loom::view::load(kv_in_k, Index{1}, kbase + i));
      float x12 = static_cast<float>(loom::view::load(kv_in_k, Index{1}, kbase + i2));
      float n11 = bf16_round(bf16_round(x11 * k1inv) * w1);
      float n12 = bf16_round(bf16_round(x12 * k1inv) * w2);
      float ko11 = bf16_round(bf16_round(n11 * c) + bf16_round(-n12 * s));
      float ko12 = bf16_round(bf16_round(n12 * c) + bf16_round(n11 * s));
      k1_lo[k] = ko11; k1_hi[k] = ko12;
      loom::view::store(static_cast<BFloat>(ko11), kv_rw, Index{0}, kv_head, Index{1}, i);
      loom::view::store(static_cast<BFloat>(ko12), kv_rw, Index{0}, kv_head, Index{1}, i2);
      BFloat bv01 = loom::view::load(kv_in_v, Index{0}, kbase + i);
      BFloat bv02 = loom::view::load(kv_in_v, Index{0}, kbase + i2);
      BFloat bv11 = loom::view::load(kv_in_v, Index{1}, kbase + i);
      BFloat bv12 = loom::view::load(kv_in_v, Index{1}, kbase + i2);
      v0_lo[k] = static_cast<float>(bv01); v0_hi[k] = static_cast<float>(bv02);
      v1_lo[k] = static_cast<float>(bv11); v1_hi[k] = static_cast<float>(bv12);
      loom::view::store(bv01, kv_rw, Index{1}, kv_head, Index{0}, i);
      loom::view::store(bv02, kv_rw, Index{1}, kv_head, Index{0}, i2);
      loom::view::store(bv11, kv_rw, Index{1}, kv_head, Index{1}, i);
      loom::view::store(bv12, kv_rw, Index{1}, kv_head, Index{1}, i2);
    }
    for (Index q_loc = Index{0}; q_loc < Index{2}; q_loc = q_loc + Index{1}) {
      loom::assume(loom::predicate::range(q_loc, 0, 1));
      Index qhead = kv_head * Index{2} + q_loc;
      Index qbase = qhead * Index{kDecoderHeadDim};
      float q1sq = 0.0f;
      for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
        float x = static_cast<float>(loom::view::load(qv, Index{1}, qbase + d));
        q1sq = q1sq + x * x;
      }
      float q1inv = loom::scalar::rsqrtf(
          loom::kernel::workgroup::reduce::addf(q1sq) / 128.0f + 1.0e-6f);
      float d0_part = 0.0f, d1_part = 0.0f;
      [[loom::unroll]] for (int k = 0; k < 2; ++k) {
        Index i = lane + Index{k * 32};
        loom::assume(loom::predicate::range(i, 0, 63));
        Index i2 = i + Index{64};
        float x1 = static_cast<float>(loom::view::load(qv, Index{1}, qbase + i));
        float x2 = static_cast<float>(loom::view::load(qv, Index{1}, qbase + i2));
        float w1 = static_cast<float>(loom::view::load(qnw, i));
        float w2 = static_cast<float>(loom::view::load(qnw, i2));
        float n1 = bf16_round(bf16_round(x1 * q1inv) * w1);
        float n2 = bf16_round(bf16_round(x2 * q1inv) * w2);
        float c = c1_tab[k], s = s1_tab[k];
        float qo1 = bf16_round(bf16_round(n1 * c) + bf16_round(-n2 * s));
        float qo2 = bf16_round(bf16_round(n2 * c) + bf16_round(n1 * s));
        d0_part = d0_part + qo1 * k0_lo[k] + qo2 * k0_hi[k];
        d1_part = d1_part + qo1 * k1_lo[k] + qo2 * k1_hi[k];
      }
      float dot0 = loom::kernel::workgroup::reduce::addf(d0_part);
      float dot1 = loom::kernel::workgroup::reduce::addf(d1_part);
      float sc0 = bf16_round(bf16_round(dot0) * 0.08838834764831845f);
      float sc1 = bf16_round(bf16_round(dot1) * 0.08838834764831845f);
      float gmax = sc0 > sc1 ? sc0 : sc1;
      float e0 = loom::scalar::expf(sc0 - gmax);
      float e1 = loom::scalar::expf(sc1 - gmax);
      float inv_sum = 1.0f / (e0 + e1);
      float p0 = e0 * inv_sum, p1 = e1 * inv_sum;
      [[loom::unroll]] for (int k = 0; k < 2; ++k) {
        Index i = lane + Index{k * 32};
        loom::assume(loom::predicate::range(i, 0, 63));
        Index i2 = i + Index{64};
        loom::view::store(static_cast<BFloat>(v0_lo[k]), ov, Index{0}, qbase + i);
        loom::view::store(static_cast<BFloat>(v0_hi[k]), ov, Index{0}, qbase + i2);
        loom::view::store(static_cast<BFloat>(p0 * v0_lo[k] + p1 * v1_lo[k]),
                          ov, Index{1}, qbase + i);
        loom::view::store(static_cast<BFloat>(p0 * v0_hi[k] + p1 * v1_hi[k]),
                          ov, Index{1}, qbase + i2);
      }
    }
  } else {
    // Generic portable path for any lanes >= 1 (x86:avx2 lanes=1, gfx9 lanes=64).
    for (Index i = lane; i < Index{64}; i = i + lanes) {
      loom::assume(loom::predicate::range(i, 0, 63));
      Index i2 = i + Index{64};
      float w1 = static_cast<float>(loom::view::load(knw, i));
      float w2 = static_cast<float>(loom::view::load(knw, i2));
      float x01 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i));
      float x02 = static_cast<float>(loom::view::load(kv_in_k, Index{0}, kbase + i2));
      loom::view::store(static_cast<BFloat>(bf16_round(bf16_round(x01 * k0inv) * w1)),
                        kv_rw, Index{0}, kv_head, Index{0}, i);
      loom::view::store(static_cast<BFloat>(bf16_round(bf16_round(x02 * k0inv) * w2)),
                        kv_rw, Index{0}, kv_head, Index{0}, i2);
      float freq = loom::scalar::expf(
          -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i)));
      float c = bf16_round(loom::scalar::cosf(freq));
      float s = bf16_round(loom::scalar::sinf(freq));
      float x11 = static_cast<float>(loom::view::load(kv_in_k, Index{1}, kbase + i));
      float x12 = static_cast<float>(loom::view::load(kv_in_k, Index{1}, kbase + i2));
      float n11 = bf16_round(bf16_round(x11 * k1inv) * w1);
      float n12 = bf16_round(bf16_round(x12 * k1inv) * w2);
      loom::view::store(static_cast<BFloat>(bf16_round(bf16_round(n11 * c) + bf16_round(-n12 * s))),
                        kv_rw, Index{0}, kv_head, Index{1}, i);
      loom::view::store(static_cast<BFloat>(bf16_round(bf16_round(n12 * c) + bf16_round(n11 * s))),
                        kv_rw, Index{0}, kv_head, Index{1}, i2);
      loom::view::store(loom::view::load(kv_in_v, Index{0}, kbase + i),
                        kv_rw, Index{1}, kv_head, Index{0}, i);
      loom::view::store(loom::view::load(kv_in_v, Index{0}, kbase + i2),
                        kv_rw, Index{1}, kv_head, Index{0}, i2);
      loom::view::store(loom::view::load(kv_in_v, Index{1}, kbase + i),
                        kv_rw, Index{1}, kv_head, Index{1}, i);
      loom::view::store(loom::view::load(kv_in_v, Index{1}, kbase + i2),
                        kv_rw, Index{1}, kv_head, Index{1}, i2);
    }
    for (Index q_loc = Index{0}; q_loc < Index{2}; q_loc = q_loc + Index{1}) {
      loom::assume(loom::predicate::range(q_loc, 0, 1));
      Index qhead = kv_head * Index{2} + q_loc;
      Index qbase = qhead * Index{kDecoderHeadDim};
      float q1sq = 0.0f;
      for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
        float x = static_cast<float>(loom::view::load(qv, Index{1}, qbase + d));
        q1sq = q1sq + x * x;
      }
      float q1inv = loom::scalar::rsqrtf(
          loom::kernel::workgroup::reduce::addf(q1sq) / 128.0f + 1.0e-6f);
      float d0_part = 0.0f, d1_part = 0.0f;
      for (Index i = lane; i < Index{64}; i = i + lanes) {
        loom::assume(loom::predicate::range(i, 0, 63));
        Index i2 = i + Index{64};
        float x1 = static_cast<float>(loom::view::load(qv, Index{1}, qbase + i));
        float x2 = static_cast<float>(loom::view::load(qv, Index{1}, qbase + i2));
        float w1 = static_cast<float>(loom::view::load(qnw, i));
        float w2 = static_cast<float>(loom::view::load(qnw, i2));
        float n1 = bf16_round(bf16_round(x1 * q1inv) * w1);
        float n2 = bf16_round(bf16_round(x2 * q1inv) * w2);
        float freq = loom::scalar::expf(
            -0.21586735246819178f * static_cast<float>(loom::index::cast<int>(i)));
        float c = bf16_round(loom::scalar::cosf(freq));
        float s = bf16_round(loom::scalar::sinf(freq));
        float qo1 = bf16_round(bf16_round(n1 * c) + bf16_round(-n2 * s));
        float qo2 = bf16_round(bf16_round(n2 * c) + bf16_round(n1 * s));
        float k01 = static_cast<float>(loom::view::load(kv_ro, Index{0}, kv_head, Index{0}, i));
        float k02 = static_cast<float>(loom::view::load(kv_ro, Index{0}, kv_head, Index{0}, i2));
        float k11 = static_cast<float>(loom::view::load(kv_ro, Index{0}, kv_head, Index{1}, i));
        float k12 = static_cast<float>(loom::view::load(kv_ro, Index{0}, kv_head, Index{1}, i2));
        d0_part = d0_part + qo1 * k01 + qo2 * k02;
        d1_part = d1_part + qo1 * k11 + qo2 * k12;
      }
      float dot0 = loom::kernel::workgroup::reduce::addf(d0_part);
      float dot1 = loom::kernel::workgroup::reduce::addf(d1_part);
      float sc0 = bf16_round(bf16_round(dot0) * 0.08838834764831845f);
      float sc1 = bf16_round(bf16_round(dot1) * 0.08838834764831845f);
      float gmax = sc0 > sc1 ? sc0 : sc1;
      float e0 = loom::scalar::expf(sc0 - gmax);
      float e1 = loom::scalar::expf(sc1 - gmax);
      float inv_sum = 1.0f / (e0 + e1);
      float p0 = e0 * inv_sum, p1 = e1 * inv_sum;
      for (Index d = lane; d < Index{kDecoderHeadDim}; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDecoderHeadDim - 1));
        float v0 = static_cast<float>(loom::view::load(kv_ro, Index{1}, kv_head, Index{0}, d));
        float v1 = static_cast<float>(loom::view::load(kv_ro, Index{1}, kv_head, Index{1}, d));
        loom::view::store(static_cast<BFloat>(v0), ov, Index{0}, qbase + d);
        loom::view::store(static_cast<BFloat>(p0 * v0 + p1 * v1), ov, Index{1}, qbase + d);
      }
    }
  }
}

// --- SwiGLU --------------------------------------------------------------

template <loom::type::size_type DimN>
[[loom::inline]] void tts_swiglu_body(loom::type::buffer<unsigned char> work,
                                      loom::type::buffer<const BFloat> gate,
                                      loom::type::buffer<const BFloat> up,
                                      loom::type::buffer<BFloat> output,
                                      int token_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  constexpr Index kDim = Index{static_cast<long long>(DimN)};
  Index count = tokens * kDim;
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  auto gv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(gate), loom::type::indices{count});
  auto uv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(up), loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{count});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < count; i = i + stride) {
    loom::assume(loom::predicate::lt(i, count));
    float g = bf16_round(static_cast<float>(loom::view::load(gv, i)));
    float act = bf16_round(g / (1.0f + loom::scalar::expf(-g)));
    float u = static_cast<float>(loom::view::load(uv, i));
    float y = bf16_round(act * u);
    loom::view::store(static_cast<BFloat>(y), ov, i);
  }
}

static loom::kernel::configuration config_dec_swiglu() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_dec_swiglu), loom::symbol("qwen_tts_dec_swiglu")]]
void qwen_tts_dec_swiglu(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const BFloat> gate,
                         loom::type::buffer<const BFloat> up,
                         loom::type::buffer<BFloat> output, int token_arg) {
  tts_swiglu_body<6144>(work, gate, up, output, token_arg);
}

[[loom::kernel(config_dec_swiglu), loom::symbol("qwen_tts_pred_swiglu")]]
void qwen_tts_pred_swiglu(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const BFloat> gate,
                          loom::type::buffer<const BFloat> up,
                          loom::type::buffer<BFloat> output, int token_arg) {
  tts_swiglu_body<3072>(work, gate, up, output, token_arg);
}

// --- Last-row selection --------------------------------------------------

static loom::kernel::configuration config_select_last() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_select_last),
  loom::symbol("qwen_tts_select_last")]]
void qwen_tts_select_last(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const BFloat> hidden,
                          loom::type::buffer<BFloat> last,
                          int token_arg, int dim_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  Index dim = loom::index::cast(dim_arg);
  loom::assume(loom::predicate::range(tokens, 1, kContextCapacity));
  auto hv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      hidden, loom::type::indices{tokens, dim});
  auto ov = loom::buffer::view<1, loom::type::dynamic>(
      last, loom::type::indices{dim});
  Index row = tokens - Index{1};
  loom::assume(loom::predicate::lt(row, tokens));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < dim; d = d + lanes) {
    loom::assume(loom::predicate::lt(d, dim));
    BFloat value = loom::view::load(hv, row, d);
    loom::view::store(value, ov, Index{0}, d);
  }
}

static loom::kernel::configuration config_noop() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_noop), loom::symbol("qwen_tts_noop")]]
void qwen_tts_noop() {}

