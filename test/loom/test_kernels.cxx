// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Test-only small-shape instantiations of the production linear/RMSNorm/
// BF16, transposed-conv, and register-resident sampler template bodies.
// The production files are included directly so the checks exercise the exact
// kernels used by Qwen3-TTS.

#include "../../program/model/talker.cxx"
#include "../../program/model/prefill.cxx"
#include "../../program/model/codec.cxx"
#include "../../program/model/base.cxx"

#include "../../program/model/q8.cxx"

static loom::kernel::configuration test_cast_config(Index count) {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(test_cast_config), loom::symbol("test_cast_bf16")]]
void test_cast_bf16(loom::type::buffer<const float> input,
                    loom::type::buffer<BFloat> output, Index count) {
  loom::assume(loom::predicate::range(count, 1, 1048576));
  auto iv = loom::buffer::view<loom::type::dynamic>(
      input, loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{count});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < count; i = i + stride) {
    loom::assume(loom::predicate::range(i, 0, 1048575));
    loom::assume(loom::predicate::lt(i, count));
    float v = loom::view::load(iv, i);
    loom::view::store(static_cast<BFloat>(v), ov, i);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
static loom::kernel::configuration test_config_linear(Index tokens) {
  (void)tokens;
  QWEN_TTS_LAUNCH_1024();
}

static loom::kernel::configuration test_config_rmsnorm(Index tokens) {
  (void)tokens;
  QWEN_TTS_LAUNCH_1024();
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void test_linear_tokens(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<RowsN, ColsN, HasBias, Epilogue>(input, weight, bias, aux, output,
                                               tokens);
}

[[loom::kernel(test_config_linear<7, 9, true, 0>),
  loom::symbol("test_linear_plain")]]
void test_linear_plain(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(test_config_linear<7, 9, true, 0>),
  loom::symbol("test_linear_guard")]]
void test_linear_guard(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(test_config_linear<7, 9, true, 2>),
  loom::symbol("test_linear_residual")]]
void test_linear_residual(loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 2>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(test_config_rmsnorm), loom::symbol("test_rmsnorm_8")]]
void test_rmsnorm_8(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<BFloat> output, Index tokens) {
  dec_rmsnorm_body<8>(input, weight, output, tokens);
}

// --- Transposed conv pack + tiled GEMM vs naive unpacked scalar reference ---

static loom::kernel::configuration test_config_tc_init(Index count) {
  (void)count;
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(test_config_tc_init), loom::symbol("test_fill_pseudo_f32")]]
void test_fill_pseudo_f32(loom::type::buffer<float> out, Index count,
                          int salt) {
  loom::assume(loom::predicate::range(count, 1, 1048576));
  auto ov = loom::buffer::view<loom::type::dynamic>(
      out, loom::type::indices{count});
  for (Index i = grid_index(); i < count; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, count));
    int ii = loom::index::cast<int>(i);
    int h = (ii * 1103515245 + salt * 12345) & 0x7FFF;
    float v = (static_cast<float>(h) * (1.0f / 16384.0f)) - 1.0f;
    loom::view::store(v, ov, i);
  }
}

[[loom::kernel(config_pack_transconv), loom::symbol("test_pack_tc_64x32x6")]]
void test_pack_tc_64x32x6(loom::type::buffer<const float> src,
                          loom::type::buffer<float> dst) {
  pack_transconv_f32_body<64, 32, 6>(src, dst);
}

static loom::kernel::configuration test_config_tc_naive(Index in_tokens) {
  (void)in_tokens;
  QWEN_TTS_LAUNCH_1024();
}

// Exact original naive causal transposed-conv formula on canonical [Cin,Cout,K].
[[loom::kernel(test_config_tc_naive),
  loom::symbol("test_transconv_ref_64x32x6_s3")]]
void test_transconv_ref_64x32x6_s3(loom::type::buffer<const float> input,
                                   loom::type::buffer<const float> weight,
                                   loom::type::buffer<const float> bias,
                                   loom::type::buffer<float> output,
                                   Index in_tokens) {
  constexpr long long kCinV = 64;
  constexpr long long kCoutV = 32;
  constexpr long long kKV = 6;
  constexpr long long kSV = 3;
  loom::assume(loom::predicate::range(in_tokens, 1, 256));
  Index out_tokens = in_tokens * Index{kSV};
  auto iv = loom::buffer::view<loom::type::dynamic, 64>(
      input, loom::type::indices{in_tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, 32>(
      output, loom::type::indices{out_tokens});
  auto wv = loom::buffer::view<64, 32, 6>(weight, {});
  auto bv = loom::buffer::view<32>(bias, {});
  Index total = out_tokens * Index{kCoutV};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    Index co = idx % Index{kCoutV};
    Index o = idx / Index{kCoutV};
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::lt(o, out_tokens));
    float acc = loom::view::load(bv, co);
    for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
      if (o >= kk) {
        Index diff = o - kk;
        if ((diff % Index{kSV}) == Index{0}) {
          Index src = diff / Index{kSV};
          if (src < in_tokens) {
            loom::assume(loom::predicate::lt(src, in_tokens));
            for (Index ci = Index{0}; ci < Index{kCinV}; ci = ci + Index{1}) {
              loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
              acc = acc + loom::view::load(iv, src, ci) *
                          loom::view::load(wv, ci, co, kk);
            }
          }
        }
      }
    }
    loom::view::store(acc, ov, o, co);
  }
}

static loom::kernel::configuration test_config_tc_prod(Index in_tokens) {
  (void)in_tokens;
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.test_tc_64x32x6_s3")
void test_tc_64x32x6_s3_impl(Index in_tokens,
                             loom::type::buffer<const float> input,
                             loom::type::buffer<const float> weight,
                             loom::type::buffer<const float> bias,
                             loom::type::buffer<float> output);

LOOM_DEVICE LOOM_TEMPLATE_DEF(test_tc_64x32x6_s3_impl)
[[loom::priority(1)]]
void test_tc_64x32x6_s3_fallback(Index in_tokens,
                                 loom::type::buffer<const float> input,
                                 loom::type::buffer<const float> weight,
                                 loom::type::buffer<const float> bias,
                                 loom::type::buffer<float> output) {
  f32_transconv_fallback_body<64, 32, 6, 3>(in_tokens, input, weight, bias,
                                            output);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(test_tc_64x32x6_s3_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void test_tc_64x32x6_s3_tiled(Index in_tokens,
                              loom::type::buffer<const float> input,
                              loom::type::buffer<const float> weight,
                              loom::type::buffer<const float> bias,
                              loom::type::buffer<float> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  f32_transconv_tiled_body<64, 32, 6, 3>(in_tokens, input, weight, bias,
                                         output);
}

[[loom::kernel(test_config_tc_prod),
  loom::symbol("test_transconv_prod_64x32x6_s3")]]
void test_transconv_prod_64x32x6_s3(loom::type::buffer<const float> input,
                                    loom::type::buffer<const float> weight,
                                    loom::type::buffer<const float> bias,
                                    loom::type::buffer<float> output,
                                    Index in_tokens) {
  loom::template_apply<test_tc_64x32x6_s3_impl>(in_tokens, input, weight, bias,
                                                output);
}

// --- Register-resident 256-thread sampler vs scalar fallback reference ------

static loom::kernel::configuration test_config_single() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

// Populates logits with exact ties across lanes and waves, plus suppressed
// tokens (>=2048), EOS (2150), and history entries (including duplicates and
// both positive/negative logits) to stress tie-breaking & repetition penalty.
[[loom::kernel(test_config_single), loom::symbol("test_init_sampler_inputs")]]
void test_init_sampler_inputs(loom::type::buffer<BFloat> logits,
                              loom::type::buffer<int> history,
                              int vocab_n, int mode) {
  loom::assume(loom::predicate::range(vocab_n, 2048, 3072));
  auto lv = loom::buffer::view<loom::type::dynamic>(
      logits, loom::type::indices{loom::index::cast(vocab_n)});
  auto hv = loom::buffer::view<kMaxFrames>(history, {});
  for (int i = 0; i < vocab_n; ++i) {
    Index ii = loom::index::cast(i);
    int h = ((i * 73 + mode * 97) % 101) - 50;
    float v = static_cast<float>(h) * 0.0625f;
    loom::view::store(static_cast<BFloat>(v), lv, ii);
  }
  // Deliberate ties across same lane (17 & 273 = 17+256) and across waves
  // (100 in wave 3, 529 in wave 0, 1041 in wave 0, 1550 in wave 0).
  loom::view::store(static_cast<BFloat>(6.0f), lv, Index{17});
  loom::view::store(static_cast<BFloat>(6.0f), lv, Index{273});
  loom::view::store(static_cast<BFloat>(6.0f), lv, Index{100});
  loom::view::store(static_cast<BFloat>(5.5f), lv, Index{529});
  loom::view::store(static_cast<BFloat>(5.5f), lv, Index{1041});
  loom::view::store(static_cast<BFloat>(5.5f), lv, Index{1550});
  loom::view::store(static_cast<BFloat>(-1.5f), lv, Index{42});
  if (vocab_n > 2200) {
    // Huge suppressed token (must be masked to -3e38f in Talker mode).
    loom::view::store(static_cast<BFloat>(50.0f), lv, Index{2050});
    // Unsuppressed EOS token (2150) tied with 5.5f.
    loom::view::store(static_cast<BFloat>(5.5f), lv, Index{kCodecEosId});
  }
  // History containing 17 (penalizes 6.0 -> 6.0/1.05 = 5.714 so 100 wins
  // greedy!), 42 (negative logit penalized -1.5 * 1.05), duplicate 17, and
  // out-of-range sentinel (-1) to verify bounds-checking.
  loom::view::store(17, hv, Index{0});
  loom::view::store(42, hv, Index{1});
  loom::view::store(17, hv, Index{2});
  loom::view::store(529, hv, Index{3});
  loom::view::store(-1, hv, Index{4});
  loom::view::store(273, hv, Index{5});
  loom::view::store(1041, hv, Index{6});
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.test_sample_talker_core")
void test_sample_talker_core_impl(loom::type::buffer<int> history,
                                  loom::type::buffer<int> codes,
                                  loom::type::buffer<const BFloat> logits,
                                  loom::type::buffer<int> output,
                                  int frame_i, int greedy, int seed_lo,
                                  int seed_hi, int current, int arg);

LOOM_DEVICE LOOM_TEMPLATE_DEF(test_sample_talker_core_impl)
[[loom::priority(1)]]
void test_sample_talker_core_fb(loom::type::buffer<int> history,
                                loom::type::buffer<int> codes,
                                loom::type::buffer<const BFloat> logits,
                                loom::type::buffer<int> output,
                                int frame_i, int greedy, int seed_lo,
                                int seed_hi, int current, int arg) {
  sampling_fallback_core<kTalkerVocab, true>(history, Offset{0}, codes, Offset{0}, logits, output,
                                             frame_i, greedy, seed_lo, seed_hi,
                                             current, arg);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(test_sample_talker_core_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void test_sample_talker_core_w32(loom::type::buffer<int> history,
                                 loom::type::buffer<int> codes,
                                 loom::type::buffer<const BFloat> logits,
                                 loom::type::buffer<int> output,
                                 int frame_i, int greedy, int seed_lo,
                                 int seed_hi, int current, int arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  sampling_wave_core<kTalkerVocab, true>(history, Offset{0}, codes, Offset{0}, logits, output,
                                         frame_i, greedy, seed_lo, seed_hi,
                                         current, arg);
}

[[loom::kernel(config_tts_sample), loom::symbol("test_sample_talker_prod")]]
void test_sample_talker_prod(loom::type::buffer<int> history,
                             loom::type::buffer<int> codes,
                             loom::type::buffer<const BFloat> logits,
                             loom::type::buffer<int> output,
                             int frame_i, int greedy, int seed_lo, int seed_hi,
                             int current, int arg) {
  loom::template_apply<test_sample_talker_core_impl>(
      history, codes, logits, output, frame_i, greedy, seed_lo, seed_hi,
      current, arg);
}

[[loom::kernel(test_config_single), loom::symbol("test_sample_talker_ref")]]
void test_sample_talker_ref(loom::type::buffer<int> history,
                            loom::type::buffer<int> codes,
                            loom::type::buffer<const BFloat> logits,
                            loom::type::buffer<int> output,
                            int frame_i, int greedy, int seed_lo, int seed_hi,
                            int current, int arg) {
  sampling_fallback_core<kTalkerVocab, true>(history, Offset{0}, codes, Offset{0}, logits, output,
                                             frame_i, greedy, seed_lo, seed_hi,
                                             current, arg);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.test_sample_pred_core")
void test_sample_pred_core_impl(loom::type::buffer<int> history,
                                loom::type::buffer<int> codes,
                                loom::type::buffer<const BFloat> logits,
                                loom::type::buffer<int> output,
                                int frame_i, int greedy, int seed_lo,
                                int seed_hi, int current, int arg);

LOOM_DEVICE LOOM_TEMPLATE_DEF(test_sample_pred_core_impl)
[[loom::priority(1)]]
void test_sample_pred_core_fb(loom::type::buffer<int> history,
                              loom::type::buffer<int> codes,
                              loom::type::buffer<const BFloat> logits,
                              loom::type::buffer<int> output,
                              int frame_i, int greedy, int seed_lo,
                              int seed_hi, int current, int arg) {
  sampling_fallback_core<kCodecVocab, false>(history, Offset{0}, codes, Offset{0}, logits, output,
                                             frame_i, greedy, seed_lo, seed_hi,
                                             current, arg);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(test_sample_pred_core_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void test_sample_pred_core_w32(loom::type::buffer<int> history,
                               loom::type::buffer<int> codes,
                               loom::type::buffer<const BFloat> logits,
                               loom::type::buffer<int> output,
                               int frame_i, int greedy, int seed_lo,
                               int seed_hi, int current, int arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  sampling_wave_core<kCodecVocab, false>(history, Offset{0}, codes, Offset{0}, logits, output,
                                         frame_i, greedy, seed_lo, seed_hi,
                                         current, arg);
}

[[loom::kernel(config_tts_sample), loom::symbol("test_sample_pred_prod")]]
void test_sample_pred_prod(loom::type::buffer<int> history,
                           loom::type::buffer<int> codes,
                           loom::type::buffer<const BFloat> logits,
                           loom::type::buffer<int> output,
                           int frame_i, int greedy, int seed_lo, int seed_hi,
                           int current, int arg) {
  loom::template_apply<test_sample_pred_core_impl>(
      history, codes, logits, output, frame_i, greedy, seed_lo, seed_hi,
      current, arg);
}

[[loom::kernel(test_config_single), loom::symbol("test_sample_pred_ref")]]
void test_sample_pred_ref(loom::type::buffer<int> history,
                          loom::type::buffer<int> codes,
                          loom::type::buffer<const BFloat> logits,
                          loom::type::buffer<int> output,
                          int frame_i, int greedy, int seed_lo, int seed_hi,
                          int current, int arg) {
  sampling_fallback_core<kCodecVocab, false>(history, Offset{0}, codes, Offset{0}, logits, output,
                                             frame_i, greedy, seed_lo, seed_hi,
                                             current, arg);
}

// --- Pass 2: Wave32 M=1 GEMV, Fused GateUp+SwiGLU, and Small-M unit tests ---

static loom::kernel::configuration test_config_scalar_lin(Index tokens) {
  (void)tokens;
  QWEN_TTS_LAUNCH_1024();
}

// Scalar reference oracle for any (RowsN, ColsN, Epilogue, tokens).
template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue>
[[loom::inline]] void test_linear_scalar_ref(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  linear_scalar_dynamic(Index{static_cast<long long>(RowsN)},
                        Index{static_cast<long long>(ColsN)}, Index{0},
                        Index{Epilogue}, input, weight, weight, aux, output,
                        tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_fill_pseudo_bf16")]]
void test_fill_pseudo_bf16(loom::type::buffer<BFloat> out, Index count,
                           int salt) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(
      out, loom::type::indices{count});
  for (Index i = grid_index(); i < count; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, count));
    int ii = loom::index::cast<int>(i);
    int h = ((ii * 1103515245 + salt * 12345) >> 4) & 0xFF;
    float v = (static_cast<float>(h) * (1.0f / 512.0f)) - 0.25f;
    loom::view::store(static_cast<BFloat>(v), ov, i);
  }
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_po_ref")]]
void test_gemv_po_ref(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<const BFloat> weight,
                      loom::type::buffer<const BFloat> aux,
                      loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<1024, 2048, 2>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_pdown_ref")]]
void test_gemv_pdown_ref(loom::type::buffer<const BFloat> input,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> aux,
                         loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<1024, 3072, 2>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_plm_ref")]]
void test_gemv_plm_ref(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<2048, 1024, 0>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_kv_ref")]]
void test_gemv_kv_ref(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<const BFloat> weight,
                      loom::type::buffer<const BFloat> aux,
                      loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<1024, 1024, 0>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_gate_ref")]]
void test_gemv_gate_ref(loom::type::buffer<const BFloat> input,
                        loom::type::buffer<const BFloat> weight,
                        loom::type::buffer<const BFloat> aux,
                        loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<3072, 1024, 0>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_swiglu_3072_ref")]]
void test_swiglu_3072_ref(loom::type::buffer<const BFloat> gate,
                          loom::type::buffer<const BFloat> up,
                          loom::type::buffer<BFloat> output, Index count) {
  loom::assume(loom::predicate::range(count, 1, 65536));
  auto gv = loom::buffer::view<loom::type::dynamic>(
      gate, loom::type::indices{count});
  auto uv = loom::buffer::view<loom::type::dynamic>(
      up, loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{count});
  for (Index i = grid_index(); i < count; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, count));
    float g = bf16_round(static_cast<float>(loom::view::load(gv, i)));
    float act = bf16_round(g / (1.0f + loom::scalar::expf(-g)));
    float u = static_cast<float>(loom::view::load(uv, i));
    loom::view::store(static_cast<BFloat>(bf16_round(act * u)), ov, i);
  }
}

// Small-M production wrapper exercising linear_body -> qwen_tts_linear_tile
// (dispatches to linear_vec_smallm_dynamic on gfx11 wave32, scalar on CPU).
[[loom::kernel(test_config_scalar_lin), loom::symbol("test_smallm_plain_prod")]]
void test_smallm_plain_prod(loom::type::buffer<const BFloat> input,
                            loom::type::buffer<const BFloat> weight,
                            loom::type::buffer<const BFloat> aux,
                            loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<64, 256, false, 0>(input, weight, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_smallm_plain_ref")]]
void test_smallm_plain_ref(loom::type::buffer<const BFloat> input,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<const BFloat> aux,
                           loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<64, 256, 0>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_smallm_resid_prod")]]
void test_smallm_resid_prod(loom::type::buffer<const BFloat> input,
                            loom::type::buffer<const BFloat> weight,
                            loom::type::buffer<const BFloat> aux,
                            loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<64, 256, false, 2>(input, weight, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_smallm_resid_ref")]]
void test_smallm_resid_ref(loom::type::buffer<const BFloat> input,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<const BFloat> aux,
                           loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<64, 256, 2>(input, weight, aux, output, tokens);
}

// --- Pass 3: Packed Conv7+Snake, Tiled Conv1+ResAdd, and Readout unit tests ---

[[loom::kernel(config_tts_codec_wg128), loom::symbol("test_pack_c7_32x64x7")]]
void test_pack_c7_32x64x7(loom::type::buffer<const float> src,
                          loom::type::buffer<float> dst) {
  pack_conv7_f32_body<32, 64, 7>(src, dst);
}

// Naive unpacked [Cout, Cin, 7] causal dilated conv7 + SnakeBeta reference.
template <int Dil>
[[loom::inline]] void test_conv7_naive_ref_body(
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output, Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, 256));
  auto iv = loom::buffer::view<loom::type::dynamic, 64>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, 32>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<32, 64, 7>(weight, {});
  auto bv = loom::buffer::view<32>(bias, {});
  auto av = loom::buffer::view<32>(alpha, {});
  auto betav = loom::buffer::view<32>(beta, {});
  Index total = tokens * Index{32};
  for (Index i = grid_index(); i < total; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, total));
    Index co = i % Index{32};
    Index t = i / Index{32};
    loom::assume(loom::predicate::range(co, 0, 31));
    loom::assume(loom::predicate::ge(t, Index{0}));
    loom::assume(loom::predicate::lt(t, tokens));
    float acc = loom::view::load(bv, co);
    for (Index kk = Index{0}; kk < Index{7}; kk = kk + Index{1}) {
      Index off = (Index{6} - kk) * Index{Dil};
      if (t >= off) {
        Index src_t = t - off;
        if (src_t < tokens) {
          loom::assume(loom::predicate::ge(src_t, Index{0}));
          loom::assume(loom::predicate::lt(src_t, tokens));
          for (Index ci = Index{0}; ci < Index{64}; ci = ci + Index{1}) {
            loom::assume(loom::predicate::range(ci, 0, 63));
            acc = acc + loom::view::load(iv, src_t, ci) *
                        loom::view::load(wv, co, ci, kk);
          }
        }
      }
    }
    float y = codec_snake_value(acc, loom::view::load(av, co),
                                loom::view::load(betav, co));
    loom::view::store(y, ov, t, co);
  }
}

static loom::kernel::configuration test_config_c7_ref(Index tokens) {
  (void)tokens;
  QWEN_TTS_LAUNCH_1024();
}

static loom::kernel::configuration test_config_c7_prod(Index tokens) {
  (void)tokens;
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

[[loom::kernel(test_config_c7_ref), loom::symbol("test_conv7_ref_d1")]]
void test_conv7_ref_d1(loom::type::buffer<const float> input,
                       loom::type::buffer<const float> weight,
                       loom::type::buffer<const float> bias,
                       loom::type::buffer<const float> alpha,
                       loom::type::buffer<const float> beta,
                       loom::type::buffer<float> output, Index tokens) {
  test_conv7_naive_ref_body<1>(input, weight, bias, alpha, beta, output, tokens);
}

[[loom::kernel(test_config_c7_ref), loom::symbol("test_conv7_ref_d9")]]
void test_conv7_ref_d9(loom::type::buffer<const float> input,
                       loom::type::buffer<const float> weight,
                       loom::type::buffer<const float> bias,
                       loom::type::buffer<const float> alpha,
                       loom::type::buffer<const float> beta,
                       loom::type::buffer<float> output, Index tokens) {
  test_conv7_naive_ref_body<9>(input, weight, bias, alpha, beta, output, tokens);
}

#define TEST_CONV7_PROD_WRAP(sym, Dil)                                        \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index tokens,                                               \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const float> weight,                     \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<const float> alpha,                      \
                  loom::type::buffer<const float> beta,                       \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(Index tokens,                                                 \
                loom::type::buffer<const float> input,                        \
                loom::type::buffer<const float> weight,                       \
                loom::type::buffer<const float> bias,                         \
                loom::type::buffer<const float> alpha,                        \
                loom::type::buffer<const float> beta,                         \
                loom::type::buffer<float> output) {                           \
    f32_conv7_snake_fallback_body<64, 32, 7, Dil>(                            \
        tokens, input, weight, bias, alpha, beta, output);                    \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index tokens,                                              \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const float> weight,                    \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<const float> alpha,                     \
                   loom::type::buffer<const float> beta,                      \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_conv7_snake_tiled_body<64, 32, 7, Dil>(                               \
        tokens, input, weight, bias, alpha, beta, output);                    \
  }                                                                           \
  [[loom::kernel(test_config_c7_prod), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> alpha,                             \
           loom::type::buffer<const float> beta,                              \
           loom::type::buffer<float> output, Index tokens) {                  \
    loom::template_apply<sym##_impl>(tokens, input, weight, bias, alpha,      \
                                     beta, output);                           \
  }

TEST_CONV7_PROD_WRAP(test_conv7_prod_d1, 1)
TEST_CONV7_PROD_WRAP(test_conv7_prod_d9, 9)

// Conv1 + ResAdd [+ SnakeBeta] tests (64 -> 64).
[[loom::kernel(test_config_c7_ref), loom::symbol("test_conv1_resadd_ref")]]
void test_conv1_resadd_ref(loom::type::buffer<const float> input,
                           loom::type::buffer<const float> weight,
                           loom::type::buffer<const float> bias,
                           loom::type::buffer<const float> residual,
                           loom::type::buffer<const float> alpha,
                           loom::type::buffer<const float> beta,
                           loom::type::buffer<float> output, Index tokens) {
  f32_conv1_resadd_fallback_body<64, 64, false>(
      tokens, input, weight, bias, residual, alpha, beta, output);
}

[[loom::kernel(test_config_c7_ref), loom::symbol("test_conv1_resadd_snake_ref")]]
void test_conv1_resadd_snake_ref(loom::type::buffer<const float> input,
                                 loom::type::buffer<const float> weight,
                                 loom::type::buffer<const float> bias,
                                 loom::type::buffer<const float> residual,
                                 loom::type::buffer<const float> alpha,
                                 loom::type::buffer<const float> beta,
                                 loom::type::buffer<float> output,
                                 Index tokens) {
  f32_conv1_resadd_fallback_body<64, 64, true>(
      tokens, input, weight, bias, residual, alpha, beta, output);
}

#define TEST_CONV1_PROD_WRAP(sym, PostSnake)                                  \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #sym)                                 \
  void sym##_impl(Index tokens,                                               \
                  loom::type::buffer<const float> input,                      \
                  loom::type::buffer<const float> weight,                     \
                  loom::type::buffer<const float> bias,                       \
                  loom::type::buffer<const float> residual,                   \
                  loom::type::buffer<const float> alpha,                      \
                  loom::type::buffer<const float> beta,                       \
                  loom::type::buffer<float> output);                          \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void sym##_fb(Index tokens,                                                 \
                loom::type::buffer<const float> input,                        \
                loom::type::buffer<const float> weight,                       \
                loom::type::buffer<const float> bias,                         \
                loom::type::buffer<const float> residual,                     \
                loom::type::buffer<const float> alpha,                        \
                loom::type::buffer<const float> beta,                         \
                loom::type::buffer<float> output) {                           \
    f32_conv1_resadd_fallback_body<64, 64, PostSnake>(                        \
        tokens, input, weight, bias, residual, alpha, beta, output);          \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(sym##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void sym##_tiled(Index tokens,                                              \
                   loom::type::buffer<const float> input,                     \
                   loom::type::buffer<const float> weight,                    \
                   loom::type::buffer<const float> bias,                      \
                   loom::type::buffer<const float> residual,                  \
                   loom::type::buffer<const float> alpha,                     \
                   loom::type::buffer<const float> beta,                      \
                   loom::type::buffer<float> output)                          \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    f32_conv1_resadd_tiled_body<64, 64, PostSnake>(                           \
        tokens, input, weight, bias, residual, alpha, beta, output);          \
  }                                                                           \
  [[loom::kernel(test_config_c7_prod), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<const float> input,                             \
           loom::type::buffer<const float> weight,                            \
           loom::type::buffer<const float> bias,                              \
           loom::type::buffer<const float> residual,                          \
           loom::type::buffer<const float> alpha,                             \
           loom::type::buffer<const float> beta,                              \
           loom::type::buffer<float> output, Index tokens) {                  \
    loom::template_apply<sym##_impl>(tokens, input, weight, bias, residual,   \
                                     alpha, beta, output);                    \
  }

TEST_CONV1_PROD_WRAP(test_conv1_resadd_prod, false)
TEST_CONV1_PROD_WRAP(test_conv1_resadd_snake_prod, true)

// Readout (96 -> 1, k=7) test kernels exercising exact production impl.
[[loom::kernel(test_config_c7_ref), loom::symbol("test_readout_ref")]]
void test_readout_ref(loom::type::buffer<const float> input,
                      loom::type::buffer<const float> weight,
                      loom::type::buffer<const float> bias,
                      loom::type::buffer<float> output,
                      Index tokens, Index skip_samples, Index out_samples) {
  tts_codec_readout_fallback_core(tokens, skip_samples, out_samples, input,
                                  weight, bias, output, Offset{0});
}

[[loom::kernel(test_config_c7_prod), loom::symbol("test_readout_prod")]]
void test_readout_prod(loom::type::buffer<const float> input,
                       loom::type::buffer<const float> weight,
                       loom::type::buffer<const float> bias,
                       loom::type::buffer<float> output,
                       Index tokens, Index skip_samples, Index out_samples) {
  loom::template_apply<tts_codec_readout_impl>(
      tokens, skip_samples, out_samples, input, weight, bias, output,
      Offset{0});
}

// --- Review polish: 1.7B wave32 GEMV refs & small-M bias+SiLU edge wrappers ---

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_6144x2048_ref")]]
void test_gemv_6144x2048_ref(loom::type::buffer<const BFloat> input,
                             loom::type::buffer<const BFloat> weight,
                             loom::type::buffer<const BFloat> aux,
                             loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<6144, 2048, 0>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_2048x2048_ref")]]
void test_gemv_2048x2048_ref(loom::type::buffer<const BFloat> input,
                             loom::type::buffer<const BFloat> weight,
                             loom::type::buffer<const BFloat> aux,
                             loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<2048, 2048, 0>(input, weight, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_1024x2048_ref")]]
void test_gemv_1024x2048_ref(loom::type::buffer<const BFloat> input,
                             loom::type::buffer<const BFloat> weight,
                             loom::type::buffer<const BFloat> aux,
                             loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<1024, 2048, 0>(input, weight, aux, output, tokens);
}

// Non-256-multiple cols=24 with has_bias=1 and epilogue=4 (SiLU): routes both
// tokens=1 and tokens=15 through qwen_tts_linear_tile -> linear_vec_smallm_dynamic.
[[loom::kernel(test_config_scalar_lin), loom::symbol("test_smallm_bias_silu_prod")]]
void test_smallm_bias_silu_prod(loom::type::buffer<const BFloat> input,
                                loom::type::buffer<const BFloat> weight,
                                loom::type::buffer<const BFloat> bias,
                                loom::type::buffer<const BFloat> aux,
                                loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<32, 24, true, 4>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_smallm_bias_silu_ref")]]
void test_smallm_bias_silu_ref(loom::type::buffer<const BFloat> input,
                               loom::type::buffer<const BFloat> weight,
                               loom::type::buffer<const BFloat> bias,
                               loom::type::buffer<const BFloat> aux,
                               loom::type::buffer<BFloat> output, Index tokens) {
  linear_scalar_dynamic(Index{32}, Index{24}, Index{1}, Index{4},
                        input, weight, bias, aux, output, tokens);
}

// --- Pass 5-8 unit test wrappers: fused attn, sq_partials + inline-RMSNorm, M=2 ---

[[loom::kernel(config_tts_single_wg), loom::symbol("test_init_work_pos")]]
void test_init_work_pos(loom::type::buffer<unsigned char> work, int pos) {
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  if (lane == Index{0}) {
    auto hdr = loom::buffer::view<16>(loom::buffer::cast<int>(work), Offset{0}, {});
    loom::view::store(0, hdr, Index{kWorkRow0});
    loom::view::store(1, hdr, Index{kWorkTalkerTokens});
    loom::view::store(pos, hdr, Index{kWorkTalkerPosition});
    loom::view::store(0, hdr, Index{kWorkFrame});
  }
}

[[loom::kernel(config_dec_rmsnorm_m1), loom::symbol("test_rmsnorm_m1_1024_prod")]]
void test_rmsnorm_m1_1024_prod(loom::type::buffer<const BFloat> input,
                               loom::type::buffer<const BFloat> weight,
                               loom::type::buffer<BFloat> output) {
  dec_rmsnorm_m1_body<1024>(input, weight, output);
}

[[loom::kernel(config_dec_rmsnorm_m1), loom::symbol("test_rmsnorm_m1_2048_prod")]]
void test_rmsnorm_m1_2048_prod(loom::type::buffer<const BFloat> input,
                               loom::type::buffer<const BFloat> weight,
                               loom::type::buffer<BFloat> output) {
  dec_rmsnorm_m1_body<2048>(input, weight, output);
}

// --- 0.6B Base speaker encoder FC (1024x3072) prod + scalar ref wrappers ---

[[loom::kernel(config_tts_base), loom::symbol("test_base_fc_06b_prod")]]
void test_base_fc_06b_prod(loom::type::buffer<const BFloat> pooled,
                           loom::type::buffer<const BFloat> weight,
                           loom::type::buffer<const BFloat> bias,
                           loom::type::buffer<unsigned char> conditioning,
                           int slot_i) {
  loom::assume(loom::predicate::range(slot_i, 0, 15));
  tts_base_fc_body<1024>(pooled, Offset{0}, loom::index::cast(slot_i),
                         weight, bias, conditioning);
}

[[loom::kernel(config_tts_base), loom::symbol("test_base_fc_06b_ref")]]
void test_base_fc_06b_ref(loom::type::buffer<const BFloat> pooled,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<unsigned char> conditioning,
                          int slot_i) {
  loom::assume(loom::predicate::range(slot_i, 0, 15));
  Index slot = loom::index::cast(slot_i);
  auto pv = loom::buffer::view<3072>(pooled, Offset{0}, {});
  auto wv = loom::buffer::view<1024, 3072, 1>(weight, {});
  auto bv = loom::buffer::view<1024>(bias, {});
  auto out = loom::buffer::view<1024>(
      loom::buffer::cast<BFloat>(conditioning),
      loom::index::scale(slot, Offset{8192}), {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  if (lane == Index{0}) {
    for (Index co = static_cast<Index>(loom::kernel::workgroup::id.x);
         co < Index{1024}; co = co + task_stride) {
      loom::assume(loom::predicate::range(co, 0, 1023));
      float acc = 0.0f;
      for (Index ci = Index{0}; ci < Index{3072}; ci = ci + Index{1}) {
        loom::assume(loom::predicate::range(ci, 0, 3071));
        acc = acc + static_cast<float>(loom::view::load(pv, ci)) *
                    static_cast<float>(loom::view::load(wv, co, ci, Index{0}));
      }
      float y = bf16_round(acc + static_cast<float>(loom::view::load(bv, co)));
      loom::view::store(static_cast<BFloat>(y), out, co);
    }
  }
}

// --- Track 1 Q8 unit test wrappers (pack + decode + edge cases) -----------

[[loom::kernel(config_pack_q8), loom::symbol("test_pack_q8_1048576")]]
void test_pack_q8_1048576(loom::type::buffer<unsigned char> dst,
                          loom::type::buffer<const BFloat> src) {
  pack_q8_32_body<1048576>(src, dst);
}

[[loom::kernel(config_pack_q8), loom::symbol("test_pack_q8_2097152")]]
void test_pack_q8_2097152(loom::type::buffer<unsigned char> dst,
                          loom::type::buffer<const BFloat> src) {
  pack_q8_32_body<2097152>(src, dst);
}

[[loom::kernel(config_pack_q8), loom::symbol("test_pack_q8_3145728")]]
void test_pack_q8_3145728(loom::type::buffer<unsigned char> dst,
                          loom::type::buffer<const BFloat> src) {
  pack_q8_32_body<3145728>(src, dst);
}

[[loom::kernel(config_pack_q8), loom::symbol("test_pack_q8_1024")]]
void test_pack_q8_1024(loom::type::buffer<unsigned char> dst,
                       loom::type::buffer<const BFloat> src) {
  pack_q8_32_body<1024>(src, dst);
}

[[loom::kernel(config_pack_q8), loom::symbol("test_q8_edge_init")]]
void test_q8_edge_init(loom::type::buffer<BFloat> w_bf16,
                       loom::type::buffer<BFloat> x_bf16) {
  // 16 x 64 matrix = 1024 elements (32 blocks):
  //   rows 0..3: all zeros (tests 0/0 NaN guard)
  //   rows 4..7: tiny sub-1e-4 values
  //   rows 8..11: large values (+/- 127.0)
  //   rows 12..15: mixed pseudo-random
  auto wv = loom::buffer::view<1024>(w_bf16, {});
  auto xv = loom::buffer::view<64>(x_bf16, {});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < Index{1024}; i = i + stride) {
    loom::assume(loom::predicate::range(i, 0, 1023));
    Index r = i / Index{64};
    Index c = i % Index{64};
    float val = 0.0f;
    if (r < Index{4}) {
      val = 0.0f;
    } else if (r < Index{8}) {
      float sign = ((c & Index{1}) == Index{0}) ? 1.0f : -1.0f;
      val = sign * 1.0e-3f;
    } else if (r < Index{12}) {
      float sign = (((r + c) & Index{1}) == Index{0}) ? 1.0f : -1.0f;
      val = sign * 127.0f;
    } else {
      int k = loom::index::cast<int>(i) * 17 + 5;
      int m = (k % 251) - 125;
      val = static_cast<float>(m) * 0.01f;
    }
    loom::view::store(static_cast<BFloat>(val), wv, i);
  }
  for (Index j = grid_index(); j < Index{64}; j = j + stride) {
    loom::assume(loom::predicate::range(j, 0, 63));
    int m = (loom::index::cast<int>(j) * 13 % 19) - 9;
    loom::view::store(static_cast<BFloat>(static_cast<float>(m) * 0.1f), xv, j);
  }
}

[[loom::kernel(config_pack_q8), loom::symbol("test_q8_edge_ref")]]
void test_q8_edge_ref(loom::type::buffer<const BFloat> x,
                      loom::type::buffer<const BFloat> w,
                      loom::type::buffer<BFloat> y) {
  linear_body<16, 64, false, 0>(x, w, x, x, y, Index{1});
}

[[loom::kernel(config_pack_q8), loom::symbol("test_q8_edge_prod")]]
void test_q8_edge_prod(loom::type::buffer<const BFloat> x,
                       loom::type::buffer<const unsigned char> wq,
                       loom::type::buffer<BFloat> y) {
  linear_q8_body<16, 64, false, 0>(x, wq, x, x, y, Index{1});
}

// --- Track 5 Q8 WMMA prefill parity tests (plain + residual, tail tokens) --

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int NTiles>
[[loom::inline]] void test_q8_prefill_ref_body(
    loom::type::buffer<const BFloat> x,
    loom::type::buffer<const BFloat> w,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> y, int tokens_i) {
  Index tokens = loom::index::cast(tokens_i);
  linear_body<RowsN, ColsN, false, Epilogue>(x, w, aux, aux, y, tokens);
}

#define TTS_TEST_Q8_PREFILL_PAIR(TAG, RowsN, ColsN, Epilogue, NTiles)          \
  [[loom::kernel(config_pack_q8), loom::symbol("test_q8_pf_ref_" TAG)]]        \
  void test_q8_pf_ref_##TAG(loom::type::buffer<const BFloat> x,               \
                            loom::type::buffer<const BFloat> w,               \
                            loom::type::buffer<const BFloat> aux,             \
                            loom::type::buffer<BFloat> y, int tokens_i) {     \
    test_q8_prefill_ref_body<RowsN, ColsN, Epilogue, NTiles>(                 \
        x, w, aux, y, tokens_i);                                              \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.test_q8_pf_" TAG)                       \
  void test_q8_pf_##TAG##_impl(loom::type::buffer<const BFloat> x,            \
                               loom::type::buffer<const unsigned char> wq,    \
                               loom::type::buffer<const BFloat> aux,          \
                               loom::type::buffer<BFloat> y, int tokens_i);   \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(test_q8_pf_##TAG##_impl)                      \
  [[loom::priority(1)]]                                                       \
  void test_q8_pf_##TAG##_fb(loom::type::buffer<const BFloat> x,              \
                             loom::type::buffer<const unsigned char> wq,      \
                             loom::type::buffer<const BFloat> aux,            \
                             loom::type::buffer<BFloat> y, int tokens_i) {    \
    Index tokens = loom::index::cast(tokens_i);                               \
    linear_q8_body<RowsN, ColsN, false, Epilogue>(x, wq, aux, aux, y, tokens);\
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(test_q8_pf_##TAG##_impl)                      \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void test_q8_pf_##TAG##_w32(loom::type::buffer<const BFloat> x,             \
                              loom::type::buffer<const unsigned char> wq,     \
                              loom::type::buffer<const BFloat> aux,           \
                              loom::type::buffer<BFloat> y, int tokens_i)     \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    Index tokens = loom::index::cast(tokens_i);                               \
    wmma_q8_prefill_dispatch<RowsN, ColsN, Epilogue, NTiles>(                 \
        x, wq, aux, y, tokens);                                               \
  }                                                                           \
  [[loom::kernel(config_q8_prefill<RowsN, NTiles>),                           \
    loom::symbol("test_q8_pf_prod_" TAG)]]                                    \
  void test_q8_pf_prod_##TAG(loom::type::buffer<const BFloat> x,              \
                             loom::type::buffer<const unsigned char> wq,      \
                             loom::type::buffer<const BFloat> aux,            \
                             loom::type::buffer<BFloat> y, int tokens_i) {    \
    loom::template_apply<test_q8_pf_##TAG##_impl>(x, wq, aux, y, tokens_i);   \
  }

// Small 64x64 test shape (32-col blocks, NTiles=1 and NTiles=2, plain + residual)
TTS_TEST_Q8_PREFILL_PAIR("n1_plain", 64, 64, 0, 1)
TTS_TEST_Q8_PREFILL_PAIR("n2_res", 64, 64, 2, 2)
[[loom::kernel(config_pack_q8), loom::symbol("test_pack_q8_4096")]]
void test_pack_q8_4096(loom::type::buffer<unsigned char> dst,
                       loom::type::buffer<const BFloat> src) {
  pack_q8_32_body<4096>(src, dst);
}
[[loom::kernel(config_pack_q8), loom::symbol("test_copy_bf16")]]
void test_copy_bf16(loom::type::buffer<const BFloat> src,
                    loom::type::buffer<BFloat> dst, int n_i) {
  Index n = loom::index::cast(n_i);
  auto sv = loom::buffer::view<loom::type::dynamic>(src, loom::type::indices{n});
  auto dv = loom::buffer::view<loom::type::dynamic>(dst, loom::type::indices{n});
  for (Index i = grid_index(); i < n; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, n));
    loom::view::store(loom::view::load(sv, i), dv, i);
  }
}
