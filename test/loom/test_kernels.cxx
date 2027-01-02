// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Test-only small-shape instantiations of the production linear/RMSNorm/
// BF16 template bodies. The production files are included directly so the
// checks exercise the exact kernels used by Qwen3-TTS.
//
// Reference kernels for the codec's transposed convolutions.

#include "../../program/model/codec.cxx"
#include "../../program/model/talker.cxx"
#include "../../program/model/prefill.cxx"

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

// --- Transposed convolutions ---------------------------------------------

// Sets the window in a work header of zeros.
[[loom::kernel(config_tts_codec), loom::symbol("test_set_decode_window")]]
void test_set_decode_window(loom::type::buffer<int> work, int frames) {
  auto header = loom::buffer::view<kWorkHeaderWords>(work, {});
  if (grid_index() == Index{kWorkDecodeWindow}) {
    loom::view::store(frames, header, Index{kWorkDecodeWindow});
  }
}

// The body that the packed and tiled kernels replaced, unchanged. It reads the
// weights as the checkpoint stores them, [Cin, Cout, K]. The production kernels
// must give the same bits.
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type StrideN,
          int Scale>
[[loom::inline]] void test_transconv_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kSV = static_cast<long long>(StrideN);
  Index in_tokens = codec_decode_window(work) * Index{Scale};
  Index out_tokens = in_tokens * Index{kSV};
  loom::assume(loom::predicate::range(in_tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{in_tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{out_tokens});
  auto wv = loom::buffer::view<CinN, CoutN, KernelN>(weight, {});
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
      loom::assume(loom::predicate::lt(o, out_tokens));
      float acc = loom::view::load(bv, co);
      for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
        if (o >= kk) {
          Index diff = o - kk;
          Index rem = diff % Index{kSV};
          if (rem == Index{0}) {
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
}

#define TEST_TRANSCONV_KERNEL(sym, Cin, Cout, K, Stride, Scale)            \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<float> output) {                             \
    test_transconv_body<Cin, Cout, K, Stride, Scale>(work, input, weight,  \
                                                     bias, output);        \
  }

TEST_TRANSCONV_KERNEL(test_codec_up0, 1024, 1024, 2, 2, 1)
TEST_TRANSCONV_KERNEL(test_codec_up1, 1024, 1024, 2, 2, 2)
TEST_TRANSCONV_KERNEL(test_codec_b1_tc, 1536, 768, 16, 8, 4)
TEST_TRANSCONV_KERNEL(test_codec_b2_tc, 768, 384, 10, 5, 32)
TEST_TRANSCONV_KERNEL(test_codec_b3_tc, 384, 192, 8, 4, 160)
TEST_TRANSCONV_KERNEL(test_codec_b4_tc, 192, 96, 6, 3, 640)

// --- Fused convolutions --------------------------------------------------

// The definition of a causal convolution with its residual and SnakeBeta, as
// the kernels had it before the tiles. The production kernels must give the
// same bits.
template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          int Scale, bool HasResidual, bool PostSnake>
[[loom::inline]] void test_conv_fused_body(
    loom::type::buffer<unsigned char> work,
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
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, CinN, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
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
      float acc = loom::view::load(bv, co);
      for (Index ci = Index{0}; ci < Index{kCinV}; ci = ci + Index{1}) {
        loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
        for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
          Index off = (Index{kKV} - Index{1} - kk) * Index{kDV};
          Index src_t = t - off;
          if (t >= off && src_t < tokens) {
            loom::assume(loom::predicate::range(
                src_t, 0, kDecodeMaxWindow * 1920 - 1));
            float x = loom::view::load(iv, src_t, ci);
            float w = loom::view::load(wv, co, ci, kk);
            acc = acc + x * w;
          }
        }
      }
      if constexpr (HasResidual) {
        auto rv = loom::buffer::view<loom::type::dynamic, CoutN>(
            residual, loom::type::indices{tokens});
        acc = loom::view::load(rv, t, co) + acc;
      }
      if constexpr (PostSnake) {
        auto av = loom::buffer::view<CoutN>(alpha, {});
        auto betav = loom::buffer::view<CoutN>(beta, {});
        float a = loom::scalar::approximate::expf(loom::view::load(av, co));
        float b = loom::scalar::approximate::expf(loom::view::load(betav, co));
        float s = loom::scalar::approximate::sinf(acc * a);
        acc = acc + (s * s) / (b + 1.0e-9f);
      }
      loom::view::store(acc, ov, t, co);
    }
  }
}

#define TEST_CONV_FUSED_KERNEL(sym, Cin, Cout, K, Dil, Scale, Residual,    \
                               Snake)                                      \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<const float> alpha,                          \
           loom::type::buffer<const float> beta,                           \
           loom::type::buffer<float> output) {                             \
    test_conv_fused_body<Cin, Cout, K, Dil, Scale, Residual, Snake>(       \
        work, input, weight, bias, residual, alpha, beta, output);         \
  }

TEST_CONV_FUSED_KERNEL(test_codec_dec0_snake, 1024, 1536, 7, 1, 4, false, true)
TEST_CONV_FUSED_KERNEL(test_codec_b1_r_d1_c1_snake, 768, 768, 7, 1, 32, false,
                       true)
TEST_CONV_FUSED_KERNEL(test_codec_b2_r_d3_c1_snake, 384, 384, 7, 3, 160, false,
                       true)
TEST_CONV_FUSED_KERNEL(test_codec_b3_r_d9_c1_snake, 192, 192, 7, 9, 640, false,
                       true)
TEST_CONV_FUSED_KERNEL(test_codec_b4_r_d9_c1_snake, 96, 96, 7, 9, 1920, false,
                       true)
TEST_CONV_FUSED_KERNEL(test_codec_b1_r_c2_add, 768, 768, 1, 1, 32, true, false)
TEST_CONV_FUSED_KERNEL(test_codec_b4_r_c2_add_snake, 96, 96, 1, 1, 1920, true,
                       true)

// Context-skip boundary checks for codec_first_token<Scale, Reach> and the
// real tts_codec_snake_768 kernel.
static loom::kernel::configuration test_config_one() {
  return {{1u, 1u, 1u}, {1u, 1u, 1u}};
}

[[loom::kernel(test_config_one), loom::symbol("test_set_decode_ctx")]]
void test_set_decode_ctx(loom::type::buffer<unsigned char> work,
                         int start, int ctx_start, int slice, int window,
                         int new_frames) {
  auto v = loom::buffer::view<kWorkHeaderWords>(
      loom::buffer::cast<int>(work), {});
  loom::view::store(start, v, Index{kWorkDecodeStart});
  loom::view::store(new_frames, v, Index{kWorkDecodeNew});
  loom::view::store(ctx_start, v, Index{kWorkDecodeCtxStart});
  loom::view::store(window, v, Index{kWorkDecodeWindow});
  loom::view::store(slice, v, Index{kWorkDecodeSlice});
}

[[loom::kernel(test_config_one), loom::symbol("test_fill_i32_7")]]
void test_fill_i32_7(int v0, int v1, int v2, int v3, int v4, int v5, int v6,
                     loom::type::buffer<int> out) {
  auto ov = loom::buffer::view<7>(out, {});
  loom::view::store(v0, ov, Index{0});
  loom::view::store(v1, ov, Index{1});
  loom::view::store(v2, ov, Index{2});
  loom::view::store(v3, ov, Index{3});
  loom::view::store(v4, ov, Index{4});
  loom::view::store(v5, ov, Index{5});
  loom::view::store(v6, ov, Index{6});
}

[[loom::kernel(test_config_one), loom::symbol("test_codec_first_tokens")]]
void test_codec_first_tokens(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<int> out) {
  auto ov = loom::buffer::view<7>(out, {});
  loom::view::store(loom::index::cast<int>(codec_first_token<2, kUp0Reach>(work)), ov, Index{0});
  loom::view::store(loom::index::cast<int>(codec_first_token<4, kUp1Reach>(work)), ov, Index{1});
  loom::view::store(loom::index::cast<int>(codec_first_token<4, kDec0Reach>(work)), ov, Index{2});
  loom::view::store(loom::index::cast<int>(codec_first_token<32, kB1Reach + 78>(work)), ov, Index{3});
  loom::view::store(loom::index::cast<int>(codec_first_token<160, kB2Reach + 78>(work)), ov, Index{4});
  loom::view::store(loom::index::cast<int>(codec_first_token<640, kB3Reach + 78>(work)), ov, Index{5});
  loom::view::store(loom::index::cast<int>(codec_first_token<1920, kB4Reach + 78>(work)), ov, Index{6});
}

[[loom::kernel(config_tts_codec), loom::symbol("test_check_snake_skip_768")]]
void test_check_snake_skip_768(loom::type::buffer<const float> actual,
                               loom::type::buffer<const float> full,
                               int first, int tokens,
                               loom::type::buffer<int> mismatches) {
  auto av = loom::buffer::view<loom::type::dynamic, 768>(
      actual, loom::type::indices{loom::index::cast(tokens)});
  auto fv = loom::buffer::view<loom::type::dynamic, 768>(
      full, loom::type::indices{loom::index::cast(tokens)});
  auto mv = loom::buffer::view<1>(mismatches, {});
  if (grid_index() == Index{0}) {
    int bad = 0;
    for (Index t = Index{0}; t < loom::index::cast(tokens); t = t + Index{1}) {
      for (Index c = Index{0}; c < Index{768}; c = c + Index{1}) {
        float got = loom::view::load(av, t, c);
        float want = t < loom::index::cast(first) ? -7.0f
                                                  : loom::view::load(fv, t, c);
        if (got != want) bad = bad + 1;
      }
    }
    loom::view::store(bad, mv, Index{0});
  }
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

[[loom::kernel(test_config_single), loom::symbol("test_init_work_pos")]]
void test_init_work_pos(loom::type::buffer<unsigned char> work, int pos) {
  auto hdr = loom::buffer::view<16>(loom::buffer::cast<int>(work), Offset{0}, {});
  for (Index i = Index{0}; i < Index{16}; i = i + Index{1}) {
    loom::view::store(0, hdr, i);
  }
  loom::view::store(1, hdr, Index{kWorkTalkerTokens});
  loom::view::store(pos, hdr, Index{kWorkTalkerPosition});
}

[[loom::kernel(test_config_scalar_lin), loom::symbol("test_gemv_o_ref")]]
void test_gemv_o_ref(loom::type::buffer<const BFloat> input,
                     loom::type::buffer<const BFloat> weight,
                     loom::type::buffer<const BFloat> aux,
                     loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_scalar_ref<2048, 2048, 2>(input, weight, aux, output, tokens);
}

// --- Round 1-3 prefill (split r3_kernels.cxx library) + Cody-Waite RoPE ---

[[loom::device, loom::symbol("qwen_tts_r3_rope_sincos_cw")]]
Float2 qwen_tts_r3_rope_sincos_cw(float ang);

#define TEST_PREFILL_VAR_WRAP(SYM, BODY)                                      \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts." #SYM)                                 \
  void SYM##_impl(Index rows, Index cols, Index has_bias, Index epilogue,     \
                  loom::type::buffer<const BFloat> input,                     \
                  loom::type::buffer<const BFloat> weight,                    \
                  loom::type::buffer<const BFloat> bias,                      \
                  loom::type::buffer<const BFloat> aux,                       \
                  loom::type::buffer<BFloat> output, Index tokens);           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(SYM##_impl)                                   \
  [[loom::priority(1)]]                                                       \
  void SYM##_fb(Index rows, Index cols, Index has_bias, Index epilogue,       \
                loom::type::buffer<const BFloat> input,                       \
                loom::type::buffer<const BFloat> weight,                      \
                loom::type::buffer<const BFloat> bias,                        \
                loom::type::buffer<const BFloat> aux,                         \
                loom::type::buffer<BFloat> output, Index tokens) {            \
    linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight,      \
                          bias, aux, output, tokens);                         \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DEF(SYM##_impl)                                   \
  [[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]                 \
  void SYM##_w32(Index rows, Index cols, Index has_bias, Index epilogue,      \
                 loom::type::buffer<const BFloat> input,                      \
                 loom::type::buffer<const BFloat> weight,                     \
                 loom::type::buffer<const BFloat> bias,                       \
                 loom::type::buffer<const BFloat> aux,                        \
                 loom::type::buffer<BFloat> output, Index tokens)             \
      [[loom::where(loom::target::subgroup::size() == 32u)]] {                \
    BODY;                                                                     \
  }                                                                           \
  [[loom::kernel(test_config_scalar_lin), loom::symbol(#SYM)]]                \
  void SYM(loom::type::buffer<const BFloat> input,                            \
           loom::type::buffer<const BFloat> weight,                           \
           loom::type::buffer<const BFloat> aux,                              \
           loom::type::buffer<BFloat> output, Index tokens) {                 \
    loom::assume(loom::predicate::range(tokens, 32, 128));                    \
    loom::template_apply<SYM##_impl>(Index{128}, Index{256}, Index{0},        \
                                     Index{2}, input, weight, weight, aux,    \
                                     output, tokens);                         \
  }

TEST_PREFILL_VAR_WRAP(
    test_prefill_l2order_o,
    if (tokens <= Index{32}) {
      wmma_linear_dynamic<2>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
    } else if (tokens <= Index{64}) {
      qwen_tts_r3_wmma_linear_wide_stream(rows, cols, has_bias, epilogue,
                                          input, weight, bias, aux, output,
                                          tokens);
    } else {
      qwen_tts_r3_wmma_linear_wide_l2order(rows, cols, has_bias, epilogue,
                                           input, weight, bias, aux, output,
                                           tokens);
    })

TEST_PREFILL_VAR_WRAP(
    test_prefill_r3_o,
    if (tokens <= Index{32}) {
      wmma_linear_dynamic<2>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
    } else if (tokens <= Index{64} || tokens > Index{96}) {
      qwen_tts_r3_wmma_linear_wide_stream(rows, cols, has_bias, epilogue,
                                          input, weight, bias, aux, output,
                                          tokens);
    } else {
      qwen_tts_r3_wmma_linear_wide_m96(rows, cols, has_bias, epilogue, input,
                                       weight, bias, aux, output, tokens);
    })

[[loom::kernel(test_config_scalar_lin),
  loom::symbol("test_prefill_var_ref_o")]]
void test_prefill_var_ref_o(loom::type::buffer<const BFloat> input,
                            loom::type::buffer<const BFloat> weight,
                            loom::type::buffer<const BFloat> aux,
                            loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(tokens, 32, 128));
  linear_scalar_dynamic(Index{128}, Index{256}, Index{0}, Index{2}, input,
                        weight, weight, aux, output, tokens);
}

#undef TEST_PREFILL_VAR_WRAP

// Verifies qwen_tts_r3_rope_sincos_cw (from standalone r3_kernels.cxx) matches
// scalar sinf/cosf after BF16 rounding across all 65,536 (pos in [0..1023],
// i in [0..63]) pairs.
[[loom::kernel(test_config_one), loom::symbol("test_rope_sincos_cw_bounds")]]
void test_rope_sincos_cw_bounds(loom::type::buffer<int> mismatches) {
  auto mv = loom::buffer::view<1>(mismatches, {});
  int bad = 0;
  for (int pos = 0; pos < 1024; ++pos) {
    float pos_f = static_cast<float>(pos);
    for (int i = 0; i < 64; ++i) {
      float freq = loom::scalar::expf(
          -0.21586735246819178f * static_cast<float>(i));
      float ang = pos_f * freq;
      Float2 got = qwen_tts_r3_rope_sincos_cw(ang);
      float got_s = bf16_round(got[0]);
      float got_c = bf16_round(got[1]);
      float ref_s = bf16_round(loom::scalar::sinf(ang));
      float ref_c = bf16_round(loom::scalar::cosf(ang));
      if (got_s != ref_s || got_c != ref_c) bad = bad + 1;
    }
  }
  loom::view::store(bad, mv, Index{0});
}
