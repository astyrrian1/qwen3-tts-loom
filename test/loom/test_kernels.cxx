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
