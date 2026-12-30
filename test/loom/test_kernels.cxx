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
