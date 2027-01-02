// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Standalone unit test library for Qwen3-TTS base-q4-c16-p4 kernels:
//   - FP16 Code2Wav packers and *_f16w kernels vs F32 reference bodies
//   - Q4_1-32 Code Predictor 5L decode and M=2 kernels vs BF16 reference

#define TTS_CODEC_F16 1
#define TTS_PRED_Q4 1
#define QWEN_TTS_OMIT_Q8_TALKER 1

#include "../../program/model/linear.cxx"
#include "../../program/model/codec.cxx"
#include "../../program/model/q8.cxx"
#include "../../program/model/q4.cxx"

static loom::kernel::configuration config_test_c16_p4() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_test_c16_p4), loom::symbol("test_c16p4_init_codec_work")]]
void test_c16p4_init_codec_work(loom::type::buffer<unsigned char> work,
                                int window, int slice) {
  if (grid_index() != Index{0}) return;
  auto hdr = loom::buffer::view<16>(loom::buffer::cast<int>(work), Offset{0}, {});
  for (Index i = Index{0}; i < Index{16}; i = i + Index{1}) {
    loom::view::store(0, hdr, i);
  }
  loom::view::store(window, hdr, Index{kWorkDecodeWindow});
  loom::view::store(slice, hdr, Index{kWorkDecodeSlice});
}

[[loom::kernel(config_test_c16_p4), loom::symbol("test_c16p4_init_codec_work_ctx")]]
void test_c16p4_init_codec_work_ctx(loom::type::buffer<unsigned char> work,
                                    int start, int ctx, int window, int slice) {
  if (grid_index() != Index{0}) return;
  auto hdr = loom::buffer::view<16>(loom::buffer::cast<int>(work), Offset{0}, {});
  for (Index i = Index{0}; i < Index{16}; i = i + Index{1}) {
    loom::view::store(0, hdr, i);
  }
  loom::view::store(start, hdr, Index{kWorkDecodeStart});
  loom::view::store(ctx, hdr, Index{kWorkDecodeCtxStart});
  loom::view::store(window, hdr, Index{kWorkDecodeWindow});
  loom::view::store(slice, hdr, Index{kWorkDecodeSlice});
}

[[loom::kernel(config_test_c16_p4), loom::symbol("test_c16p4_copy_tail_rows")]]
void test_c16p4_copy_tail_rows(loom::type::buffer<const float> src,
                               loom::type::buffer<float> dst,
                               Index start_row, Index rows, Index cols) {
  static_assert(2LL * 16777216LL * 16777216LL < 9223372036854775807LL,
                "start_row + rows times cols must fit signed 64-bit Index");
  loom::assume(loom::predicate::range(start_row, 0, 16777216));
  loom::assume(loom::predicate::range(rows, 1, 16777216));
  loom::assume(loom::predicate::range(cols, 1, 16777216));
  Index total_src = (start_row + rows) * cols;
  Index total_dst = rows * cols;
  auto sv = loom::buffer::view<loom::type::dynamic>(src, loom::type::indices{total_src});
  auto dv = loom::buffer::view<loom::type::dynamic>(dst, loom::type::indices{total_dst});
  Index base = start_row * cols;
  for (Index i = grid_index(); i < total_dst; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, total_dst));
    Index src_i = base + i;
    loom::assume(loom::predicate::ge(src_i, Index{0}));
    loom::assume(loom::predicate::lt(src_i, total_src));
    loom::view::store(loom::view::load(sv, src_i), dv, i);
  }
}

[[loom::kernel(config_test_c16_p4), loom::symbol("test_c16p4_fill_bf16")]]
void test_c16p4_fill_bf16(loom::type::buffer<BFloat> output, Index count, int seed) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(output, loom::type::indices{count});
  Index stride = grid_stride();
  for (Index i = grid_index(); i < count; i = i + stride) {
    loom::assume(loom::predicate::lt(i, count));
    unsigned int h = static_cast<unsigned int>(loom::index::cast<int>(i))
                   ^ (static_cast<unsigned int>(seed) * 0x9e3779b9u);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    int m = static_cast<int>(h & 127u) - 64;
    loom::view::store(static_cast<BFloat>(static_cast<float>(m) * 0.001f), ov, i);
  }
}

[[loom::kernel(config_test_c16_p4), loom::symbol("test_c16p4_fill_f32")]]
void test_c16p4_fill_f32(loom::type::buffer<float> output, Index count, int seed) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(output, loom::type::indices{count});
  Index stride = grid_stride();
  for (Index i = grid_index(); i < count; i = i + stride) {
    loom::assume(loom::predicate::lt(i, count));
    int k = (loom::index::cast<int>(i) * 1103515245 + seed * 12345 + 31);
    int m = ((k >> 8) & 63) - 32;
    loom::view::store(static_cast<float>(m) * 0.005f, ov, i);
  }
}

[[loom::kernel(config_test_c16_p4), loom::symbol("test_c16p4_fill_f32_const")]]
void test_c16p4_fill_f32_const(loom::type::buffer<float> output, Index count,
                               float value) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(output, loom::type::indices{count});
  for (Index i = grid_index(); i < count; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, count));
    loom::view::store(value, ov, i);
  }
}

[[loom::kernel(config_test_c16_p4), loom::symbol("test_c16p4_fill_bf16_ones")]]
void test_c16p4_fill_bf16_ones(loom::type::buffer<BFloat> output, Index count) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(output, loom::type::indices{count});
  for (Index i = grid_index(); i < count; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, count));
    loom::view::store(static_cast<BFloat>(1.0f), ov, i);
  }
}

// --- F32 reference codec kernels for FP16 weight parity checks ------------

[[loom::kernel(config_tts_codec), loom::symbol("test_c16p4_ref_cn_pw1")]]
void test_c16p4_ref_cn_pw1(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const float> input,
                           loom::type::buffer<const float> weight,
                           loom::type::buffer<const float> bias,
                           loom::type::buffer<float> output) {
  f32_linear_body<4096, 1024, 1, 4, true, float>(work, input, weight, bias, output);
}

[[loom::kernel(config_tts_codec), loom::symbol("test_c16p4_ref_cn_pw2_add")]]
void test_c16p4_ref_cn_pw2_add(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const float> input,
                               loom::type::buffer<const float> weight,
                               loom::type::buffer<const float> bias,
                               loom::type::buffer<const float> residual,
                               loom::type::buffer<const float> gamma,
                               loom::type::buffer<float> output) {
  f32_linear_resadd_scale_body<1024, 4096, 4, float>(
      work, input, weight, bias, residual, gamma, output);
}

[[loom::kernel(config_tts_codec_wg128), loom::symbol("test_c16p4_ref_b4_r_d1_c1_snake")]]
void test_c16p4_ref_b4_r_d1_c1_snake(loom::type::buffer<unsigned char> work,
                                     loom::type::buffer<const float> input,
                                     loom::type::buffer<const float> weight,
                                     loom::type::buffer<const float> bias,
                                     loom::type::buffer<const float> alpha,
                                     loom::type::buffer<const float> beta,
                                     loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{1920};
  f32_conv7_snake_fallback_body<96, 96, 7, 1, float>(
      tokens, Index{0}, input, weight, bias, alpha, beta, output);
}

[[loom::kernel(config_tts_transconv), loom::symbol("test_c16p4_ref_b4_tc")]]
void test_c16p4_ref_b4_tc(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const float> input,
                          loom::type::buffer<const float> weight,
                          loom::type::buffer<const float> bias,
                          loom::type::buffer<float> output) {
  Index in_tokens = codec_decode_window(work) * Index{640};
  f32_transconv_fallback_body<192, 96, 6, 3, float>(
      in_tokens, Index{0}, input, weight, bias, output);
}

[[loom::kernel(config_tts_codec_wg128), loom::symbol("test_c16p4_pack_c7_f32_96x96x7")]]
void test_c16p4_pack_c7_f32_96x96x7(loom::type::buffer<float> dst,
                                    loom::type::buffer<const float> src) {
  auto sv = loom::buffer::view<96, 96, 7>(src, {});
  auto dv = loom::buffer::view<7, 96, 96>(dst, {});
  Index total = Index{7 * 96 * 96};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    // No %: matches pack_conv7_f32_body to avoid x86:avx512 BACKEND/005.
    Index rem = idx / Index{96};
    Index ci = idx - rem * Index{96};
    Index kk = rem / Index{96};
    Index co = rem - kk * Index{96};
    loom::assume(loom::predicate::range(ci, 0, 95));
    loom::assume(loom::predicate::range(co, 0, 95));
    loom::assume(loom::predicate::range(kk, 0, 6));
    loom::view::store(loom::view::load(sv, co, ci, kk), dv, kk, co, ci);
  }
}

[[loom::kernel(config_tts_codec_wg128), loom::symbol("test_c16p4_pack_tc_f32_192x96x6")]]
void test_c16p4_pack_tc_f32_192x96x6(loom::type::buffer<float> dst,
                                     loom::type::buffer<const float> src) {
  auto sv = loom::buffer::view<192, 96, 6>(src, {});
  auto dv = loom::buffer::view<6, 96, 192>(dst, {});
  Index total = Index{6 * 96 * 192};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    // No %: matches pack_transconv_f32_body to avoid x86:avx512 BACKEND/005.
    Index rem = idx / Index{192};
    Index ci = idx - rem * Index{192};
    Index kk = rem / Index{96};
    Index co = rem - kk * Index{96};
    loom::assume(loom::predicate::range(ci, 0, 191));
    loom::assume(loom::predicate::range(co, 0, 95));
    loom::assume(loom::predicate::range(kk, 0, 5));
    loom::view::store(loom::view::load(sv, ci, co, kk), dv, kk, co, ci);
  }
}
