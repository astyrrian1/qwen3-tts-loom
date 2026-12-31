// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Standalone unit test library for Qwen3-TTS planar Q4_1-32 Talker kernels.

#include "../../program/model/linear.cxx"
#include "../../program/model/q8.cxx"
#include "../../program/model/q4.cxx"

static loom::kernel::configuration config_test_fill_q4() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_test_fill_q4), loom::symbol("test_q4_fill_bf16")]]
void test_q4_fill_bf16(loom::type::buffer<BFloat> output, Index count, int seed) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(output, loom::type::indices{count});
  Index stride = grid_stride();
  for (Index i = grid_index(); i < count; i = i + stride) {
    loom::assume(loom::predicate::lt(i, count));
    int k = (loom::index::cast<int>(i) * 1103515245 + seed * 12345 + 17);
    int m = ((k >> 8) & 127) - 64;
    loom::view::store(static_cast<BFloat>(static_cast<float>(m) * 0.01f), ov, i);
  }
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_fill_ones")]]
void test_q4_fill_ones(loom::type::buffer<BFloat> output, Index count) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(output, loom::type::indices{count});
  for (Index i = grid_index(); i < count; i = i + grid_stride()) {
    loom::assume(loom::predicate::lt(i, count));
    loom::view::store(static_cast<BFloat>(1.0f), ov, i);
  }
}

[[loom::kernel(config_pack_q4), loom::symbol("test_pack_q4_1024")]]
void test_pack_q4_1024(loom::type::buffer<unsigned char> dst,
                       loom::type::buffer<const BFloat> src) {
  pack_q4_32_body<1024>(src, dst);
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_edge_init")]]
void test_q4_edge_init(loom::type::buffer<BFloat> w,
                       loom::type::buffer<BFloat> x) {
  if (grid_index() != Index{0}) return;
  auto wv = loom::buffer::view<16, 64>(w, {});
  auto xv = loom::buffer::view<1, 64>(x, {});
  for (Index c = Index{0}; c < Index{64}; c = c + Index{1}) {
    loom::view::store(static_cast<BFloat>(1.0f), xv, Index{0}, c);
    loom::view::store(static_cast<BFloat>(0.0f), wv, Index{0}, c);
    loom::view::store(static_cast<BFloat>(0.25f), wv, Index{1}, c);
    float tv = (loom::index::cast<int>(c) % 2 == 0) ? 1.0e-4f : -1.0e-4f;
    loom::view::store(static_cast<BFloat>(tv), wv, Index{2}, c);
    float lv = (static_cast<float>(loom::index::cast<int>(c) % 32) - 15.5f) * 0.5f;
    loom::view::store(static_cast<BFloat>(lv), wv, Index{3}, c);
  }
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_edge_ref")]]
void test_q4_edge_ref(loom::type::buffer<const BFloat> x,
                      loom::type::buffer<const BFloat> w,
                      loom::type::buffer<BFloat> y) {
  linear_body<16, 64, false, 0>(x, w, x, x, y, Index{1});
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_edge_prod")]]
void test_q4_edge_prod(loom::type::buffer<const BFloat> x,
                       loom::type::buffer<const unsigned char> wq,
                       loom::type::buffer<BFloat> y) {
  linear_q4_body<16, 64, false, 0>(x, wq, x, x, y, Index{1});
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_ref_q_decode")]]
void test_q4_ref_q_decode(loom::type::buffer<const BFloat> x,
                          loom::type::buffer<const BFloat> w,
                          loom::type::buffer<BFloat> y) {
  linear_body<2048, 2048, false, 0>(x, w, x, x, y, Index{1});
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_ref_kv_decode")]]
void test_q4_ref_kv_decode(loom::type::buffer<const BFloat> x,
                           loom::type::buffer<const BFloat> w,
                           loom::type::buffer<BFloat> y) {
  linear_body<1024, 2048, false, 0>(x, w, x, x, y, Index{1});
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_fb_o_pf")]]
void test_q4_fb_o_pf(loom::type::buffer<const BFloat> x,
                     loom::type::buffer<const unsigned char> wq,
                     loom::type::buffer<const BFloat> aux,
                     loom::type::buffer<BFloat> y, int tokens_i) {
  linear_q4_body<2048, 2048, false, 2>(x, wq, aux, aux, y, loom::index::cast(tokens_i));
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_fb_gateup_pf")]]
void test_q4_fb_gateup_pf(loom::type::buffer<const BFloat> x,
                          loom::type::buffer<const unsigned char> gwq,
                          loom::type::buffer<const unsigned char> uwq,
                          loom::type::buffer<BFloat> y, int tokens_i) {
  linear_q4_gateup_swiglu_prefill_fb_body<6144, 2048>(x, gwq, uwq, y, loom::index::cast(tokens_i));
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_fb_gateup_decode")]]
void test_q4_fb_gateup_decode(loom::type::buffer<const BFloat> x,
                              loom::type::buffer<const BFloat> lnw,
                              loom::type::buffer<const unsigned char> gwq,
                              loom::type::buffer<const unsigned char> uwq,
                              loom::type::buffer<BFloat> y) {
  linear_q4_norm_gateup_swiglu_fallback_body<6144, 2048>(x, lnw, gwq, uwq, y);
}

[[loom::kernel(config_pack_q4), loom::symbol("test_q4_fb_q_norm_decode")]]
void test_q4_fb_q_norm_decode(loom::type::buffer<const BFloat> x,
                              loom::type::buffer<const BFloat> lnw,
                              loom::type::buffer<const unsigned char> qw,
                              loom::type::buffer<BFloat> y) {
  linear_q4_norm_plain_fallback_body<2048, 2048>(x, lnw, qw, y);
}
