// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Standalone unit test library for Qwen3-TTS planar Q8-32 kernels
// (pack, edge cases, M=1/M=2 decode parity, 0.6B parity, and f16 WMMA prefill).

#include "../../program/model/linear.cxx"
#include "../../program/model/q8.cxx"

static loom::kernel::configuration config_test_fill_q8(Index count) {
  (void)count;
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_test_fill_q8), loom::symbol("test_fill_pseudo_bf16")]]
void test_fill_pseudo_bf16(loom::type::buffer<BFloat> output, Index count, int seed) {
  loom::assume(loom::predicate::range(count, 1, 16777216));
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{count});
  Index stride = grid_stride();
  for (Index i = grid_index(); i < count; i = i + stride) {
    loom::assume(loom::predicate::lt(i, count));
    int k = (loom::index::cast<int>(i) * 1103515245 + seed * 12345 + 17);
    int m = ((k >> 8) & 127) - 64;
    loom::view::store(static_cast<BFloat>(static_cast<float>(m) * 0.01f), ov, i);
  }
}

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

#define TTS_TEST_Q8_PREFILL_PAIR(TAG, RowsN, ColsN, Epilogue, NTiles)          \
  [[loom::kernel(config_pack_q8), loom::symbol("test_q8_pf_ref_" #TAG)]]       \
  void test_q8_pf_ref_##TAG(loom::type::buffer<const BFloat> x,               \
                            loom::type::buffer<const BFloat> w,               \
                            loom::type::buffer<const BFloat> aux,             \
                            loom::type::buffer<BFloat> y, int tokens_i) {     \
    Index tokens = loom::index::cast(tokens_i);                               \
    linear_body<RowsN, ColsN, false, Epilogue>(x, w, aux, aux, y, tokens);    \
  }                                                                           \
  LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.test_q8_pf_" #TAG)                      \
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
    loom::symbol("test_q8_pf_prod_" #TAG)]]                                   \
  void test_q8_pf_prod_##TAG(loom::type::buffer<const BFloat> x,              \
                             loom::type::buffer<const unsigned char> wq,      \
                             loom::type::buffer<const BFloat> aux,            \
                             loom::type::buffer<BFloat> y, int tokens_i) {    \
    loom::template_apply<test_q8_pf_##TAG##_impl>(x, wq, aux, y, tokens_i);   \
  }

TTS_TEST_Q8_PREFILL_PAIR(n1_plain, 64, 64, 0, 1)
TTS_TEST_Q8_PREFILL_PAIR(n2_res, 64, 64, 2, 2)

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

static loom::kernel::configuration config_test_zero_q8() { QWEN_TTS_LAUNCH_1024(); }
[[loom::kernel(config_test_zero_q8), loom::symbol("test_init_work_pos")]]
void test_init_work_pos(loom::type::buffer<unsigned char> work, int pos) {
  Index wg_id = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  if (wg_id == Index{0} && lane == Index{0}) {
    auto hdr = loom::buffer::view<16>(loom::buffer::cast<int>(work), Offset{0}, {});
    loom::view::store(0, hdr, Index{kWorkRow0});
    loom::view::store(1, hdr, Index{kWorkTalkerTokens});
    loom::view::store(pos, hdr, Index{kWorkTalkerPosition});
    loom::view::store(0, hdr, Index{kWorkFrame});
  }
}

[[loom::kernel(config_pack_q8), loom::symbol("test_q8_pf_sc_n2_res")]]
void test_q8_pf_sc_n2_res(loom::type::buffer<const BFloat> x,
                          loom::type::buffer<const unsigned char> wq,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> y, int tokens_i) {
  Index tokens = loom::index::cast(tokens_i);
  linear_q8_body<64, 64, false, 2>(x, wq, aux, aux, y, tokens);
}

[[loom::kernel(config_pack_q8), loom::symbol("test_q8_gu_pf_ref")]]
void test_q8_gu_pf_ref(loom::type::buffer<const BFloat> x,
                       loom::type::buffer<const unsigned char> gw,
                       loom::type::buffer<const unsigned char> uw,
                       loom::type::buffer<BFloat> y, int tokens_i) {
  linear_q8_gateup_swiglu_prefill_fb_body<64, 64>(x, gw, uw, y, loom::index::cast(tokens_i));
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.test_q8_gu_pf")
void test_q8_gu_pf_impl(loom::type::buffer<const BFloat> x,
                        loom::type::buffer<const unsigned char> gw,
                        loom::type::buffer<const unsigned char> uw,
                        loom::type::buffer<BFloat> y, int tokens_i);
LOOM_DEVICE LOOM_TEMPLATE_DEF(test_q8_gu_pf_impl)
[[loom::priority(1)]]
void test_q8_gu_pf_fb(loom::type::buffer<const BFloat> x,
                      loom::type::buffer<const unsigned char> gw,
                      loom::type::buffer<const unsigned char> uw,
                      loom::type::buffer<BFloat> y, int tokens_i) {
  linear_q8_gateup_swiglu_prefill_fb_body<64, 64>(x, gw, uw, y, loom::index::cast(tokens_i));
}
LOOM_DEVICE LOOM_TEMPLATE_DEF(test_q8_gu_pf_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void test_q8_gu_pf_w32(loom::type::buffer<const BFloat> x,
                       loom::type::buffer<const unsigned char> gw,
                       loom::type::buffer<const unsigned char> uw,
                       loom::type::buffer<BFloat> y, int tokens_i)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  wmma_q8_gateup_swiglu_prefill_w32_body<64, 64>(x, gw, uw, y, loom::index::cast(tokens_i));
}
[[loom::kernel(config_q8_prefill<64, 1>), loom::symbol("test_q8_gu_pf_prod")]]
void test_q8_gu_pf_prod(loom::type::buffer<const BFloat> x,
                        loom::type::buffer<const unsigned char> gw,
                        loom::type::buffer<const unsigned char> uw,
                        loom::type::buffer<BFloat> y, int tokens_i) {
  loom::template_apply<test_q8_gu_pf_impl>(x, gw, uw, y, tokens_i);
}
