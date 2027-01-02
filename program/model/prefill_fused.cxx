#include "model_math.h"

static inline loom::kernel::configuration config_prefill_fused() {
  QWEN_TTS_LAUNCH_1024();
}

// Fused BF16 prefill gate + up + SwiGLU:
//   input:       [tokens, 2048]
//   gate_weight: [6144, 2048]
//   up_weight:   [6144, 2048]
//   output:      [tokens, 6144]  (silu(gate) * up)
[[loom::kernel(config_prefill_fused), loom::symbol("qwen_tts_lin_gateup_swiglu_pf")]]
void qwen_tts_lin_gateup_swiglu_pf(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> output,
    int token_arg) {
  Index tokens = token_arg >= 0
      ? static_cast<Index>(token_arg)
      : static_cast<Index>(loom::buffer::view<1>(
            loom::buffer::cast<const int>(work), {})[Index{0}]);
  loom::assume(loom::predicate::range(tokens, 16, 65536));

  constexpr Index kRows = Index{6144};
  constexpr Index kCols = Index{2048};
  constexpr Index kShape16 = Index{16};

  auto iv = loom::buffer::view<loom::type::dynamic, 2048>(
      input, loom::type::indices{tokens});
  auto gw = loom::buffer::view<6144, 2048>(gate_weight, {});
  auto uw = loom::buffer::view<6144, 2048>(up_weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, 6144>(
      output, loom::type::indices{tokens});

  auto* lds_gate = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{256});
  auto* lds_up = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{256});
  auto scratch_gate = loom::buffer::view<16, 16>(lds_gate, {});
  auto scratch_up = loom::buffer::view<16, 16>(lds_up, {});

  Index wg = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index wg_count = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index row_tiles = kRows / kShape16;
  Index m_tiles = (tokens + Index{15}) / kShape16;
  Index total_tiles = row_tiles * m_tiles;
  Index last_start = tokens - kShape16;

  auto tile_shape = loom::vector::fragment::shape<Index, Index>{kShape16, kShape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (Index tile = wg; tile < total_tiles; tile = tile + wg_count) {
    Index row_tile = tile % row_tiles;
    Index m_tile = tile / row_tiles;
    Index row_base = row_tile * kShape16;
    Index tok_base = m_tile * kShape16;
    Index origin0 = loom::index::min(tok_base, last_start);
    loom::assume(loom::predicate::range(row_base, 0, 6128));
    loom::assume(loom::predicate::range(origin0, 0, last_start));

    auto acc_gate = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc_up = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);

    for (Index k = Index{0}; k < kCols; k = k + kShape16) {
      loom::assume(loom::predicate::range(k, 0, 2032));
      auto lhs = loom::vector::fragment::load<
          loom::vector::fragment::role::lhs, BFloat16>(
          iv, loom::type::indices{origin0, k}, tile_shape);
      auto g_rhs = loom::vector::fragment::load<
          loom::vector::fragment::role::rhs, BFloat16>(
          gw, loom::type::indices{row_base, k}, tile_shape);
      auto u_rhs = loom::vector::fragment::load<
          loom::vector::fragment::role::rhs, BFloat16>(
          uw, loom::type::indices{row_base, k}, tile_shape);
      acc_gate = loom::vector::mma(lhs, g_rhs, acc_gate);
      acc_up = loom::vector::mma(lhs, u_rhs, acc_up);
    }

    loom::vector::fragment::store<loom::vector::fragment::role::result>(
        acc_gate, scratch_gate, loom::type::indices{Index{0}, Index{0}}, tile_shape);
    loom::vector::fragment::store<loom::vector::fragment::role::result>(
        acc_up, scratch_up, loom::type::indices{Index{0}, Index{0}}, tile_shape);
    lds_wg_barrier();

    for (Index idx = lane; idx < Index{256}; idx = idx + Index{32}) {
      Index r_off = idx % kShape16;
      Index m_off = idx / kShape16;
      Index out_m = origin0 + m_off;
      if (out_m >= tok_base && out_m < tokens) {
        float g = loom::view::load(scratch_gate, m_off, r_off);
        float u = loom::view::load(scratch_up, m_off, r_off);
        float silu_g = g / (1.0f + loom::scalar::exp2f(-g * 1.4426950408889634f));
        loom::view::store(static_cast<BFloat>(silu_g * u), ov, out_m, row_base + r_off);
      }
    }
    lds_wg_barrier();
  }
}

// Fused BF16 prefill Q + K + V:
//   input:    [tokens, 2048]
//   q_weight: [2048, 2048] -> q_out [tokens, 2048]
//   k_weight: [1024, 2048] -> k_out [tokens, 1024]
//   v_weight: [1024, 2048] -> v_out [tokens, 1024]
[[loom::kernel(config_prefill_fused), loom::symbol("qwen_tts_lin_qkv_pf")]]
void qwen_tts_lin_qkv_pf(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> q_weight,
    loom::type::buffer<const BFloat> k_weight,
    loom::type::buffer<const BFloat> v_weight,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out,
    int token_arg) {
  Index tokens = token_arg >= 0
      ? static_cast<Index>(token_arg)
      : static_cast<Index>(loom::buffer::view<1>(
            loom::buffer::cast<const int>(work), {})[Index{0}]);
  loom::assume(loom::predicate::range(tokens, 16, 65536));

  constexpr Index kQRows = Index{2048};
  constexpr Index kKVRows = Index{1024};
  constexpr Index kCols = Index{2048};
  constexpr Index kShape16 = Index{16};

  auto iv = loom::buffer::view<loom::type::dynamic, 2048>(
      input, loom::type::indices{tokens});
  auto qw = loom::buffer::view<2048, 2048>(q_weight, {});
  auto kw = loom::buffer::view<1024, 2048>(k_weight, {});
  auto vw = loom::buffer::view<1024, 2048>(v_weight, {});
  auto qv = loom::buffer::view<loom::type::dynamic, 2048>(
      q_out, loom::type::indices{tokens});
  auto kv = loom::buffer::view<loom::type::dynamic, 1024>(
      k_out, loom::type::indices{tokens});
  auto vv = loom::buffer::view<loom::type::dynamic, 1024>(
      v_out, loom::type::indices{tokens});

  auto* lds_out = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(Index{256});
  auto scratch = loom::buffer::view<16, 16>(lds_out, {});

  Index wg = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index wg_count = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index row_tiles = (kQRows + kKVRows + kKVRows) / kShape16; // 256
  Index m_tiles = (tokens + Index{15}) / kShape16;
  Index total_tiles = row_tiles * m_tiles;
  Index last_start = tokens - kShape16;

  auto tile_shape = loom::vector::fragment::shape<Index, Index>{kShape16, kShape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (Index tile = wg; tile < total_tiles; tile = tile + wg_count) {
    Index row_tile = tile % row_tiles;
    Index m_tile = tile / row_tiles;
    Index tok_base = m_tile * kShape16;
    Index origin0 = loom::index::min(tok_base, last_start);
    loom::assume(loom::predicate::range(origin0, 0, last_start));

    auto acc = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);

    if (row_tile < Index{128}) {
      Index row_base = row_tile * kShape16;
      loom::assume(loom::predicate::range(row_base, 0, 2032));
      for (Index k = Index{0}; k < kCols; k = k + kShape16) {
        loom::assume(loom::predicate::range(k, 0, 2032));
        auto lhs = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            qw, loom::type::indices{row_base, k}, tile_shape);
        acc = loom::vector::mma(lhs, rhs, acc);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      lds_wg_barrier();
      for (Index idx = lane; idx < Index{256}; idx = idx + Index{32}) {
        Index r_off = idx % kShape16;
        Index m_off = idx / kShape16;
        Index out_m = origin0 + m_off;
        if (out_m >= tok_base && out_m < tokens) {
          loom::view::store(static_cast<BFloat>(loom::view::load(scratch, m_off, r_off)), qv, out_m, row_base + r_off);
        }
      }
      lds_wg_barrier();
    } else if (row_tile < Index{192}) {
      Index row_base = (row_tile - Index{128}) * kShape16;
      loom::assume(loom::predicate::range(row_base, 0, 1008));
      for (Index k = Index{0}; k < kCols; k = k + kShape16) {
        loom::assume(loom::predicate::range(k, 0, 2032));
        auto lhs = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            kw, loom::type::indices{row_base, k}, tile_shape);
        acc = loom::vector::mma(lhs, rhs, acc);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      lds_wg_barrier();
      for (Index idx = lane; idx < Index{256}; idx = idx + Index{32}) {
        Index r_off = idx % kShape16;
        Index m_off = idx / kShape16;
        Index out_m = origin0 + m_off;
        if (out_m >= tok_base && out_m < tokens) {
          loom::view::store(static_cast<BFloat>(loom::view::load(scratch, m_off, r_off)), kv, out_m, row_base + r_off);
        }
      }
      lds_wg_barrier();
    } else {
      Index row_base = (row_tile - Index{192}) * kShape16;
      loom::assume(loom::predicate::range(row_base, 0, 1008));
      for (Index k = Index{0}; k < kCols; k = k + kShape16) {
        loom::assume(loom::predicate::range(k, 0, 2032));
        auto lhs = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            vw, loom::type::indices{row_base, k}, tile_shape);
        acc = loom::vector::mma(lhs, rhs, acc);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      lds_wg_barrier();
      for (Index idx = lane; idx < Index{256}; idx = idx + Index{32}) {
        Index r_off = idx % kShape16;
        Index m_off = idx / kShape16;
        Index out_m = origin0 + m_off;
        if (out_m >= tok_base && out_m < tokens) {
          loom::view::store(static_cast<BFloat>(loom::view::load(scratch, m_off, r_off)), vv, out_m, row_base + r_off);
        }
      }
      lds_wg_barrier();
    }
  }
}

