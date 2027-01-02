# Qwen3-TTS-12Hz Strix Halo Optimization Plan (Round 4 → Round 5)

- **Repository:** `qwen3-tts-loom`
- **Target GPU:** `AMD Strix Halo / gfx1151` (`40 CUs / 228 GB/s LPDDR5X preset / 32 MiB MALL`, device URI `amdgpu://0?maximum_queue_count=1&completion_spin_ns=1000000`)
- **Note on roofline rates:** `bench/roofline.json` uses the `loom-roofline` streaming-bandwidth preset of `228 GB/s` (`226.7 GB/s` measured), `43.8 TFLOP/s` BF16 WMMA (`85 W` preset; `39.5 TFLOP/s` measured at `66–69 W`), and `6.1 TFLOP/s` FP32 vector lower bound.
- **Baseline `main`:** `24a63a6`
- **Status:** `R3 complete — ready for R4/R5`
- **Preset scope:** `custom` (1.7B BF16 talker/predictor, F32 12 Hz speech-tokenizer decoder, text `long` = 84 tokens, first block = 2 frames / 160 ms audio).

---

## 1. Current Baseline vs. Roofline

Per-bucket breakdowns in `bench/roofline.json` are anchored to commit `969efbf` (`trial t11`, preset `custom`, text `long`, seed 0). Round 3 (`24a63a6`) improved `ttfa_ms` to `119.067 ms` (`-2.563 %` median-of-pair-deltas / `-3.402 %` delta-of-medians vs R1 `var_a`'s `123.260 ms`, Student-`t` 95 % CI `[-8.919 %, +1.834 %]` crossing `0 %`; combined R1+R3 vs `969efbf`'s `135.173 ms`) while holding `frame_ms` neutral (`28.456 ms` vs `28.354 ms`). A decoded 0-drop HAL profile for R3 is scheduled in Round 4.

### Top-Level Metrics (`bench/roofline.json` + `bench/targets.jsonl`)

`roof`, `ceiling`, and `target` are expressed in units/s (`1000 / ms`); `target = 0.9 × roof`.

| Metric | Measured (`969efbf` / latest R3) | Floor | Budget (`floor / 0.9`) | Over-budget | Roof / Ceiling (u/s) | Target (u/s) | Measured (u/s) | Met? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `frame_ms` (80 ms audio @ pos 226) | `28.437 ms` (`R3: 28.456 ms`) | `24.346 ms` | `27.051 ms` | `1.386 ms` (`R3: 1.405 ms`) | `41.08` | `36.97` | `35.17` (`R3: 35.14`) | No |
| `ttfa_ms` (`long`, 84 tok, 2 frames) | `135.173 ms` (`R3: 119.067 ms`) | `61.126 ms` | `67.917 ms` | `67.256 ms` (`R3: 51.150 ms`) | `16.36` | `14.72` | `7.40` (`R3: 8.40`) | No |

Unbudgeted residual (`without_floor_ms`): `frame_ms = 0.234 ms` (outside the kernels: launch waits and host).

### Ranked Over-Budget Buckets — `ttfa_ms` (`969efbf` baseline profile)

| Rank | Bucket | Measured (ms) | Floor (ms) | Budget (ms) | Over-budget (ms) | Bound | Key Notes |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `prefill gate and up` | `36.846` | `6.181` | `6.868` | `29.978` | bandwidth | 84 tok BF16; baseline read weights twice; R3 moved to K=64 stream / single-pass M=96 |
| 2 | `prefill q, k, v and o` | `18.491` | `3.091` | `3.434` | `15.057` | bandwidth | Same tiling/weight-reuse regime as gate/up |
| 3 | `prefill down` | `12.233` | `3.091` | `3.434` | `8.799` | bandwidth | Same tiling/weight-reuse regime as gate/up |
| 4 | `codec call of 2 frames, waits and host` | `9.562` | `1.852` | `2.058` | `7.504` | bandwidth | Profile aggregated codec over 20 calls; includes waits & host |
| 5 | `prefill attention and small kernels` | `5.109` | `0.171` | `0.190` | `4.919` | bandwidth | Text proj, head, KV writes, prefill attention scores/values |
| 6 | `talker and predictor, 2 frames` | `52.932` | `46.740` | `51.934` | `0.998` | bandwidth | 2 talker + 30 predictor passes (weights from memory) |

### Ranked Over-Budget Buckets — `frame_ms` (`969efbf` baseline profile)

| Rank | Bucket | Measured (ms) | Floor (ms) | Budget (ms) | Over-budget (ms) | Bound | Key Notes |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `attention` | `1.300` | `0.124` | `0.138` | `1.162` | bandwidth | 103 sequential launches (~1.35 µs empty launch ≈ 0.14 ms) |
| 2 | `codec transformer` | `0.329` | `0.059` | `0.066` | `0.263` | compute (`f32`) | F32 weights read once per 16-frame call |
| 3 | `sampler` | `0.199` | `0.000` | `0.000` | `0.199` | bandwidth | 16 launches × 1 WG (1 talker + 15 predictor) |
| 4 | `norms, sums and copies` | `0.199` | `0.000` | `0.000` | `0.199` | bandwidth | 8 of 9 kernels run 1 WG × 32 lanes |
| 5 | `codec residual units` | `0.947` | `0.684` | `0.761` | `0.186` | compute (`f32`) | Dilated F32 convolutions |
| 6 | `codec upsampling` | `0.219` | `0.043` | `0.048` | `0.171` | compute (`f32`) | F32 upsampling layers |
| 7 | `codec transposed convolutions` | `0.232` | `0.116` | `0.129` | `0.103` | compute (`f32`) | F32 transposed convs |
| 8 | `predictor heads` | `0.359` | `0.276` | `0.307` | `0.052` | bandwidth | 5 layers × 15 passes |
| 9 | `predictor o` | `1.561` | `1.380` | `1.533` | `0.028` | bandwidth | 5 layers × 15 passes |
| 10 | `codec readout` | `0.010` | `0.000` | `0.000` | `0.010` | compute (`f32`) | Output projection |
| 11 | `predictor input` | `0.314` | `0.276` | `0.307` | `0.007` | bandwidth | Near floor |
| 12 | `predictor q, k, v` | `3.070` | `2.759` | `3.066` | `0.004` | bandwidth | At budget |
| 13 | `talker head` | `0.063` | `0.055` | `0.061` | `0.002` | bandwidth | At budget |

Buckets at/under budget (`over_budget_ms = 0`): `talker gate, up` (`6.478`), `predictor gate, up` (`4.225`), `talker down` (`3.167`), `talker q, k, v` (`2.286`), `predictor down` (`2.143`), `talker o` (`1.103`). Unbudgeted: `outside the kernels` (`0.234 ms`).

---

## 2. Promoted Wins, Rollback Flags & Do-Not-Repeat Stop Reasons

### Promoted Defaults (Round 3)

- `QWEN_TTS_PREFILL_VARIANT=2` (default in `program/model/linear.cxx`): pipelined `K=64` streaming (`wmma_linear_wide_stream` for `33..64`, `>96` tokens) + single-pass overlapped `M=96` (`wmma_linear_wide_m96` for `65..96` tokens). Compile profile (`amdgpu:gfx11-generic`, 0 spills): VGPR `216 (tier 4) → 144 (tier 7, +75 % occupancy)`, SGPR `60–68 → 44–54`, `wait_max` `34–36 → 16`.
- `QWEN_TTS_ATTN_VARIANT=1` (default in `program/model/talker.cxx`): `16 WGs × 128 threads`, inline exact-split non-FMA Cody-Waite `sincos` (`4 → 0` `s_swappc_b64` calls), single-`expf` uniform online softmax, zero-clamp `base_pos <= 16` predictor fast path, `kAhead=4` talker loop. Compile profile: VGPR `62 → 49`, SGPR `56 → 30`, LDS `5,184 → 2,848 B`, code `19,424 → 15,708 B`, `wait_max` `16 → 9`, `0` spills.
- Measured R3 result (3 interleaved `A-B-B-A` pairs vs R1 `var_a` on `gfx1151`, `pcm_bit_exact=true`, `42/42` GPU unit, `4/4` smoke; **bundled `PREFILL_VARIANT=2` + `ATTN_VARIANT=1`, not isolated**; note `n=3` `[min, max]` gives only 75 % exact median coverage, NOT a 95 % CI):
  - `short` TTFA: `111.671 → 109.973 ms` (`-1.666 %`, `n=3` `[min, max]` `[-5.580 %, -1.103 %]`)
  - `medium` TTFA: `114.993 → 112.246 ms` (`-2.388 %`, `n=3` `[min, max]` `[-5.233 %, -0.477 %]`)
  - `long` TTFA: `123.260 → 119.067 ms` (`-2.563 %` median / `-3.543 %` mean, `n=3` `[min, max]` `[-6.023 %, -2.042 %]`, **true Student-`t` 95 % CI `df=2`: `[-8.919 %, +1.834 %]`, crosses `0 %`** — rerun isolated `n >= 6` pairs in Round 4)
  - Steady `frame_ms` (neutral, all `[min, max]` ranges span `0 %`): `short` `28.058 → 28.391 ms` (`+0.165 %`), `medium` `28.131 → 27.848 ms` (`-0.736 %`), `long` `28.354 → 28.456 ms` (`+0.361 %`).

### Rollback Flags & Wrappers

| Target | Flags / Macro | Wrapper / File |
| --- | --- | --- |
| R3 (current default) | `QWEN_TTS_PREFILL_VARIANT=2`, `QWEN_TTS_ATTN_VARIANT=1` | `program/model/commands.cxx` |
| R1 `var_a` rollback | `QWEN_TTS_PREFILL_VARIANT=1`, `QWEN_TTS_ATTN_VARIANT=0` | `program/model/commands_r1_baseline.cxx` |
| Pre-R1 rollback | `QWEN_TTS_PREFILL_VARIANT=0`, `QWEN_TTS_ATTN_VARIANT=0` | `program/model/commands_prefill_base.cxx` |

### Rejected R1–R3 Levers (Do Not Repeat)

| Lever | Round | Measured Outcome | Stop Reason |
| --- | --- | --- | --- |
| 4-wave team sharing 64 weight rows (up to 128 tok) | pre-R1 | Per launch @ 84 tok: `gate +56.4 %`, `down +75.3 %`, `q +40.1 %`, `o +32.9 %`, `k/v +19.5 %` | Slower on every shape AND hit importer limit (`65,699 > 65,535` values) |
| Wave order applied from `33` tokens on (`t12`) | pre-R1 | 10 pairs vs `969efbf`: `long -4.9 %`, `medium +2.4 %`, `short +4.1 %`, combined `+0.21 %` | Mixed gain/loss; hurt `short`/`medium` |
| `var_b`: single-pass `65..128` tok batched-LHS GEMM | R1 | 3 pairs: `long -4.847 %` (vs `var_a` `-7.53 %`), `short +2.273 %`, `medium +0.733 %`, `frame_ms +0.52 %` | Diminishing returns; beaten by `var_a` on every metric |
| Unified single-body ternary `(tokens > 64)` in hot `task` loop | R2 | 3 pairs vs `v0`: `short +4.974 %`, `medium +3.446 %`, `long -1.661 %` (vs 2-body `var_a` `-7.53 %`) | Cut code bytes `-22.7 %` to `-23.2 %` vs `var_a`, but raised SGPRs (`58 → 65/67/68`) and regressed all 3 shapes vs `var_a` |
| Fused BF16 prefill `gate+up+SwiGLU` & `QKV` inside `commands.cxx` | R3 | Standalone probe `144 VGPR` (tier 7), `0` spills | Hit `loom-import-cxx` shaped-type encoding ID limit (`65,624 > 65,535`); MUST live in a separate `.cxx` library |
| `base-q4-c16-p4` greedy EOS-missing patch | audit | `pred_q4` `mean_rmse=1.480` vs `pred_q8` `0.108` | Inherent Q4_1-32 numerical sensitivity of 5-layer Code Predictor under greedy argmax; not a kernel bug. Keep `base-q4-c16` recommended; never weaken `test/smoke_tts.py`. |

### Critical Repo-Specific Pitfalls

1. **HAL profiling mode (CRITICAL):** Round 3's `loom-benchmark` snapshot mode wrote a `22,116 B` `.irpf` bundle without decoded `profile_replay`/`dropped` rows in JSON, and passing repeated `--benchmark` flags selected only `lin_down_768` (`2.805 ms` mean over 320 dispatches). **In Round 4, invoke `loom-benchmark` with `--output-format=jsonl --profile-final-batch=true` and run ONE invocation per benchmark.**
2. **Importer encoding limit (`65,535`):** `program/model/commands.cxx` is right at the shaped-type encoding ID ceiling (`65,624` with fused prefill kernels). Place new fused BF16 prefill kernels in a separate `.cxx` library referenced from `model.json`.
3. **Cross-session clock drift (~1 %):** Only interleaved `A-B-B-A` pairs are comparable; never compare raw runs from separate sessions.

---

## 3. Step-by-Step Execution Plan (Round 4 → Round 5)

### Branch Setup

```sh
git checkout main
git pull --ff-only origin main
git checkout -b opt/campaign-r4
```

### Round 4 Candidates (Ranked by Over-Budget Impact)

1. **Baseline R3 HAL profile + isolate `ATTN_VARIANT` (diagnostic gate, 0 risk):**
   - Capture decoded `dropped == 0` HAL dispatch timestamps for every major R3 prefill/decode/codec kernel using `--output-format=jsonl --profile-final-batch=true` (1 invocation per benchmark).
   - Measure `QWEN_TTS_ATTN_VARIANT=1` vs `0` in isolation on `frame_ms` (keeping `PREFILL_VARIANT=2`) to confirm whether the 16-WG Cody-Waite attention kernel improved steady decode latency or is launch-bound.
2. **Target `ttfa_ms` buckets #1–#3 (`prefill gate/up`, `q/k/v/o`, `down` — `53.8 ms` pre-R3 over-budget):**
   - Move fused BF16 prefill `gate+up+SwiGLU` and `qkv` into a **separate `.cxx` library** (avoiding the `65,535` encoding ID ceiling in `commands.cxx`). Target: cut prefill weight/activation round-trips and launch count across 28 talker layers.
   - Verify whether `prefill attention` (`5.109 ms`, `4.919 ms` over budget) can fuse KV-store + RoPE + causal softmax or switch to a wider wave layout for `84`-token prompts.
3. **Target `frame_ms` bucket #1 (`attention`, `1.162 ms` over budget):**
   - Audit launch overhead across the 103 sequential decode launches (`~0.14 ms` bare launch floor). Fuse `qkv_rope_attn_decode` with adjacent RMSNorm/residual or measure a multi-WG persistent predictor pass (5 layers, 15 passes).
4. **Target `ttfa_ms` bucket #4 (`codec call of 2 frames, waits and host`, `7.504 ms` over budget) + `frame_ms` codec buckets (`0.73 ms` combined over budget):**
   - Measure the 2-frame first codec call independently (separate from 20-call aggregate) to split kernel compute vs host wait/launch overhead.

### Round 5 Candidates (Follow-On Levers)

1. **Target `frame_ms` buckets #3–#4 (`sampler` `0.199 ms`, `norms/sums/copies` `0.199 ms`):**
   - Replace 1-WG × 32-lane norm/sum/copy launches with fused epilogues or wider multi-WG dispatch where not launch-bound.
   - Evaluate whether sampler top-50 counting can reduce 16 × 1-WG overhead (vote/ballot counting across 2–4 waves without LDS spills).
2. **Target `frame_ms` buckets #2, #5–#7 (codec transformer/residual/upsampling/transposed convs):**
   - Evaluate F32 tile register blocking / SnakeBeta hoisting only on kernels showing high dispatch time in Round 4's `dropped == 0` HAL profile.
3. **Optional multi-preset check:** Re-run `custom-0.6b` and `base-q4-c16` smoke/bench after Round 5 promotions to confirm zero cross-preset regressions.

### Portable Build, Parity, Negctrl, ABABA & HAL Profile Commands

Set environment placeholders once per shell:

```sh
export LOOM_BIN_DIR="${LOOM_BIN_DIR:?path to loom venv bin}"
export MODEL_DIR="${MODEL_DIR:?path to materialized custom preset directory}"
export DEVICE="amdgpu://0?maximum_queue_count=1&completion_spin_ns=1000000"
```

1. **Compile reports (CPU-only, checks VGPR/SGPR/LDS/spills across targets):**

   ```sh
   python3 test/run_compile_reports.py --loom-bin-dir="$LOOM_BIN_DIR"
   ```

2. **Unit tests (CPU + GPU) and negative controls:**

   ```sh
   python3 test/run_loom_unit.py --loom-bin-dir="$LOOM_BIN_DIR" --device=task
   python3 test/run_loom_unit.py --loom-bin-dir="$LOOM_BIN_DIR" --device="$DEVICE"
   ```

3. **One-benchmark-per-call HAL profiling (`dispatch_complete`, verify `dropped == 0`):**

   ```sh
   for bench in qwen_tts_lin_gate qwen_tts_lin_down qwen_tts_lin_q qwen_tts_dec_qkv_rope_attn_decode; do
     "$LOOM_BIN_DIR/loom-benchmark" \
       --device="$DEVICE" \
       --measure=dispatch_complete \
       --batch-size=32 --max-batches=50 \
       --benchmark="$bench" \
       --output-format=jsonl \
       --profile-final-batch=true \
       > "scratch/hal_${bench}.jsonl"
   done
   ```

   Confirm every JSONL output decodes `profile_replay` / `dropped == 0` before trusting per-kernel timings.

4. **Interleaved `A-B-B-A` serving benchmark (3 pairs, bit-exact PCM check):**

   Serve `A` (baseline wrapper or `main`) and `B` (candidate `opt/campaign-r4`) on separate local ports using:

   ```sh
   "$LOOM_BIN_DIR/loom-serve" --device="$DEVICE" --pool_backing=elastic \
     --memory_bytes=10gib --workers=8 --model="$MODEL_DIR/model.json" \
     --preset=custom --listen=127.0.0.1:18080
   ```

   Run `test/bench_tts.py --url http://127.0.0.1:<port> --preset custom --cases short,medium,long --warm-repeats 3 --json-out scratch/pair_<n>_<arm>.json` in interleaved `A-B-B-A` order and assert identical `pcm_sha256` across all 3 shapes and pairs.

5. **Smoke & boundary checks (do not use sanitizer on a display GPU):**

   ```sh
   python3 test/smoke_tts.py --url http://127.0.0.1:18080 --preset custom
   python3 test/tts_boundary.py --url http://127.0.0.1:18080 --preset custom --long
   ```

### Promotion & Graduation / Stop Criteria

- **Promote a change** only when:
  1. `pcm_bit_exact=true` across `short`, `medium`, and `long` (and `42/42+` GPU + CPU unit tests pass, `0` spills, compile reports clean).
  2. In `>= 6` interleaved `A-B-B-A` pairs on `gfx1151`, the primary metric improves with **true Student-`t` 95 % CI strictly `< 0 %`** (do not substitute `n=3` `[min, max]` range, which has only 75 % exact median coverage) and no non-target shape regresses outside noise.
  3. Rollback wrapper or macro switch remains intact and tested.
- **Stop / graduate Round 5** when:
  - Every remaining over-budget bucket has either met its `floor / 0.9` budget OR has a measured stop reason recorded in `bench/decisions.jsonl` (launch-floor bound, importer encoding limit, or diminishing returns inside run-to-run CI95).
  - Target checkpoint: `ttfa_ms` (`long`) trending below `100 ms` (ceiling `67.92 ms` budget), `frame_ms` staying `<= 28.5 ms` (budget `27.05 ms`, floor `24.35 ms`).

---

## 4. Verification, Artifact Update & PR/Merge Gate

Before opening/merging a round PR:

1. **Parity & tests:** CPU + GPU `test/run_loom_unit.py` (`42/42+`, including negative controls), `test/run_compile_reports.py`, `test/smoke_tts.py` (`custom` and `base-q4-c16`), and `pcm_bit_exact=true` across all 3 `bench_tts.py` shapes.
2. **Local CI guardrails & CPU unit tests** (exact commands from `.github/workflows/ci.yml`):

   ```sh
   HOME=$(mktemp -d) PYTHONPATH=test python3 -m unittest test_card_files test_weights_policy test_bench_tts
   ```

   Plus the tracked-file portability/schema/license guardrail script in `.github/workflows/ci.yml` (`exit 0`, zero hits for machine-specific paths, LAN IPs, temp locks, or stale MALL constants).
3. **Update benchmark artifacts in the same PR:**
   - Append kept AND rejected experiments (with exact numbers, CIs, and stop reasons) to `bench/decisions.jsonl` and `bench/perf_log.jsonl`.
   - Append promoted metric rows (`1000 / ms`) to `bench/targets.jsonl`.
   - Update `bench/roofline.json` when a new decoded `dropped == 0` HAL profile lands.
   - Update the Strix Halo `custom` table in `README.md` (with rollback macro instructions).
4. **Cleanup:** Delete finished `opt/campaign-r*` branches (local and remote) after merge.
