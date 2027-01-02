# Qwen3-TTS-12Hz (Loom Speech ABI 2)

Source-defined Loom model package for the
[Qwen3-TTS-12Hz](https://github.com/QwenLM/Qwen3-TTS) text-to-speech family,
serving **24 kHz mono PCM16** over Loom **speech service ABI 2**
(`POST /v1/audio/speech`, `POST /v1/audio/voices`, streaming PCM chunks)
without a PyTorch/ROCm runtime stack.

- **Targets:** `amdgpu:gfx11-generic` (tested on Radeon PRO W7900 and Strix Halo `gfx1151`) and `x86:avx2` (`--device=task`, reference-speed CPU path).
- **Architecture:** Talker transformer (`28` layers, BF16), 5-layer code predictor (BF16), 12 Hz speech-tokenizer codec decoder (F32, 16 codebooks, 1920 samples / 80 ms per frame), and optional ECAPA-TDNN speaker encoder (BF16) for Base x-vector voice cloning.
- **SDK requirement:** `hrx-loom 0.3.1.dev0` built from [ROCm/hrx-system](https://github.com/ROCm/hrx-system) commit `ca2bea57` (built from source; PyPI 0.3.0 is too old for this package). See [`README.md`](README.md) for installation details.
- **Lock status:** Pinned in [`model.json.lock`](model.json.lock) (schema version 2, scope `assets`, 6 Hugging Face origins, 25 files across all 13 presets). `loom-fetch` verifies digests automatically without `--no-lock`.
- **Prefill & attention defaults (Round 3):** BF16 prefill uses streamed K=64 (`33..64`, `>96` tokens) and single-pass overlapped M=96 (`65..96` tokens) tiles (`QWEN_TTS_PREFILL_VARIANT=2` default in `program/model/linear.cxx`), and decode attention uses `16` WGs × `128` threads with inline exact-split Cody-Waite `sincos` (0 `s_swappc_b64` calls), single-`expf` uniform online softmax, and a zero-clamp `base_pos <= 16` predictor fast path (`QWEN_TTS_ATTN_VARIANT=1` default in `program/model/talker.cxx`). Clean rollback is preserved via `program/model/commands_r1_baseline.cxx` (R1 `var_a`: `PREFILL_VARIANT=1`, `ATTN_VARIANT=0`) and `program/model/commands_prefill_base.cxx` (pre-R1: `PREFILL_VARIANT=0`, `ATTN_VARIANT=0`). On Strix Halo (`gfx1151`, 3 interleaved `A-B-B-A` pairs vs R1 `var_a`, `pcm_bit_exact=true`, `42/42` GPU unit, `4/4` smoke; **bundled `PREFILL_VARIANT=2` + `ATTN_VARIANT=1`, not yet isolated**), Round 3 lowered TTFA medians across all three shapes — `short` `111.671 → 109.973 ms` (`-1.666 %`, `n=3` `[min, max]` `[-5.580 %, -1.103 %]`), `medium` `114.993 → 112.246 ms` (`-2.388 %`, `n=3` `[min, max]` `[-5.233 %, -0.477 %]`), and `long` `123.260 → 119.067 ms` (`-2.563 %` median / `-3.543 %` mean, `n=3` `[min, max]` `[-6.023 %, -2.042 %]`; combined R1+R3 medians `135.2 → 119.1 ms`) — **but note that `n=3` `[min, max]` gives only 75 % exact median coverage, NOT a 95 % CI: the true Student-`t` (`df=2, t=4.3027`) 95 % CI for `long` TTFA is `[-8.919 %, +1.834 %]`, which crosses `0 %`** (pending isolated `n>=6` GPU re-run). Steady `frame_ms` was neutral (`short +0.165 %`, `medium -0.736 %`, `long +0.361 %`, all `[min, max]` ranges spanning `0 %`). See [`bench/perf_log.jsonl`](bench/perf_log.jsonl), [`bench/decisions.jsonl`](bench/decisions.jsonl), and [`README.md`](README.md).

## Upstream Checkpoints

All checkpoints are Apache-2.0 and ungated; no weights are committed to this repository.

| Origin key | Hugging Face repository | Revision | Role |
| --- | --- | --- | --- |
| `checkpoint_custom` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `0c0e3051f131929182e2c023b9537f8b1c68adfe` | 1.7B CustomVoice (`custom`, `custom-q8`, `custom-q4`) |
| `checkpoint_design` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | 1.7B VoiceDesign (`voicedesign`) |
| `checkpoint_base` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | 1.7B Base clone (`base`, `base-q8`, `base-q4`, `base-q4-c16`, `base-q4-c16-p4`) |
| `checkpoint_custom_06b` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `85e237c12c027371202489a0ec509ded67b5e4b5` | 0.6B CustomVoice (`custom-0.6b`, `custom-0.6b-q8`) |
| `checkpoint_base_06b` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `5d83992436eae1d760afd27aff78a71d676296fc` | 0.6B Base clone (`base-0.6b`, `base-0.6b-q8`) |
| *(codec reference)* | `Qwen/Qwen3-TTS-Tokenizer-12Hz` | `7dd38ad4e9bad454aae9cd937d0cd577604fe229` | Upstream standalone 12 Hz codec reference |
| `tokenizer` | `Qwen/Qwen3-ASR-1.7B-hf` | `bcd2b5b7f32b480ab5790554cfa8347f246a14f3` | Converted `tokenizer.json` asset for Loom's `huggingface-json` loader |

The original TTS snapshots ship `vocab.json`/`merges.txt` without `tokenizer.json`; the sibling `Qwen3-ASR-1.7B-hf` `tokenizer.json` has identical vocab and merges for all TTS prompt templates (only unused `<|audio_pad|>` and ASR tokens ≥151676 differ).

## Supported Presets

### Native-precision presets (BF16 talker/predictor, F32 codec)

| Preset | Variant | Size | Built-in voices | Style `instructions` |
| --- | --- | --- | --- | --- |
| `custom` | `custom-1.7b` | 1.7B | `serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`, `vivian-zh`, `ryan-zh` | Optional |
| `voicedesign` | `voicedesign-1.7b` | 1.7B | `design`, `design-zh` | Required |
| `base` | `base-1.7b` | 1.7B | `reference` (+ `POST /v1/audio/voices` uploads) | Rejected |
| `custom-0.6b` | `custom-0.6b` | 0.6B | Same 11 CustomVoice IDs as `custom` | Optional |
| `base-0.6b` | `base-0.6b` | 0.6B | `reference` (+ `POST /v1/audio/voices` uploads) | Rejected |

### Opt-in quantized / reduced-precision presets

These presets convert the same pinned checkpoints at load time. Output audio differs from the native BF16/F32 presets; see [Known Limits](#known-limits) below.

| Preset | Variant | `tts.weight_quant` | Weight format |
| --- | --- | :---: | --- |
| `custom-q8` | `custom-q8` | `1` | Talker and predictor in 8-bit |
| `base-q8` | `base-q8` | `1` | Talker and predictor in 8-bit |
| `custom-0.6b-q8` | `custom-0.6b-q8` | `1` | 0.6B talker and predictor in 8-bit |
| `base-0.6b-q8` | `base-0.6b-q8` | `1` | 0.6B talker and predictor in 8-bit |
| `custom-q4` | `custom-q4` | `2` | Talker in 4-bit, predictor in 8-bit |
| `base-q4` | `base-q4` | `2` | Talker in 4-bit, predictor in 8-bit |
| `base-q4-c16` | `base-q4-c16` | `3` | Talker in 4-bit, predictor in 8-bit, codec convs in FP16 |
| `base-q4-c16-p4` *(experimental)* | `base-q4-c16-p4` | `4` | Talker in 4-bit, predictor in 4-bit, codec convs in FP16 (**requires sampling; greedy hits 512-frame silent loop**) |

## Speech ABI 2 Usage

### 1. Materialize one preset

```sh
export LOOM_BIN_DIR=~/loom/.venv/bin
"$LOOM_BIN_DIR/loom-fetch" model.json --preset=custom --output=./installed
```

Use `--origin=checkpoint_custom=/path/to/local/checkpoint` (or the matching origin key above) to reuse a local snapshot. Materialize each preset into its own directory; [`model.json.lock`](model.json.lock) pins all asset digests automatically.

### 2. Start `loom-serve`

```sh
# GPU (use --memory_bytes=6gib for 0.6B presets)
"$LOOM_BIN_DIR/loom-serve" --device=amdgpu://0 --pool_backing=elastic \
  --memory_bytes=10gib --workers=8 --model=installed/model.json \
  --preset=custom --listen=127.0.0.1:18080

# CPU reference (x86:avx2; much slower than real time)
"$LOOM_BIN_DIR/loom-serve" --device=task --pool_backing=fixed --workers=8 \
  --model=installed/model.json --preset=custom --listen=127.0.0.1:18080
```

Wait until `/health` returns HTTP `200` (while loading, `/v1/status` reports progress):

```sh
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18080/health
```

### 3. Synthesize speech (`POST /v1/audio/speech`)

Returns streaming 24 kHz mono signed PCM16 in blocks of `2, 4, 8, 16, ...` frames (`0.16, 0.32, 0.64, 1.28 s`).

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-TTS-12Hz-1.7B","input":"Oh, absolutely. Because that plan has never gone wrong before.","voice":"ryan","instructions":"Dry and sarcastic.","seed":0,"response_format":"pcm"}' \
  --output reply.pcm
```

- **Sampling:** `seed = 18446744073709551615` (`0xFFFFFFFFFFFFFFFF`) selects deterministic greedy mode; any other `uint64` seed uses Philox counter-based sampling (`top_k=50`, `temperature=0.9`, talker repetition penalty `1.05`).
- **Limits:** `1–4096` UTF-8 bytes of `input`, `≤1024` UTF-8 bytes of `instructions`, prompt bound `768` tokens, talker context `1024`, max generated frames `min(512, 1024 - prompt_tokens)`, and `speed = 1` only.

### 4. Register a cloned voice on `base*` presets (`POST /v1/audio/voices`)

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/voices \
  -F model=Qwen/Qwen3-TTS-12Hz-1.7B -F id=friend \
  -F 'file=@voice/base/reference.wav;type=audio/wav'
```

Supports up to 16 voices total (including the built-in `reference` fixture) and audio clips from `0.085 s` to `20 s` (`≤2 MiB` decoded PCM).

## Known Limits

- **`base-q4-c16-p4` greedy-mode silent loop (Correctness stop reason — inherent Q4_1-32 predictor sensitivity):** On Strix Halo (`gfx1151`), `base-q4-c16-p4` fails `test/smoke_tts.py` under greedy mode (`seed=18446744073709551615`), running to `983,040` PCM frames (`40.96 s`, i.e., `512` codec frames) with peak amplitude `2` and mean `0.297` (silent / missing-EOS loop). With `seed=0`, it produces healthy output (`59,520` PCM frames / `2.48 s`, peak `17,892`). Both `base-q4` and `base-q4-c16` pass greedy and `seed=0` smoke checks with matching output. Static audit of `commands_q4_c16_p4.cxx`, `weights_q4_c16_p4.loom`, and the 8 `TTS_PRED_Q4` kernels in `q4.cxx` vs `q8.cxx` found no code, grid, offset, alignment, or packer bug (all 35 real Base 1.7B predictor tensors quantize cleanly with `rel=0.0784–0.0825`, zero NaN/zero/subnormal/negative FP16 scales; 41/41 CPU unit tests pass). A pure PyTorch CPU simulation on the real `Qwen3-TTS-12Hz-1.7B-Base` weights (`"Yeah, sure, that'll definitely work."`, greedy argmax, deterministic proxy speaker vector rather than ECAPA-TDNN `reference.wav`) reproduced the loop independently of `q4.cxx`: on Frame 0 teacher-forced predictor logits vs BF16, `pred_q8` achieves `top1=15/15`, `mean_cos=1.0000`, `mean_rmse=0.108`, whereas `pred_q4` drops to `top1=13/15`, `mean_cos=0.9908`, `mean_rmse=1.480` (`max_rmse=2.402`, ~14× higher RMSE than Q8-32, exceeding early codebook top-2 margins as small as `0.05`). Autoregressively, `pred_q8` matches `pred_bf16` 16/16 on Frame 0 and hits EOS at 5 frames, while `pred_q4`, `pred_attn_q4`, and `pred_mlp_q4` all fail to hit EOS within 45 frames (`pred_q4` enters repeating `c0` cycles). Re-confirmed live on Strix Halo `gfx1151` (`amdgpu://0?maximum_queue_count=1&completion_spin_ns=1000000`, offline lock-verified `22/22` files per preset): `test/run_loom_unit.py` passed `41/41`, `test/smoke_tts.py --preset base-q4-c16` exited `0` (`base reference` `78,720` frames / `3.28 s` peak `13,899`, deterministic seeded PCM, uploaded clone `24,960` frames / `1.04 s` peak `18,174`), and `test/smoke_tts.py --preset base-q4-c16-p4` reproduced `AssertionError: ('base reference', 'silent output')`. Use `base-q4-c16` (Q8-32 predictor) for reliable greedy and sampled generation; `test/smoke_tts.py` is intentionally not weakened.
- **Base `x_vector_only_mode`:** Speech ABI 2 voice uploads carry audio only (no reference transcript), so Base presets do not implement transcript-conditioned ICL cloning.
- **Non-24 kHz upload resampling:** 24 kHz mono WAVs are bit-preserved; other sample rates/channel counts use host channel averaging and linear interpolation.
- **Validation gaps:** Full oracle/ASR/listening validation in [`docs/porting-notes.md`](docs/porting-notes.md) covers the 1.7B BF16/F32 family (`custom`, `voicedesign`, `base`). `base-0.6b` and quality/latency sweeps for the opt-in `q8`/`q4` presets are not yet recorded.
- **`x86:scalar` compiler target:** Blocked by `LOWERING/034`; use `x86:avx2` on CPU.

## Licenses and Attribution

- **This package:** Apache-2.0 — see [`LICENSE`](LICENSE).
- **Upstream Qwen3-TTS weights and reference code:** Apache-2.0 (Qwen team, not bundled in this repository).
- **Third-party Loom kernel patterns:** Referenced designs from `loom-fun/loom-skills` (MIT), `ROCm/hrx-loom-library` (MIT), and `loom-fun/openbmb-MiniCPM-V-4.7-1B-F16-loom` (MIT) — see [`NOTICE`](NOTICE) and [`docs/reuse.md`](docs/reuse.md).
- **Bundled fixture:** `voice/base/reference.wav` is a model-generated CustomVoice sample (no third-party recording).

## Further Documentation

- [`README.md`](README.md) — full setup, serving, testing, and benchmark summary
- [`docs/porting-notes.md`](docs/porting-notes.md) — numerical contract, ABI details, and validation record
- [`docs/reuse.md`](docs/reuse.md) — kernel reuse record and library file mapping
- [`NOTICE`](NOTICE) — attribution, upstream revisions, and MIT license text
