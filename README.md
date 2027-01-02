# Qwen3-TTS-12Hz in Loom

A source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
speech model package for the [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
12 Hz family. It runs on AMD GPUs of the gfx11 family (`amdgpu:gfx11-generic`,
tested on a Radeon PRO W7900 and on Strix Halo) and on x86-64 CPUs
(`--device=task`, `x86:avx2`). The
package implements the Loom **speech service ABI 2** (`POST /v1/audio/speech`,
`POST /v1/audio/voices`, streaming PCM blocks) without a PyTorch/ROCm serving
stack in the middle.

## Model and variants

- **Checkpoints (all Apache-2.0, ungated):**

  | HF repo | revision | role |
  | --- | --- | --- |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `0c0e3051f131929182e2c023b9537f8b1c68adfe` | CustomVoice variant |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | VoiceDesign variant |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | Base clone variant |
  | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `85e237c12c027371202489a0ec509ded67b5e4b5` | CustomVoice 0.6B variant |
  | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `5d83992436eae1d760afd27aff78a71d676296fc` | Base clone 0.6B variant |
  | `Qwen/Qwen3-TTS-Tokenizer-12Hz` | `7dd38ad4e9bad454aae9cd937d0cd577604fe229` | codec reference |

- **Card variants / presets (BF16 native weights):**
  - `custom-1.7b` / preset `custom` — CustomVoice; 9 stock timbres plus
    `vivian-zh` and `ryan-zh` bilingual English/Chinese IDs, optional
    `instructions` for style/emotion. Voices: `serena`, `vivian`, `uncle_fu`,
    `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`, `vivian-zh`,
    `ryan-zh`.
  - `voicedesign-1.7b` / preset `voicedesign` — VoiceDesign; voice and style
    come from `instructions` (required). Voices: `design`, `design-zh`.
  - `base-1.7b` / preset `base` — Base; ABI 2 reference-audio uploads run the
    ECAPA-TDNN speaker encoder for x-vector voice cloning. Card voice
    `reference` is prepared on load; additional voices register with
    `POST /v1/audio/voices`. The ABI 2 upload carries audio only, so this port
    implements `x_vector_only_mode` (no reference transcript / ICL path); see
    limits below.
  - `custom-0.6b` / preset `custom-0.6b` — 0.6B CustomVoice
    (`hidden_size=1024`, `ffn=3072`, 28 layers, `tts.model_size=1`); same 9
    stock timbres plus `vivian-zh` and `ryan-zh` bilingual English/Chinese
    IDs, optional `instructions` for style/emotion, and the shared F32 12 Hz
    speech-tokenizer decoder.
  - `base-0.6b` / preset `base-0.6b` — 0.6B Base; voice cloning from a
    reference recording as in `base`. No validation run of it is recorded here.
- **Presets with smaller weights (opt-in):** `custom-q8`, `base-q8`,
  `custom-0.6b-q8`, `base-0.6b-q8` (talker and code predictor in 8 bits),
  `custom-q4`, `base-q4` (talker in 4, predictor in 8 bits), `base-q4-c16` (also the codec's
  convolutions in FP16) and `base-q4-c16-p4` (experimental: also the predictor in 4 bits;
  requires sampling — greedy mode hits a 512-frame silent EOS-missing loop).
  The server converts the same checkpoints when it loads them. Their audio is
  not that of the BF16 presets; `base-q4` and `base-q4-c16` pass greedy and `seed=0`
  smoke checks on Strix Halo, while ASR/quality and latency sweeps are not yet recorded.
- **Output / service:** 24 kHz mono signed PCM16 through speech ABI 2,
  streaming blocks of 2, 4, 8 and then 16 frames (0.16, 0.32, 0.64, 1.28 s;
  `tts.decode_first_frames` sets the first),
  deterministic greedy test mode (`seed = 0xFFFFFFFFFFFFFFFF`), seeded
  sampling otherwise (Philox counter RNG), and `speed = 1` only.
- **Tokenizer asset:** `tokenizer.json` from the publisher's converted sibling
  `Qwen/Qwen3-ASR-1.7B-hf` @ `bcd2b5b7f32b480ab5790554cfa8347f246a14f3`
  (vocab/merges byte-identical to the TTS tokenizer for all TTS prompt
  templates; only unused ASR-specific tokens differ). Never committed.

## Layout

```text
model.json                       speech ABI 2 model card (origins, variants, presets, voices)
program/model/                   C++/Loom kernels and command programs
  base.cxx                       Base log-mel front end + ECAPA-TDNN speaker encoder
  codec.cxx                      F32 speech-tokenizer decoder (RVQ, transformer, ConvNeXt, SnakeBeta)
  talker.cxx / linear.cxx        BF16 Qwen3 transformer/attention/RMSNorm/RoPE/SwiGLU/linear
  prefill.cxx                    prompt embedding assembly, predictor glue, codec embedding sum, sampling
  commands.cxx                   5 command stages: prefill, predictor, talker, decode, upload
  commands_06b.cxx               0.6B talker/predictor kernels and command stages (included by commands.cxx)
  q8.cxx / q4.cxx                8-bit and 4-bit projections of the opt-in presets
  commands_q4*.cxx               command stages of the 4-bit presets
  weights_q*.loom                checkpoint policies of the opt-in presets
  vector_math.loom               fused multiply-add for the C++ importer
  config.cxx / weights.loom      variant config defaults and checkpoint policy
program/service/speech/          ABI 2 prepare/control/voice programs
voice/custom/*.wav               one-sample stock-voice tags
voice/design/*.wav               one-sample VoiceDesign tags
voice/base/reference.wav         clean reference clip for the Base preset (model-generated fixture)
test/                            smoke, boundary, ASR-loop, bake-off, bench, oracle, unit (incl. q4_c16_p4)
docs/porting-notes.md            numerical contract, design notes, dated validation record
docs/reuse.md                    which existing Loom code was compared, and where each file would go in the library
bench/roofline.json              limits and measured times by kernel group, Strix Halo, preset custom
bench/decisions.jsonl            what was kept, what was rejected, and why
tools/                           checkpoint checks and the count behind bench/roofline.json
```

## Requirements

- **Loom tools:** `hrx-loom 0.3.1.dev0`, built from source from
  [ROCm/hrx-system](https://github.com/ROCm/hrx-system) commit `ca2bea57`
  (release `0.3.0` on PyPI is too old for this package; a published
  `hrx-loom >= 0.3.1` wheel can be used once released). This builds the wheel
  with the C++ importer enabled and installs it into `~/loom/.venv`:

  ```sh
  git clone https://github.com/ROCm/hrx-system
  cd hrx-system
  git checkout ca2bea57
  bazelisk build --config=loom-sdk --config=loom-importer-cxx --config=opt //loom/packaging/python:wheel
  python3 -m venv ~/loom/.venv
  ~/loom/.venv/bin/pip install 'bazel-bin/loom/packaging/python/hrx_loom-*.whl[hf]'
  ```

  The W7900 numbers below come from an older build, `stellarmuppet/hrx-system`
  `main` @ `ad1e21cf40`.
- **Weights:** the checkpoints above, at their pinned revisions, and
  `tokenizer.json`. `loom-fetch` downloads them (see [Serving](#serving)). To
  serve from this folder instead, with `--model=model.json`, put
  `model.safetensors` and `speech_tokenizer.safetensors` (in the checkpoint:
  `speech_tokenizer/model.safetensors`) into `parameter/` for the 1.7B presets, into
  `parameter_06b/` for `custom-0.6b` or into `parameter_06b_base/` for
  `base-0.6b`, and `tokenizer.json` next to `model.json`. The three 1.7B
  checkpoints share one folder, so it must hold the one of the chosen preset.
  Git ignores these paths. Never commit weights.
- **Device:** a gfx11 GPU or an x86-64 CPU (`--device=task`,
  `--pool_backing=fixed`). `x86:scalar` currently hits the same
  `LOWERING/034` math-policy compiler gap accepted for Qwen3-ASR.

## Serving

First put the programs, the weights (4.5 GB for `custom`), the tokenizer and
the voices of one preset into a folder of their own:

```sh
export LOOM_BIN_DIR=~/loom/.venv/bin
"$LOOM_BIN_DIR/loom-fetch" model.json --preset=custom --output=./installed
```

`model.json.lock` (schema v2, scope `assets`, 6 origins, 25 files) pins every
checkpoint and asset digest across all 13 presets. If you have the checkpoint
already, add
`--origin=checkpoint_custom=/path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice`. The
folder holds a copy of `program/`, so fetch again after you change a kernel.

Then start one server:

```sh
# GPU: amdgpu://0 is the first one
"$LOOM_BIN_DIR/loom-serve" --device=amdgpu://0 --pool_backing=elastic \
  --memory_bytes=10gib --workers=8 --model=installed/model.json \
  --preset=custom --listen=127.0.0.1:18080

# CPU: correct, but far slower than real time
"$LOOM_BIN_DIR/loom-serve" --device=task --pool_backing=fixed --workers=8 \
  --model=installed/model.json --preset=custom --listen=127.0.0.1:18080
```

`"event":"ready"` only says that the server listens. The model is ready when
this prints 200. Before that, a request gets an error 503, and
`http://127.0.0.1:18080/v1/status` says how far it is or what went wrong:

```sh
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18080/health
```

For another preset, name it in both commands and give it its own folder, for
example `--preset=custom-0.6b --output=./installed-06b`. For 0.6B,
`--memory_bytes=6gib` is enough.

Synthesize (24 kHz mono PCM16):

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-TTS-12Hz-1.7B","input":"Oh, absolutely. Because that plan has never gone wrong before.","voice":"ryan","instructions":"Dry and sarcastic.","seed":18446744073709551615,"response_format":"pcm"}' \
  --output reply.pcm
```

Upload a Base reference voice (the same path the card uses on load):

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/voices \
  -F model=Qwen/Qwen3-TTS-12Hz-1.7B -F id=friend \
  -F 'file=@voice/base/reference.wav;type=audio/wav'
curl --fail-with-body http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-TTS-12Hz-1.7B","input":"Nice try.","voice":"friend","response_format":"pcm"}' \
  --output clone.pcm
```

Followed in a fresh clone on Strix Halo on 1 January 2027, with the preset
`custom`: installing the SDK, `loom-fetch` with `--origin`, the GPU server, the
first request, and on the GPU the unit cases and the kernel benchmark below. The
CPU server started and spoke, but its request was stopped after about 12 minutes,
before the end. Not followed: downloading the weights, the voice upload, the other
presets and the other tests.

### Recommended companion voice settings (provisional)

Pending the human V4 blind listening rating, the ASR/intelligibility and
listening-packet defaults are:

- **Dry, sarcastic banter:** preset `custom` (CustomVoice), voice `ryan`,
  `instructions: "Dry and sarcastic."`, `seed: 0` (deterministic;
  `18446744073709551615` selects greedy test mode).
- **Warmer/teasing banter:** preset `custom`, voice `serena`,
  `instructions: "Playful, teasing and a little smug."`.
- **Fresh non-stock timbre:** preset `voicedesign`, voice `design`,
  `instructions: "A dry, deadpan, sarcastic middle-aged man with a low voice."`
  (or a warm female description; instructions are required for VoiceDesign).
- **Base clone:** preset `base`, card voice `reference` or an uploaded voice
  registered via `POST /v1/audio/voices` (x-vector only, no reference text).

The blind listening packet (35 clips: all 9 CustomVoice timbres, voice-design
descriptions, Base clone, Pocket TTS baseline) is not in this repository.
`test/bakeoff_tts.py` makes one, with a template for the ratings.

## Tests and validation

The quick tests need no GPU, no SDK and no weights:

```sh
python3 -m unittest discover -s test -p 'test_*.py'
```

The others need the Loom tools, those from `smoke_tts.py` on also a running
server:

```sh
python3 test/run_compile_reports.py --loom-bin-dir="$LOOM_BIN_DIR"
python3 test/run_loom_unit.py --loom-bin-dir="$LOOM_BIN_DIR" --device=task
python3 test/run_loom_unit.py --loom-bin-dir="$LOOM_BIN_DIR" --device=amdgpu://0
python3 test/run_loom_bench.py --loom-bin-dir="$LOOM_BIN_DIR" \
  --device=amdgpu://0 --measure=dispatch_complete --batch-size=32 \
  --max-batches=50 --output=scratch/bench_kernels.json

python3 test/smoke_tts.py --url http://127.0.0.1:18080 --preset custom
python3 test/tts_boundary.py --url http://127.0.0.1:18080 --preset custom --long
python3 test/run_asr_loop.py --manifest test/tts_cases.json \
  --custom-url http://127.0.0.1:18080 \
  --voicedesign-url http://127.0.0.1:18082 \
  --base-url http://127.0.0.1:18083 \
  --asr-url http://127.0.0.1:18084 --tag gpu
python3 test/bench_tts.py --url http://127.0.0.1:18080 \
  --warm-repeats 5 --json-out bench_gpu.json
python3 test/bakeoff_tts.py --custom-url ... --voicedesign-url ... \
  --base-url ... --pocket-url ... --out scratch/bakeoff
```

None of these commands turns on a sanitizer. The access check
(`loom-test --sanitizer=access`) needs a GPU, and it should be one without a
display: on Strix Halo we suspect a sanitizer run behind two GPU resets.

V1 reference-oracle scripts: `test/oracle_v1.py` (development-only upstream
oracle environment) plus the per-stage measurements recorded in
[`docs/porting-notes.md`](docs/porting-notes.md).

## Benchmarks

These are informal client-side sanity numbers for the **1.7B CustomVoice
(`custom`) preset** from the development workstation **as-is** — the headless
compute AMD Radeon Pro W7900 (`amdgpu://1`) running under a self-imposed
**204 W board power cap** (intentional, for stability under sustained load).
They are scoped to that specific hardware/preset and are not a claim about
`custom-0.6b`, an uncapped card, or a different host.

### Test workstation

- **CPU:** AMD Ryzen Threadripper 3970X (32 cores / 64 threads, single socket)
- **Motherboard:** Gigabyte TRX40 AORUS MASTER (BIOS F7, 2022-09-07)
- **RAM:** 128 GiB DDR4 (8 × 16 GiB dual-rank DIMMs, 2133 MT/s)
- **GPUs:** 2 × AMD Radeon Pro W7900, 48 GB GDDR6 each; `0000:4c:00.0`
  (`amdgpu://1`) is the headless compute card, `0000:23:00.0` is the display
  card
- **OS:** Fedora Linux 45 (KDE Plasma), kernel `7.3.9-300.fc45.x86_64`
- **GPU runtime config:** 204 W board-power cap per card, runtime PM disabled;
  weights served from the verified local checkpoint copy
- **Toolchain:** `stellarmuppet/hrx-system` `main` @ `ad1e21cf40`; package commit
  `7e5977c` (post optimization pass 3); native BF16 talker/predictor and
  native F32 speech-tokenizer decoder (no quantization)

### Serving latency and RTF

Measured with `test/bench_tts.py --preset custom --warm-repeats 5 --cold`
(short/medium) and `--cases long --warm-repeats 1 --cold` (long), with the
server running

```sh
loom-serve --device=amdgpu://1 --pool_backing=elastic --memory_bytes=10gib \
  --workers=8 --model=model.json --preset=custom --listen=127.0.0.1:18080
```

at concurrency 1. `cold` is the first request on a fresh model (includes
weight activation); `warm` is measured over 5 repeats on short/medium (1
repeat on long). TTFA is client wall time from request start to the first
audio chunk (8 tokenizer frames = 0.64 s of audio in this historical W7900
baseline and upstream `model.h`, vs `kDecodeFirstFrames = 2` / 0.16 s on `main`
since `ded6450` — so TTFA is not directly comparable across `8` vs `2`); subsequent chunks are 16
frames = 1.28 s. RTF = total wall time / output audio duration. Inputs are the
fixed lines in `test/bench_tts.py` (short: 11-word dry sarcastic quip, Ryan;
medium: 21-word playful banter, Serena; long: 42-word dry conversational
reply, Ryan; seed 0). The long-run steady chunk interval is ~0.65–0.69 s per
1.28 s chunk (final partial chunk 0.51 s).

| Case | Audio | Cold TTFA | Warm TTFA p50 / p95 | Cold total | Warm total p50 | Warm RTF p50 | Baseline RTF p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 5.28 s | 279.0 ms | 288.7 / 289.5 ms | 2.75 s | 2.77 s | **0.525** | 1.383 |
| medium | 8.08 s | 291.1 ms | 290.9 / 292.1 ms | 4.28 s | 4.28 s | **0.529** | 1.789 |
| long | 21.92 s | 294.7 ms | 298.5 / 298.5 ms | 12.07 s | 12.07 s | **0.551** | 2.388 |

TTFA meets the hub's ≤500 ms p50 / ≤900 ms p95 budget on all three inputs.
The optimization passes (compact streaming decoder context, codec/talker
fusions, and tiled F32 conv/linear kernels) improved RTF from
1.383/1.789/2.388 to 0.525/0.529/0.551 while keeping bit-exact PCM (28/28 V3
WAVs) and reducing TTFA by ~70–74 ms from the pass-2 state. Pooled primary
parameters reserve/commit `4,289,605,632` B (~4.0 GiB) for the 1.7B
CustomVoice card; the decoder's three compact scratch banks are ~57.5 MB
total.

### Strix Halo (`gfx1151`) `custom-0.6b` optimization results

These numbers are from before commit `c8ba863` of 30 December 2026. Later changes, among them the first block of 2 frames (`ded6450`), are not in them.

Measured on an AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs,
~228 GB/s LPDDR5X unified memory) running `loom-serve --device=amdgpu://0?completion_spin_ns=2000000 --pool_backing=elastic --memory_bytes=4800000000 --workers=8 --model=model.json --preset=custom-0.6b` with `test/bench_tts.py --preset custom-0.6b --cases short,medium --warm-repeats 3` (concurrency 1, native BF16 talker/predictor and native F32 speech-tokenizer decoder; unoptimized `custom-0.6b` baseline):

| Case | Metric | Baseline | Pass 1 | Pass 2 | Pass 3 | Pass 4 | Total gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `short` | TTFA p50 | 523.4 ms | 330.4 ms | 239.4 ms | 194.3 ms | **110.5–122.9 ms** | **-76.5% to -78.9%** |
| `short` | RTF p50 | 0.943–0.959 | 0.586 | 0.395 | 0.288 | **0.303** (best 0.291) | **3.2× faster (3.30× RT)** |
| `medium` | TTFA p50 | 492.8 ms | 332.7 ms | 231.1 ms | 197.6 ms | **110.6 ms** (best 108.8) | **-77.6% (4.46× faster)** |
| `medium` | RTF p50 | 0.967 | 0.548 | 0.391 | 0.290 | **0.293** (best 0.291) | **3.3× faster (3.41× RT)** |

Normalized HAL GPU dispatch time (`--device_profiling_mode=dispatch-events --print_device_statistics`, `short` + `medium`) dropped from **939.4 ms/s_audio** (baseline) to **287.2 ms/s_audio** (**-69.4%**, **3.27× GPU speedup**):

- **Pass 1:** Register-resident 256-thread (8-wave) top-K sampler with an `O(frame)` LDS repetition-penalty table (13.5× faster, bit-exact token IDs) + load-time `[Cin, Cout, K] -> [K, Cout, Cin]` F32 weight packing and 4-wave `64x32x16` (`4x4` FMA) phase-decomposed transposed convolutions (102.2× faster, 96.85–98.12 dB SNR vs baseline golden PCM).
- **Pass 2:** Dedicated lean `M=1` wave32 BF16 decode GEMVs (0 LDS, 0 spills, 100% occupancy) with per-wave K-step channel staggering (resolving 4,096 B power-of-2 channel/MALL bank conflicts: `po_decode` 62.6 → 21.6 µs / 193 GB/s, `pdown_decode` 58.6 → 29.0 µs / 212 GB/s), fused `QKV` and non-interleaved `GateUp+SwiGLU` decode kernels, vectorized K-staggered `BFloat8` small-M (`2 <= tokens < 16`) GEMV, and `lds_wg_barrier()` in WMMA publish.
- **Pass 3:** Load-time `[Cout, Cin, 7] -> [7, Cout, Cin]` F32 packing for all 13 decoder `conv7` weights + 4-wave `64x32x16` dilated `conv7` + hoisted SnakeBeta (constant 6.4 KB LDS across `d=1/3/9`, 100% occupancy), 4-wave `64x32x16` pointwise `conv1 + resadd [+ SnakeBeta]`, and 4-wave coalesced LDS-staged `tts_codec_readout` (`98.7 µs/call`, 33.9× faster). Overall Bucket 2 vocoder conv time dropped 8.34× (1,953 → 234 ms across 15 chunks).
- **Pass 4:** Reduced `kDecodeFirstFrames` from `8` → `4` (`main` has `2` since `ded6450`) (0.32 s first audio block, keeping 16-frame steady-state chunks and exact `kDecodeCompactContext = 10` causal history), cutting TTFA to **~110 ms** with **bit-exact** (`0` sample diffs, `inf dB` SNR) waveform continuity across the chunk-1/chunk-2 seam (`sample 7680`) and zero RTF regression.

**Memory, startup, and portability notes:**
- Load-time packing (`program/model/weights.loom`) transforms 19 F32 speech-tokenizer conv tensors in **11.1 ms** once at startup with exact byte-length `@require` checks and **zero extra resident VRAM** (`2,267,832,320` B committed for `custom-0.6b`).
- Verification: 22/22 Loom unit tests pass on both `amdgpu:gfx11-generic` (`--sanitizer=access`) and `x86:avx2` (`task`) plus 4/4 `test/test_weights_policy.py` checks; `smoke_tts.py` and `tts_boundary.py` pass for `custom-0.6b`; local CTC ASR round-trip check produces 0.0% WER on both greedy and seeded (`seed=42`) `short` clips (Pass 3 vs Pass 2 PCM: max 1 LSB diff, 92.6–96.1 dB SNR).
- Compile matrix (`test/run_compile_reports.py`, pre-`c8ba863` `custom-0.6b` tree): **898/898** clean reports with zero warnings/errors across `amdgpu:gfx11-generic`, `amdgpu:gfx12-generic`, `amdgpu:gfx942`, `amdgpu:gfx90a`, and `x86:avx2` (`gfx12-generic`, `gfx942`, and `gfx90a` are compile-verified only; runtime latency/RTF numbers above are specific to `gfx1151`).

### Strix Halo (`gfx1151`) `custom` (1.7B, BF16)

**One frame, 80 ms of audio, takes about 28.5 ms.** The first audio comes after 116 to 139 ms.

| Case | Time per frame (ms) | First audio (ms) | RTF |
| --- | ---: | ---: | ---: |
| `short` | 28.3 | 117 | 0.364 |
| `medium` | 28.2 | 118 | 0.361 |
| `long` | 28.4 | 135 | 0.359 |

Median of three runs with seed 0, one request at a time, measured on 1 January 2027 (UTC) with the program of `969efbf` and `hrx-loom 0.3.1.dev0` on the machine above. The version before it, `d0efcfc`, ran in turn. The memory pool peaked at 4.62 GiB. In a second session about 25 minutes later the same program was about 1 % slower: 28.4 to 28.8 ms per frame, and 116 to 139 ms to the first audio. So only runs that take turns can be compared.

Seven changes led here (five pre-R1 plus Round 1 `var_a` and Round 3). Each was timed against the version before it, and each left the PCM of the tested texts unchanged (7 texts for pre-R1; `short`/`medium`/`long` × 3 pairs for R1/R3):

| Change | Measured | Before → after (ms) | Change (interval / `n=3` range) |
| --- | --- | ---: | ---: |
| One-token attention loads eight KV rows at once | Time per frame | 31.81 → 31.40 | -1.37 % (-1.73 to -1.01, 95 % CI) |
| Sampler finds the top 50 scores by counting | Time per frame | 30.91 → 30.50 | -1.34 % (-1.79 to -0.90, 95 % CI) |
| Four one-token projections read one weight row per wave (`849f876`) | Time per frame | 30.94 → 29.41 | -4.8 % (-5.8 to -3.8, 95 % CI) |
| Prefill products with more than 32 tokens read their weights through workgroup memory (`8024d1f`) | First audio of `long` | 180.5 → 138.0 | All three texts: -10.8 % (-12.5 to -9.1, 95 % CI) |
| The codec's late layers skip context rows whose output is thrown away (`969efbf`) | Time per frame | 28.99 → 28.38 | -2.15 % (-2.43 to -1.88, 95 % CI) |
| Prefill products from 65 tokens on use L2/MALL weight-sharing wave order (`var_a`, R1) | First audio of `long` (84 tok) | 133.9 → 122.0 | -7.53 % median (`n=3` `[min, max]`: -8.84 to -4.13; Student-`t` 95 % CI: -12.87 to -0.80 %) |
| Round 3: streamed K=64 + single-pass M=96 prefill + 16-WG inline-CW 1-expf attention (default, **bundled**) | First audio (`short` / `medium` / `long`) | 111.7→110.0 / 115.0→112.2 / 123.3→119.1 | -1.67 % / -2.39 % / -2.56 % medians (`long` Student-`t` 95 % CI: **-8.92 to +1.83 %, crosses 0 %**), 3 pairs vs `var_a` |

**Prefill & attention promotions (Strix Halo `gfx1151`, 3 interleaved `A-B-B-A` pairs, `pcm_bit_exact=true` across all 3 shapes and pairs, `42/42` GPU unit, `4/4` smoke):** Round 3 is promoted as default (`QWEN_TTS_PREFILL_VARIANT=2` in `program/model/linear.cxx`, `QWEN_TTS_ATTN_VARIANT=1` in `program/model/talker.cxx`). **Caveat:** Round 3 bundles `PREFILL_VARIANT=2` and `ATTN_VARIANT=1` (not yet isolated), and `n=3` `[min, max]` ranges below have only **75 % exact median coverage** (not 95 % CIs); true Student-`t` (`df=2, t=4.3027`) 95 % CIs computed from `long_ttfa_ms_pairs` in [`bench/perf_log.jsonl`](bench/perf_log.jsonl) are shown in the rightmost column. Clean rollback wrappers remain available for R1 `var_a` (`program/model/commands_r1_baseline.cxx`: `PREFILL_VARIANT=1`, `ATTN_VARIANT=0`) and pre-R1 (`program/model/commands_prefill_base.cxx`: `PREFILL_VARIANT=0`, `ATTN_VARIANT=0`).

| Variant | `long` (84 tok) TTFA Δ% (`n=3` `[min, max]`) | `long` Student-`t` 95 % CI (`df=2`) | `short` (34 tok) TTFA Δ% (`[min, max]`) | `medium` (48 tok) TTFA Δ% (`[min, max]`) | `long` `frame_ms` Δ% | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `var_a` (L2 wave order, `>= 65` tok, vs pre-R1) | **-7.53 %** (-8.84 to -4.13) | [-12.87 %, -0.80 %] | +0.13 % (-1.31 to +2.62) | +2.88 % (+1.86 to +3.09) | -0.09 % | Promoted in R1 (rollback `commands_r1_baseline.cxx`) |
| `var_b` (single-pass low-VGPR `65..128` tok) | -4.85 % (-6.01 to -3.89) | [-7.56 %, -2.28 %] | +2.27 % (-1.59 to +2.83) | +0.73 % (+0.46 to +1.87) | +0.52 % | Dropped (beaten by `var_a`) |
| Round 2 unified ternary (`tokens > 64` in one body) | -1.66 % (-6.15 to +1.63) | [-11.77 %, +7.64 %] | +4.97 % (+3.33 to +6.13) | +3.45 % (+3.06 to +5.68) | -0.22 % | Rejected (slower on all 3 shapes vs `var_a`) |
| **Round 3 (`stream K=64` + `M=96` + `16-WG` CW/1-expf attn, vs `var_a`)** | **-2.56 %** (-6.02 to -2.04) | **[-8.92 %, +1.83 %]** *(crosses 0 %)* | **-1.67 %** (-5.58 to -1.10) | **-2.39 %** (-5.23 to -0.48) | +0.36 % | **Promoted default (pending isolated `n>=6` re-run)** |

Although `medium` (48 tokens) never executes the `tokens >= 65` branch, duplicating `wmma_linear_wide` into `wmma_linear_wide_l2order` inside the same HSA kernel grew compiled code size by ~32–33 % (`gate` `7,472 → 9,912 B`, `down` `8,916 → 11,768 B`) and SGPRs (`58 → 64`, `60 → 68`), matching prior trial `t12`'s `medium +2.4 %` regression. Round 2 tested deduplicating both bodies into a single `wmma_linear_wide` using a runtime ternary `(tokens > 64)` inside the hot `task` loop (`42/42` CPU and GPU unit, `3/3` smokes, `pcm_bit_exact=true`). Although that cut compiled code size `-22.7 %` to `-23.2 %` vs 2-body `var_a`, SGPRs rose relative to `v0` and all three shapes regressed versus 2-body `var_a`, so Round 2 was rejected unmerged. Round 3 replaced both `wmma_linear_wide` bodies with pipelined K=64 streaming (`33..64`, `>96` tokens) and overlapped single-pass M=96 (`65..96` tokens), cutting prefill VGPRs `216 (tier 4) → 144 (tier 7, +75 % occ)`, SGPRs `60–68 → 44–54`, and `wait_max` `34–36 → 16` (`0` spills), and updated `qwen_tts_dec_qkv_rope_attn_decode` to `16 WGs × 128 threads`, inline exact-split Cody-Waite `sincos` (`4 → 0` `s_swappc_b64` calls), single-`expf` uniform online softmax, and a zero-clamp `base_pos <= 16` predictor fast path (`VGPR 62 → 49`, `SGPR 56 → 30`, `LDS 5,184 → 2,848 B`, `code 19,424 → 15,708 B`, `wait_max 16 → 9`, `0` spills). All three TTFA medians moved down vs `var_a` (`long` `123.260 → 119.067 ms` median, `-2.563 %` median-of-pair-deltas / `-3.402 %` delta-of-medians / `-3.543 %` mean-of-pair-deltas; combined R1+R3 medians `135.2 → 119.1 ms`), though the true Student-`t` 95 % CI for `long` TTFA at `n=3` is `[-8.919 %, +1.834 %]` (crossing `0 %`); steady `frame_ms` was neutral (`short +0.165 %`, `medium -0.736 %`, `long +0.361 %`, all `[min, max]` ranges spanning `0 %`). A standalone `loom-benchmark` snapshot run captured a `22,116 B` `.irpf` bundle for `lin_down_768` (`2.805 ms` mean over 320 dispatches) without decoded `profile_replay`/`dropped` rows in JSON; Round 4 will isolate `attn_decode` vs `linear.cxx`, rerun `n >= 6` interleaved pairs for true Student-`t` CIs, switch to `--output-format=jsonl --profile-final-batch=true` for verified `0`-drop HAL profiling, and revisit fused BF16 `gate+up+SwiGLU`/`qkv` in a separate library (under the `65,535` importer ID limit). See [`bench/perf_log.jsonl`](bench/perf_log.jsonl) and [`bench/decisions.jsonl`](bench/decisions.jsonl).

**Where the time goes (`969efbf` profile baseline).** The limit is the time that the weights need to come from memory, or that the arithmetic needs if that is longer. Measured with the text `long` (before R1/R3; latest R3 `long` TTFA median is `119.1 ms`, with a decoded R3 HAL profile scheduled in Round 4):

| Part | Measured (ms) | Limit (ms) |
| --- | ---: | ---: |
| **One frame** | **28.4** | **24.3** |
| Talker, projections | 13.1 | 12.4 |
| Code predictor, projections | 11.7 | 10.9 |
| Codec | 1.7 | 0.9 |
| Attention of talker and predictor | 1.3 | 0.1 |
| Sampler, norms, sums and copies | 0.4 | under 0.1 |
| Outside the kernels | 0.2 | not known |
| **First audio**, block of 2 frames (`969efbf` profile) | **135.2** | **61.1** |
| Prefill of the 84 tokens | 72.7 | 12.5 |
| Talker and predictor, 2 frames | 52.9 | 46.7 |
| Codec call, waits and host | 9.6 | 1.9 |

So a frame takes 17 % longer than its limit, and the prefill has the most left to gain. Every kernel group with its bytes and operations is in [`bench/roofline.json`](bench/roofline.json), and what was tried is in [`bench/decisions.jsonl`](bench/decisions.jsonl). The start of a launch is in no limit, and the codec's limit rests on a rate that the GPU may exceed.

**Measurement caveats:** The five pre-R1 changes were each timed only against the version immediately before them (never as a single combined A/B from `8f12c42` to `969efbf`), whereas R1 `var_a` and R3 were timed in 3 interleaved `A-B-B-A` pairs on `short`/`medium`/`long`. The prefill gain of `8024d1f` comes from `long` alone (`short` and `medium` moved by -1.6 % each, which three pairs do not resolve), and `frame_ms` stayed neutral. Between the first two changes, a fix of the BF16 prefill changed the audio of some prompts with more than 32 tokens; the sampler was timed against that fixed version. Note that upstream `model.h` and the historical W7900 table above use `kDecodeFirstFrames = 8` (640 ms) vs `2` (160 ms) here since `ded6450`, so TTFA numbers are not directly comparable across `8` vs `2`. Other presets were not timed with these changes, tests compare samples (no listening test recorded).

### CPU reference

CPU serving uses
`loom-serve --device=task --pool_backing=fixed --workers=8 --model=model.json
--preset=custom`; it is correctness/reference-oriented, not real-time, and
keeps the portable scalar fallback for the tiled kernels (the tiled wave32
path is gated on `lanes == 32`). Bit-exact CPU spot checks after pass 3:
`quip_08` 59.27 s for 3.92 s audio (**RTF 15.12**) and `zh_02` 55.07 s for
3.52 s audio (**RTF 15.65**); the pre-optimization V3 CPU subset was RTF
20.13–26.44. CPU compile/unit tests pass (`x86:avx2`); `x86:scalar` is
blocked by the accepted `LOWERING/034` target math-policy gap.

### Isolated kernel benchmarks (historical W7900 baseline @ `7e5977c`)

Idle-GPU `dispatch_complete` numbers from `test/run_loom_bench.py
--measure=dispatch_complete --batch-size=32 --max-batches=50` (median of the
per-operation host completion time; 16/16 correctness checks passed, 0 spills,
0 warnings; `scratch/bench_kernels_opt3_e.json`):

| Kernel | Workload | p50 | p90 | VGPR / SGPR | Code | Occupancy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen_tts_dec_rmsnorm` | 768 tokens × 2048 | 8.0 µs | 10.5 µs | 39 / 28 | 1904 B | 100% |
| `qwen_tts_lin_q` | 768 × 2048→2048 | 373.3 µs | 377.0 µs | 72 / 34 | 5112 B | 75% |
| `qwen_tts_lin_gate` | 768 × 2048→6144 | 834.8 µs | 843.1 µs | 72 / 36 | 5180 B | 75% |
| `qwen_tts_lin_down` | 768 × 6144→2048 residual | 1140.2 µs | 1162.9 µs | 72 / 38 | 6628 B | 75% |
| `qwen_tts_lin_codec_head` | 1 × 2048→3072 | 8.6 µs | 9.9 µs | 72 / 36 | 5180 B | 75% |
| `tts_codec_q` | 88 × 512→1024 F32 tiled4 | 27.7 µs | 28.5 µs | 40 / 26 | 1112 B | 100% |
| `tts_codec_swiglu` | 88 × 1024 F32 | 2.3 µs | 2.4 µs | 10 / 16 | 256 B | 100% |
| `tts_codec_layernorm` | 104 × 1024 F32 (compact 26×4) | 14.6 µs | 14.7 µs | 9 / 16 | 476 B | 100% |
| `tts_codec_in_proj` | 88 × 1024→512 F32 tiled4 | 26.3 µs | 27.4 µs | 40 / 28 | 1092 B | 100% |
| `tts_codec_b1_r_d1_c1_snake` | 832 × 768 conv7+Snake F32 tiled | 3293.7 µs | 3314.0 µs | 20 / 38 | 2312 B | 43% |
| `tts_codec_b1_r_c2_add` | 832 × 768 conv1+resadd F32 tiled | 984.5 µs | 992.3 µs | 20 / 28 | 1232 B | 68% |
| `tts_codec_b2_r_d1_c1_snake` | 4160 × 384 conv7+Snake F32 tiled | 3610.2 µs | 3619.7 µs | 20 / 38 | 2312 B | 43% |
| `qwen_tts_lin_talker_gateup` | 1 × 2048→2×6144 BF16 fused | 27.2 µs | 28.6 µs | 27 / 24 | 1124 B | 100% |
| `tts_codec_cn_pw1` | 104 × 1024→4096 F32 tiled4 | 320.2 µs | 352.2 µs | 44 / 28 | 2008 B | 100% |
| `tts_codec_cn_pw2_add` | 104 × 4096→1024 add F32 tiled4 | 259.8 µs | 285.4 µs | 40 / 32 | 1300 B | 100% |
| `tts_codec_b4_r_c2_add` | 49920 × 96 conv1+resadd F32 tiled | 964.1 µs | 982.0 µs | 20 / 28 | 1184 B | 68% |

These are single-dispatch microbenchmarks, not serving numbers. Weights and
input tiles are cache-resident in the repeated-dispatch benchmark, whereas
serving reads per-layer weights from HBM. The tiled F32 kernels gave 2.8–7.7×
isolated speedups over the scalar versions while preserving exact PCM; Conv7
occupancy is LDS-limited at 43% (4.4 KB LDS/workgroup), leaving optional
second-pass tile/register-blocking headroom. Talker/predictor projections
remain launch-light in isolation.

**Caveats:** the serving set is three fixed lines at seed 0, not a broad
corpus; cold numbers are a single fresh-model request; long uses one warm
repeat. TTFA measures time to the first audio block (0.64 s / 8 frames in the
historical W7900 baseline table above; 0.32 s / 4 frames after Pass 4; 0.16 s /
2 frames on `main` since `ded6450`), not full synthesis time. The F32 decoder preserves native checkpoint precision and bit-exact
output relative to the pre-optimization port (76.01 dB SNR against the native
F32 reference oracle in V1); no quantization is used. V3 ASR loop-back and V4
human listening are separate from these performance numbers; the 35-clip
blind bake-off packet is not in this repository. The W7900 tables above
cover the 1.7B CustomVoice (`custom`) preset on the specific W7900 host and
204 W GPU cap listed above, and no Vulkan path is claimed for this package. Expect
different absolute latencies on other hardware, and CPU timings use the
portable scalar fallback.

### Upstream SDK compatibility

Commit `c8ba863` of 30 December 2026 reconciled `main` (`vector_math.loom` upstream-SDK build compatibility, `docs/reuse.md`, and `pcm_sha256` tracking in `test/bench_tts.py`) with `custom-0.6b` and Strix Halo Passes 1–8 (`perf/pass5-qwen3-tts`, now the tag `archive/perf/pass5-qwen3-tts`):

- **Fused multiply-add:** All 259 vector FMA calls use `vector_fmaf(...)` backed by `program/model/vector_math.loom` (`@qwen_tts_fmaf4` / `@qwen_tts_fmaf8`), so upstream `hrx-loom 0.3.1.dev0` (`ca2bea57`) compiles the full package directly.
- **Unified verification (Strix Halo, `hrx-loom 0.3.1.dev0`, commit `c8ba863`):** `25/25` Loom unit tests pass on both `x86:avx2` (`task`) and `amdgpu:gfx11-generic` (`amdgpu://0`); `1,203/1,203` compile reports pass across 6 targets (`x86:avx512`, `x86:avx2`, `amdgpu:gfx11-generic`, `amdgpu:gfx12-generic`, `amdgpu:gfx942`, and `amdgpu:gfx90a`, including `m0`/`m1` control roots and 19 command links).
- **`main` on 1 January 2027 (commit `d8a6ccf`):** same SDK: 41 of 41 unit cases pass on both the CPU (`x86:avx2`) and the GPU (`amdgpu:gfx11-generic`, `amdgpu://0`), including `test/loom/test_q4_c16_p4.cxx` / `q4_c16_p4_test.loom` and `q4_test.loom`; 734 of 734 compile and lint reports pass across 2 targets (`x86:avx2` and `amdgpu:gfx11-generic`, covering all 4 `commands*.cxx` variants, `speech_prepare_v2` for `weight_quant=0..4`, and `loom-lint` on all 5 `weights*.loom` policies). Offline `loom-fetch --no-lock --origin=...`, `loom-import-cxx`, and `loom-link` pass for `custom`, `base-q8`, `base-q4`, `base-q4-c16`, and `base-q4-c16-p4` (with `tokenizers.text.origin` referencing `@tokenizer/tokenizer.json`). Live `loom-serve` (`amdgpu://0?maximum_queue_count=1&completion_spin_ns=1000000`) after `969efbf`: `custom` passes `test/smoke_tts.py` (ryan 2.64 s, peak 17793; vivian-zh 2.08 s, peak 16249; bit-identical same-seed PCM); `base-q4` and `base-q4-c16` both produce healthy matching output in greedy mode (78720 frames / 3.28 s, peak 13899, mean 7.875 vs 7.878) and `seed=0` (61440 frames / 2.56 s, peak 15921); `base-q4-c16-p4` fails `test/smoke_tts.py` in greedy mode (`seed=18446744073709551615` hits 983040 frames / 40.96 s, peak 2, mean 0.297 — silent/EOS-missing loop) while `seed=0` produces 59520 frames / 2.48 s, peak 17892.
- **`model.json.lock` pinned and `base-q4-c16-p4` greedy loop root-caused (1 January 2027):** `model.json.lock` (schema v2, scope `assets`, 6 origins, 25 files) was generated with `loom-fetch --update-lock --all-variants --lock-scope assets` and verified with `--dry-run --offline` across all 13 presets. CPU static audit and a pure PyTorch CPU simulation on the real `Qwen3-TTS-12Hz-1.7B-Base` checkpoint (deterministic proxy speaker vector) confirmed `base-q4-c16-p4`'s greedy EOS-missing loop is inherent Q4_1-32 numerical sensitivity of the 5-layer Code Predictor (`mean_rmse=1.480` vs Q8-32's `0.108`), not a kernel or policy bug; `base-q4-c16` remains the recommended quantized Base preset. See `OVERVIEW.md` and `bench/decisions.jsonl`.

## Status and known limits

Validation evidence (V1–V5 for the 1.7B family on the W7900 dev workstation,
plus `custom-0.6b` port and compile checks) is recorded in
[`docs/porting-notes.md`](docs/porting-notes.md). 1.7B summary (W7900 dev
host, 204 W cap): V1 tokenizer exact,
codec 76.01 dB SNR, Base x-vector corr 0.999998; V2 compile 325/325 reports
PASS (159 kernel roots), isolated kernel bench 16/16, CPU+GPU unit/sanitizer
4/4, smoke+boundary all variants, materialized `loom-fetch` card serves; V3 GPU
28-case ASR loop-back clean WER 0.0, stressed 0.0106, Chinese CER 0.0,
numbers/names review set 0.2281 (before the BF16 prefill stored each prompt row
once; see `num_02` in the porting notes),
CPU subset 4/4 normalized transcript parity at WER 0.0; V4 35-clip blind packet
generated including Pocket TTS baseline; V5 GPU TTFA p50 289–299 ms, RTF
0.525/0.529/0.551 short/medium/long after optimization pass 3 (`sw-tts-nlt.2.3`
tiled F32 conv/linear kernels; pass-2 0.772/0.786/0.819; baseline
1.383/1.789/2.388; bit-exact PCM), CPU spot checks bit-exact (pass-1 RTF 15–16,
baseline 20–26). Known limits:

- **Base ICL / reference transcript:** speech ABI 2 voice upload supplies only
  audio; Base therefore runs `x_vector_only_mode` (speaker embedding only, no
  reference-text ICL track). The model card notes cloning quality is somewhat
  lower in this mode; transcript-conditioned ICL would require an upload
  transcript channel/ABI extension.
- **0.6B variants:** `Qwen3-TTS-12Hz-0.6B-CustomVoice` is implemented as
  variant/preset `custom-0.6b` (`tts.model_size=1`,
  `program/model/commands_06b.cxx`, `parameter_06b/`) and
  `Qwen3-TTS-12Hz-0.6B-Base` as `base-0.6b`. No validation of `base-0.6b` is
  recorded. The V1–V5
  oracle, full-corpus ASR loop-back, and W7900 benchmark tables above cover
  the 1.7B family; W7900 V5 and full-corpus V1/V3/V4 runs for `custom-0.6b`
  are not yet recorded (Strix Halo `custom-0.6b` `bench_tts.py`, smoke,
  boundary, and spot ASR checks are recorded above).
- **`x86:scalar`:** blocked by the accepted `LOWERING/034` target math-policy
  gap (same as Qwen3-ASR); `x86:avx2` is the CPU target.
- **Greedy oracle near-ties:** BF16 accumulation-order differences stay within
  documented tolerances; exact greedy token equality holds over the matching
  prefix and every divergence is recorded with logit margins in the porting
  notes.
- **Base upload audio preprocessing:** 24 kHz mono avoids resampling; other
  rates/channels are mixed and linearly resampled on the CPU upload path
  (0.085–20 s), which is an approximation relative to librosa's resampler.
- **Human bake-off (V4):** the packet and notes template are generated for
  lead/human listening; the porting agent does not self-certify voice quality.
  Pocket TTS remains the bring-up baseline until the human chooses.

## Generated with

The port, optimization passes, validation runs, benchmarks, and documentation
for this session were generated with **DeepSeek V4.1 Flash 1214**
(`deepseek/deepseek-v4.1-flash-1214`) through
[OpenRouter](https://openrouter.ai/). For the record, the OpenRouter dashboard
reports the token cost of this session as **$1.33**.

## Attribution and license

Model weights and reference code are distributed by the Qwen team under
Apache-2.0. Referenced Loom kernel patterns come from `loom-fun/loom-skills`
(MIT), `ROCm/hrx-loom-library` (MIT), and
`loom-fun/openbmb-MiniCPM-V-4.7-1B-F16-loom` (MIT). See [`NOTICE`](NOTICE),
[`docs/reuse.md`](docs/reuse.md), and [`LICENSE`](LICENSE).
