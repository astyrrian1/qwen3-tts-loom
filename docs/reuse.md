# Reuse record

Which existing Loom code does the same work as our kernels, and what came of each comparison. As of 2027-01-01, measured
on a Strix Halo (gfx1151).

- **Taken over:** its form is in our kernel, adapted to our weights and state. The line names the commit.
- **Does not fit:** format or shape rule it out. The line says which.
- **Slower:** timed, with the numbers.
- **Nothing to gain:** our kernel already reads its weights almost as fast as the memory delivers them.
- **Open:** not decided. The line says why.

Each candidate ran between two runs of our own kernel. So there are two numbers, its time per launch against the run
before and against the run after. A difference counts only if it is larger than the one between our own two runs.

| Short name | Source | Revision |
|---|---|---|
| Generator | [loom-skills](https://github.com/loom-fun/loom-skills), `skills/loom-port-llm/starter/`, MIT license | `115655e` |
| Qwen3-1.7B port | [loom-fun/ggml-org-Qwen3-1.7B-loom](https://huggingface.co/loom-fun/ggml-org-Qwen3-1.7B-loom) | `b6d050e1` |
| MiniCPM-V port | [loom-fun/openbmb-MiniCPM-V-4.7-1B-F16-loom](https://huggingface.co/loom-fun/openbmb-MiniCPM-V-4.7-1B-F16-loom) | `aa28b5a3` |
| Library | [hrx-loom-library](https://github.com/ROCm/hrx-loom-library), `motif/tensor/` | `fd76ddce` |
| Pocket TTS | Library, `model/kyutai/pocket-tts/program/` | `fd76ddce` |
| Kokoro | [kokoro-tts-loom](https://github.com/astyrrian1/kokoro-tts-loom) | `0a0f1e4` |
| Strix Halo kernels | This repository, merged in `c8ba863` | |

## Groups with more than 1 % of a frame

Shares from a profile of `5019ef5` with the 1.7B model, a preset voice and a text of 284 frames: 30.70 ms of GPU time
per frame of 80 ms.

What the changes gave in the whole model, three pairs of runs each, against the version before. In brackets the
interval, 99 % in the first row and 95 % in the second. Checked only with the preset `custom`. The two together were never
timed against `8f12c42`, the version before both.

| Change | Time per frame | First audio | Samples that differ |
|---|---|---|---|
| `849f876`, one wave per weight row: predictor `gate`/`up` and `q`/`k`/`v`, talker `o` and `down` | 30.94 to 29.41 ms, -4.8 % (-7.0 to -2.5) | No clear difference | 0 of 1,351,680 in seven texts |
| `8024d1f`, prefill products from 33 tokens on through workgroup memory | 29.20 to 29.27 ms, no clear difference | Long text 180.5 to 138.0 ms, -23.6 %. Medium and short -1.6 % each, which three pairs do not resolve. All three together -10.8 % (-12.5 to -9.1) | 0 of 1,351,680 in seven texts |

| Our kernels | ms per frame | Compared with | Result |
|---|---|---|---|
| Talker, one token: `gate`/`up`, `q`/`k`/`v` | 8.85 | Generator, `mv_rows.py`: one wave per weight row | **Nothing to gain.** In a profile of `849f876` they read 211 GB/s. At the 227 GB/s we measured as the limit they would take 0.62 ms less per frame. Launched alone, `gate`/`up` took -4.7 and -3.2 % and `q`/`k`/`v` -14.3 and -7.4 %, but our own runs differ by up to 4.7 and 9.4 % |
| Talker, one token: `o`, `down` | 4.61 | Same | **Taken over** in `1f9fb54`, in our order of additions, and each wave requests several blocks of its row at once. `o` -9.2 and -9.6 %, `down` -9.4 and -8.2 %. Same bits |
| Predictor, one token: `gate`/`up`, `q`/`k`/`v` | 7.68 | Same | **Taken over** in `d0396bf`, in our order of additions. `gate`/`up` -14.0 and -12.8 %, `q`/`k`/`v` -18.0 and -15.8 %. Same bits |
| Same | | MiniCPM-V port, `@g_mv_f16_k1024_r1` and `@g_mv_f16_k1024_swiglu_r1`: 32 columns at a time | **Slower** than the form above at `gate`/`up`, only -5.9 and -5.0 %. No difference from it at `q`/`k`/`v`, -19.4 and -15.2 % |
| Predictor, one token: `o`, `down` | 3.43 | Same | **Nothing to gain.** They read 214 GB/s. At the 227 GB/s we measured as the limit they would take 0.20 ms less per frame |
| Predictor's first step, two tokens | 0.91 | Forms of the ports for 1, 4, 8 and 16 tokens, *by name* | **Nothing to gain.** None is for two tokens, and at 227 GB/s our products would take 0.11 ms less per frame |
| Code heads and the predictor's input | 0.73 | Same as for one token | **Nothing to gain.** At 227 GB/s they would take 0.14 ms less per frame |
| All products above | | Library `linear.loom`, `linear_tiled.loom`, `linear_temporal.loom` | **Does not fit**, shape: tiles of at least 16 input rows |
| Attention, one token | 1.29 | Qwen3-1.7B port, three launches | Predictor: **slower**, +72.2 and +72.6 %. Talker: **open**. With 60 positions in the cache it is slower, +27.9 and +50.4 %. With 245 there is no difference, -1.1 and +1.7 %. With 600 it is -29.7 and -11.8 %, but our own runs differ by 23.6 %. Outputs not compared yet |
| Same | | Library `attention_shared.loom` | **Does not fit**, shape: 16 queries at a time over one complete input, no cache |
| Codec, plain and transposed convolutions | 1.91 | Strix Halo kernels, `codec.cxx` | **Taken over** in `c8ba863` |
| Same | | Library `convolution.loom` | **Does not fit**, shape: square kernels without dilation |
| Same | | Library `convolution_matrix.loom` | **Does not fit**, shape: 3 x 3 kernels |
| Same | | Pocket TTS, convolutions | **Does not fit**, format: BF16 weights, ours are F32 |
| Same | | Kokoro, `linear_conv.cxx` | **Does not fit**, format: channels first, ours has time first |
| Prefill, products from 16 tokens on | 0.39, 110 ms per request | Library `linear_tiled.loom`; MiniCPM-V port, `@g_gemm_f16_store` | **Taken over** in `8024d1f` for 33 tokens or more, in our order of additions: 16 x 64 weights at a time go through workgroup memory. Launched alone with 39 and 103 tokens: `gate`/`up` -28 to -50 %, `down` -67 to -81 %, `q`, `k`, `v` and `o` -30 to -46 %. With fewer tokens it is **slower**, at `gate`/`up` +4 to +6 % with 23 and +10 to +12 % with 16, so our old form stays there. Same bits. **In the model only `gate` and `up` gained:** in the long text, 84 tokens, they take 37.9 instead of 80.4 ms per request. `down` takes 12.5 instead of 12.4 ms, `q`, `k`, `v` and `o` together 18.6 instead of 16.9. That is one profile before and one after. Why the launches alone promise more is not known |
| Same, from 33 tokens on | | Generator, `gen_gemm.py`: the waves of a workgroup share a tile of weights in workgroup memory | **Slower** in every shape. Built after its design with four waves, 64 rows and up to 128 tokens, in our order of additions. Launched alone with 84 tokens: `gate` +56.4 %, `down` +75.3 %, `q` +40.1 %, `o` +32.9 %, `k` and `v` +19.5 %. One comparison, our kernel first. Same bits |

## Groups with less than 1 % of a frame

Not compared further. Together they take 0.89 ms per frame, the largest group is the codec's transformer with 0.28 ms.
The others are the samplers and their random numbers, norms, rotary positions, SwiGLU on its own, embeddings, the codec's
pointwise and per-channel convolutions, the attention of the prefill and the packing of weights at load time.

## Speaker encoder and service

| Our code | Compared with | Result |
|---|---|---|
| `tts_base_*`: spectrogram and speaker vector of the Base model | Nothing found | Runs only for a cloned voice |
| `program/service/speech/` | Pocket TTS `prepare.loom`, `control.loom`, `voice.loom` | Same interface: all seven `speech_*_v2` functions have the same arguments and results. The code behind them is ours |

## File mapping

Target: `model/Qwen/Qwen3-TTS-12Hz/` in the library, one folder for all five checkpoints. Not tried with the library's
own build or checks.

| Here | There |
|---|---|
| `model.json`, `README.md`, `LICENSE`, `NOTICE` | Same names at the model root |
| Missing here | `model.json.lock`, and `OVERVIEW.md` from the first half of `docs/porting-notes.md` |
| `program/model/commands*.cxx`, `config.cxx`, `model.h`, `weights*.loom` | `program/`: command stages, settings and checkpoint policies |
| `program/model/linear.cxx`, `talker.cxx`, `prefill.cxx`, `codec.cxx`, `base.cxx`, `q8.cxx`, `q4.cxx` | `program/kernel/`, one operation per file. Today each of them holds many operations, and the shared bodies next to the launches |
| The bodies without a launch in these files, `model_math.h`, `vector_math.loom` | `program/` until a second model needs them, then `motif/` |
| `program/service/speech/` | `program/`, as `prepare`, `control` and `voice` of Pocket TTS |
| `voice/` | Same folder at the model root |
| `test/loom/*_test.loom`, `test/loom/test_*.cxx`, `test/loom/bench_kernels.loom`, `test/loom/fixtures/` | `test/` |
| `test/*.py`, `tools/*.py` | `test/` for oracles and checks, `tools/` for the preparation of checkpoints |
| `bench/`, `docs/`, `tools/estimate_roofline.py` | Not contributed |

## Search

The kernel names of nine published ports: the two above and LFM3-Omni-2B, Llama-3.2-3B, Qwen3.5-4B, Qwen3.5-35B-A3B,
Qwen3-VL-4B, FLUX.2-klein-4B and Z-Image-Turbo. None has a snake activation or a transposed convolution. In the library's
`motif/`, `kernel/`, `program/` and `model/`, by text: `snake`, `ecapa`, `codebook`, `quantizer`, `stft`, `mel_`,
`transpose_conv`, `convnext`. A miss is not proof that no such code exists.
