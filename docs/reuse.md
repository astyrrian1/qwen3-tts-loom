# Reuse record

Our kernels at `c0f35bd` and the existing Loom code they were compared with, by reading, on 2026-12-30. Only the
codec's transposed and fused convolutions have been replaced since. No candidate has been timed. A candidate replaces a
kernel only if the PCM stays bit-identical and a paired timing shows the gain.

| Short name | Source | Revision |
|---|---|---|
| Library | `ROCm/hrx-loom-library` | `279afe36` |
| Pocket TTS | Library, `model/kyutai/pocket-tts/program/` | `279afe36` |
| Kokoro | [kokoro-tts-loom](https://github.com/astyrrian1/kokoro-tts-loom), C++ like ours | `0a0f1e4` |
| Strix Halo kernels | This repository, branch `feat/0.6b-and-gfx11-optimizations`, written for the 0.6B model | `2f5a159` |

*Unpublished port*: code that is not public. The method is described here, the source is not named. *Header only*: only
the description at the top of the file was read. *By name*: only the name was seen.

## Best candidates

Ordered by the gain we expect. No profile exists yet, so the order may change.

1. **Lossless 12-bit weight rows** for the projections of one token. Counted from the tensor shapes, these read about
   5.3 GB of BF16 weights per 80 ms of audio. Each value keeps its sign, its seven mantissa bits and a four-bit exponent
   above a base per row, so eight values take three 32-bit words. Values that do not fit are kept exactly in extra
   records, and the kernel puts them back before it multiplies: those more than 15 powers of two below the largest of
   their row, subnormals and zeros. Counted in the 1.7B CustomVoice checkpoint, 78 of a million weights do not fit, at
   most 9 in a row. With row headers and records, these matrices take 75.4 % of their BF16 size
   (`tools/count_12bit_rows.py`).
2. **The Strix Halo kernels' staggered loads** for the same projections. There each wave starts its row at another block
   of 256 columns, so that the waves do not all ask the same part of the memory at once. That also rotates the additions.
   For our bits only the loads may rotate, and the sums have to be added in the old order.

## What has to stay

Storage and launch shape may change. The order of additions may not, because it decides the last bit:

- **Projection of one token:** the lanes of a workgroup share one row and take eight columns per load. Each lane adds in
  F32 with fused multiply-add. Then come the sum of the eight, the sum over the workgroup and the rounding to BF16.
- **Convolution:** bias first, then input channels in order, and the taps of each channel in order. Multiply and add
  round separately.
- **Transposed convolution:** bias first, then taps in order, and the input channels of each tap in order.

## Talker and code predictor

| Our kernels | Operation | Candidate | Decision and reason |
|---|---|---|---|
| `qwen_tts_lin_*` with one token | BF16 matrix times one row | Lossless 12-bit rows, see above; *unpublished port* | **Adapt, first trial.** Every weight survives unchanged. The format needs whole groups of 1,024 columns, and ours have 1,024, 2,048, 3,072 or 6,144. That port rounds after the multiplication and again after the addition, so we would take the format and the decoder and keep our sum |
| Same | Same | BF16 rows packed for one lane per row; *unpublished port* | **Not suitable.** One lane adds a whole row in column order with error compensation, so the result rounds differently. With this layout, our order would need 256 partial sums per row in one lane |
| Same | Same | Library `linear.loom`, `linear_tiled.loom`, `linear_temporal.loom`, *header only* | **Not suitable.** They work on tiles of at least 16 input rows |
| `qwen_tts_lin_*` with 16 tokens or more | Same, matrix instructions | Library `linear_tiled.loom`, *header only* | **Not compared further.** It runs once per request, in the prefill. Look again if a profile shows it |
| `qwen_tts_dec_rmsnorm`, `qwen_tts_pred_rmsnorm` | RMS norm | Library `rmsnorm.loom`, `normalization.rms_inverse_bf16` | **Not suitable.** Approximate reciprocal square root, and separate multiply and add; ours are exact and fused |
| `qwen_tts_dec_q_prepare`, `qwen_tts_dec_kv_prepare` | Norm per head, then rotary positions | Library `rotary.loom`, `attention.normalize_half_rotary_bf16`, *header only* | **Adapt the table only.** It joins the same two steps and pairs the two halves of a head, as ours does. It reads sine and cosine from tables; ours computes them in every launch. A table filled with our own rounded values gives the same bits |
| `qwen_tts_dec_swiglu`, `qwen_tts_pred_swiglu` | SwiGLU | Library `pointwise.loom`, `activation.silu_bf16` | **Adapt after a check.** It rounds at the same points, but its exponential and division are approximate. All 65,536 inputs can be compared |
| `qwen_tts_dec_decode_attn_*` | Attention of one token over the cache | Library `attention_shared.loom`, *header only* | **Not suitable.** It needs complete inputs; ours adds one token to a growing cache |
| `tts_sample_*`, random words | Philox4x32-10 | Library `random.loom`, `random.philox4x32` | **Use, once this package takes its first library file.** Same constants, rounds and key steps, integers only. No gain in speed expected |
| `tts_sample_*`, choice of the code | Top 50, then a draw | Library `topk.loom`, `sampling.loom`, *header only* | **Not suitable.** Top-k returns at most 16 entries. The sampler counts its random words differently, so every seed would give other audio |
| `tts_prefill_embed_tokens`, `tts_pred_embed_token`, `tts_sum_codec_embeddings` | Embedding rows | Library `embedding.loom`, `embedding.lookup_bf16` | **Keep.** The candidate is a single load; ours also add up codebooks |

## Codec decoder

F32 weights, time-major. One launch decodes a whole window and carries no state to the next.

| Our kernels | Operation | Candidate | Decision and reason |
|---|---|---|---|
| `tts_codec_dec0_snake`, `tts_codec_b*_r_*` | Causal convolution with 1 or 7 taps, dilation 1, 3 or 9, joined with SnakeBeta or the residual | Strix Halo kernels, `codec.cxx`: `f32_conv7_snake_tiled_body`, `f32_conv1_resadd_tiled_body` | **Adapted.** Tiles of 64 times by 32 channels, with input and weights in workgroup memory. With seven taps they repack the weights and add tap by tap. Ours adds channel by channel, so it copies all taps of 16 channels at once and needs no packing. Fused multiply-add became a multiply and an add |
| Same, and `tts_codec_pre_conv` | Same, and 3 taps | Kokoro `linear_conv.cxx`: `conv_body`; `kokoro_paired_conv3`, comments only | **Not needed.** It loads each weight once for many output times, as the tiles do. It adds the bias last and stores channels first, so both would have to change. `tts_codec_pre_conv` keeps its small tiles: it has about 4 % of the multiplications of one `tts_codec_b1_r_d*` |
| `tts_codec_up*`, `tts_codec_b*_tc` | Transposed convolution | Strix Halo kernels, `codec.cxx`: `f32_transconv_tiled_body` and its packers | **Adapted.** Weights repacked at load time, tiles of 64 times by 32 channels, and only the K / stride taps that count. Its order is ours already. Its fused multiply-add became a multiply and an add, which keeps our bits |
| Same | Same | Kokoro `transpose_phases` | **Not needed.** It also goes straight to the taps that count, but it takes the channels in the outer loop and adds the bias last, so its order would have to change |
| Both kinds | Same | Library `convolution.loom`, `convolution_matrix.loom`, *header only* | **Not suitable.** The first uses fused multiply-add, the second rounds its operands to BF16 |
| Both kinds | Same | Pocket TTS `batch_convolution.loom`, *header only* | **Not compared further.** It carries history and overlap from block to block |
| `tts_codec_cn_dw`, `tts_codec_cn2_dw` | One convolution per channel | Library `grouped_convolution.loom`, *header only* | **Not compared further.** Also starts each block from zeros. Seven taps per output, so little to gain |
| `tts_codec_snake_*`, `tts_codec_*_snake` | Snake activation | Kokoro `kokoro_snake1d` | **Not suitable.** It has one parameter per channel; ours has two, stored as logarithms |
| `tts_codec_attn_*`, `tts_codec_rope`, `tts_codec_*norm`, `tts_codec_swiglu` | Transformer in the codec | Pocket TTS `batch_attention.loom`, `batch_normalization.loom`, *by name* | **Not compared** |
| `tts_codec_codebook_acc`, `tts_codec_quantizer_out` | Sum of the codebooks | Nothing in the library | **Keep** |

## Speaker encoder and service

| Our code | Candidate | Decision and reason |
|---|---|---|
| `tts_base_*`: spectrogram and speaker vector of the Base model | None found | **Keep.** It runs only for a cloned voice |
| `program/service/speech/` | Pocket TTS `prepare.loom`, `control.loom`, `voice.loom` | **Same interface.** All seven `speech_*_v2` functions have the same arguments and results. The code behind them is ours |

## Search

In the library's `motif/`, `kernel/`, `program/` and `model/`, by text: `snake`, `ecapa`, `codebook`, `quantizer`,
`stft`, `mel_`, `transpose_conv`, `convnext`. By file name: `linear`, `rmsnorm`, `rotary`, `pointwise`, `attention`,
`random`, `sampling`, `topk`, `embedding`, `convolution`. In Kokoro, the files named above. A miss is not proof that no
such code exists.
