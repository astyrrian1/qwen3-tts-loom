// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS-12Hz 0.6B talker (hidden_size=1024, ffn=3072, 28 layers, 16Q/8KV
// head_dim=128) + 5-layer 1024-dim code predictor (identity MTP input).

inline constexpr long long kTalkerDim06B = 1024;
inline constexpr long long kTalkerFfn06B = 3072;

[[loom::kernel(config_tts_1024), loom::symbol("tts_prefill_assemble_06b")]]
void tts_prefill_assemble_06b(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const unsigned char> requests,
                              loom::type::buffer<unsigned char> streams,
                              loom::type::buffer<unsigned char> conditioning,
                              loom::type::buffer<const BFloat> projected,
                              loom::type::buffer<const BFloat> codec_weight,
                              loom::type::buffer<BFloat> output) {
  int row_i = work_word(work, kWorkRow0);
  Index row = loom::index::cast(row_i);
  int prompt_i = work_word(work, kWorkTalkerTokens);
  Index prompt_n = loom::index::cast(prompt_i);
  loom::assume(loom::predicate::range(prompt_n, 1, kMaxPromptTokens));
  int instruct_i = payload_word(requests, row, kPayInstructCount);
  int text_i = payload_word(requests, row, kPayTextCount);
  int lang_id = payload_word(requests, row, kPayLanguage);
  int speaker_id = payload_word(requests, row, kPaySpeaker);
  int flags = payload_word(requests, row, kPayFlags);
  int voice_slot = payload_word(requests, row, kPayVoiceSlot);
  loom::assume(loom::predicate::range(instruct_i, 0, kMaxInstructTokens));
  loom::assume(loom::predicate::range(text_i, 0, kMaxPromptTokens - 8));
  Index I = loom::index::cast(instruct_i);
  Index T = loom::index::cast(text_i);
  int prefix_len_i = lang_id >= 0 ? 4 : 3;
  bool base_speaker = (flags & 1) != 0;
  bool has_speaker = speaker_id >= 0 || base_speaker;
  int codec_len_i = prefix_len_i + (has_speaker ? 1 : 0) + 2;
  Index C = loom::index::cast(codec_len_i);
  Index bos_idx = I + Index{3} + T;
  Index pad_idx = bos_idx + Index{2};
  auto pv = loom::buffer::view<loom::type::dynamic, kTalkerDim06B>(
      projected, loom::type::indices{Index{1024}});
  auto codec_v = loom::buffer::view<kTalkerVocab, kTalkerDim06B>(codec_weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kTalkerDim06B>(
      output, loom::type::indices{prompt_n});
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto pad_stream = loom::buffer::view<kTalkerDim06B>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamTtsPadOffset}, {});
  auto cond_v = loom::buffer::view<loom::type::dynamic, kTalkerDim06B>(
      loom::buffer::cast<const BFloat>(conditioning),
      loom::index::scale(loom::index::cast(voice_slot),
                         Offset{static_cast<unsigned long long>(8192)}),
      loom::type::indices{Index{1}});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < prompt_n; r = r + task_stride) {
    loom::assume(loom::predicate::lt(r, prompt_n));
    Index proj_row = Index{0};
    Index codec_token = Index{kCodecPadId};
    int kind = 0;
    if (r < I + Index{3}) {
      proj_row = r;
      kind = 0;
    } else if (r < I + Index{3} + (C - Index{1})) {
      Index j = r - (I + Index{3});
      proj_row = (j == C - Index{2}) ? bos_idx : pad_idx;
      if (j < Index{prefix_len_i}) {
        if (lang_id < 0) {
          if (j == Index{0}) codec_token = Index{kCodecNothinkId};
          else if (j == Index{1}) codec_token = Index{kCodecThinkBosId};
          else codec_token = Index{kCodecThinkEosId};
        } else {
          if (j == Index{0}) codec_token = Index{kCodecThinkId};
          else if (j == Index{1}) codec_token = Index{kCodecThinkBosId};
          else if (j == Index{2}) codec_token = loom::index::cast(lang_id);
          else codec_token = Index{kCodecThinkEosId};
        }
      } else if (has_speaker && j == Index{prefix_len_i}) {
        codec_token = Index{0};
      } else {
        codec_token = Index{kCodecPadId};
      }
      kind = (has_speaker && j == Index{prefix_len_i}) ? 4 : 1;
    } else if (r < I + Index{3} + (C - Index{1}) + (T + Index{1})) {
      Index k = r - (I + Index{3} + (C - Index{1}));
      proj_row = (k == T) ? (bos_idx + Index{1}) : (Index{3} + k + I);
      kind = 2;
    } else {
      proj_row = pad_idx;
      kind = 3;
    }
    loom::assume(loom::predicate::range(proj_row, 0, 1023));
    loom::assume(loom::predicate::range(codec_token, 0, kTalkerVocab - 1));
    if (speaker_id >= 0) {
      loom::assume(loom::predicate::range(speaker_id, 0, kTalkerVocab - 1));
    }
    for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
      float base_f = static_cast<float>(loom::view::load(pv, proj_row, d));
      float other_f = 0.0f;
      if (kind == 1) {
        other_f = static_cast<float>(loom::view::load(codec_v, codec_token, d));
      } else if (kind == 2) {
        other_f = static_cast<float>(loom::view::load(codec_v, Index{kCodecPadId}, d));
      } else if (kind == 3) {
        other_f = static_cast<float>(loom::view::load(codec_v, Index{kCodecBosId}, d));
      } else if (kind == 4) {
        if (base_speaker) {
          other_f = static_cast<float>(loom::view::load(cond_v, Index{0}, d));
        } else {
          Index spk_i = loom::index::cast(speaker_id);
          loom::assume(loom::predicate::range(spk_i, 0, kTalkerVocab - 1));
          other_f = static_cast<float>(loom::view::load(codec_v, spk_i, d));
        }
      }
      float y = kind == 0 ? base_f : bf16_round(base_f + other_f);
      loom::view::store(static_cast<BFloat>(y), ov, r, d);
    }
  }
  Index group0 = static_cast<Index>(loom::kernel::workgroup::id.x);
  if (group0 == Index{0}) {
    for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
      loom::view::store(loom::view::load(pv, pad_idx, d), pad_stream, d);
    }
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_store_talker_input_06b")]]
void tts_store_talker_input_06b(loom::type::buffer<unsigned char> work,
                                loom::type::buffer<unsigned char> streams,
                                loom::type::buffer<const BFloat> input) {
  Index row = work_row(work);
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto dst = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamTalkerInputOffset}, {});
  auto src = loom::buffer::view<1, kTalkerDim06B>(input, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
    loom::view::store(loom::view::load(src, Index{0}, d), dst, Index{0}, d);
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_copy_talker_input_from_stream_06b")]]
void tts_copy_talker_input_from_stream_06b(loom::type::buffer<unsigned char> work,
                                           loom::type::buffer<unsigned char> streams,
                                           loom::type::buffer<BFloat> output) {
  Index row = work_row(work);
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto src = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamTalkerInputOffset}, {});
  auto dst = loom::buffer::view<1, kTalkerDim06B>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
    loom::view::store(loom::view::load(src, Index{0}, d), dst, Index{0}, d);
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_store_past_hidden_06b")]]
void tts_store_past_hidden_06b(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<unsigned char> streams,
                               loom::type::buffer<const BFloat> input) {
  Index row = work_row(work);
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto dst = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamPastHiddenOffset}, {});
  auto src = loom::buffer::view<1, kTalkerDim06B>(input, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
    loom::view::store(loom::view::load(src, Index{0}, d), dst, Index{0}, d);
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_build_pred_input_06b")]]
void tts_build_pred_input_06b(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<unsigned char> streams,
                              loom::type::buffer<BFloat> output) {
  Index row = work_row(work);
  int current = work_word(work, kWorkCurrentToken);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  loom::assume(loom::predicate::range(current, 0, kCodecVocab - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto past = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamPastHiddenOffset}, {});
  auto next_emb = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamNextTokenEmbedOffset}, {});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto ov = loom::buffer::view<2, kTalkerDim06B>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  if (lane == Index{0}) {
    Index code_index = frame * Index{kCodebooks};
    loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
    loom::view::store(current, codes, code_index);
  }
  for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
    loom::view::store(loom::view::load(past, Index{0}, d), ov, Index{0}, d);
    loom::view::store(loom::view::load(next_emb, Index{0}, d), ov, Index{1}, d);
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_pred_embed_token_06b")]]
void tts_pred_embed_token_06b(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<unsigned char> streams,
                              loom::type::buffer<const BFloat> codec_weight,
                              loom::type::buffer<BFloat> output, int code_slot) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  loom::assume(loom::predicate::range(code_slot, 0, kCodebooks - 1));
  Index slot_i = loom::index::cast(code_slot);
  loom::assume(loom::predicate::range(slot_i, 0, kCodebooks - 1));
  Index code_index = frame * Index{kCodebooks} + slot_i;
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));
  auto wv = loom::buffer::view<kCodecVocab, kTalkerDim06B>(codec_weight, {});
  auto ov = loom::buffer::view<1, kTalkerDim06B>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
    loom::view::store(loom::view::load(wv, token_i, d), ov, Index{0}, d);
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_pred_embed_token_06b_sq")]]
void tts_pred_embed_token_06b_sq(loom::type::buffer<unsigned char> work,
                                 loom::type::buffer<unsigned char> streams,
                                 loom::type::buffer<const BFloat> codec_weight,
                                 loom::type::buffer<BFloat> output,
                                 loom::type::buffer<float> sq_partials,
                                 int code_slot) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  loom::assume(loom::predicate::range(code_slot, 0, kCodebooks - 1));
  Index slot_i = loom::index::cast(code_slot);
  Index code_index = frame * Index{kCodebooks} + slot_i;
  loom::assume(loom::predicate::range(code_index, 0, kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));
  auto wv = loom::buffer::view<kCodecVocab, kTalkerDim06B>(codec_weight, {});
  auto ov = loom::buffer::view<1, kTalkerDim06B>(output, {});
  auto sqv = loom::buffer::view<128>(sq_partials, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index p = lane; p < Index{128}; p = p + lanes) {
    loom::assume(loom::predicate::range(p, 0, 127));
    Index d0 = p * Index{8};
    loom::assume(loom::predicate::range(d0, 0, 1016));
    BFloat8 v = loom::vector::load<BFloat8>(wv, loom::type::indices{token_i, d0});
    loom::vector::store(v, ov, loom::type::indices{Index{0}, d0});
    Float8 vf = loom::convert<Float8>(v);
    float sq = loom::vector::reduce::addf(vf * vf, 0.0f);
    loom::view::store(sq, sqv, p);
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_sum_codec_embeddings_06b")]]
void tts_sum_codec_embeddings_06b(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> w1, loom::type::buffer<const BFloat> w2,
    loom::type::buffer<const BFloat> w3, loom::type::buffer<const BFloat> w4,
    loom::type::buffer<const BFloat> w5, loom::type::buffer<const BFloat> w6,
    loom::type::buffer<const BFloat> w7, loom::type::buffer<const BFloat> w8,
    loom::type::buffer<const BFloat> w9, loom::type::buffer<const BFloat> w10,
    loom::type::buffer<const BFloat> w11, loom::type::buffer<const BFloat> w12,
    loom::type::buffer<const BFloat> w13, loom::type::buffer<const BFloat> w14,
    loom::type::buffer<const BFloat> w15,
    loom::type::buffer<BFloat> output) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto next_emb = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamNextTokenEmbedOffset}, {});
  auto pad = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamTtsPadOffset}, {});
  auto ov = loom::buffer::view<1, kTalkerDim06B>(output, {});
  auto m1 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w1, {});
  auto m2 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w2, {});
  auto m3 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w3, {});
  auto m4 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w4, {});
  auto m5 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w5, {});
  auto m6 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w6, {});
  auto m7 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w7, {});
  auto m8 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w8, {});
  auto m9 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w9, {});
  auto m10 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w10, {});
  auto m11 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w11, {});
  auto m12 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w12, {});
  auto m13 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w13, {});
  auto m14 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w14, {});
  auto m15 = loom::buffer::view<kCodecVocab, kTalkerDim06B>(w15, {});
  Index base = frame * Index{kCodebooks};
  loom::assume(loom::predicate::range(base, 0, kMaxFrames * kCodebooks - 16));
  Index t1 = loom::index::cast(loom::view::load(codes, base + Index{1}));
  Index t2 = loom::index::cast(loom::view::load(codes, base + Index{2}));
  Index t3 = loom::index::cast(loom::view::load(codes, base + Index{3}));
  Index t4 = loom::index::cast(loom::view::load(codes, base + Index{4}));
  Index t5 = loom::index::cast(loom::view::load(codes, base + Index{5}));
  Index t6 = loom::index::cast(loom::view::load(codes, base + Index{6}));
  Index t7 = loom::index::cast(loom::view::load(codes, base + Index{7}));
  Index t8 = loom::index::cast(loom::view::load(codes, base + Index{8}));
  Index t9 = loom::index::cast(loom::view::load(codes, base + Index{9}));
  Index t10 = loom::index::cast(loom::view::load(codes, base + Index{10}));
  Index t11 = loom::index::cast(loom::view::load(codes, base + Index{11}));
  Index t12 = loom::index::cast(loom::view::load(codes, base + Index{12}));
  Index t13 = loom::index::cast(loom::view::load(codes, base + Index{13}));
  Index t14 = loom::index::cast(loom::view::load(codes, base + Index{14}));
  Index t15 = loom::index::cast(loom::view::load(codes, base + Index{15}));
  loom::assume(loom::predicate::range(t1, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t2, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t3, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t4, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t5, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t6, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t7, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t8, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t9, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t10, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t11, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t12, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t13, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t14, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t15, 0, kCodecVocab - 1));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
    float sum = static_cast<float>(loom::view::load(next_emb, Index{0}, d));
    sum = sum + static_cast<float>(loom::view::load(m1, t1, d));
    sum = sum + static_cast<float>(loom::view::load(m2, t2, d));
    sum = sum + static_cast<float>(loom::view::load(m3, t3, d));
    sum = sum + static_cast<float>(loom::view::load(m4, t4, d));
    sum = sum + static_cast<float>(loom::view::load(m5, t5, d));
    sum = sum + static_cast<float>(loom::view::load(m6, t6, d));
    sum = sum + static_cast<float>(loom::view::load(m7, t7, d));
    sum = sum + static_cast<float>(loom::view::load(m8, t8, d));
    sum = sum + static_cast<float>(loom::view::load(m9, t9, d));
    sum = sum + static_cast<float>(loom::view::load(m10, t10, d));
    sum = sum + static_cast<float>(loom::view::load(m11, t11, d));
    sum = sum + static_cast<float>(loom::view::load(m12, t12, d));
    sum = sum + static_cast<float>(loom::view::load(m13, t13, d));
    sum = sum + static_cast<float>(loom::view::load(m14, t14, d));
    sum = sum + static_cast<float>(loom::view::load(m15, t15, d));
    float rounded = bf16_round(sum);
    float pad_f = static_cast<float>(loom::view::load(pad, Index{0}, d));
    float y = bf16_round(rounded + pad_f);
    loom::view::store(static_cast<BFloat>(y), ov, Index{0}, d);
  }
}

[[loom::kernel(config_tts_single_wg), loom::symbol("tts_store_output_embedding_06b")]]
void tts_store_output_embedding_06b(loom::type::buffer<unsigned char> work,
                                    loom::type::buffer<unsigned char> streams,
                                    loom::type::buffer<const BFloat> codec_weight,
                                    loom::type::buffer<const unsigned char> output) {
  Index row = work_row(work);
  auto outv = loom::buffer::view<1>(loom::buffer::cast<const int>(output), {});
  int token = loom::view::load(outv, Index{0});
  loom::assume(loom::predicate::range(token, 0, kTalkerVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kTalkerVocab - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto dst = loom::buffer::view<1, kTalkerDim06B>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamNextTokenEmbedOffset}, {});
  auto wv = loom::buffer::view<kTalkerVocab, kTalkerDim06B>(codec_weight, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim06B}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim06B - 1));
    loom::view::store(loom::view::load(wv, token_i, d), dst, Index{0}, d);
  }
}

[[loom::command_program, loom::symbol("qwen_tts_prefill_06b")]]
void qwen_tts_prefill_06b(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  auto* hidden_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerDim06B});
  auto hidden = loom::buffer::root(hidden_storage);
  auto* text_in_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{1024 * 2048});
  auto text_in = loom::buffer::root(text_in_storage);
  auto* proj1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{1024 * 2048});
  auto proj1 = loom::buffer::root(proj1_storage);
  auto* proj2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{1024 * kTalkerDim06B});
  auto proj2 = loom::buffer::root(proj2_storage);
  auto* normed_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerDim06B});
  auto normed = loom::buffer::root(normed_storage);
  auto* q_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * 2048});
  auto q_proj = loom::buffer::root(q_storage);
  auto* qp_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * 2048});
  auto q_prepared = loom::buffer::root(qp_storage);
  auto* attn_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * 2048});
  auto attn_out = loom::buffer::root(attn_storage);
  auto* k_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerKvHeads * kHeadDim});
  auto k_proj = loom::buffer::root(k_storage);
  auto* v_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerKvHeads * kHeadDim});
  auto v_proj = loom::buffer::root(v_storage);
  auto* gate_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerFfn06B});
  auto gate_buf = loom::buffer::root(gate_storage);
  auto* up_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerFfn06B});
  auto up_buf = loom::buffer::root(up_storage);
  auto* fc_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerFfn06B});
  auto fc_buf = loom::buffer::root(fc_storage);
  auto* last_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim06B});
  auto last_hidden = loom::buffer::root(last_storage);
  auto* logits_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerVocab});
  auto logits = loom::buffer::root(logits_storage);
  auto* attn_w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(attn_w_storage);

  auto text_w = loom::command::parameter<loom::type::shape<151936, 2048>, const BFloat>(
      parameters, "talker.model.text_embedding.weight");
  auto fc1w = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.text_projection.linear_fc1.weight");
  auto fc1b = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
      parameters, "talker.text_projection.linear_fc1.bias");
  auto fc2w = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
      parameters, "talker.text_projection.linear_fc2.weight");
  auto fc2b = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
      parameters, "talker.text_projection.linear_fc2.bias");
  auto codec_embed = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
      parameters, "talker.model.codec_embedding.weight");
  auto codec_embed_base = loom::command::base(codec_embed);
  auto fc1w_base = loom::command::base(fc1w);
  auto fc2w_base = loom::command::base(fc2w);

  loom::kernel::launch<tts_prefill_embed_tokens>(
      work, loom::buffer::cast<const unsigned char>(requests),
      loom::command::base(text_w), text_in);
  loom::kernel::launch<qwen_tts_lin_tp1>(
      work, loom::buffer::cast<const BFloat>(text_in), fc1w_base,
      loom::command::base(fc1b), fc1w_base, proj1, -2);
  loom::kernel::launch<qwen_tts_lin_mtp>(
      work, loom::buffer::cast<const BFloat>(proj1), fc2w_base,
      loom::command::base(fc2b), fc2w_base, proj2, -2);
  loom::kernel::launch<tts_prefill_assemble_06b>(
      work, loom::buffer::cast<const unsigned char>(requests), streams,
      conditioning, loom::buffer::cast<const BFloat>(proj2),
      codec_embed_base, hidden);

  bool use_q8 = (tts_weight_quant == Index{1});
  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kTalkerLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "talker.model.layers.{}.input_layernorm.weight", layer);
    auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.q_norm.weight", layer);
    auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.k_norm.weight", layer);
    auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "talker.model.layers.{}.post_attention_layernorm.weight", layer);
    Offset layer_offset = loom::index::scale(
        layer, Offset{static_cast<unsigned long long>(kTalkerKvLayerBytes)});
    auto hidden_const = loom::buffer::cast<const BFloat>(hidden);
    auto normed_const = loom::buffer::cast<const BFloat>(normed);

    loom::kernel::launch<qwen_tts_pred_rmsnorm>(
        work, hidden_const, loom::command::base(ln1), normed, -1);
    if (use_q8) {
      auto qw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(2048, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.q_proj.weight", layer);
      auto kw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.k_proj.weight", layer);
      auto vw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.v_proj.weight", layer);
      auto ow = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 2048)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.o_proj.weight", layer);
      auto gw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.mlp.gate_proj.weight", layer);
      auto uw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.mlp.up_proj.weight", layer);
      auto dw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 3072)>, const unsigned char>(
          parameters, "talker.model.layers.{}.mlp.down_proj.weight", layer);
      loom::kernel::launch<qwen_tts_lin_q8_pq>(
          work, normed_const, loom::command::base(qw), hidden_const, q_proj, -1);
      loom::kernel::launch<qwen_tts_lin_q8_pkv>(
          work, normed_const, loom::command::base(kw), hidden_const, k_proj, -1);
      loom::kernel::launch<qwen_tts_lin_q8_pkv>(
          work, normed_const, loom::command::base(vw), hidden_const, v_proj, -1);
      loom::kernel::launch<qwen_tts_dec_q_prepare>(
          work, q_proj, loom::command::base(qn), q_prepared, -1, -1);
      loom::kernel::launch<qwen_tts_dec_kv_prepare>(
          work, k_proj, v_proj, loom::command::base(kn), streams, layer_offset,
          -1, -1);
      loom::kernel::launch<qwen_tts_dec_attn_weights>(
          work, q_prepared, streams, layer_offset, attn_weights, -1, -1);
      loom::kernel::launch<qwen_tts_dec_attn_values>(
          work, loom::buffer::cast<const float>(attn_weights), streams,
          layer_offset, attn_out, -1, -1);
      loom::kernel::launch<qwen_tts_lin_q8_po>(
          work, loom::buffer::cast<const BFloat>(attn_out),
          loom::command::base(ow), hidden_const, hidden, -1);
      loom::kernel::launch<qwen_tts_pred_rmsnorm>(
          work, hidden_const, loom::command::base(ln2), normed, -1);
      loom::kernel::launch<qwen_tts_lin_q8_pgate>(
          work, normed_const, loom::command::base(gw), hidden_const, gate_buf, -1);
      loom::kernel::launch<qwen_tts_lin_q8_pgate>(
          work, normed_const, loom::command::base(uw), hidden_const, up_buf, -1);
      loom::kernel::launch<qwen_tts_pred_swiglu>(
          work, loom::buffer::cast<const BFloat>(gate_buf),
          loom::buffer::cast<const BFloat>(up_buf), fc_buf, -1);
      loom::kernel::launch<qwen_tts_lin_q8_pdown>(
          work, loom::buffer::cast<const BFloat>(fc_buf),
          loom::command::base(dw), hidden_const, hidden, -1);
    } else {
      auto qw = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.q_proj.weight", layer);
      auto kw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.k_proj.weight", layer);
      auto vw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.v_proj.weight", layer);
      auto ow = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.o_proj.weight", layer);
      auto gw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.mlp.gate_proj.weight", layer);
      auto uw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.mlp.up_proj.weight", layer);
      auto dw = loom::command::parameter<loom::type::shape<1024, 3072>, const BFloat>(
          parameters, "talker.model.layers.{}.mlp.down_proj.weight", layer);
      auto qw_base = loom::command::base(qw);
      auto kw_base = loom::command::base(kw);
      auto vw_base = loom::command::base(vw);
      auto ow_base = loom::command::base(ow);
      auto gw_base = loom::command::base(gw);
      auto uw_base = loom::command::base(uw);
      auto dw_base = loom::command::base(dw);
      loom::kernel::launch<qwen_tts_lin_pq>(
          work, normed_const, qw_base, qw_base, qw_base, q_proj, -1);
      loom::kernel::launch<qwen_tts_lin_pkv>(
          work, normed_const, kw_base, kw_base, kw_base, k_proj, -1);
      loom::kernel::launch<qwen_tts_lin_pkv>(
          work, normed_const, vw_base, vw_base, vw_base, v_proj, -1);
      loom::kernel::launch<qwen_tts_dec_q_prepare>(
          work, q_proj, loom::command::base(qn), q_prepared, -1, -1);
      loom::kernel::launch<qwen_tts_dec_kv_prepare>(
          work, k_proj, v_proj, loom::command::base(kn), streams, layer_offset,
          -1, -1);
      loom::kernel::launch<qwen_tts_dec_attn_weights>(
          work, q_prepared, streams, layer_offset, attn_weights, -1, -1);
      loom::kernel::launch<qwen_tts_dec_attn_values>(
          work, loom::buffer::cast<const float>(attn_weights), streams,
          layer_offset, attn_out, -1, -1);
      loom::kernel::launch<qwen_tts_lin_po>(
          work, loom::buffer::cast<const BFloat>(attn_out), ow_base, ow_base,
          hidden_const, hidden, -1);
      loom::kernel::launch<qwen_tts_pred_rmsnorm>(
          work, hidden_const, loom::command::base(ln2), normed, -1);
      loom::kernel::launch<qwen_tts_lin_pgate>(
          work, normed_const, gw_base, gw_base, gw_base, gate_buf, -1);
      loom::kernel::launch<qwen_tts_lin_pgate>(
          work, normed_const, uw_base, uw_base, uw_base, up_buf, -1);
      loom::kernel::launch<qwen_tts_pred_swiglu>(
          work, loom::buffer::cast<const BFloat>(gate_buf),
          loom::buffer::cast<const BFloat>(up_buf), fc_buf, -1);
      loom::kernel::launch<qwen_tts_lin_pdown>(
          work, loom::buffer::cast<const BFloat>(fc_buf), dw_base, dw_base,
          hidden_const, hidden, -1);
    }
  }

  auto final_norm = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
      parameters, "talker.model.norm.weight");
  loom::kernel::launch<qwen_tts_pred_rmsnorm>(
      work, loom::buffer::cast<const BFloat>(hidden),
      loom::command::base(final_norm), normed, -1);
  loom::kernel::launch<qwen_tts_select_last>(
      work, loom::buffer::cast<const BFloat>(normed), last_hidden, -1, 1024);
  loom::kernel::launch<tts_store_past_hidden_06b>(
      work, streams, loom::buffer::cast<const BFloat>(last_hidden));
  if (use_q8) {
    auto codec_head = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
        parameters, "talker.codec_head.weight");
    loom::kernel::launch<qwen_tts_lin_q8_codec_head_06b_decode>(
        loom::buffer::cast<const BFloat>(last_hidden),
        loom::command::base(codec_head), logits);
  } else {
    auto codec_head = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
        parameters, "talker.codec_head.weight");
    auto head_base = loom::command::base(codec_head);
    loom::kernel::launch<qwen_tts_lin_codec_head_06b_decode>(
        loom::buffer::cast<const BFloat>(last_hidden), head_base, logits);
  }
  loom::kernel::launch<tts_sample_talker>(
      work, loom::buffer::cast<const unsigned char>(requests), streams,
      loom::buffer::cast<const BFloat>(logits), output, 0);
  loom::kernel::launch<tts_store_output_embedding_06b>(
      work, streams, codec_embed_base,
      loom::buffer::cast<const unsigned char>(output));
}

[[loom::command_program, loom::symbol("qwen_tts_predictor_06b")]]
void qwen_tts_predictor_06b(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)conditioning;
  (void)output;
  auto* ph2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorDim});
  auto pred_h2 = loom::buffer::root(ph2_storage);
  auto* pn2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorDim});
  auto pred_n2 = loom::buffer::root(pn2_storage);
  auto* pq2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * 2048});
  auto pred_q2 = loom::buffer::root(pq2_storage);
  auto* pk2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerKvHeads * kHeadDim});
  auto pred_k2 = loom::buffer::root(pk2_storage);
  auto* pv2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerKvHeads * kHeadDim});
  auto pred_v2 = loom::buffer::root(pv2_storage);
  auto* pqp2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * 2048});
  auto pred_qp2 = loom::buffer::root(pqp2_storage);
  auto* pa2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * 2048});
  auto pred_a2 = loom::buffer::root(pa2_storage);
  auto* pg2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorFfn});
  auto pred_gate2 = loom::buffer::root(pg2_storage);
  auto* pu2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorFfn});
  auto pred_up2 = loom::buffer::root(pu2_storage);
  auto* pf2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorFfn});
  auto pred_fc2 = loom::buffer::root(pf2_storage);
  auto* paw2_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{2 * kTalkerHeads * kContextCapacity});
  auto pred_aw2 = loom::buffer::root(paw2_storage);

  auto* ph1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorDim});
  auto pred_h1 = loom::buffer::root(ph1_storage);
  auto* pn1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorDim});
  auto pred_n1 = loom::buffer::root(pn1_storage);
  auto* pq1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2048});
  auto pred_q1 = loom::buffer::root(pq1_storage);
  auto* pk1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto pred_k1 = loom::buffer::root(pk1_storage);
  auto* pv1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto pred_v1 = loom::buffer::root(pv1_storage);
  auto* pqp1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2048});
  auto pred_qp1 = loom::buffer::root(pqp1_storage);
  auto* pa1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2048});
  auto pred_a1 = loom::buffer::root(pa1_storage);
  auto* pf1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorFfn});
  auto pred_fc1 = loom::buffer::root(pf1_storage);
  auto* plast_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorDim});
  auto pred_last = loom::buffer::root(plast_storage);
  auto* plog_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kCodecVocab});
  auto pred_logits = loom::buffer::root(plog_storage);
  auto* psq_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{512});
  auto pred_sq = loom::buffer::root(psq_storage);
  auto* partial_out_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks * kHeadDim});
  auto partial_out = loom::buffer::root(partial_out_storage);
  auto* partial_max_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_max = loom::buffer::root(partial_max_storage);
  auto* partial_sum_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_sum = loom::buffer::root(partial_sum_storage);
  auto* attn_w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(attn_w_storage);
  auto* tsum_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim06B});
  auto talker_sum = loom::buffer::root(tsum_storage);

  auto requests_const = loom::buffer::cast<const unsigned char>(requests);
  auto pred_norm_w = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
      parameters, "talker.code_predictor.model.norm.weight");
  auto pred_norm_base = loom::command::base(pred_norm_w);

  // 0.6B has kTalkerDim == kPredictorDim == 1024 (no small_to_mtp_projection).
  loom::kernel::launch<tts_build_pred_input_06b>(work, streams, pred_h2);
  bool use_q8 = (tts_weight_quant == Index{1});
  if (use_q8) {
    [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kPredictorLayers};
                          layer = layer + Index{1}) {
      auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.input_layernorm.weight", layer);
      auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.post_attention_layernorm.weight", layer);
      auto qw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(2048, 1024)>, const unsigned char>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.q_proj.weight", layer);
      auto kw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.k_proj.weight", layer);
      auto vw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.v_proj.weight", layer);
      auto ow = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 2048)>, const unsigned char>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.o_proj.weight", layer);
      auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.q_norm.weight", layer);
      auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.k_norm.weight", layer);
      auto gw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
          parameters, "talker.code_predictor.model.layers.{}.mlp.gate_proj.weight", layer);
      auto uw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
          parameters, "talker.code_predictor.model.layers.{}.mlp.up_proj.weight", layer);
      auto dw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 3072)>, const unsigned char>(
          parameters, "talker.code_predictor.model.layers.{}.mlp.down_proj.weight", layer);
      Offset layer_offset =
          Offset{static_cast<unsigned long long>(kPredictorKvOffset)} +
          loom::index::scale(layer, Offset{static_cast<unsigned long long>(kPredictorKvLayerBytes)});
      auto h_const = loom::buffer::cast<const BFloat>(pred_h2);
      auto n_const = loom::buffer::cast<const BFloat>(pred_n2);
      loom::kernel::launch<qwen_tts_pred_rmsnorm_m2>(
          h_const, loom::command::base(ln1), pred_n2);
      loom::kernel::launch<qwen_tts_lin_q8_pred_qkv_m2>(
          n_const, loom::command::base(qw), loom::command::base(kw),
          loom::command::base(vw), pred_q2, pred_k2, pred_v2);
      loom::kernel::launch<qwen_tts_dec_qkv_rope_attn_m2>(
          work, loom::buffer::cast<const BFloat>(pred_q2),
          loom::buffer::cast<const BFloat>(pred_k2),
          loom::buffer::cast<const BFloat>(pred_v2),
          loom::command::base(qn), loom::command::base(kn),
          streams, layer_offset, pred_a2);
      loom::kernel::launch<qwen_tts_lin_q8_po_m2>(
          loom::buffer::cast<const BFloat>(pred_a2),
          loom::command::base(ow), h_const, pred_h2);
      loom::kernel::launch<qwen_tts_pred_rmsnorm_m2>(
          h_const, loom::command::base(ln2), pred_n2);
      loom::kernel::launch<qwen_tts_lin_q8_pred_gateup_swiglu_m2>(
          n_const, loom::command::base(gw), loom::command::base(uw), pred_fc2);
      loom::kernel::launch<qwen_tts_lin_q8_pdown_m2>(
          loom::buffer::cast<const BFloat>(pred_fc2),
          loom::command::base(dw), h_const, pred_h2);
    }
    auto lm0 = loom::command::parameter<loom::type::shape<q8_tensor_bytes(2048, 1024)>, const unsigned char>(
        parameters, "talker.code_predictor.lm_head.0.weight");
    loom::kernel::launch<qwen_tts_pred_rmsnorm_m2>(
        loom::buffer::cast<const BFloat>(pred_h2), pred_norm_base, pred_n2);
    loom::kernel::launch<qwen_tts_select_last>(
        work, loom::buffer::cast<const BFloat>(pred_n2), pred_last, 2, 1024);
    loom::kernel::launch<qwen_tts_lin_q8_plm_decode>(
        loom::buffer::cast<const BFloat>(pred_last),
        loom::command::base(lm0), pred_logits);
    loom::kernel::launch<tts_sample_predictor>(
        work, requests_const, streams, loom::buffer::cast<const BFloat>(pred_logits), 1);

    [[loom::unroll]] for (Index g = Index{1}; g < Index{15}; g = g + Index{1}) {
      auto embed_w = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
          parameters, "talker.code_predictor.model.codec_embedding.{}.weight",
          g - Index{1});
      auto lm = loom::command::parameter<loom::type::shape<q8_tensor_bytes(2048, 1024)>, const unsigned char>(
          parameters, "talker.code_predictor.lm_head.{}.weight", g);
      int code_slot_i = loom::index::cast<int>(g);
      int pos_i = loom::index::cast<int>(g + Index{1});
      int next_slot_i = loom::index::cast<int>(g + Index{1});
      loom::kernel::launch<tts_pred_embed_token_06b_sq>(
          work, streams, loom::command::base(embed_w), pred_h1, pred_sq, code_slot_i);
      [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kPredictorLayers};
                            layer = layer + Index{1}) {
        auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.input_layernorm.weight", layer);
        auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.post_attention_layernorm.weight", layer);
        auto qw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(2048, 1024)>, const unsigned char>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.q_proj.weight", layer);
        auto kw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.k_proj.weight", layer);
        auto vw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.v_proj.weight", layer);
        auto ow = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 2048)>, const unsigned char>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.o_proj.weight", layer);
        auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.q_norm.weight", layer);
        auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.k_norm.weight", layer);
        auto gw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
            parameters, "talker.code_predictor.model.layers.{}.mlp.gate_proj.weight", layer);
        auto uw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
            parameters, "talker.code_predictor.model.layers.{}.mlp.up_proj.weight", layer);
        auto dw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 3072)>, const unsigned char>(
            parameters, "talker.code_predictor.model.layers.{}.mlp.down_proj.weight", layer);
        Offset layer_offset =
            Offset{static_cast<unsigned long long>(kPredictorKvOffset)} +
            loom::index::scale(layer, Offset{static_cast<unsigned long long>(kPredictorKvLayerBytes)});
        auto h_const = loom::buffer::cast<const BFloat>(pred_h1);
        loom::kernel::launch<qwen_tts_lin_q8_pred_qkv_norm>(
            h_const, loom::command::base(ln1),
            loom::buffer::cast<const float>(pred_sq),
            loom::command::base(qw), loom::command::base(kw),
            loom::command::base(vw), pred_q1, pred_k1, pred_v1);
        loom::kernel::launch<qwen_tts_dec_qkv_rope_attn_decode>(
            work, loom::buffer::cast<const BFloat>(pred_q1),
            loom::buffer::cast<const BFloat>(pred_k1),
            loom::buffer::cast<const BFloat>(pred_v1),
            loom::command::base(qn), loom::command::base(kn),
            streams, layer_offset, pred_a1, pos_i);
        loom::kernel::launch<qwen_tts_lin_q8_po_decode_sq>(
            loom::buffer::cast<const BFloat>(pred_a1),
            loom::command::base(ow), h_const, pred_h1, pred_sq);
        loom::kernel::launch<qwen_tts_lin_q8_pred_gateup_swiglu_norm>(
            h_const, loom::command::base(ln2),
            loom::buffer::cast<const float>(pred_sq),
            loom::command::base(gw), loom::command::base(uw), pred_fc1);
        loom::kernel::launch<qwen_tts_lin_q8_pdown_decode_sq>(
            loom::buffer::cast<const BFloat>(pred_fc1),
            loom::command::base(dw), h_const, pred_h1, pred_sq);
      }
      loom::kernel::launch<qwen_tts_lin_q8_plm_decode_norm>(
          loom::buffer::cast<const BFloat>(pred_h1), pred_norm_base,
          loom::buffer::cast<const float>(pred_sq),
          loom::command::base(lm), pred_logits);
      loom::kernel::launch<tts_sample_predictor>(
          work, requests_const, streams, loom::buffer::cast<const BFloat>(pred_logits),
          next_slot_i);
    }
  } else {
    [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kPredictorLayers};
                          layer = layer + Index{1}) {
      auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.input_layernorm.weight", layer);
      auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.post_attention_layernorm.weight", layer);
      auto qw = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.q_proj.weight", layer);
      auto kw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.k_proj.weight", layer);
      auto vw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.v_proj.weight", layer);
      auto ow = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.o_proj.weight", layer);
      auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.q_norm.weight", layer);
      auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.self_attn.k_norm.weight", layer);
      auto gw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.mlp.gate_proj.weight", layer);
      auto uw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.mlp.up_proj.weight", layer);
      auto dw = loom::command::parameter<loom::type::shape<1024, 3072>, const BFloat>(
          parameters, "talker.code_predictor.model.layers.{}.mlp.down_proj.weight", layer);
      Offset layer_offset =
          Offset{static_cast<unsigned long long>(kPredictorKvOffset)} +
          loom::index::scale(layer, Offset{static_cast<unsigned long long>(kPredictorKvLayerBytes)});
      auto qw_base = loom::command::base(qw);
      auto kw_base = loom::command::base(kw);
      auto vw_base = loom::command::base(vw);
      auto ow_base = loom::command::base(ow);
      auto gw_base = loom::command::base(gw);
      auto uw_base = loom::command::base(uw);
      auto dw_base = loom::command::base(dw);
      auto h_const = loom::buffer::cast<const BFloat>(pred_h2);
      auto n_const = loom::buffer::cast<const BFloat>(pred_n2);
      loom::kernel::launch<qwen_tts_pred_rmsnorm_m2>(
          h_const, loom::command::base(ln1), pred_n2);
      loom::kernel::launch<qwen_tts_lin_pred_qkv_m2>(
          n_const, qw_base, kw_base, vw_base, pred_q2, pred_k2, pred_v2);
      loom::kernel::launch<qwen_tts_dec_qkv_rope_attn_m2>(
          work, loom::buffer::cast<const BFloat>(pred_q2),
          loom::buffer::cast<const BFloat>(pred_k2),
          loom::buffer::cast<const BFloat>(pred_v2),
          loom::command::base(qn), loom::command::base(kn),
          streams, layer_offset, pred_a2);
      loom::kernel::launch<qwen_tts_lin_po_m2>(
          loom::buffer::cast<const BFloat>(pred_a2), ow_base, h_const, pred_h2);
      loom::kernel::launch<qwen_tts_pred_rmsnorm_m2>(
          h_const, loom::command::base(ln2), pred_n2);
      loom::kernel::launch<qwen_tts_lin_pred_gateup_swiglu_m2>(
          n_const, gw_base, uw_base, pred_fc2);
      loom::kernel::launch<qwen_tts_lin_pdown_m2>(
          loom::buffer::cast<const BFloat>(pred_fc2), dw_base, h_const, pred_h2);
    }
    auto lm0 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
        parameters, "talker.code_predictor.lm_head.0.weight");
    auto lm0_base = loom::command::base(lm0);
    loom::kernel::launch<qwen_tts_pred_rmsnorm_m2>(
        loom::buffer::cast<const BFloat>(pred_h2), pred_norm_base, pred_n2);
    loom::kernel::launch<qwen_tts_select_last>(
        work, loom::buffer::cast<const BFloat>(pred_n2), pred_last, 2, 1024);
    loom::kernel::launch<qwen_tts_lin_plm_decode>(
        loom::buffer::cast<const BFloat>(pred_last), lm0_base, pred_logits);
    loom::kernel::launch<tts_sample_predictor>(
        work, requests_const, streams, loom::buffer::cast<const BFloat>(pred_logits), 1);

    [[loom::unroll]] for (Index g = Index{1}; g < Index{15}; g = g + Index{1}) {
      auto embed_w = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
          parameters, "talker.code_predictor.model.codec_embedding.{}.weight",
          g - Index{1});
      auto embed_base = loom::command::base(embed_w);
      auto lm = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
          parameters, "talker.code_predictor.lm_head.{}.weight", g);
      auto lm_base = loom::command::base(lm);
      int code_slot_i = loom::index::cast<int>(g);
      int pos_i = loom::index::cast<int>(g + Index{1});
      int next_slot_i = loom::index::cast<int>(g + Index{1});
      loom::kernel::launch<tts_pred_embed_token_06b_sq>(
          work, streams, embed_base, pred_h1, pred_sq, code_slot_i);
      [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kPredictorLayers};
                            layer = layer + Index{1}) {
        auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.input_layernorm.weight", layer);
        auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.post_attention_layernorm.weight", layer);
        auto qw = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.q_proj.weight", layer);
        auto kw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.k_proj.weight", layer);
        auto vw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.v_proj.weight", layer);
        auto ow = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.o_proj.weight", layer);
        auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.q_norm.weight", layer);
        auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.self_attn.k_norm.weight", layer);
        auto gw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.mlp.gate_proj.weight", layer);
        auto uw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.mlp.up_proj.weight", layer);
        auto dw = loom::command::parameter<loom::type::shape<1024, 3072>, const BFloat>(
            parameters, "talker.code_predictor.model.layers.{}.mlp.down_proj.weight", layer);
        Offset layer_offset =
            Offset{static_cast<unsigned long long>(kPredictorKvOffset)} +
            loom::index::scale(layer, Offset{static_cast<unsigned long long>(kPredictorKvLayerBytes)});
        auto qw_base = loom::command::base(qw);
        auto kw_base = loom::command::base(kw);
        auto vw_base = loom::command::base(vw);
        auto ow_base = loom::command::base(ow);
        auto gw_base = loom::command::base(gw);
        auto uw_base = loom::command::base(uw);
        auto dw_base = loom::command::base(dw);
        auto h_const = loom::buffer::cast<const BFloat>(pred_h1);
        auto n_const = loom::buffer::cast<const BFloat>(pred_n1);
        loom::kernel::launch<qwen_tts_lin_pred_qkv_norm>(
            h_const, loom::command::base(ln1),
            loom::buffer::cast<const float>(pred_sq),
            qw_base, kw_base, vw_base, pred_q1, pred_k1, pred_v1);
        loom::kernel::launch<qwen_tts_dec_qkv_rope_attn_decode>(
            work, loom::buffer::cast<const BFloat>(pred_q1),
            loom::buffer::cast<const BFloat>(pred_k1),
            loom::buffer::cast<const BFloat>(pred_v1),
            loom::command::base(qn), loom::command::base(kn),
            streams, layer_offset, pred_a1, pos_i);
        loom::kernel::launch<qwen_tts_lin_po_decode_sq>(
            loom::buffer::cast<const BFloat>(pred_a1), ow_base, h_const,
            pred_h1, pred_sq);
        loom::kernel::launch<qwen_tts_lin_pred_gateup_swiglu_norm>(
            h_const, loom::command::base(ln2),
            loom::buffer::cast<const float>(pred_sq),
            gw_base, uw_base, pred_fc1);
        loom::kernel::launch<qwen_tts_lin_pdown_decode_sq>(
            loom::buffer::cast<const BFloat>(pred_fc1), dw_base, h_const,
            pred_h1, pred_sq);
      }
      loom::kernel::launch<qwen_tts_lin_plm_decode_norm>(
          loom::buffer::cast<const BFloat>(pred_h1), pred_norm_base,
          loom::buffer::cast<const float>(pred_sq), lm_base, pred_logits);
      loom::kernel::launch<tts_sample_predictor>(
          work, requests_const, streams, loom::buffer::cast<const BFloat>(pred_logits),
          next_slot_i);
    }
  }

  auto e0 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.0.weight");
  auto e1 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.1.weight");
  auto e2 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.2.weight");
  auto e3 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.3.weight");
  auto e4 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.4.weight");
  auto e5 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.5.weight");
  auto e6 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.6.weight");
  auto e7 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.7.weight");
  auto e8 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.8.weight");
  auto e9 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.9.weight");
  auto e10 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.10.weight");
  auto e11 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.11.weight");
  auto e12 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.12.weight");
  auto e13 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.13.weight");
  auto e14 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.14.weight");
  loom::kernel::launch<tts_sum_codec_embeddings_06b>(
      work, streams,
      loom::command::base(e0), loom::command::base(e1),
      loom::command::base(e2), loom::command::base(e3),
      loom::command::base(e4), loom::command::base(e5),
      loom::command::base(e6), loom::command::base(e7),
      loom::command::base(e8), loom::command::base(e9),
      loom::command::base(e10), loom::command::base(e11),
      loom::command::base(e12), loom::command::base(e13),
      loom::command::base(e14), talker_sum);
  loom::kernel::launch<tts_store_talker_input_06b>(
      work, streams, loom::buffer::cast<const BFloat>(talker_sum));
}

[[loom::command_program, loom::symbol("qwen_tts_talker_06b")]]
void qwen_tts_talker_06b(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)conditioning;
  auto* partial_out_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks * kHeadDim});
  auto partial_out = loom::buffer::root(partial_out_storage);
  auto* partial_max_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_max = loom::buffer::root(partial_max_storage);
  auto* partial_sum_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_sum = loom::buffer::root(partial_sum_storage);
  auto* attn_w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(attn_w_storage);

  auto* th_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim06B});
  auto talker_hidden = loom::buffer::root(th_storage);
  auto* tn_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim06B});
  auto talker_normed = loom::buffer::root(tn_storage);
  auto* tq_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2048});
  auto talker_q = loom::buffer::root(tq_storage);
  auto* tk_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto talker_k = loom::buffer::root(tk_storage);
  auto* tv_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto talker_v = loom::buffer::root(tv_storage);
  auto* tqp_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2048});
  auto talker_qp = loom::buffer::root(tqp_storage);
  auto* ta_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2048});
  auto talker_attn = loom::buffer::root(ta_storage);
  auto* tf_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerFfn06B});
  auto talker_fc = loom::buffer::root(tf_storage);
  auto* tlast_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim06B});
  auto talker_last = loom::buffer::root(tlast_storage);
  auto* tlog_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerVocab});
  auto talker_logits = loom::buffer::root(tlog_storage);
  auto* tsq_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{512});
  auto talker_sq = loom::buffer::root(tsq_storage);

  auto requests_const = loom::buffer::cast<const unsigned char>(requests);
  auto talker_codec_embed = loom::command::parameter<
      loom::type::shape<3072, 1024>, const BFloat>(
      parameters, "talker.model.codec_embedding.weight");
  auto talker_codec_embed_base = loom::command::base(talker_codec_embed);
  loom::kernel::launch<tts_copy_talker_input_from_stream_06b>(
      work, streams, talker_hidden);

  bool use_q8 = (tts_weight_quant == Index{1});
  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kTalkerLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "talker.model.layers.{}.input_layernorm.weight", layer);
    auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.q_norm.weight", layer);
    auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.k_norm.weight", layer);
    auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "talker.model.layers.{}.post_attention_layernorm.weight", layer);
    Offset layer_offset = loom::index::scale(
        layer, Offset{static_cast<unsigned long long>(kTalkerKvLayerBytes)});
    auto h_const = loom::buffer::cast<const BFloat>(talker_hidden);
    auto n_const = loom::buffer::cast<const BFloat>(talker_normed);
    if (use_q8) {
      auto qw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(2048, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.q_proj.weight", layer);
      auto kw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.k_proj.weight", layer);
      auto vw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.v_proj.weight", layer);
      auto ow = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 2048)>, const unsigned char>(
          parameters, "talker.model.layers.{}.self_attn.o_proj.weight", layer);
      auto gw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.mlp.gate_proj.weight", layer);
      auto uw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
          parameters, "talker.model.layers.{}.mlp.up_proj.weight", layer);
      auto dw = loom::command::parameter<loom::type::shape<q8_tensor_bytes(1024, 3072)>, const unsigned char>(
          parameters, "talker.model.layers.{}.mlp.down_proj.weight", layer);
      if (layer == Index{0}) {
        loom::kernel::launch<qwen_tts_pred_rmsnorm_m1>(
            h_const, loom::command::base(ln1), talker_normed);
        loom::kernel::launch<qwen_tts_lin_q8_pred_qkv>(
            n_const, loom::command::base(qw), loom::command::base(kw),
            loom::command::base(vw), talker_q, talker_k, talker_v);
      } else {
        loom::kernel::launch<qwen_tts_lin_q8_pred_qkv_norm>(
            h_const, loom::command::base(ln1),
            loom::buffer::cast<const float>(talker_sq),
            loom::command::base(qw), loom::command::base(kw),
            loom::command::base(vw), talker_q, talker_k, talker_v);
      }
      loom::kernel::launch<qwen_tts_dec_qkv_rope_attn_decode>(
          work, loom::buffer::cast<const BFloat>(talker_q),
          loom::buffer::cast<const BFloat>(talker_k),
          loom::buffer::cast<const BFloat>(talker_v),
          loom::command::base(qn), loom::command::base(kn),
          streams, layer_offset, talker_attn, -1);
      loom::kernel::launch<qwen_tts_lin_q8_po_decode_sq>(
          loom::buffer::cast<const BFloat>(talker_attn),
          loom::command::base(ow), h_const, talker_hidden, talker_sq);
      loom::kernel::launch<qwen_tts_lin_q8_pred_gateup_swiglu_norm>(
          h_const, loom::command::base(ln2),
          loom::buffer::cast<const float>(talker_sq),
          loom::command::base(gw), loom::command::base(uw), talker_fc);
      loom::kernel::launch<qwen_tts_lin_q8_pdown_decode_sq>(
          loom::buffer::cast<const BFloat>(talker_fc),
          loom::command::base(dw), h_const, talker_hidden, talker_sq);
    } else {
      auto qw = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.q_proj.weight", layer);
      auto kw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.k_proj.weight", layer);
      auto vw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.v_proj.weight", layer);
      auto ow = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
          parameters, "talker.model.layers.{}.self_attn.o_proj.weight", layer);
      auto gw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.mlp.gate_proj.weight", layer);
      auto uw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters, "talker.model.layers.{}.mlp.up_proj.weight", layer);
      auto dw = loom::command::parameter<loom::type::shape<1024, 3072>, const BFloat>(
          parameters, "talker.model.layers.{}.mlp.down_proj.weight", layer);
      auto qw_base = loom::command::base(qw);
      auto kw_base = loom::command::base(kw);
      auto vw_base = loom::command::base(vw);
      auto ow_base = loom::command::base(ow);
      auto gw_base = loom::command::base(gw);
      auto uw_base = loom::command::base(uw);
      auto dw_base = loom::command::base(dw);
      if (layer == Index{0}) {
        loom::kernel::launch<qwen_tts_pred_rmsnorm_m1>(
            h_const, loom::command::base(ln1), talker_normed);
        loom::kernel::launch<qwen_tts_lin_pred_qkv>(
            n_const, qw_base, kw_base, vw_base, talker_q, talker_k, talker_v);
      } else {
        loom::kernel::launch<qwen_tts_lin_pred_qkv_norm>(
            h_const, loom::command::base(ln1),
            loom::buffer::cast<const float>(talker_sq),
            qw_base, kw_base, vw_base, talker_q, talker_k, talker_v);
      }
      loom::kernel::launch<qwen_tts_dec_qkv_rope_attn_decode>(
          work, loom::buffer::cast<const BFloat>(talker_q),
          loom::buffer::cast<const BFloat>(talker_k),
          loom::buffer::cast<const BFloat>(talker_v),
          loom::command::base(qn), loom::command::base(kn),
          streams, layer_offset, talker_attn, -1);
      loom::kernel::launch<qwen_tts_lin_po_decode_sq>(
          loom::buffer::cast<const BFloat>(talker_attn), ow_base, h_const,
          talker_hidden, talker_sq);
      loom::kernel::launch<qwen_tts_lin_pred_gateup_swiglu_norm>(
          h_const, loom::command::base(ln2),
          loom::buffer::cast<const float>(talker_sq),
          gw_base, uw_base, talker_fc);
      loom::kernel::launch<qwen_tts_lin_pdown_decode_sq>(
          loom::buffer::cast<const BFloat>(talker_fc), dw_base, h_const,
          talker_hidden, talker_sq);
    }
  }

  auto final_norm = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
      parameters, "talker.model.norm.weight");
  loom::kernel::launch<qwen_tts_pred_rmsnorm_m1>(
      loom::buffer::cast<const BFloat>(talker_hidden),
      loom::command::base(final_norm), talker_normed);
  loom::kernel::launch<tts_store_past_hidden_06b>(
      work, streams, loom::buffer::cast<const BFloat>(talker_normed));
  if (use_q8) {
    auto codec_head = loom::command::parameter<loom::type::shape<q8_tensor_bytes(3072, 1024)>, const unsigned char>(
        parameters, "talker.codec_head.weight");
    loom::kernel::launch<qwen_tts_lin_q8_codec_head_06b_decode>(
        loom::buffer::cast<const BFloat>(talker_normed),
        loom::command::base(codec_head), talker_logits);
  } else {
    auto codec_head = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
        parameters, "talker.codec_head.weight");
    auto head_base = loom::command::base(codec_head);
    loom::kernel::launch<qwen_tts_lin_codec_head_06b_decode>(
        loom::buffer::cast<const BFloat>(talker_normed), head_base, talker_logits);
  }
  loom::kernel::launch<tts_sample_talker>(
      work, requests_const, streams,
      loom::buffer::cast<const BFloat>(talker_logits), output, 1);
  loom::kernel::launch<tts_store_output_embedding_06b>(
      work, streams, talker_codec_embed_base,
      loom::buffer::cast<const unsigned char>(output));
}

// --- Voice upload stage (0.6B Base ECAPA-TDNN, 1024-dim output) ----------

TTS_DEFINE_BASE_UPLOAD_CMD(qwen_tts_voice_upload_base_06b, 1024,
                           tts_base_fc_06b)
