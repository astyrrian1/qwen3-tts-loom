// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Reproducibility switch for the Round 1 promoted baseline (var_a 2-body L2
// wave order for prefill tokens >= 65, baseline 8-WG attention decode).

#define QWEN_TTS_PREFILL_VARIANT 1
#define QWEN_TTS_ATTN_VARIANT 0
#include "commands.cxx"
