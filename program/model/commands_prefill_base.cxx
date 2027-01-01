// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Reproducibility switch for the pre-promotion prefill traversal order
// (wmma_linear_wide for all tokens >= 33, prior to promoting L2 wave order
// from 65 tokens on as the default in linear.cxx).

#define QWEN_TTS_PREFILL_VARIANT 0
#define QWEN_TTS_ATTN_VARIANT 0
#include "commands.cxx"
