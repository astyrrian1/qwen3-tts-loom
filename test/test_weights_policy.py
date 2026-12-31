#!/usr/bin/env python3
# Copyright 2026 stellarmuppet
# SPDX-License-Identifier: Apache-2.0
"""Verify program/model/weights.loom load-time packing policy invariants."""

from __future__ import annotations

import json
import re
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_LOOM = REPO_ROOT / "program/model/weights.loom"
COMMANDS_CXX = REPO_ROOT / "program/model/commands.cxx"

# Expected (safetensors key, packer command root, exact F32 byte length).
EXPECTED_PACKED_KEYS: dict[str, tuple[str, int]] = {
    # 6 transposed-conv weights: [Cin, Cout, K] -> [K, Cout, Cin] F32
    "decoder.upsample.0.0.conv.weight": ("qwen_tts_pack_tc_1024x1024x2", 1024 * 1024 * 2 * 4),
    "decoder.upsample.1.0.conv.weight": ("qwen_tts_pack_tc_1024x1024x2", 1024 * 1024 * 2 * 4),
    "decoder.decoder.1.block.1.conv.weight": ("qwen_tts_pack_tc_1536x768x16", 1536 * 768 * 16 * 4),
    "decoder.decoder.2.block.1.conv.weight": ("qwen_tts_pack_tc_768x384x10", 768 * 384 * 10 * 4),
    "decoder.decoder.3.block.1.conv.weight": ("qwen_tts_pack_tc_384x192x8", 384 * 192 * 8 * 4),
    "decoder.decoder.4.block.1.conv.weight": ("qwen_tts_pack_tc_192x96x6", 192 * 96 * 6 * 4),
    # 13 causal conv7 weights: [Cout, Cin, 7] -> [7, Cout, Cin] F32
    "decoder.decoder.0.conv.weight": ("qwen_tts_pack_c7_1536x1024x7", 1536 * 1024 * 7 * 4),
    "decoder.decoder.1.block.2.conv1.conv.weight": ("qwen_tts_pack_c7_768x768x7", 768 * 768 * 7 * 4),
    "decoder.decoder.1.block.3.conv1.conv.weight": ("qwen_tts_pack_c7_768x768x7", 768 * 768 * 7 * 4),
    "decoder.decoder.1.block.4.conv1.conv.weight": ("qwen_tts_pack_c7_768x768x7", 768 * 768 * 7 * 4),
    "decoder.decoder.2.block.2.conv1.conv.weight": ("qwen_tts_pack_c7_384x384x7", 384 * 384 * 7 * 4),
    "decoder.decoder.2.block.3.conv1.conv.weight": ("qwen_tts_pack_c7_384x384x7", 384 * 384 * 7 * 4),
    "decoder.decoder.2.block.4.conv1.conv.weight": ("qwen_tts_pack_c7_384x384x7", 384 * 384 * 7 * 4),
    "decoder.decoder.3.block.2.conv1.conv.weight": ("qwen_tts_pack_c7_192x192x7", 192 * 192 * 7 * 4),
    "decoder.decoder.3.block.3.conv1.conv.weight": ("qwen_tts_pack_c7_192x192x7", 192 * 192 * 7 * 4),
    "decoder.decoder.3.block.4.conv1.conv.weight": ("qwen_tts_pack_c7_192x192x7", 192 * 192 * 7 * 4),
    "decoder.decoder.4.block.2.conv1.conv.weight": ("qwen_tts_pack_c7_96x96x7", 96 * 96 * 7 * 4),
    "decoder.decoder.4.block.3.conv1.conv.weight": ("qwen_tts_pack_c7_96x96x7", 96 * 96 * 7 * 4),
    "decoder.decoder.4.block.4.conv1.conv.weight": ("qwen_tts_pack_c7_96x96x7", 96 * 96 * 7 * 4),
}


def parse_weights_loom(text: str) -> dict[str, tuple[str, int]]:
    """Extract key -> (pack_root, expected_bytes) rules from weights.loom."""
    # Match each branch: one or more utf8("decoder...") keys matched via @equals,
    # followed by the scf.if block containing %root = utf8("qwen_tts_pack_...")
    # and %bytes = scalar.constant <N> : i64.
    rules: dict[str, tuple[str, int]] = {}
    pending_keys: list[str] = []
    current_root: str | None = None

    key_re = re.compile(r'buffer\.constant\s+utf8\("(decoder\.[^"]+)"\)')
    root_re = re.compile(r'%root\s*=\s*buffer\.constant\s+utf8\("(qwen_tts_pack_[^"]+)"\)')
    bytes_re = re.compile(r'%bytes\s*=\s*scalar\.constant\s+(\d+)\s*:\s*i64')

    for line in text.splitlines():
        km = key_re.search(line)
        if km:
            pending_keys.append(km.group(1))
            continue
        rm = root_re.search(line)
        if rm:
            current_root = rm.group(1)
            continue
        bm = bytes_re.search(line)
        if bm and current_root is not None:
            nbytes = int(bm.group(1))
            if not pending_keys:
                raise AssertionError(f"Pack root {current_root} has no preceding keys")
            for key in pending_keys:
                if key in rules:
                    raise AssertionError(f"Duplicate key in weights.loom: {key}")
                rules[key] = (current_root, nbytes)
            pending_keys = []
            current_root = None

    if pending_keys or current_root is not None:
        raise AssertionError(
            f"Unpaired keys/root at end of weights.loom: keys={pending_keys}, root={current_root}"
        )
    return rules


def read_safetensors_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return {k: v for k, v in header.items() if k != "__metadata__"}


class WeightsPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.loom_text = WEIGHTS_LOOM.read_text(encoding="utf-8")
        self.rules = parse_weights_loom(self.loom_text)

    def test_exact_19_keys_roots_and_byte_lengths(self) -> None:
        self.assertEqual(len(self.rules), 19)
        self.assertEqual(self.rules, EXPECTED_PACKED_KEYS)

    def test_exact_key_matching_and_length_guard(self) -> None:
        # Must use full-string @equals matching (never prefix/suffix matching)
        # and @require exact byte-length validation inside @stage_pack.
        self.assertIn("func.def @equals(", self.loom_text)
        self.assertIn('func.decl import("input") @require(', self.loom_text)
        self.assertIn("func.call @require(%cond, %diag)", self.loom_text)
        self.assertEqual(self.loom_text.count("func.call @equals("), 19)
        for key in self.rules:
            self.assertFalse(key.startswith("encoder."), f"Unexpected encoder key: {key}")

    def test_all_pack_roots_defined_in_commands_cxx(self) -> None:
        cmd_text = COMMANDS_CXX.read_text(encoding="utf-8")
        roots = {root for root, _ in self.rules.values()}
        self.assertEqual(len(roots), 10)
        for root in sorted(roots):
            self.assertIn(root, cmd_text, f"Missing command root {root} in commands.cxx")

    def test_live_safetensors_headers_when_present(self) -> None:
        candidates = [
            REPO_ROOT / "parameter/speech_tokenizer.safetensors",
            REPO_ROOT / "parameter_06b/speech_tokenizer.safetensors",
            REPO_ROOT / "parameter_06b_base/speech_tokenizer.safetensors",
        ]
        present = [p for p in candidates if p.is_file()]
        if not present:
            self.skipTest("No local speech_tokenizer.safetensors files present")

        for sf_path in present:
            with self.subTest(safetensors=str(sf_path.relative_to(REPO_ROOT))):
                header = read_safetensors_header(sf_path)
                matched_keys = [k for k in header if k in self.rules]
                self.assertEqual(len(matched_keys), 19)
                for key, (_, expected_bytes) in self.rules.items():
                    self.assertIn(key, header, f"Missing {key} in {sf_path}")
                    meta = header[key]
                    self.assertEqual(meta["dtype"], "F32", f"Expected F32 for {key}")
                    start, end = meta["data_offsets"]
                    self.assertEqual(
                        end - start,
                        expected_bytes,
                        f"Byte length mismatch for {key} in {sf_path}",
                    )
                encoder_collisions = [
                    k for k in header if k.startswith("encoder.") and k in self.rules
                ]
                self.assertEqual(encoder_collisions, [])


if __name__ == "__main__":
    unittest.main()
