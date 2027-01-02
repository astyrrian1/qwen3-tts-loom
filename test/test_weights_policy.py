#!/usr/bin/env python3
# Copyright 2026 stellarmuppet
# SPDX-License-Identifier: Apache-2.0
"""Verify all five program/model/weights*.loom load-time packing policies."""

from __future__ import annotations

import json
import re
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMANDS_CXX = REPO_ROOT / "program/model/commands.cxx"
COMMANDS_Q4_CXX = REPO_ROOT / "program/model/commands_q4.cxx"
CODEC_CXX = REPO_ROOT / "program/model/codec.cxx"
Q8_CXX = REPO_ROOT / "program/model/q8.cxx"
Q4_CXX = REPO_ROOT / "program/model/q4.cxx"

# Expected (safetensors key, packer command root, exact F32 byte length).
EXPECTED_PACKED_KEYS: dict[str, tuple[str, int]] = {
    "decoder.upsample.0.0.conv.weight": ("qwen_tts_pack_tc_1024x1024x2", 1024 * 1024 * 2 * 4),
    "decoder.upsample.1.0.conv.weight": ("qwen_tts_pack_tc_1024x1024x2", 1024 * 1024 * 2 * 4),
    "decoder.decoder.1.block.1.conv.weight": ("qwen_tts_pack_tc_1536x768x16", 1536 * 768 * 16 * 4),
    "decoder.decoder.2.block.1.conv.weight": ("qwen_tts_pack_tc_768x384x10", 768 * 384 * 10 * 4),
    "decoder.decoder.3.block.1.conv.weight": ("qwen_tts_pack_tc_384x192x8", 384 * 192 * 8 * 4),
    "decoder.decoder.4.block.1.conv.weight": ("qwen_tts_pack_tc_192x96x6", 192 * 96 * 6 * 4),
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

EXPECTED_PWCONV_KEYS: dict[str, tuple[str, int]] = {
    "decoder.upsample.0.1.pwconv1.weight": ("qwen_tts_pack_f16_4096x1024", 4096 * 1024 * 4),
    "decoder.upsample.1.1.pwconv1.weight": ("qwen_tts_pack_f16_4096x1024", 4096 * 1024 * 4),
    "decoder.upsample.0.1.pwconv2.weight": ("qwen_tts_pack_f16_1024x4096", 1024 * 4096 * 4),
    "decoder.upsample.1.1.pwconv2.weight": ("qwen_tts_pack_f16_1024x4096", 1024 * 4096 * 4),
}

ALL_POLICIES = [
    ("weights.loom", 0, False, False, False, 19, 10),
    ("weights_q8.loom", 1, True, False, False, 19, 16),
    ("weights_q4.loom", 2, True, True, False, 19, 17),
    ("weights_q4_c16.loom", 3, True, True, True, 23, 19),
    ("weights_q4_c16_p4.loom", 4, True, True, True, 23, 19),
]


def parse_codec_rules(text: str) -> dict[str, tuple[str, int]]:
    # Restrict to @prepare_weight body so linear rules don't mix in.
    marker = "func.def public @prepare_weight("
    body = text[text.index(marker):] if marker in text else text
    rules: dict[str, tuple[str, int]] = {}
    pending_keys: list[str] = []
    current_root: str | None = None
    key_re = re.compile(r'buffer\.constant\s+utf8\("(decoder\.[^"]+)"\)')
    root_re = re.compile(r'%root\s*=\s*buffer\.constant\s+utf8\("(qwen_tts_pack_[^"]+)"\)')
    bytes_re = re.compile(r'%bytes\s*=\s*scalar\.constant\s+(\d+)\s*:\s*i64')
    for line in body.splitlines():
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
                    raise AssertionError(f"Duplicate key: {key}")
                rules[key] = (current_root, nbytes)
            pending_keys = []
            current_root = None
    if pending_keys or current_root is not None:
        raise AssertionError(f"Unpaired keys/root: keys={pending_keys}, root={current_root}")
    return rules


def parse_all_pack_roots(text: str) -> set[str]:
    return set(re.findall(r'utf8\("(qwen_tts_pack_[a-zA-Z0-9_]+)"\)', text))


def read_safetensors_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return {k: v for k, v in header.items() if k != "__metadata__"}


def _expected_f16_codec_rules() -> dict[str, tuple[str, int]]:
    out = {}
    for k, (root, nb) in EXPECTED_PACKED_KEYS.items():
        f16_root = root.replace("pack_tc_", "pack_tc_f16_").replace("pack_c7_", "pack_c7_f16_")
        out[k] = (f16_root, nb)
    out.update(EXPECTED_PWCONV_KEYS)
    return out


class WeightsPolicyTest(unittest.TestCase):
    def _defined_roots_for(self, quant: int) -> str:
        # Combine command sources and included kernel/packer files for that quant level.
        files = [CODEC_CXX, COMMANDS_CXX if quant <= 1 else COMMANDS_Q4_CXX]
        if quant >= 1:
            files.append(Q8_CXX)
        if quant >= 2:
            files.append(Q4_CXX)
        return "\n".join(p.read_text(encoding="utf-8") for p in files)

    def test_all_five_policies_exact_codec_sets_and_guards(self) -> None:
        f16_expected = _expected_f16_codec_rules()
        for fname, wq, has_q8, has_q4, is_f16_codec, codec_count, total_root_count in ALL_POLICIES:
            with self.subTest(policy=fname):
                path = REPO_ROOT / "program/model" / fname
                text = path.read_text(encoding="utf-8")
                codec_rules = parse_codec_rules(text)
                expected_codec = f16_expected if is_f16_codec else EXPECTED_PACKED_KEYS
                self.assertEqual(len(codec_rules), codec_count)
                self.assertEqual(codec_rules, expected_codec)

                # Must use full-string @equals matching for codec keys and @require byte guards.
                self.assertIn("func.def @equals(", text)
                self.assertIn('func.decl import("input") @require(', text)
                self.assertIn("func.call @require(%cond, %diag)", text)
                for key in codec_rules:
                    self.assertFalse(key.startswith("encoder."), f"Unexpected encoder key: {key}")

                # Header comment must match tts.weight_quant value (no copy-paste drift).
                if wq > 0:
                    self.assertIn(f"tts.weight_quant == {wq}", text)

                roots = parse_all_pack_roots(text)
                self.assertEqual(len(roots), total_root_count, sorted(roots))
                if has_q8:
                    self.assertTrue(any("_q8_" in r for r in roots))
                else:
                    self.assertFalse(any("_q8_" in r for r in roots))
                if has_q4:
                    self.assertTrue(any("_q4_" in r for r in roots))
                else:
                    self.assertFalse(any("_q4_" in r for r in roots))

                defined = self._defined_roots_for(wq)
                for root in sorted(roots):
                    self.assertRegex(defined, rf"\b{re.escape(root)}\b", f"Missing command root {root} for {fname}")

    def test_q4_predictor_roots_only_in_p4(self) -> None:
        p4_only = {"qwen_tts_pack_q4_1048576", "qwen_tts_pack_q4_3145728"}
        for fname in ("weights_q4.loom", "weights_q4_c16.loom"):
            roots = parse_all_pack_roots((REPO_ROOT / "program/model" / fname).read_text(encoding="utf-8"))
            self.assertEqual(roots & p4_only, set(), fname)
        p4_roots = parse_all_pack_roots((REPO_ROOT / "program/model/weights_q4_c16_p4.loom").read_text(encoding="utf-8"))
        self.assertTrue(p4_only.issubset(p4_roots))

    def test_live_safetensors_headers_when_present(self) -> None:
        candidates = [
            REPO_ROOT / "parameter/speech_tokenizer.safetensors",
            REPO_ROOT / "parameter_06b/speech_tokenizer.safetensors",
            REPO_ROOT / "parameter_06b_base/speech_tokenizer.safetensors",
        ]
        present = [p for p in candidates if p.is_file()]
        if not present:
            self.skipTest("No local speech_tokenizer.safetensors files present")

        f16_expected = _expected_f16_codec_rules()
        for sf_path in present:
            header = read_safetensors_header(sf_path)
            for label, rules in (("f32", EXPECTED_PACKED_KEYS), ("f16", f16_expected)):
                with self.subTest(safetensors=str(sf_path.relative_to(REPO_ROOT)), codec=label):
                    matched_keys = [k for k in header if k in rules]
                    self.assertEqual(len(matched_keys), len(rules))
                    for key, (_, expected_bytes) in rules.items():
                        self.assertIn(key, header, f"Missing {key} in {sf_path}")
                        meta = header[key]
                        self.assertEqual(meta["dtype"], "F32", f"Expected F32 for {key}")
                        start, end = meta["data_offsets"]
                        self.assertEqual(end - start, expected_bytes, f"Byte mismatch for {key}")
                    encoder_collisions = [
                        k for k in header if k.startswith("encoder.") and k in rules
                    ]
                    self.assertEqual(encoder_collisions, [])

    def test_live_linear_counts_when_present(self) -> None:
        # 1.7B has 248 Talker+Predictor linear tensors; 0.6B has 247 (no small_to_mtp_projection).
        cases = [
            (REPO_ROOT / "parameter/model.safetensors", 248),
            (REPO_ROOT / "parameter_06b/model.safetensors", 247),
            (REPO_ROOT / "parameter_06b_base/model.safetensors", 247),
        ]
        present = [(p, n) for p, n in cases if p.is_file()]
        if not present:
            self.skipTest("No local model.safetensors files present")

        lin_re = re.compile(
            r"^(talker\.model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight"
            r"|talker\.code_predictor\.model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight"
            r"|talker\.code_predictor\.lm_head\.\d+\.weight"
            r"|talker\.code_predictor\.small_to_mtp_projection\.weight"
            r"|talker\.codec_head\.weight)$"
        )
        for sf_path, expected_count in present:
            with self.subTest(model=str(sf_path.relative_to(REPO_ROOT))):
                header = read_safetensors_header(sf_path)
                matched = [k for k in header if lin_re.match(k)]
                self.assertEqual(len(matched), expected_count)


if __name__ == "__main__":
    unittest.main()
