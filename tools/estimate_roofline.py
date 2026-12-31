#!/usr/bin/env python3
"""Estimate the least time a frame and the first audio need on Strix Halo, and write bench/roofline.json.

Nothing is timed. Bytes and FLOPs come from the tensor shapes and from the order in which the programs run. Each part
takes the longer of its memory reads and its arithmetic. Needs the tokenizers package and loom-skills in ../work.
"""
import json
from pathlib import Path
import re
import struct
import sys

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "test"), str(ROOT.parent / "work/loom-skills/skills/loom-roofline")]
from bench_tts import DEFAULT_CASES  # noqa: E402
from roofline import BW, COMPUTE, bucket_roof  # noqa: E402

# From program/model/model.h: new frames of the first and of a later codec call, old rows repeated before and after
# the codec's transformer.
FIRST, CHUNK, LEFT, COMPACT = 8, 16, 72, 10
KV_BYTES = 28 * 2 * 8 * 128 * 2  # the talker's keys and values, per position
LONG_FRAMES = 274  # the long text in the README
F32 = 6.1e12  # multiply and add as two instructions: best of one simple loop on this machine
F32_DATASHEET = 40 * 64 * 2 * 2.9e9  # compute units, lanes, two instructions per cycle, clock
LOCAL_BW, LOCAL_BF16 = 226.7e9, 39.5e12  # measured on this machine at 66 to 69 W

# How often a codec tensor is applied per row, and which rows count: all in the window, those kept after the
# transformer, or only the new ones.
APPLIED = [
    (r"quantizer\..*output_proj|pre_conv|pre_transformer\..*proj", "window", 1),
    (r"upsample\.0\.0\.", "kept", 1),
    (r"upsample\.0\.1\.|upsample\.1\.0\.", "kept", 2),
    (r"upsample\.1\.1\.|decoder\.0\.|decoder\.1\.block\.1\.", "kept", 4),
    (r"decoder\.1\.block\.[234]\.|decoder\.2\.block\.1\.", "kept", 32),
    (r"decoder\.2\.block\.[234]\.|decoder\.3\.block\.1\.", "kept", 160),
    (r"decoder\.3\.block\.[234]\.|decoder\.4\.block\.1\.", "kept", 640),
    (r"decoder\.4\.block\.[234]\.", "kept", 1920),
    (r"decoder\.6\.", "new", 1920),
]


def elements(name):
    """Number of elements of each tensor with two or more dimensions in a checkpoint."""
    with (ROOT / "parameter" / name).open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    result = {}
    for key, info in header.items():
        if key != "__metadata__" and len(info["shape"]) > 1:
            count = 1
            for length in info["shape"]:
                count *= length
            result[key] = count
    return result


def codec_call(tensors, window, rows, kept, new):
    """Bytes and FLOPs of one codec call that computes the last `rows` rows of its window."""
    count = {"window": rows, "kept": kept, "new": new}
    used, products = 0, 0
    for name, size in tensors.items():
        for pattern, stage, times in APPLIED:
            if name.startswith("decoder.") and re.search(pattern, name):
                used += size
                products += size * times * count[stage]
                break
    keys = sum(min(row + 1, LEFT) for row in range(window - rows, window))
    products += 8 * 2 * 1024 * keys  # attention: 8 layers, scores and values, 16 heads of 64
    return {"bytes": 4 * used, "flops": 2 * products, "flops_rate": F32}


def row(metric, step, parts, **extra):
    """One row in the format of the other audio ports."""
    buckets, roof = bucket_roof(parts, BW, COMPUTE["flops"])
    local = bucket_roof(parts, LOCAL_BW, LOCAL_BF16)[1]
    for part in buckets.values():
        part["floor_ms"] = round(part["floor_ms"], 4)
    return {"metric": metric, "step": step, "buckets": buckets, "floor_ms": round(1000 / roof, 3),
            "budget_ms": round(1000 / roof / 0.9, 3), "floor_ms_local_rates": round(1000 / local, 3),
            "roof_per_second": round(roof, 3), "target_per_second": round(0.9 * roof, 3), **extra}


def main():
    model, codec = elements("model.safetensors"), elements("speech_tokenizer.safetensors")
    layers = 2 * sum(size for name, size in model.items() if name.startswith("talker.model.layers."))
    head = 2 * model["talker.codec_head.weight"]
    predictor = 2 * (sum(size for name, size in model.items() if name.startswith("talker.code_predictor.model.layers."))
                     + model["talker.code_predictor.small_to_mtp_projection.weight"]
                     + model["talker.code_predictor.lm_head.0.weight"])
    # A BF16 weight has two bytes and takes two FLOPs, so for one token FLOPs equal bytes. The first of the
    # predictor's 15 passes has two tokens.
    talker = {"bytes": layers + head, "flops": layers + head, "flops_rate": F32}
    codes = {"bytes": 15 * predictor, "flops": 16 * predictor, "flops_rate": F32}

    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    prompts = {}
    for name, case in DEFAULT_CASES.items():
        instruction = f"<|im_start|>user\n{case['instructions']}<|im_end|>\n"
        prompts[name] = len(tokenizer.encode(instruction).ids) + len(tokenizer.encode(case["text"]).ids) + 11

    call = codec_call(codec, LEFT + CHUNK, LEFT + CHUNK, COMPACT + CHUNK, CHUNK)
    fresh = codec_call(codec, LEFT + CHUNK, CHUNK, CHUNK, CHUNK)
    middle = prompts["long"] + LONG_FRAMES // 2
    rows = [row("frame", f"80 ms of audio in the middle of the long text (position {middle})", {
        "talker": talker,
        "talker_kv": {"bytes": KV_BYTES * middle},
        "predictor": codes,
        "codec": dict(call, bytes=call["bytes"] // CHUNK, flops=call["flops"] // CHUNK),
    }, codec_ms_without_repeated_rows=round(1000 * fresh["flops"] / CHUNK / F32, 4),
        codec_ms_at_datasheet_rate=round(1000 * call["flops"] / CHUNK / F32_DATASHEET, 4))]
    rows[0]["real_time_factor"] = round(rows[0]["floor_ms"] / 80, 4)
    for name, prompt in prompts.items():
        rows.append(row(f"first_audio_{name}", f"prefill, {FIRST} frames and the first codec call", {
            "prefill": {"bytes": layers + head, "flops": layers * prompt + head},
            "talker": dict(talker, bytes=FIRST * talker["bytes"], flops=FIRST * talker["flops"]),
            "talker_kv": {"bytes": KV_BYTES * sum(prompt + frame for frame in range(FIRST))},
            "predictor": dict(codes, bytes=FIRST * codes["bytes"], flops=FIRST * codes["flops"]),
            "codec": codec_call(codec, FIRST, FIRST, FIRST, FIRST),
        }, prompt_tokens=prompt))

    result = {
        "scope": "Estimate on paper. No profile of this port exists yet.",
        "device": "gfx1151",
        "source": "https://github.com/loom-fun/loom-skills/blob/115655e4c1b4433520d5fdc50bf75b4087c05418/skills/loom-roofline/roofline.py#L426-L449",
        "power_mode": COMPUTE["label"],
        "bandwidth_Bps": BW,
        "bf16_flops_per_second": COMPUTE["flops"],
        "f32_flops_per_second": F32,
        "local_rates": {"bandwidth_Bps": LOCAL_BW, "bf16_flops_per_second": LOCAL_BF16, "power": "66 to 69 W"},
        "basis": "Bytes and FLOPs from the tensor shapes and the order of the programs. loom-roofline has no F32 rate, "
                 "so that one was measured on this machine with multiply and add as two instructions. It is the best of "
                 "one simple loop, and the hardware may do more. Every predictor pass reads its weights from memory: "
                 "they are five times the size of the 32 MB cache. The codec's repeated rows count as required, because "
                 "without them long texts would no longer give the same PCM.",
        "rows": rows,
        "end_to_end_target": None,
        "missing": "Baseline and profile, F32 rate with fused multiply-add, sampling, normalization, Snake activations, "
                   "the codec's intermediate results in memory, scheduling and transport.",
    }
    path = ROOT / "bench/roofline.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
    for item in rows:
        print(f"{item['metric']:20} {item['floor_ms']:8.3f} ms, local rates {item['floor_ms_local_rates']:8.3f} ms")
        for name, part in item["buckets"].items():
            print(f"  {name:18} {part.get('bytes', 0) / 1e6:9.1f} MB {part.get('flops', 0) / 1e9:8.2f} GFLOP "
                  f"{part['floor_ms']:9.3f} ms  {part['bound']}")


if __name__ == "__main__":
    main()
