#!/usr/bin/env python3
"""Estimate the least time that a frame and the first audio need on Strix Halo, and write bench/roofline.json.

Nothing is timed. Bytes and FLOPs of each kernel group come from the tensor shapes and from the order in which the
programs run. A group takes the longer of its memory reads and its arithmetic, and its budget is that time / 0.9, as in
loom-roofline. Needs the tokenizers package and loom-skills in ../work.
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

# From program/model/model.h: the frames of the first and of a later codec call, and the old rows that a call computes
# again before and after the codec's transformer.
FIRST, CHUNK, LEFT, COMPACT = 8, 16, 72, 10
KV_BYTES = 28 * 2 * 8 * 128 * 2  # the talker's keys and values, per position
LONG_FRAMES = 274  # the long text in the README
F32 = 6.1e12  # multiply and add as two instructions: best of one simple loop on this machine
F32_DATASHEET = 40 * 64 * 2 * 2.9e9  # compute units, lanes, two instructions per cycle, clock
LOCAL_BW, LOCAL_BF16 = 226.7e9, 39.5e12  # measured on this machine at 66 to 69 W

LAYER = {"qkv": r"\.self_attn\.[qkv]_proj", "o": r"\.self_attn\.o_proj", "gate_up": r"\.mlp\.(gate|up)_proj",
         "down": r"\.mlp\.down_proj"}
# Kernel group and tensors of the codec, how often a tensor is applied per row, and which rows count: all in the window,
# those kept after the transformer, or only the new ones.
CODEC = [
    ("transformer", r"quantizer\..*output_proj|pre_conv|pre_transformer\..*proj", "window", 1),
    ("upsampling", r"upsample\.0\.0\.", "kept", 1),
    ("upsampling", r"upsample\.0\.1\.|upsample\.1\.0\.", "kept", 2),
    ("upsampling", r"upsample\.1\.1\.|decoder\.0\.", "kept", 4),
    ("transposed_convolutions", r"decoder\.1\.block\.1\.", "kept", 4),
    ("transposed_convolutions", r"decoder\.2\.block\.1\.", "kept", 32),
    ("transposed_convolutions", r"decoder\.3\.block\.1\.", "kept", 160),
    ("transposed_convolutions", r"decoder\.4\.block\.1\.", "kept", 640),
    ("residual_units", r"decoder\.1\.block\.[234]\.", "kept", 32),
    ("residual_units", r"decoder\.2\.block\.[234]\.", "kept", 160),
    ("residual_units", r"decoder\.3\.block\.[234]\.", "kept", 640),
    ("residual_units", r"decoder\.4\.block\.[234]\.", "kept", 1920),
    ("readout", r"decoder\.6\.", "new", 1920),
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


def one_token(tensors, prefix, passes=1, tokens=1):
    """The projections of one model. A BF16 weight has two bytes and takes two FLOPs for one token."""
    parts = {}
    for name, pattern in LAYER.items():
        size = 2 * sum(count for key, count in tensors.items() if key.startswith(prefix) and re.search(pattern, key))
        parts[name] = {"bytes": passes * size, "flops": tokens * size, "flops_rate": F32}
    return parts


def codec_call(tensors, window, rows, kept, new):
    """Bytes and FLOPs per kernel group of one codec call that computes the last `rows` rows of its window."""
    count = {"window": rows, "kept": kept, "new": new}
    parts = {}
    for name, size in tensors.items():
        for group, pattern, stage, times in CODEC:
            if name.startswith("decoder.") and re.search(pattern, name):
                part = parts.setdefault(group, {"bytes": 0, "flops": 0, "flops_rate": F32})
                part["bytes"] += 4 * size
                part["flops"] += 2 * size * times * count[stage]
                break
    keys = sum(min(row + 1, LEFT) for row in range(window - rows, window))
    parts["transformer"]["flops"] += 2 * 8 * 2 * 1024 * keys  # 8 layers, scores and values, 16 heads of 64
    return parts


def total(parts, times=1):
    """All groups as one."""
    return {"bytes": times * sum(part["bytes"] for part in parts.values()),
            "flops": times * sum(part.get("flops", 0) for part in parts.values()), "flops_rate": F32}


def row(metric, step, parts, **extra):
    """One row in the format of the other audio ports, with the budget of each group."""
    buckets, roof = bucket_roof(parts, BW, COMPUTE["flops"])
    local = bucket_roof(parts, LOCAL_BW, LOCAL_BF16)[1]
    overlapped = max(sum(part.get("bytes", 0) for part in parts.values()) / BW,
                     sum(part.get("flops", 0) / part.get("flops_rate", COMPUTE["flops"]) for part in parts.values()))
    for part in buckets.values():
        part["floor_ms"], part["budget_ms"] = round(part["floor_ms"], 4), round(part["floor_ms"] / 0.9, 4)
    return {"metric": metric, "step": step, "buckets": buckets, "floor_ms": round(1000 / roof, 3),
            "budget_ms": round(1000 / roof / 0.9, 3), "floor_ms_all_overlapped": round(1000 * overlapped, 3),
            "floor_ms_local_rates": round(1000 / local, 3), "roof_per_second": round(roof, 3),
            "target_per_second": round(0.9 * roof, 3), **extra}


def main():
    model, codec = elements("model.safetensors"), elements("speech_tokenizer.safetensors")
    talker = one_token(model, "talker.model.layers.")
    talker["head"] = {"bytes": 2 * model["talker.codec_head.weight"], "flops": 2 * model["talker.codec_head.weight"],
                      "flops_rate": F32}
    # 15 passes, one after the other. The first has two tokens.
    predictor = one_token(model, "talker.code_predictor.model.layers.", 15, 16)
    for name, key, tokens in (("input", "small_to_mtp_projection", 16), ("heads", "lm_head.0", 15)):
        size = 2 * model[f"talker.code_predictor.{key}.weight"]
        predictor[name] = {"bytes": 15 * size, "flops": tokens * size, "flops_rate": F32}

    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    prompts = {}
    for name, case in DEFAULT_CASES.items():
        instruction = f"<|im_start|>user\n{case['instructions']}<|im_end|>\n"
        prompts[name] = len(tokenizer.encode(instruction).ids) + len(tokenizer.encode(case["text"]).ids) + 11

    middle = prompts["long"] + LONG_FRAMES // 2
    call = codec_call(codec, LEFT + CHUNK, LEFT + CHUNK, COMPACT + CHUNK, CHUNK)
    fresh = total(codec_call(codec, LEFT + CHUNK, CHUNK, CHUNK, CHUNK))
    frame = {f"talker_{name}": part for name, part in talker.items()}
    frame["talker_attention"] = {"bytes": KV_BYTES * middle}
    frame.update({f"predictor_{name}": part for name, part in predictor.items()})
    frame.update({f"codec_{name}": dict(part, bytes=part["bytes"] // CHUNK, flops=part["flops"] // CHUNK)
                  for name, part in call.items()})
    rows = [row("frame", f"80 ms of audio in the middle of the long text (position {middle})", frame,
                codec_ms_without_repeated_rows=round(1000 * fresh["flops"] / CHUNK / F32, 4),
                codec_ms_at_datasheet_rate=round(1000 * total(call)["flops"] / CHUNK / F32_DATASHEET, 4))]
    rows[0]["real_time_factor"] = round(rows[0]["floor_ms"] / 80, 4)

    # The first audio needs the prefill, the codes of its frames and the codec. One frame is the least that can be heard,
    # and its codes need no talker step after the prefill.
    prompt, layers = prompts["long"], sum(talker[name]["bytes"] for name in LAYER)
    for metric, step, frames, steps in (
            ("first_audio", "the least: one frame", 1, 0),
            ("first_audio_4_frames", "first block of 4 frames, codec after the fourth talker step", 4, 4),
            ("first_audio_today", f"first block of {FIRST} frames, codec after talker step {FIRST}", FIRST, FIRST)):
        parts = {"prefill": {"bytes": layers + talker["head"]["bytes"],
                             "flops": layers * prompt + talker["head"]["flops"]},
                 "talker": total(talker, steps), "talker_attention": {
                     "bytes": KV_BYTES * sum(prompt + frame for frame in range(steps))},
                 "predictor": total(predictor, frames), "codec": total(codec_call(codec, *[frames] * 4))}
        rows.append(row(metric, step, {name: part for name, part in parts.items() if part["bytes"]},
                        prompt_tokens=prompt))

    result = {
        "scope": "Estimate on paper. No profile of this port exists yet.",
        "device": "gfx1151",
        "source": "https://github.com/loom-fun/loom-skills/blob/115655e4c1b4433520d5fdc50bf75b4087c05418/skills/loom-roofline/roofline.py#L426-L449",
        "power_mode": COMPUTE["label"],
        "bandwidth_Bps": BW,
        "bf16_flops_per_second": COMPUTE["flops"],
        "f32_flops_per_second": F32,
        "local_rates": {"bandwidth_Bps": LOCAL_BW, "bf16_flops_per_second": LOCAL_BF16, "power": "66 to 69 W"},
        "metrics": {
            "frame_ms": "Time from the first to the last block / frames after the first block. Row: frame.",
            "ttfa_ms": "Time from the request to the first audio. Row: first_audio.",
            "start_ms": "The earliest time after the request at which playback can start and never has to wait for a "
                        "block. Never less than ttfa_ms. Row: first_audio.",
            "rtf": "Total time / length of the audio. Follows from the other two.",
            "guards": "The same PCM as before the change, and the peak of the memory pool.",
        },
        "basis": "Bytes and FLOPs from the tensor shapes and the order of the programs. loom-roofline has no F32 rate, "
                 "so that one was measured on this machine with multiply and add as two instructions. It is the best of "
                 "one simple loop, and the hardware may do more. Every predictor pass reads its weights from memory: "
                 "they are five times the size of the 32 MB cache. The codec's repeated rows count as required, because "
                 "without them long texts would no longer give the same PCM.",
        "rows": rows,
        "end_to_end_target": {"frame_ms": rows[0]["budget_ms"], "ttfa_ms": rows[1]["budget_ms"],
                              "start_ms": rows[1]["budget_ms"], "rtf": round(rows[0]["budget_ms"] / 80, 3)},
        "missing": "Baseline and profile, F32 rate with fused multiply-add. Without a size so far: sampling, "
                   "normalization, Snake activations, the wait between dependent kernels, the codec's intermediate "
                   "results in memory, and transport.",
    }
    path = ROOT / "bench/roofline.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
    for item in rows:
        print(f"{item['metric']:32} {'':22} {item['floor_ms']:8.3f} ms, budget {item['budget_ms']:8.3f}, all overlapped "
              f"{item['floor_ms_all_overlapped']:8.3f}, local rates {item['floor_ms_local_rates']:8.3f}")
        for name, part in item["buckets"].items():
            print(f"  {name:30} {part['bytes'] / 1e6:9.1f} MB {part.get('flops', 0) / 1e9:7.2f} GFLOP "
                  f"{part['floor_ms']:8.3f} ms, budget {part['budget_ms']:8.3f}  {part['bound']}")


if __name__ == "__main__":
    main()
