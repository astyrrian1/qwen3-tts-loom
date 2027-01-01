#!/usr/bin/env python3
"""Count what a frame and the first audio need at least on Strix Halo, and write bench/roofline.json.

estimate_roofline.py PROFILE.json COMMIT FRAME_MS TTFA_MS

Bytes and operations of each kernel group come from the tensor shapes and from the order in which the programs run. The
times come from PROFILE.json: a profile of the text `long` of bench_tts.py, whose `kernels` maps each kernel to its launches
and their milliseconds. FRAME_MS and TTFA_MS are the medians of that text in a timing of the same COMMIT without a profile.
A group takes the longer of its memory reads and its arithmetic, and its budget is that time / 0.9, as in loom-roofline.
Needs the tokenizers package, the preset custom only.
"""
import json
from pathlib import Path
import re
import struct
import sys

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "test"))
from bench_tts import DEFAULT_CASES  # noqa: E402

RATES = {"bw": 228e9, "flops": 43.8e12, "f32": 6.1e12}
# From program/model/model.h: frames of the first and of a later codec call, and the old rows before and after the
# codec's transformer that a call computes again.
FIRST, CHUNK, LEFT, COMPACT = 2, 16, 72, 10
KV_ROW = 2 * 8 * 128 * 2  # keys and values of one position in one layer, in bytes
SCORES = 2 * 2 * 16 * 128  # scores and values of 16 heads, operations per pair of positions and layer
LAYER = {"q, k, v": r"\.self_attn\.[qkv]_proj", "o": r"\.self_attn\.o_proj", "gate, up": r"\.mlp\.(gate|up)_proj",
         "down": r"\.mlp\.down_proj"}
# Tokens that a layer of the codec needs before the first new sample, as in program/model/codec.cxx.
B4 = 6
B3 = (B4 + 78 + 2) // 3 + 1
B2 = (B3 + 78 + 3) // 4 + 1
B1 = (B2 + 78 + 4) // 5 + 1
DEC0 = (B1 + 78 + 7) // 8 + 1
UP1 = DEC0 + 12
UP0 = (UP1 + 1) // 2 + 6
# Codec groups: tensors, tokens per frame at which they are applied, and tokens needed before the new ones. A transposed
# convolution applies its weights once per input token, so its output tokens are divided by the stride.
CODEC = [
    ("codec transformer", r"quantizer\..*output_proj|pre_conv|pre_transformer\..*proj", 1, None),
    ("codec upsampling", r"upsample\.0\.0\.", 1, UP0 / 2), ("codec upsampling", r"upsample\.0\.1\.", 2, UP0 - 6),
    ("codec upsampling", r"upsample\.1\.0\.", 2, UP1 / 2), ("codec upsampling", r"upsample\.1\.1\.", 4, UP1 - 6),
    ("codec upsampling", r"decoder\.0\.", 4, DEC0),
    *[("codec transposed convolutions", rf"decoder\.{n}\.block\.1\.", scale, (reach + 78) / stride)
      for n, scale, stride, reach in ((1, 4, 8, B1), (2, 32, 5, B2), (3, 160, 4, B3), (4, 640, 3, B4))],
    *[("codec residual units", rf"decoder\.{n}\.block\.{unit}\.", scale, reach + more)
      for n, scale, reach in ((1, 32, B1), (2, 160, B2), (3, 640, B3), (4, 1920, B4))
      for unit, more in ((2, 72), (3, 54), (4, 0))],
    ("codec readout", r"decoder\.6\.", 1920, 0),
]
# Kernels of each group, the first match counts. The server packs the codec's weights once when it loads them: left out.
LOAD = r"pack_(tc|c7)_kernel|noop"
PREFILL = [("gate and up", r"lin_(gate|up)$"), ("down", r"lin_down$"), ("q, k, v and o", r"lin_(q|kv|o)$"),
           ("attention and small kernels", r"lin_tp\d$|tts_prefill|^qwen_tts_dec_(attn_weights|attn_values|swiglu|rmsnorm|q_prepare|kv_prepare)$")]
FRAME = [
    ("talker q, k, v", r"lin_talker_qkv"), ("talker gate, up", r"lin_talker_gateup"), ("talker o", r"lin_o_"),
    ("talker down", r"lin_down_"), ("talker head", r"lin_codec_head"), ("predictor q, k, v", r"lin_pred_qkv"),
    ("predictor gate, up", r"lin_pred_gateup"), ("predictor o", r"lin_po"), ("predictor down", r"lin_pdown"),
    ("predictor input", r"mtp"), ("predictor heads", r"lin_plm"), ("attention", r"rope_attn"), ("sampler", r"tts_sample"),
    ("codec residual units", r"^tts_codec_(b\d_r_|snake_)"), ("codec transposed convolutions", r"^tts_codec_b\d_tc"),
    ("codec upsampling", r"^tts_codec_(up\d|cn|dec0)"), ("codec readout", r"^tts_codec_readout"),
    ("codec transformer", r"^tts_codec_"), ("norms, sums and copies", r""),
]


def elements(name):
    """Number of elements of each tensor with two or more dimensions in a checkpoint."""
    with (ROOT / "parameter" / name).open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    result = {}
    for key, info in header.items():
        if key != "__metadata__" and len(info["shape"]) > 1:
            result[key] = 1
            for length in info["shape"]:
                result[key] *= length
    return result


def projections(tensors, prefix, passes=1, tokens=1):
    """The projections of one model. A BF16 weight has two bytes and takes two operations per token."""
    parts = {}
    for name, pattern in LAYER.items():
        size = 2 * sum(count for key, count in tensors.items() if key.startswith(prefix) and re.search(pattern, key))
        parts[name] = {"bytes": passes * size, "flops": tokens * size, "flops_rate": "f32"}
    return parts


def codec_call(tensors, context, new):
    """Bytes and operations per group of one codec call with `new` frames after `context` frames."""
    window = (LEFT if context else 0) + new
    parts = {}
    for name, size in tensors.items():
        for group, pattern, scale, before in CODEC:
            if name.startswith("decoder.") and re.search(pattern, name):
                rows = window if before is None else scale * new + min(before, scale * context)
                part = parts.setdefault(group, {"bytes": 0, "flops": 0, "flops_rate": "f32"})
                part["bytes"] += 4 * size
                part["flops"] += round(2 * size * rows)
                break
    parts["codec transformer"]["flops"] += 2 * 8 * 2 * 1024 * sum(min(row + 1, LEFT) for row in range(window))
    return parts


def total(parts, times=1):
    """All groups as one."""
    return {"bytes": times * sum(part["bytes"] for part in parts.values()),
            "flops": times * sum(part.get("flops", 0) for part in parts.values()), "flops_rate": "f32"}


def row(metric, step, measured, buckets, **extra):
    """One row. Every group gets its limit, its budget and what it takes above the budget."""
    floors = 0.0
    for part in buckets.values():
        reads = 1e3 * part.get("bytes", 0) / RATES["bw"]
        sums = 1e3 * part.get("flops", 0) / RATES[part.get("flops_rate", "flops")]
        known = "bytes" in part or "flops" in part
        floor = max(reads, sums) if known else None
        floors += floor or 0
        part["measured_ms"] = round(part["measured_ms"], 3)
        part["floor_ms"] = round(floor, 3) if known else None
        if known:
            part.update(budget_ms=round(floor / 0.9, 3), over_budget_ms=round(max(0, part["measured_ms"] - floor / 0.9), 3),
                        bound="bandwidth" if reads >= sums else "compute")
    return {"metric": metric, "step": step, "measured_ms": measured, "floor_ms": round(floors, 3),
            "budget_ms": round(floors / 0.9, 3), "over_budget_ms": round(max(0, measured - floors / 0.9), 3),
            "roof": round(1e3 / floors, 2), "target": round(900 / floors, 2), **extra, "buckets": buckets}


def main():
    profile, commit = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]
    frame_ms, ttfa_ms = map(float, sys.argv[3:5])
    model, codec = elements("model.safetensors"), elements("speech_tokenizer.safetensors")
    frames = round(profile["request"]["audio_seconds"] / 0.08)

    talker = projections(model, "talker.model.layers.")
    head = 2 * model["talker.codec_head.weight"]
    talker["head"] = {"bytes": head, "flops": head, "flops_rate": "f32"}
    # 15 passes, one after the other. The first has two tokens.
    predictor = projections(model, "talker.code_predictor.model.layers.", 15, 16)
    for name, key, tokens in (("input", "small_to_mtp_projection", 16), ("heads", "lm_head.0", 15)):
        size = 2 * model[f"talker.code_predictor.{key}.weight"]
        predictor[name] = {"bytes": 15 * size, "flops": tokens * size, "flops_rate": "f32"}

    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    case = DEFAULT_CASES["long"]
    prompt = (len(tokenizer.encode(f"<|im_start|>user\n{case['instructions']}<|im_end|>\n").ids)
              + len(tokenizer.encode(case["text"]).ids) + 11)
    middle = prompt + frames // 2

    # Times. A kernel with one launch more than there are frames also ran once in the prefill.
    prefill, frame, kernel_of = {}, {}, {}
    for kernel, (count, ms) in profile["kernels"].items():
        if re.search(LOAD, kernel):
            continue
        group = next((name for name, pattern in PREFILL if re.search(pattern, kernel)), None)
        if group:
            prefill[group] = prefill.get(group, 0) + ms
            continue
        group = next(name for name, pattern in FRAME if re.search(pattern, kernel))
        if count == frames + 1:
            prefill["attention and small kernels"] = prefill.get("attention and small kernels", 0) + ms / count
            ms *= frames / count
        frame[group] = frame.get(group, 0) + ms / frames
        kernel_of.setdefault(group, []).append((ms / frames, kernel))

    buckets = {f"talker {name}": part for name, part in talker.items()}
    buckets.update({f"predictor {name}": part for name, part in predictor.items()})
    buckets.update({name: dict(part, bytes=part["bytes"] // CHUNK, flops=part["flops"] // CHUNK)
                    for name, part in codec_call(codec, COMPACT, CHUNK).items()})
    buckets["attention"] = {"bytes": KV_ROW * (28 * middle + 5 * sum(range(2, 16))),
                            "flops": SCORES * (28 * (middle + 1) + 5 * sum(range(1, 17))), "flops_rate": "f32"}
    buckets["sampler"] = {"bytes": 2 * (15 * 2048 + 3072)}
    buckets["norms, sums and copies"] = {"bytes": 2 * 16 * 2048}
    basis = {
        "talker": "28 layers, BF16 weights read once per frame.",
        "predictor": "5 layers, 15 passes one after the other, the first with two tokens. The weights are five times the "
                     "size of the 32 MB cache, so every pass reads them from memory.",
        "codec": "F32 weights read once per call of 16 frames. Operations only for the tokens that the new samples look "
                 "back to, and for 72 old frames in the transformer, which the same PCM needs.",
        "attention": f"Keys and values of the talker at position {middle} and of the predictor. Not in the limit: 103 "
                     "launches that wait for each other. An empty launch takes 1.35 us, so 0.14 ms, and one kernel for a "
                     "whole layer would save most of them.",
        "sampler": "The BF16 scores of 15 predictor and 1 talker samplings, each read once. They come from a cache, so "
                   "this is an upper value, 0.0003 ms. What is measured is the search in them, in 16 launches of one workgroup.",
        "norms, sums and copies": "Only the 16 embedding rows that must come from memory, 0.0003 ms. The vectors passed from kernel "
                                  "to kernel stay in the caches and are not counted. 8 of the 9 kernels are one workgroup "
                                  "of 32 lanes.",
    }
    for name, part in buckets.items():
        part["measured_ms"] = frame[name]
        part["basis"] = basis.get(name) or basis[name.split()[0]]
    buckets["outside the kernels"] = {"measured_ms": frame_ms - sum(frame.values()), "floor_ms": None, "basis":
                                      "Waits between launches and the host: the row minus all kernels. Not measured by "
                                      "itself. The row comes from a run without a profile, the kernels from one with it."}
    rows = [row("frame_ms", f"80 ms of audio in the middle of the text `long` (position {middle})", frame_ms, buckets)]

    # The program sends a first block of 2 frames: the prefill, two frames of predictor and talker, one codec call.
    layers = {name: talker[name]["bytes"] for name in LAYER}
    pairs = prompt * (prompt + 1) // 2
    first = {f"prefill {name}": {"bytes": sum(layers[key] for key in keys), "flops": prompt * sum(layers[key] for key in keys),
                                 "measured_ms": prefill[name], "basis": text}
             for name, keys, text in (
                 ("gate and up", ("gate, up",), f"BF16 weights read once for all {prompt} tokens, products on the matrix unit. "
                                                "The program takes 64 tokens at a time and reads them twice."),
                 ("down", ("down",), "As gate and up."), ("q, k, v and o", ("q, k, v", "o"), "As gate and up."))}
    projection = 2 * (model["talker.text_projection.linear_fc1.weight"] + model["talker.text_projection.linear_fc2.weight"])
    first["prefill attention and small kernels"] = {
        "bytes": projection + head + 28 * KV_ROW * prompt, "flops": 28 * SCORES * pairs, "flops_rate": "f32",
        "measured_ms": prefill["attention and small kernels"],
        "basis": "Weights of the text projection and of the head read once, keys and values written once, and the scores "
                 "and values of the attention."}
    two = total({**talker, **{f"predictor {name}": part for name, part in predictor.items()}}, FIRST)
    two["bytes"] += KV_ROW * (28 * sum(prompt + step for step in range(FIRST)) + 5 * sum(range(2, 16)) * FIRST)
    codec_ms = sum(ms for name, ms in frame.items() if name.startswith("codec"))
    two.update(measured_ms=FIRST * (sum(frame.values()) - codec_ms), basis="Two talker steps and 30 predictor passes, each "
               "with its weights from memory. The time is the mean of a frame of the whole text. At its start the attention "
               "has fewer positions to read.")
    call = total(codec_call(codec, 0, FIRST))
    call.update(measured_ms=ttfa_ms - sum(part["measured_ms"] for part in first.values()) - two["measured_ms"],
                basis="The limit is that of the codec call alone: F32 weights read once. The time is the row minus the other "
                      "groups, because the profile has the codec only as a sum over all 20 calls. So it contains waits and host.")
    first.update({"talker and predictor, 2 frames": two, "codec call of 2 frames, waits and host": call})
    rows.append(row("ttfa_ms", f"from the request to the first block of 2 frames, text `long` with {prompt} tokens", ttfa_ms, first))

    result = {
        "device": "gfx1151 (Strix Halo)", "power_mode": "85 W", "rates": RATES,
        "rates_source": {
            "bw": "Preset of loom-roofline for this device. 226.7e9 was measured here.",
            "flops": "Preset of loom-roofline for 85 W. One run here gave 39.5e12 at 66 to 69 W.",
            "f32": "Measured here with one simple loop, multiply and add as two instructions. The unit may do more, so every "
                   "limit that rests on it may be lower."},
        "measured": {"commit": commit, "profile": "trial t11, preset custom, text `long`, seed 0: the rows are medians of "
                     "three runs, the groups come from one profile", "date": "2027-01-01"},
        "metrics": rows,
        "notes": [
            "Only the preset custom (1.7B, BF16) is counted and measured. The other presets have no table.",
            "start_ms, the earliest start at which playback never waits for a block, equals ttfa_ms in all three texts. rtf "
            "follows from the two rows.",
            "With a first block of one frame, the least that can be heard, the limit of ttfa_ms would be "
            f"{1e3 * (sum(layers.values()) + head + total(predictor)['bytes'] + call['bytes']) / RATES['bw']:.1f} ms.",
            "The limits of the codec groups rest on the F32 rate. The unit may do more, so they may be too high.",
            "The codec's intermediate results are not counted. In its last layers they are larger than the weights.",
            "The launch of a kernel is in no limit.",
            "No kernel above 1 % of its row runs with one lane per workgroup. They have 32, 128 or 256 lanes."],
    }
    path = ROOT / "bench/roofline.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
    for item in rows:
        print(f"{item['metric']}: {item['measured_ms']} ms, limit {item['floor_ms']}, budget {item['budget_ms']}")
        for name, part in sorted(item["buckets"].items(), key=lambda pair: -(pair[1].get("over_budget_ms") or 0)):
            print(f"  {name:42} {part['measured_ms']:7.3f}  limit {part['floor_ms'] if part['floor_ms'] is not None else '-':>7}"
                  f"  over {part.get('over_budget_ms', '-'):>7}  {part.get('bound', '')}")
    for name, items in kernel_of.items():
        for ms, kernel in items:
            if ms > 0.01 * frame_ms:
                print(f"over 1 %: {ms:.3f} {kernel}")


if __name__ == "__main__":
    main()
