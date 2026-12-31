#!/usr/bin/env python3
"""Add to bench/roofline.json what each kernel group took. Run it after estimate_roofline.py.

add_profile.py PROFILE.json COMMIT

The profile is one of the long text. Its `kernels` maps each kernel to its launches and their milliseconds, and its
`metrics` come from the same request without a profile.
"""
import json
from pathlib import Path
import re
import sys

# The first match counts. Weights are packed once, when the server loads them: left out.
GROUPS = [
    ("load", r"pack_(tc|c7)_kernel"),
    ("prefill", r"lin_(q|kv|o|gate|up|down|tp\d)$|tts_prefill"
                r"|qwen_tts_dec_(attn_weights|attn_values|swiglu|rmsnorm|q_prepare|kv_prepare)$"),
    ("talker_qkv", r"lin_talker_qkv"), ("talker_gate_up", r"lin_talker_gateup"), ("talker_o", r"lin_o_"),
    ("talker_down", r"lin_down_"), ("talker_head", r"lin_codec_head"), ("predictor_qkv", r"lin_(pred_qkv|pq|pkv)"),
    ("predictor_gate_up", r"lin_(pred_gateup|pgate|pup)"), ("predictor_o", r"lin_po"),
    ("predictor_down", r"lin_pdown"), ("predictor_input", r"mtp"), ("predictor_heads", r"lin_plm"),
    ("attention", r"rope_attn"), ("sampler", r"tts_sample"),
    ("codec_residual_units", r"^tts_codec_(b\d_r_|snake_)"), ("codec_transposed_convolutions", r"^tts_codec_b\d_tc"),
    ("codec_upsampling", r"^tts_codec_(up\d|cn|dec0)"), ("codec_readout", r"^tts_codec_readout"),
    ("codec_transformer", r"^tts_codec_"),
]
KV_ROW = 2 * 8 * 128 * 2  # keys and values of one position in one layer, in bytes
ATTENTION_FLOPS = 2 * 2 * 16 * 128  # scores and values of 16 heads, per position and layer


def main():
    path = Path(__file__).resolve().parent.parent / "bench/roofline.json"
    result, profile, commit = json.loads(path.read_text()), json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]
    rows = {row["metric"]: row for row in result["rows"]}
    frame = rows["frame"]

    # The estimate counts only the talker's keys and values. Add the predictor's, 5 layers at positions 2 to 15, and
    # the arithmetic of both. The predictor's first pass has two tokens.
    size = frame["buckets"].pop("talker_attention")["bytes"]
    position = size // (28 * KV_ROW)
    size += 5 * KV_ROW * sum(range(2, 16))
    flops = ATTENTION_FLOPS * (28 * (position + 1) + 5 * sum(range(1, 17)))
    floor = 1000 * max(size / result["bandwidth_Bps"], flops / result["f32_flops_per_second"])
    frame["buckets"]["attention"] = {
        "bytes": size, "flops": flops, "flops_rate": result["f32_flops_per_second"], "floor_ms": round(floor, 4),
        "bound": "bandwidth", "budget_ms": round(floor / 0.9, 4), "floor_complete": False,
        "missing": "98 launches per frame, each waiting for the one before: start and end of a launch, norm, rotary "
                   "position and softmax. None of them has been timed on its own."}

    times = {}
    for kernel, (_, ms) in profile["kernels"].items():
        group = next((group for group, pattern in GROUPS if re.search(pattern, kernel)), "small_kernels")
        times[group] = times.get(group, 0) + ms
    times.pop("load", None)
    prefill, frames = times.pop("prefill"), profile["request"]["audio_seconds"] / 0.08
    times = {group: ms / frames for group, ms in times.items()}
    for buckets, measured in ((frame["buckets"], times), (rows["first_audio"]["buckets"], {"prefill": prefill})):
        for group, part in buckets.items():
            if group in measured:
                part["measured_ms"] = round(measured[group], 4)
                part["over_budget_ms"] = round(measured[group] - part["budget_ms"], 4)
    frame["measured_without_floor_ms"] = {group: round(ms, 4) for group, ms in times.items() if group not in frame["buckets"]}
    first = round(profile["request"]["chunk_audio_s"][0] / 0.08)
    for metric in ("first_audio_4_frames", "first_audio_today"):
        rows[metric]["outdated"] = f"The first block now has {first} frames."

    result["scope"] = "Floors on paper. measured_ms and over_budget_ms come from a profile, see measured."
    result["missing"] = result["missing"].replace("Baseline and profile, ", "")
    result["measured"] = {"commit": commit, "text": "long", "frames": round(frames), "metrics": {
        name: round(value, 3) for name, value in profile["metrics"].items()}}
    path.write_text(json.dumps(result, indent=1) + "\n")

    for group, part in sorted(frame["buckets"].items(), key=lambda item: -item[1].get("over_budget_ms", -9)):
        print(f"{group:30} {part.get('measured_ms', 0):7.3f} floor {part['floor_ms']:7.3f} budget {part['budget_ms']:7.3f} "
              f"over {part.get('over_budget_ms', 0):7.3f}", "" if part.get("floor_complete", True) else " floor not complete")
    print("without a floor:", frame["measured_without_floor_ms"])
    print("prefill, per request:", rows["first_audio"]["buckets"]["prefill"])


if __name__ == "__main__":
    main()
