#!/usr/bin/env python3
"""Baseline of the CustomVoice preset under the device guard: time to first audio, real-time factor and memory.

The rule, written before the first run:
- One server and one request at a time, in rounds over the short, medium and long case of bench_tts.py with its seed.
  The first round warms up. It is checked as in smoke_tts.py and does not count.
- Reported per case: median, lowest and highest time to first audio and real-time factor. For the server: the most
  memory that its pool held, and the growth of the device.
- The run is valid only if every request succeeds, each case gives the same PCM in every round, and the guard finds
  nothing.
- If the real-time factors of a case lie further apart than 3 % of their median, the machine was not calm. The numbers
  are kept, and the run is repeated once.
- The hashes of the PCM are the reference for later changes on this device. Other devices are not compared.

--device=task --cases short --rounds 1 rehearses the run on the CPU. --device=amdgpu needs the harness GPU lock, the
manifest of a passing rehearsal with the same inputs, and the file that names the last reviewed kernel record. The result
is in scratch/baseline-DEVICE: manifest.json, serve.log and a WAV file per case.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from bench_tts import DEFAULT_CASES, raw_request
from device_guard import DeviceGuard, check_pressure, journal_cursor, new_run
from device_smoke import ROOT, digest, inputs, serving, wait_ready
from smoke_tts import MODEL, audio_headers_check, check_pcm, get_json, save_wav, synthesize

CALM = 0.03  # Widest spread of the real-time factors of a case, as a part of their median.
SETTLED = 1.5  # PSI avg10, percent of time stalled on memory. Below the guard's limit for a start.


def settle():
    """Read the weights into the page cache, then let the stalls of that decay, for at most 90 s."""
    for path in sorted((ROOT / "parameter").glob("*.safetensors")):
        with path.open("rb", buffering=0) as file:
            while file.read(1 << 24):
                pass
    end = time.monotonic() + 90
    while time.monotonic() < end:
        try:
            return check_pressure(Path("/proc/pressure/memory").read_text(), SETTLED)
        except RuntimeError:
            time.sleep(1)


def warm_up(url, name, run):
    """Speak a case, check it, keep it as a WAV file and return the hash of its PCM."""
    case = DEFAULT_CASES[name]
    status, headers, pcm = synthesize(url, case["text"], case["voice"], case["instructions"], seed=0)
    if status != 200:
        raise RuntimeError(f"{name}: HTTP {status}: {pcm[:300]!r}")
    audio_headers_check(headers, name)
    check_pcm(name, headers, pcm)
    save_wav(run / f"{name}.wav", pcm)
    return hashlib.sha256(pcm).hexdigest()


def timed(url, name, expected):
    case = DEFAULT_CASES[name]
    record = raw_request(url, {"model": MODEL, "input": case["text"], "voice": case["voice"], "seed": 0,
                               "instructions": case["instructions"], "response_format": "pcm"})
    if record["status"] != 200 or record["pcm_sha256"] != expected:
        raise RuntimeError(f"{name}: HTTP {record['status']}, PCM {record['pcm_sha256']} instead of {expected}")
    return record


def summary(runs):
    result = {"audio_seconds": runs[0]["audio_seconds"], "pcm_sha256": runs[0]["pcm_sha256"]}
    for key in ("ttfa_s", "rtf"):
        values = [run[key] for run in runs]
        result[key] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
    rtf = result["rtf"]
    result["calm"] = rtf["max"] - rtf["min"] <= CALM * rtf["median"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sdk-bin", type=Path, required=True)
    parser.add_argument("--device", choices=("task", "amdgpu"), default="task")
    parser.add_argument("--cases", nargs="+", choices=DEFAULT_CASES, default=list(DEFAULT_CASES))
    parser.add_argument("--rounds", type=int, default=5, help="timed rounds after the warm-up")
    parser.add_argument("--port", type=int, default=18610)
    parser.add_argument("--manifest", type=Path, help="manifest.json of the CPU rehearsal")
    parser.add_argument("--anchor", type=Path, help="file with the last reviewed kernel record")
    args = parser.parse_args()
    if args.device == "amdgpu" and not (args.manifest and args.anchor and os.environ.get("LOOM_GPU_LOCK_HELD")):
        parser.error("--device=amdgpu needs --manifest, --anchor and the harness GPU lock")
    pins = inputs(args.sdk_bin)
    pins.update({f"test/{name}": digest(ROOT / "test" / name) for name in ("bench_tts.py", "device_baseline.py")})
    cursor = journal_cursor(args.anchor)
    if args.manifest:
        rehearsal = json.loads(args.manifest.read_text())
        if rehearsal["device"] != "task" or not rehearsal.get("passed") or rehearsal["inputs"] != pins:
            parser.error("the manifest is not a passing CPU rehearsal of these inputs")
    settle()
    report = {"device": args.device, "inputs": pins, "kernel_cursor": cursor, "runs": []}
    guard = DeviceGuard(report, cursor, args.anchor)
    report["conditions"] = {str(path): path.read_text().strip() for path in (
        Path("/sys/firmware/acpi/platform_profile"), guard.device / "power_dpm_force_performance_level",
        Path("/proc/loadavg"), Path("/proc/version"))}
    run, url = ROOT / f"scratch/baseline-{args.device}", f"http://127.0.0.1:{args.port}"
    new_run(run)
    try:
        with guard, serving(run, args.sdk_bin, args.device, args.port) as server:
            started = time.monotonic()
            wait_ready(url, server, guard)
            report["ready_seconds"] = round(time.monotonic() - started, 3)
            expected = {}
            for name in args.cases:
                expected[name] = warm_up(url, name, run)
                guard.check()
            for _ in range(args.rounds):
                for name in args.cases:
                    report["runs"].append({"case": name, **timed(url, name, expected[name])})
                    guard.check()
            report["pool"] = get_json(url + "/v1/status")["server"]["resources"]["pools"][0]["memory"]
        report["summary"] = {name: summary([one for one in report["runs"] if one["case"] == name])
                             for name in args.cases}
        report["passed"] = True
    finally:
        (run / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, case in report["summary"].items():
        first, rtf = case["ttfa_s"], case["rtf"]
        print(f"{name}: {case['audio_seconds']:.2f} s of audio, "
              f"first audio {first['median'] * 1000:.0f} ms ({first['min'] * 1000:.0f} to {first['max'] * 1000:.0f}), "
              f"real-time factor {rtf['median']:.3f} ({rtf['min']:.3f} to {rtf['max']:.3f}), "
              f"{'calm' if case['calm'] else 'NOT CALM'}, PCM {case['pcm_sha256'][:12]}")
    print(f"pool peak {report['pool']['retained']['peak_bytes'] / 2**30:.2f} GiB, "
          f"device growth {report['guard']['device_growth_peak_bytes'] / 2**30:.2f} GiB, "
          f"ready after {report['ready_seconds']} s")


if __name__ == "__main__":
    main()
