#!/usr/bin/env python3
"""Device time per kernel for one case of bench_tts.py, under the device guard. A profile is not a speed trial.

The driver times every launch and waits between launches for that. So the request takes longer than without a profile, and
launches that would overlap run one after the other. The request time comes from the baseline: what its frames take beyond
the sum of the kernels goes to gaps between launches and to the host.

--baseline is the manifest.json of a passing device_baseline.py run with the same inputs on the same device. The PCM must
be the same as there. --device=amdgpu also needs the harness GPU lock and the file that names the last reviewed kernel
record. The result is in scratch/profile-DEVICE: manifest.json and serve.log.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess

from bench_tts import DEFAULT_CASES
from device_baseline import settle, timed
from device_guard import DeviceGuard, journal_cursor, new_run, stop_server
from device_smoke import POOL, ROOT, inputs, wait_ready

SAMPLES = 1920  # One frame: 80 ms at 24 kHz.
# The data to ask for, and what the statistics call their total and the rows of a kernel. The CPU cannot time launches
# as the GPU does.
PROFILE = {"amdgpu": ("dispatch-events", "dispatch_function_total", "dispatch"),
           "task": ("host-execution", "host_execution_function_total", "host_execute")}
MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
TIME = r"([\d.]+) (ns|us|ms|s)"


@contextmanager
def profiled(run, sdk_bin, device, port):
    """device_smoke.serving with a profile. The server prints its statistics when it ends."""
    flags = [f"--device_profiling_mode={PROFILE[device][0]},executable-metadata",
             "--device_profiling_flush_interval_ms=5", "--print_device_statistics"]
    env = dict(os.environ, XDG_CACHE_HOME=str(run / "cache"))
    if device == "task":
        env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    with (run / "serve.log").open("wb") as log:
        server = subprocess.Popen([sdk_bin / "loom-serve", f"--device={device}", "--pool_backing=elastic",
                                   f"--memory_bytes={POOL}", "--workers=4", *flags,
                                   f"--model={ROOT / 'model.json'}", "--preset=custom", f"--listen=127.0.0.1:{port}"],
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield server
        finally:
            stop_server(server)


def kernels(log, device):
    """[launches, milliseconds] of each kernel, the most expensive first. A kernel has one row per launch shape."""
    _, total_name, row_name = PROFILE[device]
    totals = re.findall(rf"^\s*{total_name}={TIME}$", log, re.M)
    found = re.findall(rf"^\s*session=\d+ {row_name} (\S+)\s+count=(\d+) total={TIME} avg=", log, re.M)
    if len(totals) != 1 or any(map(int, re.findall(r"dropped_records=(\d+)", log))):
        raise RuntimeError("the statistics are missing or incomplete")
    rows, rounding = {}, 0.001 * MS[totals[0][1]]
    for name, count, time, unit in found:
        row = rows.setdefault(name, [0, 0.0])
        row[0] += int(count)
        row[1] += float(time) * MS[unit]
        rounding += 0.001 * MS[unit]
    total = float(totals[0][0]) * MS[totals[0][1]]
    if not rows or abs(total - sum(time for _, time in rows.values())) > rounding:
        raise RuntimeError(f"the rows do not add up to the total of {total} ms")
    return dict(sorted(rows.items(), key=lambda row: -row[1][1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sdk-bin", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--device", choices=("task", "amdgpu"), default="task")
    parser.add_argument("--case", choices=DEFAULT_CASES, default="long")
    parser.add_argument("--port", type=int, default=18612)
    parser.add_argument("--anchor", type=Path, help="file with the last reviewed kernel record")
    args = parser.parse_args()
    if args.device == "amdgpu" and not (args.anchor and os.environ.get("LOOM_GPU_LOCK_HELD")):
        parser.error("--device=amdgpu needs --anchor and the harness GPU lock")
    pins, cursor, baseline = inputs(args.sdk_bin), journal_cursor(args.anchor), json.loads(args.baseline.read_text())
    if (baseline["device"] != args.device or not baseline.get("passed") or args.case not in baseline["summary"]
            or any(baseline["inputs"].get(name) != pin for name, pin in pins.items())):
        parser.error("the baseline is not a passing run of this case with these inputs on this device")
    expected = baseline["summary"][args.case]
    settle()
    report = {"device": args.device, "inputs": pins, "kernel_cursor": cursor, "case": args.case}
    guard = DeviceGuard(report, cursor, args.anchor)
    run, url = ROOT / f"scratch/profile-{args.device}", f"http://127.0.0.1:{args.port}"
    new_run(run)
    try:
        with guard, profiled(run, args.sdk_bin, args.device, args.port) as server:
            wait_ready(url, server, guard)
            report["request"] = timed(url, args.case, expected["pcm_sha256"])
        report["kernels"] = kernels((run / "serve.log").read_text(errors="replace"), args.device)
        report["passed"] = True
    finally:
        (run / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    frames = report["request"]["frames"] / SAMPLES
    busy = sum(time for _, time in report["kernels"].values()) / frames
    wall = 1000 * expected["rtf"]["median"] * expected["audio_seconds"] / frames
    print(f"{args.case}: {frames:.0f} frames, {busy:.2f} ms of kernels per frame. Without a profile a frame takes "
          f"{wall:.2f} ms, with it {1000 * report['request']['total_s'] / frames:.2f} ms.")
    print(f"{'kernel':34} {'per frame':>9} {'us each':>9} {'ms/frame':>9} {'share':>6}")
    for name, (count, time) in report["kernels"].items():
        print(f"{name:34} {count / frames:9.2f} {1000 * time / count:9.2f} {time / frames:9.3f} "
              f"{100 * time / frames / busy:5.1f}%")


if __name__ == "__main__":
    main()
