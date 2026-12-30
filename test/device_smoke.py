#!/usr/bin/env python3
"""Serve the CustomVoice preset under the device guard, speak one short sentence twice and keep the PCM.

--device=task rehearses the run on the CPU. --device=amdgpu needs the harness GPU lock, the manifest of a passing
rehearsal with the same inputs, and the file that names the last reviewed kernel record. The result is in
scratch/smoke-DEVICE: manifest.json, serve.log and smoke.wav.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from device_guard import DeviceGuard, journal_cursor, new_run, stop_server
from smoke_tts import MODEL, audio_headers_check, check_pcm, get_json, save_wav, synthesize

ROOT = Path(__file__).resolve().parent.parent
CASE = "Hi there, you absolute muppet.", "ryan", "Dry and sarcastic."  # As in smoke_tts.py, with the greedy seed.
READY = 300.0  # Seconds that the server gets to compile the programs.
POOL = "7gib"  # Below the guard's limit for growth.


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inputs(sdk_bin):
    """Hash the SDK, the package and this check. The weights go by size and time: their download checks the hash."""
    paths = [sdk_bin / name for name in ("loom-serve", "libloomc.so", "libiree.so")]
    paths += [ROOT / "model.json", ROOT / "tokenizer.json", *(ROOT / "program").rglob("*"), *(ROOT / "voice").rglob("*")]
    paths += [ROOT / "test" / name for name in ("cpu_segfault.py", "device_guard.py", "device_smoke.py", "smoke_tts.py")]
    pins = {path.name if path.parent == sdk_bin else str(path.relative_to(ROOT)): digest(path)
            for path in sorted(paths) if path.is_file()}
    for path in sorted((ROOT / "parameter").glob("*.safetensors")):
        pins[path.name] = [path.stat().st_size, path.stat().st_mtime_ns]
    return pins


@contextmanager
def serving(run, sdk_bin, device, port):
    with socket.socket() as probe:  # Another server on this port must not answer for ours.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    env = dict(os.environ, XDG_CACHE_HOME=str(run / "cache"))
    if device == "task":
        env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    with (run / "serve.log").open("wb") as log:
        server = subprocess.Popen([sdk_bin / "loom-serve", f"--device={device}", "--pool_backing=elastic",
                                   f"--memory_bytes={POOL}", "--workers=4",
                                   f"--model={ROOT / 'model.json'}", "--preset=custom", f"--listen=127.0.0.1:{port}"],
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield server
        finally:
            stop_server(server)


def model_state(url):
    return next(entry["loom"] for entry in get_json(url + "/v1/status")["data"] if entry["id"] == MODEL)


def wait_ready(url, server, guard):
    end = time.monotonic() + READY
    while time.monotonic() < end:
        guard.check()
        if server.poll() is not None:
            raise RuntimeError(f"loom-serve ended with code {server.returncode}")
        try:
            model = model_state(url)
        except (OSError, StopIteration):  # Not listening yet, or the model is not listed yet.
            model = {}
        if model.get("registration") == "ready":
            return
        if model.get("registration") == "failed":
            raise RuntimeError(f"the model did not register: {json.dumps(model)[:3000]}")
        time.sleep(0.2)
    raise TimeoutError("the model did not become ready")


def speak(url, guard):
    started = time.monotonic()
    status, headers, pcm = synthesize(url, *CASE)
    seconds = round(time.monotonic() - started, 3)
    guard.check()
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {pcm[:300]!r}")
    audio_headers_check(headers, "smoke")
    check_pcm("smoke", headers, pcm)
    return pcm, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sdk-bin", type=Path, required=True)
    parser.add_argument("--device", choices=("task", "amdgpu"), default="task")
    parser.add_argument("--port", type=int, default=18608)
    parser.add_argument("--manifest", type=Path, help="manifest.json of the CPU rehearsal")
    parser.add_argument("--anchor", type=Path, help="file with the last reviewed kernel record")
    args = parser.parse_args()
    if args.device == "amdgpu" and not (args.manifest and args.anchor and os.environ.get("LOOM_GPU_LOCK_HELD")):
        parser.error("--device=amdgpu needs --manifest, --anchor and the harness GPU lock")
    pins, cursor = inputs(args.sdk_bin), journal_cursor(args.anchor)
    if args.manifest:
        rehearsal = json.loads(args.manifest.read_text())
        if rehearsal["device"] != "task" or not rehearsal.get("passed") or rehearsal["inputs"] != pins:
            parser.error("the manifest is not a passing CPU rehearsal of these inputs")
    report = {"device": args.device, "inputs": pins, "kernel_cursor": cursor}
    guard = DeviceGuard(report, cursor, args.anchor)
    run, url = ROOT / f"scratch/smoke-{args.device}", f"http://127.0.0.1:{args.port}"
    new_run(run)
    try:
        with guard, serving(run, args.sdk_bin, args.device, args.port) as server:
            started = time.monotonic()
            wait_ready(url, server, guard)
            report["ready_seconds"] = round(time.monotonic() - started, 3)
            (first, cold), (second, warm) = speak(url, guard), speak(url, guard)
            save_wav(run / "smoke.wav", first)
            report["pcm"] = {"sha256": hashlib.sha256(first).hexdigest(), "samples": len(first) // 2,
                             "seconds": [cold, warm]}
            report["model"] = model_state(url)
            report["pool"] = get_json(url + "/v1/status")["server"]["resources"]["pools"][0]["memory"]
            if first != second:
                raise RuntimeError("the same seed gave different PCM")
        report["passed"] = True
    finally:
        (run / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("ready_seconds", "pcm", "pool", "guard")}, indent=2))


if __name__ == "__main__":
    main()
