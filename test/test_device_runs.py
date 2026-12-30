"""device_baseline.main() and device_profile.main() against a fake server. No model, no SDK and no device."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import threading
import unittest
from unittest import mock

from bench_tts import DEFAULT_CASES
import device_baseline
import device_profile
from smoke_tts import MODEL

# As the CPU and the GPU print them, shortened.
STATISTICS = """
IREE HAL device statistics:
  dispatch_function_total=0 ns
  host_execution_function_total=3.500 ms
  host_execution_queue_total=9.000 ms
  session=1 host_execute_queue p=0 q=0 dispatch  count=54 total=3.500 ms avg=64.815 us operations=54 tiles=55296
  session=1 host_execute qwen_tts_lin_q  count=40 total=2.000 ms avg=50.000 us tiles=40960 tile_sum=4.000 ms
  session=1 host_execute qwen_tts_lin_q  count=10 total=500.000 us avg=50.000 us tiles=10240 tile_sum=1.000 ms
  session=1 host_execute tts_codec_rope  count=4 total=1.000 ms avg=250.000 us tiles=4096 tile_sum=2.000 ms
"""
GPU_STATISTICS = """
IREE HAL device statistics:
  dispatch_function_total=3.500 ms
  session=1 dispatch qwen_tts_lin_q  count=40 total=2.000 ms avg=50.000 us
  session=1 dispatch qwen_tts_lin_q  count=10 total=500.000 us avg=50.000 us
  session=1 dispatch tts_codec_rope  count=4 total=1.000 ms avg=250.000 us
"""


def pcm(text, wrong=False):
    samples = 1920 * (10 + len(text) // 8)
    return struct.pack(f"<{samples}h", *(int(9000 * math.sin(i / 9)) + (wrong and i == 5) for i in range(samples)))


class Handler(BaseHTTPRequestHandler):
    """Answer server.good requests correctly, and the later ones with server.fault."""
    protocol_version = "HTTP/1.1"

    def reply(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        pool = {"memory": {"retained": {"peak_bytes": 4 << 30}}}
        self.reply(json.dumps({"data": [{"id": MODEL, "loom": {"registration": "ready"}}],
                               "server": {"resources": {"pools": [pool]}}}).encode(), "application/json")

    def do_POST(self):
        text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
        self.server.good -= 1
        fault = self.server.fault if self.server.good < 0 else None
        self.reply(pcm(text, fault == "pcm"), "audio/pcm; rate=24000; channels=1", 500 if fault == "http" else 200)

    def log_message(self, *args):
        pass


class Guard:
    """Stands in for DeviceGuard, which has its own tests."""
    device = None

    def __init__(self, report, cursor, anchor=None):
        report["guard"] = {"device_growth_peak_bytes": 0}

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def check(self):
        pass


class DeviceRunsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "scratch").mkdir()
        (self.root / "test").symlink_to(Path(__file__).resolve().parent)
        (self.root / "power_dpm_force_performance_level").write_text("auto\n")
        Guard.device = self.root
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("LOOM_GPU_LOCK_HELD", None)

    def main(self, module, *arguments, good=99, fault=None, log=STATISTICS):
        """Run a script in an empty scratch folder. Return its exception and its manifest, each None if there is none."""
        @contextmanager
        def serving(run, sdk_bin, device, port):
            yield mock.Mock(poll=lambda: None)
            (run / "serve.log").write_text(log)

        fakes = {"ROOT": self.root, "inputs": lambda sdk_bin: {"x": 1}, "settle": lambda: None, "DeviceGuard": Guard,
                 "journal_cursor": lambda anchor: "cursor",
                 "serving" if module is device_baseline else "profiled": serving}
        for run in (self.root / "scratch").iterdir():
            shutil.rmtree(run)
        error, self.stderr = None, io.StringIO()
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.good, server.fault = good, fault
            threading.Thread(target=server.serve_forever, daemon=True).start()
            command = [module.__name__, "--sdk-bin", "sdk", "--port", server.server_port, *arguments]
            with (mock.patch.multiple(module, **fakes), mock.patch("sys.argv", list(map(str, command))),
                  redirect_stdout(io.StringIO()), redirect_stderr(self.stderr)):
                try:
                    module.main()
                except (RuntimeError, SystemExit) as caught:
                    error = caught
            server.shutdown()
        manifests = list((self.root / "scratch").glob("*/manifest.json"))
        return error, json.loads(manifests[0].read_text()) if manifests else None

    def profile(self, change=None, **options):
        audio = pcm(DEFAULT_CASES["long"]["text"])
        case = {"audio_seconds": len(audio) / 48000, "pcm_sha256": hashlib.sha256(audio).hexdigest(),
                "rtf": {"median": 2.0}}
        baseline = {"device": "task", "passed": True, "inputs": {"x": 1, "more": 2}, "summary": {"long": case}}
        file = self.root / "baseline.json"
        file.write_text(json.dumps({**baseline, **(change or {})}))
        return self.main(device_profile, "--baseline", file, **options)

    def test_baseline(self):
        error, report = self.main(device_baseline, "--rounds", 2)
        self.assertIsNone(error)
        self.assertTrue(report["passed"])
        self.assertEqual([run["case"] for run in report["runs"]], 2 * list(DEFAULT_CASES))
        self.assertEqual(list(report["summary"]), list(DEFAULT_CASES))

    def test_baseline_stops_at_a_fault(self):
        for fault in ("pcm", "http"):
            with self.subTest(fault):  # Three requests warm up, one is timed, and the next one is wrong.
                error, report = self.main(device_baseline, "--rounds", 2, good=4, fault=fault)
                self.assertIsInstance(error, RuntimeError)
                self.assertNotIn("passed", report)
                self.assertEqual(len(report["runs"]), 1)

    def test_baseline_needs_a_rehearsal_of_the_same_inputs(self):
        short = "--rounds", 1, "--cases", "short"
        _, rehearsal = self.main(device_baseline, *short)
        file = self.root / "rehearsal.json"
        for change in ({}, {"passed": False}, {"inputs": {"x": 2}}, {"device": "amdgpu"}):
            with self.subTest(change):
                file.write_text(json.dumps({**rehearsal, **change}))
                error, report = self.main(device_baseline, *short, "--manifest", file)
                if change:
                    self.assertIsInstance(error, SystemExit)
                    self.assertIsNone(report)
                else:
                    self.assertIsNone(error)
                    self.assertTrue(report["passed"])

    def test_spread_decides_whether_a_case_is_calm(self):
        def runs(*factors):
            return [{"audio_seconds": 1.0, "pcm_sha256": "a", "ttfa_s": 0.3, "rtf": factor} for factor in factors]
        self.assertTrue(device_baseline.summary(runs(1.0, 1.01, 1.029))["calm"])
        self.assertFalse(device_baseline.summary(runs(1.0, 1.0, 1.04))["calm"])

    def test_gpu_needs_the_lock(self):
        file = self.root / "any.json"
        file.write_text("{}")
        for module, option in ((device_baseline, "--manifest"), (device_profile, "--baseline")):
            with self.subTest(module.__name__):
                error, report = self.main(module, "--device", "amdgpu", option, file, "--anchor", file)
                self.assertIsInstance(error, SystemExit)
                self.assertIn("GPU lock", self.stderr.getvalue())
                self.assertIsNone(report)

    def test_profile_adds_the_rows_of_a_kernel(self):
        error, report = self.profile()
        self.assertIsNone(error)
        self.assertTrue(report["passed"])
        rows = {"qwen_tts_lin_q": [50, 2.5], "tts_codec_rope": [4, 1.0]}
        self.assertEqual(report["kernels"], rows)
        self.assertEqual(device_profile.kernels(GPU_STATISTICS, "amdgpu"), rows)
        for device, other in (("task", GPU_STATISTICS), ("amdgpu", STATISTICS)):
            with self.subTest(device), self.assertRaises(RuntimeError):
                device_profile.kernels(other, device)

    def test_profile_fails_with_other_pcm_or_incomplete_statistics(self):
        for options in ({"good": 0, "fault": "pcm"}, {"log": ""}, {"log": STATISTICS + "  dropped_records=3\n"},
                        {"log": STATISTICS[:STATISTICS.rindex("  session")]}):
            with self.subTest(options):
                error, report = self.profile(**options)
                self.assertIsInstance(error, RuntimeError)
                self.assertNotIn("passed", report)

    def test_profile_needs_a_baseline_of_the_same_run(self):
        for change in ({"passed": False}, {"device": "amdgpu"}, {"inputs": {"x": 2}}, {"summary": {}}):
            with self.subTest(change):
                error, report = self.profile(change)
                self.assertIsInstance(error, SystemExit)
                self.assertIsNone(report)


if __name__ == "__main__":
    unittest.main()
