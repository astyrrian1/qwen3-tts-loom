import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import device_guard
from device_guard import (GIB, LIVE_PRESSURE, START_PRESSURE, DeviceGuard, check_kernel, check_pressure, running,
                          stalled)

QUIET = "some avg10=0.00 avg60=0.04 avg300=0.15 total=5\nfull avg10=0.00 avg60=0.02 avg300=0.13 total=5\n"


def record(message, cursor="next", priority="6", subsystem="pci", stamp=10**15):
    return {"__CURSOR": cursor, "MESSAGE": message, "PRIORITY": priority, "_KERNEL_SUBSYSTEM": subsystem,
            "__REALTIME_TIMESTAMP": str(stamp)}


class DeviceGuardTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.device = self.root / "drm/card1/device"
        self.device.mkdir(parents=True)
        (self.root / "proc/pressure").mkdir(parents=True)
        self.pressure(QUIET)
        self.available(64 * GIB)
        for name, value in (("vram_used", GIB), ("gtt_used", GIB), ("gtt_total", 40 * GIB)):
            self.counter(name, value)
        self.records = [record("anchor", cursor="anchor")]
        self.report = {}

    def replace(self, path, text):
        # Replace atomically so the sampler never reads a partial file.
        temporary = path.with_suffix(".new")
        temporary.write_text(text)
        temporary.replace(path)

    def pressure(self, text):
        self.replace(self.root / "proc/pressure/memory", text)

    def available(self, size):
        self.replace(self.root / "proc/meminfo", f"MemTotal: 1 kB\nMemAvailable: {size // 1024} kB\n")

    def counter(self, name, value):
        self.replace(self.device / f"mem_info_{name}", f"{value}\n")

    def guard(self, anchor=None):
        return DeviceGuard(self.report, "anchor", anchor, drm=self.root / "drm", proc=self.root / "proc",
                           read_journal=self.journal)

    def journal(self, *arguments):
        """The records from the one that --cursor names, as journalctl returns them. Any other query returns all."""
        name, _, cursor = arguments[0].partition("=")
        places = [place for place, line in enumerate(self.records) if name != "--cursor" or line["__CURSOR"] == cursor]
        return self.records[places[0]:] if places else []

    def stops(self, change, message):
        """The change must interrupt a blocked replay, not only fail at its end."""
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, message):
            with self.guard():
                change()
                threading.Event().wait(10)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsNotNone(self.report["guard"]["failure"])

    def test_clean_run(self):
        with self.guard() as guard:
            self.counter("vram_used", 2 * GIB)
            time.sleep(0.2)
            guard.check()
        self.assertEqual(self.report["guard"]["device_growth_peak_bytes"], GIB)
        self.assertIsNone(self.report["guard"]["failure"])

    def test_refuses_to_start(self):
        cases = {
            "found 0": lambda: (self.device / "mem_info_gtt_total").unlink(),
            "vram_used": lambda: (self.device / "mem_info_vram_used").unlink(),
            "pressure": lambda: self.pressure(QUIET.replace("some avg10=0.00", "some avg10=2.00")),
            "bytes available": lambda: self.available(31 * GIB),
            "GTT free": lambda: self.counter("gtt_used", 25 * GIB),
            "incident": lambda: self.records.append(record("amdgpu: GPU reset(1) succeeded!")),
            "anchor": lambda: self.records.clear(),
        }
        for message, change in cases.items():
            with self.subTest(message):
                self.setUp()
                change()
                with self.assertRaisesRegex((RuntimeError, OSError), message):
                    self.guard()

    def test_stops_on_pressure(self):
        for kind in ("some", "full"):
            with self.subTest(kind):
                self.setUp()
                self.stops(lambda: self.pressure(QUIET.replace(f"{kind} avg10=0.00", f"{kind} avg10=10.00")), "pressure")

    def test_pressure_limits(self):
        for kind in ("some", "full"):
            text = QUIET.replace(f"{kind} avg10=0.00", f"{kind} avg10=%s")
            for limit, below, reached in ((START_PRESSURE, "1.99", "2.00"), (LIVE_PRESSURE, "9.99", "10.00")):
                with self.subTest(kind=kind, limit=limit):
                    check_pressure(text % below, limit)
                    with self.assertRaisesRegex(RuntimeError, "pressure"):
                        check_pressure(text % reached, limit)

    def test_pressure_below_the_limits_does_not_stop(self):
        self.pressure(QUIET.replace("avg10=0.00", "avg10=1.99"))
        with self.guard() as guard:
            self.pressure(QUIET.replace("avg10=0.00", "avg10=9.99"))
            time.sleep(0.2)
            guard.check()
        self.assertIsNone(self.report["guard"]["failure"])

    def test_stops_on_low_memory(self):
        self.stops(lambda: self.available(15 * GIB), "bytes available")

    def test_stops_on_low_gtt(self):
        self.stops(lambda: self.counter("gtt_total", 10 * GIB), "GTT free")

    def test_stops_on_growth(self):
        self.report["device"] = "amdgpu"
        self.stops(lambda: self.counter("vram_used", 10 * GIB), "grew")

    def test_growth_in_a_cpu_run_is_another_job(self):
        """Growth is only reported. The rule for free memory still stops the run."""
        self.report["device"] = "task"
        with self.guard() as guard:
            self.counter("vram_used", 10 * GIB)
            time.sleep(0.2)
            guard.check()
        self.assertEqual(self.report["guard"]["device_growth_peak_bytes"], 9 * GIB)
        self.assertIsNone(self.report["guard"]["failure"])
        self.stops(lambda: self.counter("gtt_used", 30 * GIB), "GTT free")

    def test_stops_on_kernel_incident(self):
        self.stops(lambda: self.records.append(record("amdgpu: Freeing queue vital buffer 0x1, queue evicted")),
                   "incident")

    def test_stops_when_the_sampler_raises(self):
        self.stops(lambda: (self.device / "mem_info_gtt_used").unlink(), "gtt_used")

    def test_stops_when_the_sampler_exits_silently(self):
        with mock.patch.object(DeviceGuard, "watch", lambda self: None):
            with self.assertRaisesRegex(RuntimeError, "stopped sampling"):
                with self.guard() as guard:
                    guard.thread.join()
                    guard.check()
            with self.assertRaisesRegex(RuntimeError, "stopped sampling"):
                with self.guard() as guard:
                    guard.thread.join()

    def test_stops_when_the_sampler_stalls(self):
        with mock.patch.object(device_guard, "STALE", 0.0), self.assertRaisesRegex(RuntimeError, "stopped sampling"):
            with self.guard() as guard:
                guard.check()

    def test_slow_preparation_is_not_a_stall(self):
        with mock.patch.object(device_guard, "STALE", 0.5):
            guard = self.guard()
            time.sleep(0.6)
            with guard:
                guard.check()

    def test_keeps_the_replay_error(self):
        with self.assertRaisesRegex(ValueError, "gate"):
            with self.guard():
                raise ValueError("gate")

    def test_kernel_lines(self):
        anchor = record("anchor", cursor="anchor")
        for line in ("amdgpu: [gfxhub] page fault (src_id:0)", "amdgpu: MODE2 reset", "kfd: queue evicted",
                     "[drm:amdgpu_job_timedout [amdgpu]] *ERROR* ring gfx timeout"):
            with self.subTest(line), self.assertRaises(RuntimeError):
                check_kernel([anchor, record(line)], "anchor")
        with self.assertRaises(RuntimeError):
            check_kernel([anchor, record(list(b"amdgpu: page fault"))], "anchor")
        with self.assertRaises(RuntimeError):
            check_kernel([anchor, record("amdgpu: note", priority="3")], "anchor")
        with self.assertRaisesRegex(RuntimeError, "anchor"):
            check_kernel([record("quiet", cursor="other")], "anchor")
        check_kernel([anchor, record("audit: failed"), record("amdgpu: ring sdma0 uses VM inv eng")], "anchor")

    def test_anchor_file(self):
        path = self.root / "anchor.json"
        path.write_text(json.dumps({"ANCHOR": ["7000001", "3", "killed"]}))
        rows = [record("killed", priority="3", cursor=cursor) | {"__REALTIME_TIMESTAMP": stamp}
                for cursor, stamp in (("other", "7000000"), ("wanted", "7000001"))]
        with mock.patch.object(device_guard, "journal", lambda *arguments: rows):
            self.assertEqual(device_guard.journal_cursor(path), "wanted")
            rows.pop()
            with self.assertRaisesRegex(RuntimeError, "0 records"):
                device_guard.journal_cursor(path)

    def test_own_segfault_is_not_an_incident(self):
        line = ("loom-compile[221025]: segfault at 0 ip 000071c0371a9fd7 sp 00007ffeab8ee5f0 error 4 in {}"
                "[11a8fd7,71c036724000+f77000] likely on CPU 30 (core 15, socket 0)")
        check_kernel([record("anchor", "c"), record(line.format("libloomc.so"), subsystem="")], "c")
        with self.assertRaisesRegex(RuntimeError, "incident"):
            check_kernel([record("anchor", "c"), record(line.format("libdrm_amdgpu.so"), subsystem="")], "c")

    def test_stops_with_sigint_ignored(self):
        """A shell starts "&" jobs with SIGINT ignored. Run a stop test in a child that starts that way."""
        code = ("import signal, sys, unittest\n"
                "assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN\n"
                "import test_device_guard\n"
                "test = test_device_guard.DeviceGuardTest('test_stops_on_growth')\n"
                "passed = unittest.TextTestRunner().run(test).wasSuccessful()\n"
                "sys.exit(not (passed and signal.getsignal(signal.SIGINT) is signal.SIG_IGN))\n")
        child = subprocess.run(["sh", "-c", 'trap "" INT; exec "$0" -c "$1"', sys.executable, code],
                               cwd=Path(__file__).parent, capture_output=True, text=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_program_of_a_stopped_run(self):
        """The guard stops a run whose program is still at work: exit code, and shortest and longest wait in seconds."""
        ready, incident = self.root / "ready", record("amdgpu: MODE2 reset")
        head = f"import pathlib, signal, sys, time\n{{}}\npathlib.Path({str(ready)!r}).touch()\n"
        ignore = head.format("signal.signal(signal.SIGTERM, signal.SIG_IGN)")
        flood = "time.sleep(1)\nfor _ in range(4000): print('x' * 99)\n"  # More than a pipe holds.
        for name, code, memory, returncode, least, most in (
                ("finishes", head.format("") + flood, 64 * GIB, 0, 1, 2.9),
                ("needs SIGTERM", head.format("") + "time.sleep(60)", 64 * GIB, -15, 3, 4.5),
                ("needs SIGKILL", ignore + "time.sleep(60)", 64 * GIB, -9, 4, 6),
                ("memory is low", ignore + "time.sleep(60)", 15 * GIB, -9, 0, 1.5)):
            with (self.subTest(name), mock.patch.multiple(device_guard, FINISH=3.0, EXIT=1.0),
                  mock.patch.object(device_guard.stop, "__defaults__", (lambda: (memory, 64 * GIB),))):
                ready.unlink(missing_ok=True)
                self.records = [record("anchor", cursor="anchor")]
                with self.assertRaisesRegex(RuntimeError, "incident"), self.guard():
                    with running([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) as process:
                        while not ready.exists():
                            time.sleep(0.01)
                        started = time.monotonic()
                        self.records.append(incident)
                        # A second interrupt, as from timeout(1), must not cut the wait short.
                        again = threading.Timer(0.8, os.kill, (os.getpid(), signal.SIGINT)) if least else None
                        if again:
                            again.start()
                        for _ in process.stdout:
                            pass
                        process.wait()
                waited = time.monotonic() - started
                self.assertEqual(process.returncode, returncode)
                self.assertTrue(least <= waited <= most, waited)

    def test_waits_for_the_review_of_evictions(self):
        """Only evictions wait, and only an anchor at or after the last of them ends the wait."""
        anchor = self.root / "gpu-anchor.json"
        first, last = (record(f"amdgpu: Freeing queue vital buffer 0x7{i}, queue evicted", f"e{i}", stamp=10**15 + i)
                       for i in (1, 2))
        fault = record("amdgpu: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:32776)")

        def review(of):
            self.replace(anchor, json.dumps({"ANCHOR": [of["__REALTIME_TIMESTAMP"], of["PRIORITY"], of["MESSAGE"]]}))

        for name, lines, before, after, least, most, starts in (
                ("covered already", (first, last), last, None, 0, 0.3, True),
                ("covered later", (first, last), first, last, 0.5, 1.0, True),
                ("never covered", (first, last), first, None, 1.5, 2.5, False),
                ("half written, then covered", (first, last), None, last, 0.5, 1.0, True),
                ("a page fault too", (first, last, fault), last, None, 0, 0.3, False),
                ("a page fault while it waits", (first, last), first, fault, 0.5, 1.0, False)):
            with self.subTest(name), mock.patch.multiple(device_guard, HOLD=1.5, POLL=0.05):
                self.report, self.records = {}, [record("anchor", cursor="anchor"), *lines]
                review(before) if before else anchor.write_text('{"ANCHOR": [')
                change = {id(None): lambda: None, id(fault): lambda: self.records.append(fault)}.get(
                    id(after), lambda: review(after))
                timer = threading.Timer(0.5, change)
                timer.start()
                started = time.monotonic()
                try:
                    self.guard(anchor)
                    passed = True
                except RuntimeError as error:
                    self.assertIn("incident", str(error))
                    passed = False
                waited = time.monotonic() - started
                timer.join()
                self.assertEqual(passed, starts)
                self.assertTrue(least <= waited <= most, waited)
                self.assertEqual(self.report.get("kernel_cursor"), "e2" if starts else None)
        self.records = [record("anchor", cursor="anchor")]
        review(last)
        with self.assertRaisesRegex(RuntimeError, "incident"), self.guard(anchor):  # An eviction during the replay.
            self.records.append(first)
            threading.Event().wait(5)

    def test_server_gets_time_to_exit(self):
        """A server that needs a second after SIGTERM ends by itself. One that ignores it is killed, at once if memory
        is low or unreadable."""
        slow, deaf, enough = "time.sleep(1), sys.exit(7)", "None", (64 * GIB, 32 * GIB)
        for name, handler, limit, memory, code, most in (
                ("slow", slow, 10, lambda: enough, 7, 5), ("deaf", deaf, 0.5, lambda: enough, -9, 2),
                ("low memory", deaf, 10, lambda: (15 * GIB, 32 * GIB), -9, 0.5),
                ("low GTT", deaf, 10, lambda: (64 * GIB, 15 * GIB), -9, 0.5),
                ("unreadable", deaf, 10, lambda: 1 / 0, -9, 0.5)):
            source = f"import signal, sys, time; signal.signal(15, lambda *_: ({handler})); print(1, flush=True)\n" \
                     "while True: time.sleep(0.1)"
            with self.subTest(name), mock.patch.object(device_guard, "SERVER_EXIT", limit), subprocess.Popen(
                    [sys.executable, "-c", source], stdout=subprocess.PIPE) as server:
                server.stdout.readline()
                started = time.monotonic()
                device_guard.stop_server(server, memory)
                self.assertEqual(server.returncode, code)
                self.assertLess(time.monotonic() - started, most)
                device_guard.stop_server(server, memory)  # Nothing to do for a server that has ended.

    def test_new_run_keeps_the_earlier_one(self):
        directory = self.root / "scratch/panels-task"
        device_guard.new_run(directory)
        (directory / "manifest.json").write_text("first")
        device_guard.new_run(directory)
        self.assertEqual(list(directory.iterdir()), [])
        earlier, = directory.parent.glob("panels-task-*")
        self.assertEqual((earlier / "manifest.json").read_text(), "first")

    def test_stall_counter(self):
        self.pressure(QUIET.replace("total=5", "total=9", 1))
        self.assertEqual(stalled(self.root / "proc/pressure/memory"), 9)

    def test_unreadable_pressure(self):
        for text in ("", "some avg10=0.00 avg60=0.00\n", QUIET.replace("avg10", "avg11"), QUIET.replace("0.00", "nan", 1),
                     QUIET.replace("0.00", "-1.00", 1), QUIET.replace("0.00", "", 1)):
            with self.subTest(text), self.assertRaises(RuntimeError):
                check_pressure(text, LIVE_PRESSURE)


if __name__ == "__main__":
    unittest.main()
