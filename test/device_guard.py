"""Stop a bounded device run on memory pressure, a kernel GPU incident or a blind guard."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

from cpu_segfault import cpu_segfault

GIB = 1 << 30
START_AVAILABLE, LIVE_AVAILABLE, GTT_FREE = 32 * GIB, 16 * GIB, 16 * GIB
# A stop limit, not an estimate. The 1.7B weights alone take 4.0 GiB of the device pool.
MAX_GROWTH = 8 * GIB
# Limits for the PSI avg10 values, percent of time stalled on memory.
START_PRESSURE, LIVE_PRESSURE = 2.0, 10.0
INTERVAL, JOURNAL_INTERVAL, STALE = 0.05, 0.5, 2.0
# Seconds that a program of a stopped run gets to finish, and then to exit after SIGTERM.
FINISH, EXIT = 60.0, 2.0
# Seconds that a server gets to end its GPU work and exit after SIGTERM.
SERVER_EXIT = 30.0
# Seconds that a run waits at its start for the review of queue evictions, and between two looks at the anchor file.
HOLD, POLL = 600.0, 2.0
GPU = re.compile(r"amdgpu|\bdrm(?:\b|_)|\bkfd", re.I)
INCIDENT = re.compile(r"error|fail|fault|reset|evict|wedged|hang|hung|timeout|timed out", re.I)
EVICTION = re.compile(r"amdgpu: Freeing queue vital buffer 0x[0-9a-f]+, queue evicted")
PRESSURE = re.compile(r"some avg10=(\d+\.\d\d) .*\nfull avg10=(\d+\.\d\d) .*\n?")
JOURNAL = ["journalctl", "-q", "-k", "-b", "--no-pager", "-o", "json", "--all",
           "--output-fields=MESSAGE,PRIORITY,_KERNEL_SUBSYSTEM"]


def journal(*arguments):
    result = subprocess.run([*JOURNAL, *arguments], check=True, capture_output=True, timeout=1)
    if result.stderr:
        raise RuntimeError(f"unreliable kernel journal: {result.stderr[:200]!r}")
    return [json.loads(line) for line in result.stdout.splitlines()]


def journal_cursor(anchor=None, read_journal=None):
    """Return the cursor of the last record, or of the record that an anchor file names by time, priority and text."""
    read_journal = read_journal or journal
    if anchor is None:
        record, = read_journal("-n", "1")
        return record["__CURSOR"]
    stamp, priority, message = json.loads(anchor.read_text())["ANCHOR"]
    second = int(stamp) // 10**6
    found = [record["__CURSOR"] for record in read_journal(f"--since=@{second}", f"--until=@{second + 1}")
             if (record["__REALTIME_TIMESTAMP"], record["PRIORITY"], record["MESSAGE"]) == (stamp, priority, message)]
    if len(found) != 1:
        raise RuntimeError(f"the kernel journal has {len(found)} records like the anchor")
    return found[0]


def free(drm=Path("/sys/class/drm"), proc=Path("/proc")):
    """Available system memory and free GTT, in bytes."""
    available = 1024 * int(re.search(r"^MemAvailable:\s*(\d+) kB$", (proc / "meminfo").read_text(), re.M)[1])
    card, = drm.glob("card[0-9]*/device/mem_info_gtt_total")
    return available, int(card.read_text()) - int(card.with_name("mem_info_gtt_used").read_text())


def low(free):
    """Whether free memory is below the limits of a running replay, or cannot be read."""
    try:
        available, margin = free()
        return available < LIVE_AVAILABLE or margin < GTT_FREE
    except Exception:
        return True


def ended(process, seconds, free):
    """Wait for a process to end. Give up after some seconds, or at once if memory runs low."""
    end = time.monotonic() + seconds
    while process.poll() is None and time.monotonic() < end and not low(free):
        time.sleep(INTERVAL)
    return process.poll() is not None


def stop_server(server, free=free):
    """Send SIGTERM and wait. SIGKILL is the last step, because it can end a process in the middle of its GPU work.
    It comes at once if memory runs low."""
    if server.poll() is None:
        server.terminate()
        if not ended(server, SERVER_EXIT, free):
            print("the server did not exit after SIGTERM, or memory ran low: SIGKILL", flush=True)
            server.kill()
            server.wait(timeout=SERVER_EXIT)


def new_run(directory):
    """Make the directory of a run. An earlier run's directory is kept, with the time of its last change in its name."""
    if directory.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(directory.stat().st_mtime))
        earlier = directory.with_name(f"{directory.name}-{stamp}")
        if earlier.exists():
            raise FileExistsError(earlier)
        directory.rename(earlier)
    directory.mkdir(parents=True)


def stop(process, free=free):
    """Let a program finish, then send SIGTERM, then SIGKILL. The later steps come at once if memory runs low.

    loom-test and loom-benchmark handle no signal, so SIGTERM ends them in the middle of their GPU work, as SIGKILL does.
    """
    if process.stdout:  # A full pipe would keep the program from finishing.
        threading.Thread(target=lambda: [None for _ in process.stdout], daemon=True).start()
    for seconds, act in ((FINISH, process.terminate), (EXIT, process.kill)):
        if ended(process, seconds, free):
            return
        act()
    process.wait(EXIT)


@contextmanager
def running(command, **options):
    """A child process that an interrupted run stops with stop(). It has its own session, so that a signal to the
    run's process group does not reach it."""
    with subprocess.Popen(command, start_new_session=True, **options) as process:
        try:
            yield process
        except BaseException:
            handler = signal.signal(signal.SIGINT, signal.SIG_IGN)  # A second interrupt must not cut the wait short.
            try:
                stop(process)
            finally:
                signal.signal(signal.SIGINT, handler)
            raise


def stalled(pressure):
    """Microseconds in which some task waited for memory, from a pressure file of the host or of a cgroup."""
    return int(re.search(r"^some .* total=(\d+)$", pressure.read_text(), re.M)[1])


def check_pressure(text, limit):
    match = PRESSURE.fullmatch(text)
    if not match or max(map(float, match.groups())) >= limit:
        raise RuntimeError(f"memory pressure or unreadable PSI: {text[:200]!r}")


def incidents(records, cursor):
    """Position and text of each GPU incident. Require the anchor record, so an unreadable or rotated journal cannot
    look clean."""
    if not records or records[0]["__CURSOR"] != cursor:
        raise RuntimeError("the kernel journal no longer holds its anchor record")
    found = []
    for position, record in enumerate(records[1:], 1):
        line = record["MESSAGE"]
        if not isinstance(line, str):
            line = bytes(line or ()).decode(errors="replace")
        if cpu_segfault(record["MESSAGE"], record["PRIORITY"], record.get("_KERNEL_SUBSYSTEM") or ""):
            continue
        if ((GPU.search(line) or GPU.search(record.get("_KERNEL_SUBSYSTEM") or ""))
                and (int(record["PRIORITY"]) <= 3 or INCIDENT.search(line))):
            found.append((position, line))
    return found


def check_kernel(records, cursor):
    for _, line in incidents(records, cursor):
        raise RuntimeError(f"kernel GPU incident, do not retry: {line[:300]}")


class DeviceGuard:
    """Check before the replay, sample during it, and check again after teardown.

    anchor names the file with the last reviewed kernel record. With it, a start after queue evictions waits for their
    review. Any other incident, and any incident during the replay, stops the run.
    """

    def __init__(self, report, cursor, anchor=None, *, drm=Path("/sys/class/drm"), proc=Path("/proc"),
                 read_journal=journal):
        self.report, self.cursor, self.proc, self.read_journal = report, cursor, proc, read_journal
        cards = sorted(drm.glob("card[0-9]*/device/mem_info_gtt_total"))
        if len(cards) != 1:
            raise RuntimeError(f"expected one GPU with memory counters, found {len(cards)}")
        self.device = cards[0].parent
        self.failure, self.peak, self.margins = None, 0, []
        self.done = threading.Event()
        self.reviewed(anchor)
        self.baseline = self.memory(START_AVAILABLE, START_PRESSURE)
        self.kernel()

    def reviewed(self, anchor):
        """Move the cursor to the anchor once it covers the evictions since the cursor. Give up after HOLD seconds."""
        end = time.monotonic() + HOLD
        while anchor is not None:
            records = self.read_journal(f"--cursor={self.cursor}")
            found = incidents(records, self.cursor)
            if not found or not all(EVICTION.fullmatch(line) for _, line in found):
                return  # kernel() decides.
            try:
                cursor = journal_cursor(anchor, self.read_journal)
            except (OSError, ValueError, RuntimeError):  # The file may be half written, or name an older boot.
                cursor = None
            if cursor in [record["__CURSOR"] for record in records[found[-1][0]:]]:
                self.cursor = self.report["kernel_cursor"] = cursor
                self.report["reviewed_evictions"] = len(found)
                return
            if time.monotonic() >= end:
                return
            time.sleep(POLL)

    def counter(self, name):
        return int((self.device / f"mem_info_{name}").read_text())

    def memory(self, minimum, pressure):
        check_pressure((self.proc / "pressure/memory").read_text(), pressure)
        available = 1024 * int(re.search(r"^MemAvailable:\s*(\d+) kB$",
                                         (self.proc / "meminfo").read_text(), re.M)[1])
        gtt = self.counter("gtt_used")
        margin = self.counter("gtt_total") - gtt
        if available < minimum or margin < GTT_FREE:
            raise RuntimeError(f"insufficient memory: {available} bytes available, {margin} bytes GTT free")
        self.margins.append((available, margin))
        return self.counter("vram_used") + gtt

    def kernel(self):
        check_kernel(self.read_journal(f"--cursor={self.cursor}"), self.cursor)

    def sample(self):
        self.peak = max(self.peak, self.memory(LIVE_AVAILABLE, LIVE_PRESSURE) - self.baseline)
        # The counters cover the whole card. A CPU run does not hold the GPU lock, so there the growth is another job's.
        if self.peak > MAX_GROWTH and self.report.get("device") != "task":
            raise RuntimeError(f"device memory grew by {self.peak} bytes")

    def watch(self):
        try:
            due = 0.0
            while not self.done.wait(INTERVAL):
                self.sample()
                if time.monotonic() >= due:
                    self.kernel()
                    due = time.monotonic() + JOURNAL_INTERVAL
                self.sampled = time.monotonic()
        except BaseException as error:  # A sampler that cannot sample must stop the run.
            self.failure = error
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    def check(self):
        """Called between stages: catch a sampler that died or stalled without raising."""
        if self.failure is None and (not self.thread.is_alive() or time.monotonic() - self.sampled > STALE):
            self.failure = RuntimeError("the device guard stopped sampling")
        if self.failure is not None:
            raise RuntimeError(f"device guard: {self.failure}") from self.failure

    def __enter__(self):
        # A shell starts "&" jobs with SIGINT ignored, and then the signal of watch() would stop nothing.
        self.handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.sampled = time.monotonic()  # Not in __init__: inputs may be prepared before the run.
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, error, trace):
        try:
            if self.failure is None and not isinstance(error, Exception):
                self.check()
            self.done.set()
            self.thread.join(timeout=5)
            if self.failure is None:
                self.sample()
                self.kernel()
        except Exception as problem:
            self.failure = self.failure or problem
        finally:
            self.done.set()
            signal.signal(signal.SIGINT, self.handler)
            available, margin = map(min, zip(*self.margins))
            self.report["guard"] = {"device_growth_peak_bytes": self.peak, "available_min_bytes": available,
                                    "gtt_free_min_bytes": margin, "samples": len(self.margins),
                                    "failure": str(self.failure) if self.failure else None}
        if self.failure is not None:
            raise RuntimeError(f"device guard: {self.failure}") from (error or self.failure)
        leaked = Path(f"/proc/self/task/{os.getpid()}/children").read_text().split()
        if leaked:
            raise RuntimeError(f"the replay left child processes: {leaked}")
