"""judge_pair.py on made-up manifests: each part of its rule has a case that only this part decides."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import judge_pair

OLD = {"program/model/codec.cxx": "a", "model.json": "b", "loom-serve": "c"}
NEW = {**OLD, "program/model/codec.cxx": "d", "program/model/new.loom": "e"}


def run(inputs, factor=1.0, first=0.4, pcm="same", cases=(("short", 5.0), ("long", 20.0)), **change):
    """A manifest with two rounds, the second 1 % slower than the first. factor is the real-time factor."""
    runs = [{"case": name, "audio_seconds": audio, "pcm_sha256": f"{pcm} {name}", "ttfa_s": first * slower,
             "total_s": audio * factor * slower} for slower in (1.0, 1.01) for name, audio in cases]
    return {"device": "amdgpu", "passed": True, "inputs": inputs, "runs": runs, **change}


def four(new, old=None):
    return [old or run(OLD), new, new, run(OLD)]


class JudgePairTest(unittest.TestCase):
    def reasons(self, runs):
        return judge_pair.judge(runs)[2]

    def test_a_faster_change_is_kept(self):
        rows, gain, reasons, calm = judge_pair.judge(four(run(NEW, 0.7, first=0.3)))
        self.assertEqual([row[0] for row in rows], ["short", "long"])
        self.assertAlmostEqual(gain, 0.3)
        self.assertEqual(reasons, [])
        self.assertTrue(calm)

    def test_each_reason_against_a_change(self):
        for name, new, expected in (
                ("other PCM", run(NEW, 0.7, pcm="other"), ["short: other PCM", "long: other PCM"]),
                ("later first audio", run(NEW, 0.7, first=0.41), ["the first audio comes later"] * 2),
                ("too small", run(NEW, 0.985), ["all cases together: 1.5 % less time, 2 % needed"])):
            with self.subTest(name):
                reasons = self.reasons(four(new))
                self.assertEqual(len(reasons), len(expected))
                for reason, part in zip(reasons, expected):
                    self.assertIn(part, reason)

    def test_one_slow_request_counts(self):
        slow = run(NEW, 0.7)
        slow["runs"][0]["total_s"] = 5.0  # As fast as main's fastest.
        self.assertEqual(self.reasons([run(OLD), run(NEW, 0.7), slow, run(OLD)]),
                         ["short: not every request is faster than each of main"])

    def test_main_was_not_calm(self):
        for factor, expected in ((1.015, True), (1.04, False)):
            with self.subTest(factor):
                self.assertIs(judge_pair.judge(four(run(NEW, 0.7), run(OLD, factor)))[3], expected)

    def test_runs_that_cannot_be_compared(self):
        good = run(NEW, 0.7)
        for name, runs in {
                "a run that failed": four(run(NEW, 0.7, passed=False)),
                "another device": four(run(NEW, 0.7, device="task")),
                "other cases": four(run(NEW, 0.7, cases=(("short", 5.0),))),
                "a version that changed between its runs": [run(OLD), good, run({**NEW, "program/x": "f"}, 0.7), run(OLD)],
                "main and change in the wrong order": [run(OLD), good, run(OLD), good],
                "the same version twice": four(run(OLD, 0.7)),
                "another SDK": four(run({**NEW, "loom-serve": "f"}, 0.7))}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                judge_pair.judge(runs)

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            for expected, new in ((0, run(NEW, 0.7)), (1, run(NEW, 1.0)), (2, run(OLD, 0.7))):
                paths = [Path(folder, f"{expected}-{i}.json") for i in range(4)]
                for path, manifest in zip(paths, four(new)):
                    path.write_text(json.dumps(manifest))
                with mock.patch("sys.argv", ["judge_pair.py", *map(str, paths)]), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(judge_pair.main(), expected)
                self.assertIn(("KEPT", "NOT KEPT", "NOT COMPARABLE")[expected], out.getvalue())


if __name__ == "__main__":
    unittest.main()
