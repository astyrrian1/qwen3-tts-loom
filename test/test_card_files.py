"""loom-fetch copies only the files that the card names, so a program must name every file that it includes."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def included(path):
    """Every file of this repository that path includes, directly or through another file."""
    found, todo = set(), [path]
    while todo:
        source = todo.pop()
        for name in INCLUDE.findall((ROOT / source).read_text()):
            file = (ROOT / source).parent / name
            if not file.exists():
                file = ROOT / "program/model" / name
            file = str(file.resolve().relative_to(ROOT))
            if file not in found:
                found.add(file)
                todo.append(file)
    return found


class CardFiles(unittest.TestCase):
    def test_programs_name_every_file_that_they_include(self):
        programs = json.loads((ROOT / "model.json").read_text())["programs"]
        for name, program in programs.items():
            for entry in program["inputs"] + program["libraries"]:
                entry = {"path": entry} if isinstance(entry, str) else entry
                with self.subTest(program=name, file=entry["path"]):
                    self.assertEqual(sorted(included(entry["path"]) - set(entry.get("data", []))), [])

    def test_programs_name_the_weight_policy_of_each_preset(self):
        card = json.loads((ROOT / "model.json").read_text())
        source = (ROOT / "program/service/speech/prepare.cxx").read_text()
        policies = dict(re.findall(r'weight_quant == (\d)\s*\?\s*loom::buffer::root\(loom::buffer::constant\("([^"]+)"\)', source))
        default_match = re.search(r'loom::buffer::constant\("(weights[^"]*\.loom)"\)', source)
        self.assertIsNotNone(default_match, "prepare.cxx must name a weights*.loom policy")
        default_policy = default_match.group(1)
        for name, preset in card["presets"].items():
            config = card["variants"][preset["variant"]]["services"]["speech"]["config"]
            policy = policies.get(str(config.get("tts.weight_quant", 0)), default_policy)
            prepare, = [entry for entry in card["programs"][preset["programs"]]["inputs"] if entry["path"].endswith("prepare.cxx")]
            with self.subTest(preset=name):
                self.assertIn(f"program/model/{policy}", prepare["data"])

    def test_named_files_exist(self):
        programs = json.loads((ROOT / "model.json").read_text())["programs"]
        for program in programs.values():
            for entry in program["inputs"] + program["libraries"]:
                entry = {"path": entry} if isinstance(entry, str) else entry
                for path in [entry["path"], *entry.get("data", [])]:
                    self.assertTrue((ROOT / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
