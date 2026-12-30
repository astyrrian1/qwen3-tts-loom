"""program/model/weights.loom: which tensors it packs, with which packer, and the size it returns. No SDK, no device."""
import json
from pathlib import Path
import re
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "program/model"
CHECKPOINT = (ROOT / "parameter/speech_tokenizer.safetensors", ROOT / "parameter/model.safetensors")

# [input channels, output channels, taps] of the codec's transposed convolutions.
SHAPES = {
    "decoder.upsample.0.0.conv.weight": (1024, 1024, 2),
    "decoder.upsample.1.0.conv.weight": (1024, 1024, 2),
    "decoder.decoder.1.block.1.conv.weight": (1536, 768, 16),
    "decoder.decoder.2.block.1.conv.weight": (768, 384, 10),
    "decoder.decoder.3.block.1.conv.weight": (384, 192, 8),
    "decoder.decoder.4.block.1.conv.weight": (192, 96, 6),
}


def expected(name):
    """What the policy must do with a tensor: the packers it stages, with their sizes, and the size it returns."""
    if name not in SHAPES:
        return [], 0
    channels_in, channels_out, taps = SHAPES[name]
    size = 4 * channels_in * channels_out * taps
    return [(f"qwen_tts_pack_tc_{channels_in}x{channels_out}x{taps}", size)], size


def prepare_weight(text, key):
    """Evaluate @prepare_weight for one tensor name. A line of a new form is an error, so nothing is passed over."""
    body = re.search(r"^func\.def public @prepare_weight\(%key: buffer\) -> \(i64\) \{\n(.*?)^\}", text, re.S | re.M)[1]
    values, staged = {"%key": key}, []
    for line in body.splitlines():
        line = line.split("//")[0].strip()
        if not line:
            continue
        if m := re.fullmatch(r'(%\w+) = buffer\.constant utf8\("([^"]*)"\) : buffer', line):
            values[m[1]] = m[2]
        elif m := re.fullmatch(r"(%\w+) = scalar\.constant (\d+) : i64", line):
            values[m[1]] = int(m[2])
        elif m := re.fullmatch(r"(%\w+) = scalar\.addi (%\w+), (%\w+) : i64", line):
            values[m[1]] = values[m[2]] + values[m[3]]
        elif m := re.fullmatch(r"(%\w+) = func\.call @pack\((%\w+), (%\w+), (%\w+), (%\w+)\) : .*", line):
            matched = values[m[2]] == values[m[3]]
            if matched:
                staged.append((values[m[4]], values[m[5]]))
            values[m[1]] = values[m[5]] if matched else 0
        elif m := re.fullmatch(r"func\.return (%\w+) : i64", line):
            return staged, values[m[1]]
        else:
            raise AssertionError(f"not understood: {line}")
    raise AssertionError("@prepare_weight does not return")


def tensors(path):
    """Name, type, shape and size of every tensor, from the header of a safetensors file."""
    with path.open("rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
    header.pop("__metadata__", None)
    return {name: (t["dtype"], tuple(t["shape"]), t["data_offsets"][1] - t["data_offsets"][0])
            for name, t in header.items()}


class WeightsPolicyTest(unittest.TestCase):
    def setUp(self):
        self.policy = (MODEL / "weights.loom").read_text(encoding="utf-8")

    def test_packs_exactly_the_transposed_convolutions(self):
        for name in SHAPES:
            others = "encoder." + name, name + ".x", name[1:], name[:-1], name.replace("weight", "bias")
            for key in (name, *others):
                with self.subTest(key=key):
                    self.assertEqual(prepare_weight(self.policy, key), expected(key))

    def test_each_packer_has_the_shape_in_its_name(self):
        commands = dict(re.findall(r"^TTS_PACK_COMMAND\((\w+),\s*(\w+)\)", (MODEL / "commands.cxx").read_text(), re.M))
        kernels = {name: tuple(map(int, shape)) for name, *shape in re.findall(
            r"^TTS_DEFINE_PACK_TRANSCONV_KERNEL\((\w+),\s*(\d+), (\d+), (\d+)\)", (MODEL / "codec.cxx").read_text(), re.M)}
        self.assertEqual({command: kernels[kernel] for command, kernel in commands.items()},
                         {expected(name)[0][0][0]: shape for name, shape in SHAPES.items()})

    def test_every_tensor_of_the_checkpoint(self):
        if not all(path.is_file() for path in CHECKPOINT):
            self.skipTest("no checkpoint in parameter/")
        found = {}
        for path in CHECKPOINT:
            for name, (dtype, shape, size) in tensors(path).items():
                with self.subTest(file=path.name, name=name):
                    self.assertEqual(prepare_weight(self.policy, name), expected(name))
                    if name in SHAPES:
                        self.assertEqual((dtype, shape, size), ("F32", SHAPES[name], expected(name)[1]))
                        found[name] = shape
        self.assertEqual(found, SHAPES)


if __name__ == "__main__":
    unittest.main()
