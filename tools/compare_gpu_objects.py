#!/usr/bin/env python3
"""Compare the GPU objects of two compile sweeps.

    python3 tools/compare_gpu_objects.py OLD NEW

OLD and NEW are output folders of test/run_compile_reports.py (--out). For each
kernel whose object differs, this prints the ELF sections that differ. The
machine code is in .text, the metadata in .note. The exit code is 1 if a kernel
has other machine code or is missing in one of the folders.
"""

import argparse
import pathlib
import struct

NOBITS = 8  # Type of a section that takes no space in the file.


def sections(data):
    """The contents of all sections of a 64-bit little-endian ELF file, by name."""
    if data[:6] != b"\x7fELF\x02\x01":
        raise SystemExit("not a 64-bit little-endian ELF file")
    table, = struct.unpack_from("<Q", data, 0x28)
    size, count, names = struct.unpack_from("<HHH", data, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", data, table + i * size) for i in range(count)]
    strings = headers[names][4]
    result = {}
    for name, kind, _, _, offset, length in headers:
        start = strings + name
        key = data[start:data.index(b"\0", start)].decode()
        result[key] = b"" if kind == NOBITS else data[offset:offset + length]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=pathlib.Path)
    parser.add_argument("new", type=pathlib.Path)
    args = parser.parse_args()

    old, new = ({path.name for path in folder.glob("*_amdgpu_*.out")} for folder in (args.old, args.new))
    if not old & new:
        raise SystemExit("the two folders have no GPU object (*_amdgpu_*.out) in common")
    for name in sorted(old ^ new):
        print(f"only in {args.old if name in old else args.new}: {name}")

    identical = recoded = 0
    for name in sorted(old & new):
        before, after = ((folder / name).read_bytes() for folder in (args.old, args.new))
        if before == after:
            identical += 1
            continue
        before, after = sections(before), sections(after)
        parts = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
        line = f"{name.removesuffix('.out')}: {', '.join(parts) or 'only the ELF headers'}"
        if ".text" in parts:
            recoded += 1
            line += f" ({len(before['.text'])} -> {len(after['.text'])} bytes of machine code)"
        print(line)
    print(f"{len(old & new)} kernels: {identical} identical, {recoded} with other machine code")
    raise SystemExit(1 if recoded or old != new else 0)


if __name__ == "__main__":
    main()
