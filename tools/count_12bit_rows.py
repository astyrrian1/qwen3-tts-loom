#!/usr/bin/env python3
"""Count the BF16 weights that do not fit the lossless 12-bit rows of docs/reuse.md. Needs NumPy.

Only the matrices of the one-token projections count. A row is one output, as the kernels read it. A weight does not fit
if it is zero, subnormal or more than 15 powers of two below the largest of its row. A packed row takes 12 bits per
weight, a 16-byte header with room for one such weight, and 8 bytes for each further one.
"""
import argparse
import json
from pathlib import Path
import re
import struct

import numpy as np

CHECKPOINT = Path(__file__).resolve().parent.parent / "parameter/model.safetensors"


def matrices(path):
    """Name and BF16 bits of each projection matrix in a safetensors file."""
    with path.open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    data = np.memmap(path, np.uint8, "r", 8 + size)
    for name, info in header.items():
        if (name != "__metadata__" and info["dtype"] == "BF16" and len(info["shape"]) == 2
                and re.search("proj|lm_head|codec_head", name) and "speaker" not in name):
            start, end = info["data_offsets"]
            yield name, np.frombuffer(data[start:end], np.uint16).reshape(info["shape"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=CHECKPOINT)
    groups = {}
    for name, bits in matrices(parser.parse_args().checkpoint):
        exponent = ((bits >> 7) & 255).astype(np.int16)
        lowest = np.maximum(exponent.max(axis=1, keepdims=True) - 15, 1)
        misfits = (exponent < lowest).sum(axis=1)
        packed = bits.size * 3 // 2 + 16 * len(bits) + 8 * int(np.maximum(misfits - 1, 0).sum())
        groups.setdefault(re.sub(r"\d+", "N", name), []).append((bits.size, int(misfits.sum()), int(misfits.max()), packed))
    if not groups:
        raise SystemExit("no projection matrix found")
    groups = dict(sorted(groups.items()))
    groups["all"] = [row for rows in groups.values() for row in rows]
    for name, rows in groups.items():
        size, misfits, worst, packed = (sum(row[0] for row in rows), sum(row[1] for row in rows),
                                        max(row[2] for row in rows), sum(row[3] for row in rows))
        print(f"{name}: {misfits} of {size} weights do not fit ({1e6 * misfits / size:.1f} per million), at most {worst} "
              f"in a row, {packed / 1e9:.3f} GB instead of {2 * size / 1e9:.3f} GB ({packed / (2 * size):.4f})")


if __name__ == "__main__":
    main()
