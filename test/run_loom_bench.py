#!/usr/bin/env python3
"""Run isolated production-shape Qwen3-TTS kernel benchmarks.

Imports program/model/commands.cxx (which includes the talker/linear/codec
kernels), merges program/model/vector_math.loom into it, appends the benchmark
cases from test/loom/bench_kernels.loom, and invokes loom-benchmark with
dispatch_complete timing.
"""

import argparse
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def tool(bin_dir, name):
    if bin_dir:
        candidate = pathlib.Path(bin_dir) / name
        if candidate.exists():
            return str(candidate)
    resolved = shutil.which(name)
    if resolved:
        return resolved
    raise SystemExit(f"missing tool {name}; pass --loom-bin-dir")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-bin-dir", default="")
    parser.add_argument("--device", default="amdgpu://1")
    parser.add_argument("--target", default="amdgpu:gfx11-generic")
    parser.add_argument("--benchmark", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=50)
    parser.add_argument("--measure", default="dispatch_complete")
    parser.add_argument("--output", default=str(ROOT / "scratch/bench_kernels.json"))
    args = parser.parse_args()

    out_dir = ROOT / "scratch/bench-kernels"
    out_dir.mkdir(parents=True, exist_ok=True)
    imported = out_dir / "commands.loom"
    subprocess.run([
        tool(args.loom_bin_dir, "loom-import-cxx"),
        str(ROOT / "program/model/commands.cxx"),
        f"--I={ROOT / 'program/model'}",
        f"--output={imported}",
    ], check=True, cwd=ROOT)

    fixture_dir = out_dir / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    for fixture in (ROOT / "test/loom/fixtures").glob("bench_work_*.npy"):
        shutil.copy2(fixture, fixture_dir / fixture.name)
    body = (ROOT / "test/loom/bench_kernels.loom").read_text()
    merged = out_dir / "bench_linked.loombc"
    r3_imported = out_dir / "r3_kernels.loom"
    subprocess.run([
        tool(args.loom_bin_dir, "loom-import-cxx"),
        str(ROOT / "program/model/r3_kernels.cxx"),
        f"--I={ROOT / 'program/model'}",
        f"--output={r3_imported}",
    ], check=True, cwd=ROOT)
    decls = {}
    for match in re.finditer(
        r"kernel\.launch @([A-Za-z0-9_]+)\(([^)]*)\)\s*:\s*\(([^)]*)\)", body
    ):
        sym, _, types = match.group(1), match.group(2), match.group(3)
        if sym in decls:
            continue
        params = []
        for idx, typ in enumerate(x.strip() for x in types.split(",") if x.strip()):
            arg_t = "buffer" if typ.startswith("tensor<") else typ
            params.append(f"%a{idx}: {arg_t}")
        decls[sym] = f"kernel.decl @{sym}() launch({', '.join(params)})"
    bench_cases = out_dir / "bench_kernels.loom"
    bench_cases.write_text(
        "\n".join(decls[k] for k in sorted(decls)) + "\n\n" + body
    )
    subprocess.run([
        tool(args.loom_bin_dir, "loom-link"), "--mode=link",
        str(bench_cases),
        f"--library={imported}",
        f"--library={r3_imported}",
        f"--library={ROOT / 'program/model/vector_math.loom'}",
        "--include-input-tests=true",
        "--to=bc",
        f"--output={merged}",
    ], check=True, cwd=ROOT)

    output_path = pathlib.Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    command = [
        tool(args.loom_bin_dir, "loom-benchmark"),
        str(merged),
        f"--device={args.device}",
        f"--target={args.target}",
        f"--measure={args.measure}",
        f"--batch-size={args.batch_size}",
        f"--max-batches={args.max_batches}",
        f"--output={output_path}",
    ]
    for benchmark in args.benchmark:
        command.append(f"--benchmark={benchmark}")
    print(" ".join(command), file=sys.stderr)
    subprocess.run(command, check=True, cwd=ROOT)
    print(output_path.read_text())


if __name__ == "__main__":
    main()
