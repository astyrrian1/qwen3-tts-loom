#!/usr/bin/env python3
"""Measure the rates behind bench/roofline.json: arithmetic in registers only, and a streaming read.

  wmma     BF16 matrix product, gen_peak.py of the Loom skills with a quarter of its workgroups
  fma      F32 fused multiply-add as dual instructions (v_dual_fmac_f32): 2 operations per lane and half
  single   F32 fused multiply-add one at a time (v_fma_f32), what the compiler makes of vector.fmaf
  mul_add  F32 multiply and add as two instructions, for kernels that must round twice. Every dual instruction
           reads its four registers from four different banks
  banks    the same work in the order of an earlier loop: half of the dual instructions read a bank twice
  packed   F16 fused multiply-add, two per lane
  read     bw_read.loom of the Loom skills at half its size: 512 MiB read in order and 32 MiB written, both counted

Four launches in a row take less than 20 ms, because a desktop may run on the same GPU. They are timed together, so a
time per launch is a mean of four. Each series warms up for 5 s, until the power has settled, and then counts 5 s. The series run forwards, backwards and forwards again. A rate is the work of a
launch divided by its median time. Clock and power are not read.

--check compiles the loops and counts their instructions without a GPU. The Loom skills are
https://github.com/loom-fun/loom-skills (MIT license), tested with revision 115655e.
"""
import argparse
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from device_guard import DeviceGuard, journal_cursor, running

ROOT = Path(__file__).resolve().parent.parent
GROUPS, LANES = 640, 640 * 256
VALUES, STEPS = 16, 4096  # Values that each lane computes in one step, and steps per launch.
TARGET = "amdgpu.target<gfx11-generic> @w32 {subgroup_size = 32}\n"
FMAC = """low.func.def inline target<amdgpu.gfx11.generic.core> @fmac(%acc: reg<amdgpu.vgpr>, %a: reg<amdgpu.vgpr>, %b: reg<amdgpu.vgpr>) -> (reg<amdgpu.vgpr>) asm {
  %r = v_fmac_f32 %acc, %a, %b
  return %r
}

"""
# Operands of value k: a[..], b[..]. The orders come from the registers in the compiled program.
SPREAD = [4 * (k // 4) + (0, 3, 1, 2)[k % 4] for k in range(VALUES)]
TURNED = [4 * (k // 4) + (3, 0, 1, 2)[k % 4] for k in range(VALUES)]
PLAIN = list(range(VALUES))
# Products of 4 a with 4 b: two dual instructions in a row use the same four operands.
PAIRS = [(i + p, j + (p ^ q)) for i in (0, 2) for j in (0, 2) for q in (0, 1) for p in (0, 1)]
ORDERS = {"fma": [(a, (2, 3, 0, 1)[b]) for a, b in PAIRS], "single": [(a, (1, 3, 2, 0)[b]) for a, b in PAIRS], "mul_add": list(zip(SPREAD, SPREAD)), "packed": list(zip(PLAIN, TURNED))}
FLOPS = {"fma": 2, "single": 2, "mul_add": 2, "banks": 2, "packed": 4}


def loop(kind, steps=STEPS):
    """mul_add: s = b + s * a. The others: t = t + a * b, then t = t - a * b, so that t changes with every step."""
    packed = kind == "packed"
    item, scalar, wide, count = ("f16", "vector<2xf16>", "vector<8xf16>", 8) if packed else ("f32", "f32", "vector<4xf32>", 4)
    operation = "vector" if packed else "scalar"
    view = f"view<{LANES}x{VALUES // 4}x{count}x{item}>"
    text = [f"""kernel.def target(@w32) @{kind}() {{
  %c1 = index.constant 1 : index
  %groups = index.constant {GROUPS} : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%a_arg: buffer, %b_arg: buffer, %out_arg: buffer) {{
  %a, %b, %out = buffer.assume.noalias %a_arg, %b_arg, %out_arg : buffer, buffer, buffer
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %steps = index.constant {steps // 2} : index
  %group = kernel.workgroup.id<x> : index
  %thread = kernel.workitem.id<x> : index
  %flat = index.madd %group, %c256, %thread : index
  %i = index.assume %flat [range(%flat, 0, {LANES - 1})] : index
  %av = buffer.view %a[%origin] : buffer -> {view}
  %bv = buffer.view %b[%origin] : buffer -> {view}
  %ov = buffer.view %out[%origin] : buffer -> view<{LANES}x{item}>"""]
    for row in range(VALUES // 4):
        text.append(f"  %row{row} = index.constant {row} : index")
        for name in "ab":
            text.append(f"  %{name}_row{row} = vector.load %{name}v[%i, %row{row}, %c0] : {view} -> {wide}")
            part = "vector.slice %{0}_row{1}[{2}]" if packed else "vector.extract %{0}_row{1}[{2}]"
            text += [f"  %{name}{4 * row + k} = {part.format(name, row, k * (count // 4))} : {wide} -> {scalar}" for k in range(4)]
    if kind != "mul_add":
        text.append(f"  %minus = {'vector.splatf' if packed else 'scalar.constant'} -1.0 : {scalar}")
        text += [f"  %n{k} = {operation}.mulf %a{k}, %minus : {scalar}" for k in sorted({a for a, _ in ORDERS[kind]})]
    results, types = (", ".join(part) for part in ([f"%r{k}" for k in range(VALUES)], [scalar] * VALUES))
    text.append(f"  {results} = scf.for %step = [%c0 to %steps step %c1]("
                + ", ".join(f"%t0_{k} = %b{k} : {scalar}" for k in range(VALUES)) + f") -> ({types}) {{")
    for turn, sign in enumerate("an"):
        now, then = f"%t{turn}_", f"%t{turn + 1}_"
        for k, (a, b) in enumerate(ORDERS[kind]):
            text.append({
                "mul_add": f"    %m{turn}_{k} = scalar.mulf {now}{k}, %a{a} : f32",
                "fma": f"    {then}{k} = low.invoke @fmac({now}{k}, %{sign}{a}, %b{b}) : (f32, f32, f32) -> (f32)",
            }.get(kind, f"    {then}{k} = {operation}.fmaf %{sign}{a}, %b{b}, {now}{k} : {scalar}"))
        if kind == "mul_add":
            text += [f"    {then}{k} = scalar.addf %b{b}, %m{turn}_{k} : f32" for k, (_, b) in enumerate(ORDERS[kind])]
    text.append("    scf.yield " + ", ".join(f"%t2_{k}" for k in range(VALUES)) + f" : {types}\n  }}")
    last = "%r0"
    for k in range(1, VALUES):
        text.append(f"  %sum{k} = {operation}.addf {last}, %r{k} : {scalar}")
        last = f"%sum{k}"
    if packed:
        text += [f"  %half{k} = vector.extract {last}[{k}] : {scalar} -> f16" for k in (0, 1)]
        text.append("  %halves = scalar.addf %half0, %half1 : f16")
        last = "%halves"
    text.append(f"  view.store {last}, %ov[%i] : {item}, view<{LANES}x{item}>\n  kernel.return\n}}\n")
    return (FMAC if kind == "fma" else "") + "\n".join(text)


def bank_loop(steps=STEPS):
    """The loop of an earlier measurement (6.1e12 on Strix Halo): the same work as mul_add in another order."""
    view, wide = f"view<{LANES}x4x4xf32>", "vector<4xf32>"
    text = loop("mul_add", steps).replace("@mul_add", "@banks").replace(f"{steps // 2} : index", f"{steps} : index")
    head = [line for line in text[:text.index("  %r0")].splitlines() if "vector.extract" not in line]
    head += ["  " + ", ".join(f"%r{q}" for q in range(4)) + " = scf.for %step = [%c0 to %steps step %c1]("
             + ", ".join(f"%t{q} = %b_row{q} : {wide}" for q in range(4)) + f") -> ({', '.join([wide] * 4)}) {{"]
    for q in range(4):
        head += [f"    %m{q} = vector.mulf %t{q}, %a_row{q} : {wide}", f"    %u{q} = vector.addf %b_row{q}, %m{q} : {wide}"]
    head += ["    scf.yield " + ", ".join(f"%u{q}" for q in range(4)) + f" : {', '.join([wide] * 4)}", "  }",
             f"  %x0 = vector.addf %r0, %r1 : {wide}", f"  %x1 = vector.addf %r2, %r3 : {wide}", f"  %x = vector.addf %x0, %x1 : {wide}"]
    head += [f"  %y{k} = vector.extract %x[{k}] : {wide} -> f32" for k in range(4)]
    head += ["  %z0 = scalar.addf %y0, %y1 : f32", "  %z1 = scalar.addf %y2, %y3 : f32", "  %z = scalar.addf %z0, %z1 : f32",
             f"  view.store %z, %ov[%i] : f32, view<{LANES}xf32>", "  kernel.return", "}", ""]
    assert view in text
    return "\n".join(head)


def case(name, item):
    """A check case for one of our loops, with its inputs from files."""
    size, out = LANES * VALUES * (2 if item == "f16" else 1), f"tensor<{LANES}x{item}>"
    kind = f"tensor<{size}x{item}>"
    return (f'check.case public @case_{name} {{\n  %a = check.file.read.npy path("a_{item}.npy") : {kind}\n'
            f'  %b = check.file.read.npy path("b_{item}.npy") : {kind}\n  %out = check.generate.fill value(0.0) : {out}\n'
            f"  kernel.launch @{name}(%a, %b, %out) : ({kind}, {kind}, {out})\n  check.return\n}}\n\n"
            f"check.benchmark<@case_{name}> @{name}_bm\n")


def prepare(out, skills, steps=STEPS):
    """Write every loop with its inputs. Returns file, work per launch and unit of each."""
    out.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(1)
    for item, count in (("f32", 1), ("f16", 2)):
        for name in "ab":
            np.save(out / f"{name}_{item}.npy", random.uniform(-1, 1, LANES * VALUES * count).astype({"f32": np.float32, "f16": np.float16}[item]))
    series = {}
    for name in ("fma", "single", "mul_add", "banks", "packed"):
        text = bank_loop(steps) if name == "banks" else loop(name, steps)
        (out / f"{name}.loom").write_text(TARGET + text + "\n" + case(name, "f16" if name == "packed" else "f32"))
        series[name] = (name, f"{name}_bm", LANES * VALUES * steps * FLOPS[name], "FLOP/s")
    kbench = skills / ".github/devlab/kbench"
    spec = importlib.util.spec_from_file_location("gen_peak", kbench / "wmma_peak/gen_peak.py")
    peak = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(peak)
    peak.G, peak.NFRAG = GROUPS, GROUPS * peak.NW * 8
    peak.VARIANTS["bf16_rand"] = ("bf16", "rand", "rand")
    text, files = peak.bench("bf16_rand")
    (out / "data").mkdir(exist_ok=True)
    for path, pattern, kind, size in files:
        np.save(out / path, peak.data(pattern, size, kind, random).view(np.int16))  # Same bits. The case declares i16.
    (out / "wmma.loom").write_text(text)
    series["wmma"] = ("k_peak", "peak_bm", GROUPS * peak.NW * peak.ITER * 16 * 2 * 16**3, "FLOP/s")
    text = (kbench / "bw/bw_read.loom").read_text()
    assert "1024 MiB" in text  # In its first comment.
    text = text.replace("1024 MiB", "512 MiB")
    for size in (65536, 67108864, 16777216, 16777215, 268435456):  # Half of the groups, and of every view and tensor.
        assert str(size) in text
        text = text.replace(str(size), str((size + size % 2) // 2 - size % 2))
    (out / "read.loom").write_text(text)
    series["read"] = ("k_read", "read_bm", 2**29 + 2**25, "B/s")  # Read and written.
    return {name: series[name] for name in ("wmma", "fma", "single", "mul_add", "banks", "packed", "read")}


def check(sdk, out, series):
    """Compile for gfx1151 and print how many instructions were paired."""
    for name, (kernel, _, work, unit) in series.items():
        report = out / f"{name}.json"
        subprocess.run([sdk / "loom-compile", out / f"{name}.loom", "--target=amdgpu:gfx1151", f"--root=@{kernel}",
                        "--format=amdgpu-hsaco", f"--output={out / name}.hsaco", "--compile-report=summary",
                        f"--compile-report-output={report}"], check=True)
        count = json.loads(report.read_text())["emission"]
        print(f"{name:8} {count['instruction_count']:4} instructions, {count['coissued_instruction_count']:3} of them dual, "
              f"{work:.3g} {unit[:-2]} per launch", flush=True)


def measure(args, name, benchmark, result):
    """Run one series. Its result goes into a file of its own."""
    command = [args.sdk / "loom-benchmark", args.out / f"{name}.loom", f"--benchmark=@{benchmark}", f"--device={args.device}",
               "--target=amdgpu:gfx1151", "--measure=dispatch_complete", "--batch-size=4", "--input-ring-count=1",
               f"--warmup-time-ms={1000 * args.settle}", f"--min-time-ms={1000 * args.seconds}", "--max-batches=1000000",
               "--stable-p90-to-p50-ppm=0", f"--output={result}"]
    with running(command, cwd=args.out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        said, _ = process.communicate(timeout=args.settle + args.seconds + 60)
    if process.returncode:
        raise SystemExit(f"{name}: loom-benchmark ended with {process.returncode}: {said[-600:]}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sdk", type=Path, required=True, help="folder with loom-benchmark and loom-compile")
    parser.add_argument("--skills", type=Path, required=True, help="checkout of the Loom skills")
    parser.add_argument("--device", default="amdgpu://0")
    parser.add_argument("--settle", type=int, default=5, help="seconds before the count")
    parser.add_argument("--seconds", type=int, default=5, help="seconds that count")
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/rates-run")
    parser.add_argument("--anchor", type=Path, help="file with the last reviewed kernel record: run under the device guard")
    parser.add_argument("--check", action="store_true", help="compile and count only, no GPU")
    args = parser.parse_args()
    if args.anchor and not args.check and not os.environ.get("LOOM_GPU_LOCK_HELD"):
        parser.error("--anchor needs the harness GPU lock")
    args.sdk, args.out = args.sdk.resolve(), args.out.resolve()  # loom-benchmark runs in the folder of its inputs.
    series = prepare(args.out, args.skills)
    check(args.sdk, args.out, series)
    if args.check:
        return
    names, report, times = list(series), {}, {name: [] for name in series}
    guard = DeviceGuard(report, journal_cursor(args.anchor), args.anchor) if args.anchor else nullcontext()
    with guard:
        for turn, name in enumerate(names + names[::-1] + names):
            _, benchmark, work, unit = series[name]
            times[name].append(launch_time(measure(args, name, benchmark, args.out / f"series_{turn:02}_{name}.json")))
            print(f"{name:8} {times[name][-1] / 1e6:7.3f} ms per launch, {work / times[name][-1] * 1e9:.4g} {unit}", flush=True)
            if args.anchor:
                guard.check()
    rates = {name: sorted(series[name][2] / time * 1e9 for time in times[name]) for name in names}
    print("\nmedian of three series (lowest to highest)")
    for name, values in rates.items():
        print(f"{name:8} {median(values):.4g} ({values[0]:.4g} to {values[-1]:.4g}) {series[name][3]}")
    report.update(rates=rates, launch_ns=times)
    (args.out / "rates.json").write_text(json.dumps(report, indent=1) + "\n")


def launch_time(path):
    """The median time of one launch from a result of loom-benchmark."""
    result = json.loads(path.read_text())
    if result["summary"]["failures"]["row_count"] or len(result["work_items"]) != 1:
        raise SystemExit(f"{path}: {json.dumps(result['summary'])}")
    return result["work_items"][0]["measurement"]["operation_timing_ns"]["p50"]


if __name__ == "__main__":
    main()
