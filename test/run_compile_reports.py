#!/usr/bin/env python3
"""Compile report sweep for Qwen3-TTS kernels, control roots (m0/m1 x v0/v2, wq 0..4),
all 4 command source variants, command links, and loom-lint on all 5 weights*.loom policies.

A GPU kernel that spills registers or uses private memory counts as a failure.
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEIGHT_POLICIES = [
    "program/model/weights.loom",
    "program/model/weights_q8.loom",
    "program/model/weights_q4.loom",
    "program/model/weights_q4_c16.loom",
    "program/model/weights_q4_c16_p4.loom",
]
COMMAND_SOURCES = [
    ("commands", "program/model/commands.cxx"),
    ("commands_q4", "program/model/commands_q4.cxx"),
    ("commands_q4_c16", "program/model/commands_q4_c16.cxx"),
    ("commands_q4_c16_p4", "program/model/commands_q4_c16_p4.cxx"),
]
SPILLS = ("allocation_spill_count", "allocation_materialized_spill_store_bytes",
          "allocation_materialized_reload_bytes", "private_memory_bytes")


def run(cmd, cwd=ROOT, timeout=1800):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True,
                          timeout=timeout)


def spills(report):
    """One line for each kernel of a GPU report and each kind of spill or private memory in it."""
    rows = json.loads(report.read_text())["entries"]["rows"]
    return "".join(f"{row['function']}: {key} {row[key]}\n" for row in rows for key in SPILLS if row[key])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-bin-dir", default=os.environ.get("LOOM_BIN_DIR"),
                        help="folder of the Loom tools; default: LOOM_BIN_DIR, then PATH")
    parser.add_argument("--out", default=str(ROOT / "scratch" / "compile_reports"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--targets", default="x86:avx2,amdgpu:gfx11-generic")
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--skip-variants", action="store_true")
    args = parser.parse_args()
    found = args.loom_bin_dir or os.path.dirname(shutil.which("loom-import-cxx") or "")
    if not found:
        parser.error("no Loom tools: set LOOM_BIN_DIR or pass --loom-bin-dir")
    bin_dir = pathlib.Path(found)
    out = pathlib.Path(args.out)
    imp = out / "import"
    imp.mkdir(parents=True, exist_ok=True)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    cmd_specs = COMMAND_SOURCES if not args.skip_variants else [COMMAND_SOURCES[0]]
    import_specs = [
        *[(name, path, ["--I=program/model", "--I=."]) for name, path in cmd_specs],
        ("prepare", "program/service/speech/prepare.cxx",
         ["--I=program/model", "--I=program/service/speech", "--I=."]),
        ("control", "program/service/speech/control.cxx",
         ["--I=program/model", "--I=program/service/speech", "--I=."]),
        ("config", "program/model/config.cxx",
         ["--I=program/model", "--I=."]),
    ]
    imported = {}
    for name, path, includes in import_specs:
        dest = imp / f"{name}.loom"
        cmd = [str(bin_dir / "loom-import-cxx"), path, *includes,
               f"--output={dest}"]
        res = run(cmd)
        if res.returncode != 0:
            sys.stderr.write(res.stdout + res.stderr)
            raise SystemExit(f"import failed: {path}")
        imported[name] = dest
        print("imported", name, dest)

    # Link each commands*.loom with vector_math.loom and record its roots.
    cmd_roots_by_name = {}
    linked_cmds = {}
    for name, _ in cmd_specs:
        text = imported[name].read_text()
        k_roots = sorted(set(re.findall(r"(?m)^kernel\.def @([A-Za-z0-9_]+)", text)))
        c_roots = sorted(set(re.findall(
            r"(?m)^command\.def\s+(?:public\s+)?@([A-Za-z0-9_]+)", text)))
        print(f"{name}: kernel roots={len(k_roots)}, command roots={len(c_roots)}")
        linked = imp / f"{name}.loombc"
        res = run([str(bin_dir / "loom-link"), "--mode=link",
                   str(imported[name]),
                   "--library=program/model/vector_math.loom",
                   *(f"--root=@{root}" for root in k_roots + c_roots),
                   "--to=bc", f"--output={linked}"])
        if res.returncode != 0:
            sys.stderr.write(res.stdout + res.stderr)
            raise SystemExit(f"link failed: {name}")
        linked_cmds[name] = linked
        cmd_roots_by_name[name] = (k_roots, c_roots)

    jobs = []
    # Full kernel matrix for base `commands`; variant-specific new/changed roots for q4/c16/p4.
    base_k, base_c = cmd_roots_by_name["commands"]
    for root in base_k:
        for target in targets:
            tag = target.split(":")[-1]
            jobs.append(("kernel", root, target, tag, f"{root}_{tag}", linked_cmds["commands"], None))
    seen_variant_roots = set(base_k)
    for name, _ in cmd_specs[1:]:
        vk, vc = cmd_roots_by_name[name]
        for root in vk:
            if root in seen_variant_roots:
                continue
            seen_variant_roots.add(root)
            for target in targets:
                tag = target.split(":")[-1]
                jobs.append(("kernel", root, target, tag, f"{name}_{root}_{tag}", linked_cmds[name], None))
        for root in vc:
            jobs.append(("command", root, "link", "link", f"{name}_{root}", linked_cmds[name], None))

    # Lint all 5 weight policy files.
    for policy in WEIGHT_POLICIES:
        jobs.append(("lint", policy, "lint", "lint", pathlib.Path(policy).stem, pathlib.Path(policy), None))

    control_roots = [
        ("speech_prepare_v2", "prepare"),
        ("speech_prepare_voice_v2", "control"),
        ("speech_prepare_request_v2", "control"),
        ("speech_prepare_work_v2", "control"),
        ("speech_prepare_batch_v2", "control"),
        ("speech_generate_v2", "control"),
        ("speech_complete_v2", "control"),
    ]
    if not args.skip_control:
        for model_size in (0, 1):
            for variant_type in (0, 2):
                tag = f"core_m{model_size}_v{variant_type}"
                for root, src in control_roots:
                    jobs.append(("control", root, "vm:core", tag,
                                 f"{root}_m{model_size}_v{variant_type}",
                                 imported[src], (model_size, variant_type, 0)))
        # speech_prepare_v2 for weight_quant in {0, 1, 2, 3, 4} (wq=0 covered above)
        for model_size in (0, 1):
            for variant_type in (0, 2):
                for wq in (1, 2, 3, 4):
                    jobs.append(("control", "speech_prepare_v2", "vm:core",
                                 f"core_m{model_size}_v{variant_type}_wq{wq}",
                                 f"speech_prepare_v2_m{model_size}_v{variant_type}_wq{wq}",
                                 imported["prepare"], (model_size, variant_type, wq)))
        for root in base_c:
            jobs.append(("command", root, "link", "link", f"commands_{root}", linked_cmds["commands"], None))

    def execute(job):
        kind, root, target, tag, stem, src_path, cfg = job
        if kind == "kernel":
            extra = ["--format=amdgpu-hsaco"] if target.startswith("amdgpu") else []
            report = out / f"{stem}.json"
            artifact = out / f"{stem}.out"
            cmd = [str(bin_dir / "loom-compile"), str(src_path),
                   f"--target={target}", f"--root=@{root}",
                   f"--output={artifact}", "--compile-report=summary",
                   f"--compile-report-output={report}", *extra]
        elif kind == "control":
            ms, vt, wq = cfg
            extra = [f"--config=tts.variant_type={vt}",
                     f"--config=tts.model_size={ms}",
                     f"--config=tts.weight_quant={wq}",
                     "--config=tts.decode_first_frames=2"]
            report = out / "control" / f"{stem}.json"
            artifact = out / "control" / f"{stem}.out"
            report.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(bin_dir / "loom-compile"), str(src_path),
                   f"--target={target}", f"--root=@{root}",
                   f"--output={artifact}", "--compile-report=summary",
                   f"--compile-report-output={report}", *extra]
        elif kind == "lint":
            report = out / "lint" / f"{stem}.log"
            report.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(bin_dir / "loom-lint"), str(ROOT / root)]
        else:
            report = out / "command" / f"{stem}.log"
            artifact = out / "command" / f"{stem}.loombc"
            report.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(bin_dir / "loom-link"), str(src_path),
                   "--mode=link", f"--root=@{root}",
                   "--to=bc", f"--output={artifact}"]
        err_path = report.with_suffix(".err")
        res = run(cmd)
        log = res.stdout + res.stderr
        ok = (res.returncode == 0 and
              not re.search(r"(?i)warning:|error:", log))
        if ok and target.startswith("amdgpu"):
            spilled = spills(report)
            ok, log = not spilled, log + spilled
        err_path.write_text(log)
        return kind, root, target, ok, res.returncode, log

    failures = []
    ok_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for kind, root, target, ok, rc, log in pool.map(execute, jobs):
            if ok:
                ok_count += 1
            else:
                failures.append((kind, root, target, rc, log[-600:]))
                print(f"FAIL {kind} {root} {target} rc={rc}")
                print(log[-600:])
    print(f"PASS {ok_count}/{len(jobs)} compile reports ({', '.join(targets)})")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
