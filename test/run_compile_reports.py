#!/usr/bin/env python3
"""Compile report sweep for Qwen3-TTS kernels, control roots (m0/m1 x v0/v2), and command links."""

import argparse
import concurrent.futures
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run(cmd, cwd=ROOT, timeout=1800):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True,
                          timeout=timeout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-bin-dir", default=os.environ.get("LOOM_BIN_DIR"),
                        help="folder of the Loom tools; default: LOOM_BIN_DIR, then PATH")
    parser.add_argument("--out", default=str(ROOT / "scratch" / "compile_reports"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--targets", default="x86:avx2,amdgpu:gfx11-generic")
    parser.add_argument("--skip-control", action="store_true")
    args = parser.parse_args()
    found = args.loom_bin_dir or os.path.dirname(shutil.which("loom-import-cxx") or "")
    if not found:
        parser.error("no Loom tools: set LOOM_BIN_DIR or pass --loom-bin-dir")
    bin_dir = pathlib.Path(found)
    out = pathlib.Path(args.out)
    imp = out / "import"
    imp.mkdir(parents=True, exist_ok=True)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    import_specs = [
        ("commands", "program/model/commands.cxx",
         ["--I=program/model", "--I=."]),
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

    text = imported["commands"].read_text()
    roots = sorted(set(re.findall(r"(?m)^kernel\.def @([A-Za-z0-9_]+)", text)))
    command_roots = sorted(set(re.findall(
        r"(?m)^command\.def\s+(?:public\s+)?@([A-Za-z0-9_]+)", text)))
    print(f"kernel roots: {len(roots)}, command roots: {len(command_roots)}")

    linked = imp / "commands.loombc"
    res = run([str(bin_dir / "loom-link"), "--mode=link",  # As the server.
               str(imported["commands"]),
               "--library=program/model/vector_math.loom",
               *(f"--root=@{root}" for root in roots + command_roots),
               "--to=bc", f"--output={linked}"])
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit("link failed: program/model/vector_math.loom")
    imported["commands"] = linked

    jobs = []
    for root in roots:
        for target in targets:
            tag = "gpu" if target.startswith("amdgpu") else target.split(":")[-1]
            jobs.append(("kernel", root, target, tag,
                         f"{root}_{tag}", "commands", None))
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
                                 src, (model_size, variant_type, 0)))
        for model_size in (0, 1):
            for variant_type in (0, 2):
                jobs.append(("control", "speech_prepare_v2", "vm:core",
                             f"core_m{model_size}_v{variant_type}_q8",
                             f"speech_prepare_v2_m{model_size}_v{variant_type}_q8",
                             "prepare", (model_size, variant_type, 1)))
        for root in command_roots:
            jobs.append(("command", root, "link", "link", root, "commands", None))

    def execute(job):
        kind, root, target, tag, stem, src_name, cfg = job
        src = imported[src_name]
        if kind == "kernel":
            extra = []
            if target.startswith("amdgpu"):
                extra = ["--format=amdgpu-hsaco"]
            report = out / f"{stem}.json"
            artifact = out / f"{stem}.out"
            cmd = [str(bin_dir / "loom-compile"), str(src),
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
            cmd = [str(bin_dir / "loom-compile"), str(src),
                   f"--target={target}", f"--root=@{root}",
                   f"--output={artifact}", "--compile-report=summary",
                   f"--compile-report-output={report}", *extra]
        else:
            report = out / "command" / f"{stem}.log"
            artifact = out / "command" / f"{stem}.loombc"
            report.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(bin_dir / "loom-link"), str(src),
                   "--mode=link", f"--root=@{root}",
                   "--to=bc", f"--output={artifact}"]
        err_path = report.with_suffix(".err")
        res = run(cmd)
        err_path.write_text(res.stdout + res.stderr)
        ok = (res.returncode == 0 and
              not re.search(r"(?i)warning:|error:", res.stdout + res.stderr))
        return (kind, root, target, ok, res.returncode,
                res.stdout + res.stderr)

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
