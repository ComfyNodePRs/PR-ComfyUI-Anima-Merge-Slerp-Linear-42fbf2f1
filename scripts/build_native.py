#!/usr/bin/env python3
"""Build the Rust core with every speed optimisation.

For each flavor (abi3, abi3t):
  pgo   : instrumented build, run scripts/pgo_workload.py, rebuild with the profile
  bolt  : (Linux) post-link optimisation of that binary with llvm-bolt
Fat LTO and a single codegen unit come from rust/Cargo.toml.

The two stages are separate so that Linux CI can compile inside a manylinux
container (old glibc) and run BOLT on the host.
"""

import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import elfstack

ROOT = Path(__file__).resolve().parent.parent
WORKLOAD = ROOT / "scripts" / "pgo_workload.py"
NAME = "_anima_merge_core"
LINUX = sys.platform.startswith("linux")


def run(command, **options):
    print("+", " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], check=True, **options)


def output(command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def suffix():
    return ".pyd" if sys.platform == "win32" else ".so"


def host_triple():
    return next(line.split()[1] for line in output(["rustc", "-vV"]).splitlines() if line.startswith("host:"))


def find_profdata():
    if os.environ.get("LLVM_PROFDATA"):
        return os.environ["LLVM_PROFDATA"]
    exe = ".exe" if sys.platform == "win32" else ""
    inside = (
        Path(output(["rustc", "--print", "sysroot"]))
        / "lib"
        / "rustlib"
        / host_triple()
        / "bin"
        / f"llvm-profdata{exe}"
    )
    if inside.exists():
        return str(inside)
    found = shutil.which("llvm-profdata")
    if found:
        return found
    raise SystemExit("llvm-profdata not found: rustup component add llvm-tools-preview")


def cargo_build(python, flavor, target, work, rustflags):
    environment = dict(
        os.environ, PYO3_PYTHON=str(python), CARGO_TARGET_DIR=str(work), CARGO_ENCODED_RUSTFLAGS="\x1f".join(rustflags)
    )
    if sys.platform == "darwin":
        environment.setdefault("MACOSX_DEPLOYMENT_TARGET", "11.0")
    # --target keeps the flags away from build scripts
    run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            ROOT / "rust" / "Cargo.toml",
            "-p",
            "anima-merge-py",
            "--features",
            flavor,
            "--target",
            target,
        ],
        env=environment,
    )
    name = {"win32": f"{NAME}.dll", "darwin": f"lib{NAME}.dylib"}.get(sys.platform, f"lib{NAME}.so")
    return Path(work) / target / "release" / name


def pgo(python, flavor, target, work, destination):
    profiles = work / "profiles"
    shutil.rmtree(profiles, ignore_errors=True)
    profiles.mkdir(parents=True)

    flags = [f"-Cprofile-generate={profiles}"]
    if sys.platform == "win32" and target.startswith("aarch64"):
        # link.exe's Arm64 branch optimisation pads the name section, and llvm-profdata then
        # rejects the profile ("symbol name is empty"): https://github.com/llvm/llvm-project/pull/244211
        flags.append("-Clink-arg=/OPT:NOLBR")
    built = cargo_build(python, flavor, target, work / "generate", flags)
    instrumented = work / f"instrumented{suffix()}"
    shutil.copy2(built, instrumented)
    run([python, WORKLOAD, instrumented])
    raw = glob.glob(str(profiles / "*.profraw"))
    if not raw:
        raise SystemExit("the PGO workload produced no profile")
    merged = work / "merged.profdata"
    run([find_profdata(), "merge", "-o", merged, *raw])

    flags = [f"-Cprofile-use={merged}", "-Cllvm-args=-pgo-warn-missing-function"]
    if LINUX:  # BOLT needs relocations and the symbol table
        flags += ["-Clink-arg=-Wl,--emit-relocs", "-Cstrip=none"]
    built = cargo_build(python, flavor, target, work / "use", flags)
    shutil.copy2(built, destination)


def find_bolt():
    for name in (
        "llvm-bolt",
        "llvm-bolt-23",
        "llvm-bolt-22",
        "llvm-bolt-21",
        "llvm-bolt-20",
        "llvm-bolt-19",
        "llvm-bolt-18",
    ):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    candidates = sorted(glob.glob("/usr/lib/llvm-*/bin/llvm-bolt"), reverse=True)
    if candidates:
        return Path(candidates[0])
    raise SystemExit("llvm-bolt not found (apt install bolt-23)")


def bolt(python, binary, work):
    llvm_bolt = find_bolt()
    profile = work / "bolt.fdata"
    instrumented, optimised = work / "bolt-instrumented.so", work / "bolt-optimised.so"
    profile.unlink(missing_ok=True)
    # the runtime library is looked up relative to the llvm-bolt installation
    run(
        [
            llvm_bolt,
            binary,
            "-instrument",
            "-o",
            instrumented,
            f"--instrumentation-file={profile}",
            "--runtime-instrumentation-lib=libbolt_rt_instr.a",
        ]
    )
    elfstack.make_stack_non_executable(instrumented)  # the workload may run on a glibc that refuses an executable stack
    run([python, WORKLOAD, instrumented])
    if not profile.is_file() or not profile.stat().st_size:
        raise SystemExit("the BOLT workload produced no profile")
    flags = [
        "-reorder-blocks=ext-tsp",
        "-reorder-functions=cdsort",
        "-split-functions",
        "-split-all-cold",
        "-split-eh",
        "-icf=1",
        "-use-gnu-stack",
        "-dyno-stats",
    ]
    run([llvm_bolt, binary, "-o", optimised, f"-data={profile}", *flags])
    shutil.copy2(optimised, binary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["pgo", "bolt", "all"], default="all")
    parser.add_argument("--python", default=sys.executable, help="interpreter for the abi3 build (>= 3.12)")
    parser.add_argument("--python-t", help="free-threaded interpreter (>= 3.15) for the abi3t build")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: bin/<platform>)")
    parser.add_argument("--work", type=Path, default=ROOT / "rust" / "target" / "optimised")
    parser.add_argument("--target", default=None, help="Rust target triple (default: this machine)")
    parser.add_argument("--no-bolt", action="store_true", help="skip BOLT in --stage all")
    args = parser.parse_args()

    destination = args.out
    if destination is None:
        sys.path.insert(0, str(ROOT))
        import native

        destination = Path(native.binary_path()).parent
    destination.mkdir(parents=True, exist_ok=True)
    target = args.target or host_triple()

    interpreters = {"abi3": args.python}
    if args.python_t:
        interpreters["abi3t"] = args.python_t
    elif sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise SystemExit("pass a GIL-enabled interpreter as --python and this one as --python-t")

    for flavor, python in interpreters.items():
        work = (args.work / flavor).resolve()
        work.mkdir(parents=True, exist_ok=True)
        binary = destination.resolve() / f"{NAME}.{flavor}{suffix()}"
        if args.stage in ("pgo", "all"):
            pgo(python, flavor, target, work, binary)
        if LINUX and (args.stage == "bolt" or (args.stage == "all" and not args.no_bolt)):
            bolt(python, binary, work)
        if LINUX and args.stage != "pgo":
            run(["strip", "--strip-unneeded", binary])
            # BOLT's -use-gnu-stack (needed for strip) removes PT_GNU_STACK; glibc 2.41+ then refuses to load the file
            print(f"{binary.name}: PT_GNU_STACK {elfstack.make_stack_non_executable(binary)}")
            if elfstack.stack_flags(binary) != elfstack.PF_RW:
                raise SystemExit(f"{binary} would need an executable stack")
        run([python, WORKLOAD, binary])  # the final binary must load and run
        print(f"built {binary} ({binary.stat().st_size / 1e6:.2f} MB, {platform.machine()})")


if __name__ == "__main__":
    main()
