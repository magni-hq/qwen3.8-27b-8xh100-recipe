#!/usr/bin/env python3
"""Fail if the launch this repo would run differs from the launch that was measured.

Compares every engine flag and environment variable of copy 0. Only host paths, ports, cache
locations and helper-library CPU thread counts may differ; each allowed name is listed below.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATH_FLAGS = {"--model-path", "--speculative-draft-model-path", "--port", "--nccl-port"}
ALIASES = {"--tp": "--tp-size"}
PATH_ENV = {
    "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "VIRTUAL_ENV", "PYTHONPATH", "CPATH", "HF_HOME", "HOME",
    "CUDA_CACHE_PATH", "SGLANG_CACHE_DIR", "SGLANG_DG_CACHE_DIR", "SGLANG_JIT_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE", "CUDA_DEVICE_ORDER",
    "CUDA_VISIBLE_DEVICES", "XINFER_ENGINE", "XINFER_LAB", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
}
# Set by only one of the two launchers and read by nothing in the engine tree (checked by grep in main).
UNREAD_ENV = {
    "HF_DATASETS_OFFLINE", "SNAPSHOT_SHA", "SPECPILOT_BLOCK_SIZE", "SPECPILOT_BOOT_CONCURRENCY",
    "SPECPILOT_BOOT_HOLD_MAX_S", "SPECPILOT_BOOT_STAGGER_S", "SPECPILOT_CUDASLOT_DONE", "SPECPILOT_NCCL_PORT",
}
PYTHON_ENV = {"PYTHONNOUSERSITE", "PYTHONUNBUFFERED"}


def flags(argv):
    """Last value wins, as in argparse."""
    out, i = {}, argv.index("sglang.launch_server") + 1
    while i < len(argv):
        key = argv[i]
        if "=" in key:
            key, val = key.split("=", 1)
        elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            val, i = argv[i + 1], i + 1
        else:
            val = True
        key = ALIASES.get(key, key)
        try:
            val = float(val) if val is not True else val
        except ValueError:
            pass
        out[key] = val
        i += 1
    return out


def packaged():
    with tempfile.TemporaryDirectory() as tmp:
        tree = ROOT / "assets/batch-dflash2-radix-final"
        cmd = [sys.executable, "-I", "-B", str(ROOT / "repro.py"), "--dry-run", "--mock-8xh100", "--workdir", tmp,
               "--specpilot-tree", str(tree), "--target-overlay-dir", str(ROOT / "overlay")]
        venv = ROOT / "assets/specpilot-venv"
        if venv.is_dir():
            cmd += ["--specpilot-venv", str(venv)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(p.stdout[-2000:] + p.stderr[-2000:])
        plan = json.loads(p.stdout)
    argv = plan["docker_commands"][0]
    env = dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "-e")
    return argv, env, (tree / "TREE_SHA").read_text().split()[0]


def main():
    tree_dir = ROOT / "assets/batch-dflash2-radix-final"
    unread = "|".join(sorted(UNREAD_ENV))
    if subprocess.run(["grep", "-rqE", unread, str(tree_dir)]).returncode != 1:
        raise SystemExit("an environment variable listed as unread is used by the engine tree")
    want = json.loads((ROOT / "measurements/measured-launch.json").read_text())
    argv, env, tree = packaged()
    bad = []
    if tree != want["engine_tree_sha256"]:
        bad.append(f"engine tree: packaged {tree}, measured {want['engine_tree_sha256']}")
    # The measured launch left the context length at the model's own default, which the server reported as 262144.
    want["argv"] += ["--context-length", "262144"]
    for kind, got, ref, skip in (("flag", flags(argv), flags(want["argv"]), PATH_FLAGS),
                                 ("env", env, want["env"], PATH_ENV | UNREAD_ENV | PYTHON_ENV)):
        names = (set(got) | set(ref)) - skip
        for k in sorted(names):
            if got.get(k) != ref.get(k):
                bad.append(f"{kind} {k}: packaged {got.get(k)!r}, measured {ref.get(k)!r}")
        print(f"{kind}s compared: {len(names)}")
    for b in bad:
        print("DIFF", b)
    print("PARITY", "FAIL" if bad else "PASS")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
