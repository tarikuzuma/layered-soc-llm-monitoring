"""Environment check for the sandbox arm. Run inside WSL2 after pip install.

    python verify_env.py

Reports whether control_arena / inspect_ai / pysigma import and whether Docker is
reachable. The bundled spike core (selftest.py) does NOT need any of these.
"""
from __future__ import annotations

import shutil
import subprocess
import sys


def _check_import(mod: str) -> str:
    try:
        m = __import__(mod)
        return f"ok      {mod} ({getattr(m, '__version__', 'version unknown')})"
    except Exception as e:  # noqa: BLE001
        return f"MISSING {mod}  -> {e}"


def _check_docker() -> str:
    exe = shutil.which("docker")
    if not exe:
        return "MISSING docker not on PATH (install Docker Desktop, WSL2 backend)"
    try:
        out = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode == 0:
            return f"ok      docker daemon reachable (server {out.stdout.strip()})"
        return f"PRESENT docker CLI found but daemon not reachable: {out.stderr.strip()[:120]}"
    except Exception as e:  # noqa: BLE001
        return f"PRESENT docker CLI found but check failed: {e}"


def main() -> int:
    print(f"python  {sys.version.split()[0]}  ({sys.platform})")
    rows = [
        _check_import("inspect_ai"),
        _check_import("control_arena"),
        _check_import("sigma"),  # pysigma imports as `sigma`
        _check_import("yaml"),
        _check_docker(),
    ]
    for r in rows:
        print(r)
    missing = [r for r in rows if r.startswith("MISSING")]
    if missing:
        print("\nNot ready for the sandbox arm yet. The spike core still runs: python selftest.py")
        return 1
    print("\nSandbox arm looks ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
