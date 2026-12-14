"""Run the JavaScript parity check and fail loudly if the two twins disagree.

The dashboard runs demo/engine.js; the package runs twinlab/. tools/parity_check.js replays the
committed noiseless reference through the JavaScript engine and compares every channel. This wrapper
exists so the check is one command next to the Python tests.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    node = shutil.which("node")
    if not node:
        print("no node on PATH; skipping the engine parity check")
        return 0
    res = subprocess.run([node, os.path.join(ROOT, "tools", "parity_check.js")],
                         capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip())
        print("parity FAILED")
        return 1
    print("parity ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
