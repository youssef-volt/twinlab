"""Capture the dashboard to results/demo_live.png with headless Chrome.

The screenshot is taken from the page itself, so it cannot drift away from what the page draws.
Needs google-chrome (or chromium) on PATH; skipped with a message when it is not.
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "demo", "index.html")
OUT = os.path.join(ROOT, "results", "demo_live.png")


def main() -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print("no chrome on PATH; leaving the committed screenshot alone")
        return
    source = open(PAGE).read()
    probe = source.replace(
        "startTwin('healthy');\nrequestAnimationFrame(tick);",
        "startTwin('bearing');\nfor (let k = 0; k < 130; k++) { wallT += 0.1; advance(0.1); }\n"
        "render();\nplaying=false;\n"
        "document.getElementById('play').textContent='Play';")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as fh:
        fh.write(probe)
        tmp = fh.name
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--virtual-time-budget=9000", "--window-size=1150,1000",
                    "--user-data-dir=" + tempfile.mkdtemp(), "--screenshot=" + OUT,
                    "file://" + tmp], check=False, capture_output=True)
    os.unlink(tmp)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
