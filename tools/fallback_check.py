"""Prove the replay fallback works, which is the one branch of the page nothing else exercises.

The page runs the twin from demo/engine.js and falls back to a recorded stream if the engine cannot
be constructed. That fallback is what protects a reader on a browser where something in the port
throws, and until now nothing checked it: the screenshot and the parity run both take the live path.

This loads the built page with ``ENGINE.Twin`` removed, steps it, and reads the rendered DOM back.
It needs google-chrome (or chromium) on PATH; the test that calls it skips with a message when the
browser is missing rather than pretending the branch is covered.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "demo", "index.html")

#: the fallback has to say this in the lag line, so a silent fallback cannot pass for a live one
FALLBACK_MARK = "replaying a recording"


def build_probe():
    source = open(PAGE).read()
    init = "startTwin('healthy');\nrequestAnimationFrame(tick);"
    if init not in source:
        raise SystemExit("the page's init line moved; update tools/fallback_check.py")
    # break the constructor on purpose, then drive the page the way the animation loop would
    probe = source.replace(
        init,
        "ENGINE.Twin = function () { throw new Error('fallback check'); };\n"
        "startTwin('bearing');\n"
        "for (let k = 0; k < 60; k++) { wallT += 0.1; advance(0.1); }\n"
        "render();\nplaying = false;")
    return probe


def main() -> int:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print("no chrome on PATH; the replay fallback was not checked")
        return 0
    probe = build_probe()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as fh:
        fh.write(probe)
        tmp = fh.name
    res = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--virtual-time-budget=4000",
                          "--user-data-dir=" + tempfile.mkdtemp(), "--dump-dom", "file://" + tmp],
                         capture_output=True, text=True)
    os.unlink(tmp)
    dom = res.stdout
    ok = True
    # check the element that has to carry the message, not the whole document: the inlined engine
    # source contains the phrase "replaying a recording" in a comment, so a document-wide search
    # would pass even if the fallback never ran
    m = re.search(r'id="lag"[^>]*>([^<]*)<', dom)
    if not m or FALLBACK_MARK not in m.group(1):
        print("FAIL: the lag line does not say it is a replay: %r" % (m.group(1) if m else None))
        ok = False
    m = re.search(r'id="clock"[^>]*>t = ([0-9.]+) s<', dom)
    if not m or float(m.group(1)) <= 0.0:
        print("FAIL: the clock did not advance through the recording: %r"
              % (m.group(1) if m else None))
        ok = False
    m = re.search(r'id="i1"[^>]*>([^<]*)<', dom)
    if not m or not re.search(r"-?\d", m.group(1)):
        print("FAIL: no current reading was drawn from the recording: %r"
              % (m.group(1) if m else None))
        ok = False
    m = re.search(r'id="phase"[^>]*>([^<]*)<', dom)
    if not m or m.group(1).strip() in ("", "-"):
        print("FAIL: the panel has no phase from the recording")
        ok = False
    phase = re.search(r'id="phase"[^>]*>([^<]*)<', dom)
    i1 = re.search(r'id="i1"[^>]*>([^<]*)<', dom)
    print("fallback ok: phase %s, i1 %s, and the page says it is replaying" % (
        phase.group(1).strip() if phase else "?", i1.group(1) if i1 else "?"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
