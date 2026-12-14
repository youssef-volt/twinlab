"""Check the page's cycle-time field against the frame it was rendered from.

The panel prints the cycle count and the last completed cycle time, and until now nothing checked
either of them. They are the two numbers on the page that are null for the first several seconds of a
run, which is exactly the state a formatting mistake survives: `cycle_s` is null until a cycle
finishes, so a page that prints `null s`, or keeps showing the previous cycle's number, looks fine to
the screenshot and the parity run and is wrong for the reader.

This drives the built page twice - once before the first cycle completes and once after - and reads
the rendered DOM back. It needs google-chrome (or chromium) on PATH; the test that calls it skips
with a message when the browser is missing rather than pretending the branch is covered.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "demo", "index.html")

#: the first pick-and-place cycle finishes around 6.7 s of twin time, so 4 s is before and 9 s after
BEFORE_STEPS = 40
AFTER_STEPS = 90


def build_probe(steps):
    """The page with the animation loop replaced by a fixed number of steps, plus its last frame."""
    source = open(PAGE).read()
    init = "startTwin('healthy');\nrequestAnimationFrame(tick);"
    if init not in source:
        raise SystemExit("the page's init line moved; update tools/cycle_check.py")
    probe = source.replace(
        init,
        "startTwin('healthy');\n"
        "for (let k = 0; k < %d; k++) { wallT += 0.1; advance(0.1); }\n"
        "let probeError = null;\n"
        "try { render(); } catch (e) { probeError = String(e && e.message || e); }\n"
        "playing = false;\n"
        "const probeFrame = document.createElement('div');\n"
        "probeFrame.id = 'probe-frame';\n"
        "probeFrame.style.display = 'none';\n"
        "probeFrame.textContent = JSON.stringify({cycle_s: frame.cycle_s, cycle_n: frame.cycle_n,"
        " error: probeError});\n"
        "document.body.appendChild(probeFrame);" % steps)
    return probe


def render(chrome, steps):
    probe = build_probe(steps)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as fh:
        fh.write(probe)
        tmp = fh.name
    try:
        res = subprocess.run([chrome, "--headless=new", "--disable-gpu",
                              "--virtual-time-budget=6000",
                              "--user-data-dir=" + tempfile.mkdtemp(), "--dump-dom",
                              "file://" + tmp], capture_output=True, text=True)
    finally:
        os.unlink(tmp)
    return res.stdout


def field(dom, element):
    m = re.search(r'id="%s"[^>]*>([^<]*)<' % element, dom)
    return m.group(1).strip() if m else None


def frame_of(dom):
    raw = field(dom, "probe-frame")
    if raw is None:
        raise SystemExit("the probe frame was not written; the page's init line may have moved")
    return json.loads(raw)


def report_error(frame, steps):
    """A page that throws while drawing is a failure of the field, not of this check."""
    if frame.get("error"):
        print("FAIL: the page threw while rendering after %d steps: %s" % (steps, frame["error"]))
        return False
    return True


def main() -> int:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print("no chrome on PATH; the cycle-time field was not checked")
        return 0
    ok = True

    dom = render(chrome, BEFORE_STEPS)
    frame = frame_of(dom)
    ok = report_error(frame, BEFORE_STEPS) and ok
    shown = field(dom, "cyclet")
    count = field(dom, "cycle")
    if frame["cycle_n"] != 0:
        print("FAIL: %d steps already completed %d cycles; the 'before' case is not before"
              % (BEFORE_STEPS, frame["cycle_n"]))
        ok = False
    if shown != "in progress":
        print("FAIL: before the first cycle the field reads %r, not 'in progress'" % (shown,))
        ok = False
    if count != "0":
        print("FAIL: before the first cycle the count reads %r, not 0" % (count,))
        ok = False

    dom = render(chrome, AFTER_STEPS)
    frame = frame_of(dom)
    ok = report_error(frame, AFTER_STEPS) and ok
    shown = field(dom, "cyclet")
    count = field(dom, "cycle")
    if frame["cycle_s"] is None:
        print("FAIL: %d steps completed no cycle; the 'after' case is not after" % AFTER_STEPS)
        ok = False
    else:
        want = "%.2f s" % frame["cycle_s"]
        if shown != want:
            print("FAIL: the field reads %r, the frame says %r" % (shown, want))
            ok = False
        if shown and not re.match(r"^\d+\.\d\d s$", shown):
            print("FAIL: the field is not a formatted duration: %r" % (shown,))
            ok = False
        if count != str(frame["cycle_n"]):
            print("FAIL: the count reads %r, the frame says %r" % (count, frame["cycle_n"]))
            ok = False
        if frame["cycle_n"] < 1:
            print("FAIL: a cycle time is shown but no cycle was counted")
            ok = False
        print("cycle time ok: %s shown for a %.3f s cycle, count %s"
              % (shown, frame["cycle_s"], count))

    print("cycle field ok" if ok else "cycle field FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
