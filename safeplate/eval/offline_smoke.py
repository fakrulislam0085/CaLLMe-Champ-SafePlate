"""End-to-end smoke test meant to run with the network closed: real pose + detector inference on a still photo, the pacing
engine, the Live Rhythm renderers, and a plate check against a LOCAL stub server (127.0.0.1) in place of the VLM.
Exit code 0 and 'SMOKE OK' only if every step worked. Run it under the Python-level guard and/or an OS-level outbound block:

    python offline_guard.py safeplate/eval/offline_smoke.py
    (macOS only) sandbox-exec -p '(version 1)(allow default)(deny network-outbound)(allow network-outbound (remote ip "localhost:*"))' python safeplate/eval/offline_smoke.py
"""
import json
import os
import sys
import tempfile
import threading
import time
from http.server import HTTPServer

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("YOLO_OFFLINE", "1")


def main():
    import cv2
    import ultralytics
    import plate
    from safeplate import render, rhythm
    from safeplate.eval.plate_overhead import Stub
    from safeplate.pacing import Meal, PacingConfig
    from safeplate.vision import FrameState, Perception

    steps = []
    img = cv2.cvtColor(cv2.resize(cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg")), (640, 480)), cv2.COLOR_BGR2RGB)
    perc = Perception(models_dir=os.environ.get("SAFEPLATE_YOLO_DIR")).load()
    st, meal, t0 = FrameState(), Meal(PacingConfig()), time.monotonic()
    for i in range(12):
        obs, _ = perc.observe(img, t0 + i * 0.1, st)
        meal.update(obs)
    steps.append(f"vision: 12 frames through pose + detector, pose calls {perc.calls['pose']}, detector calls {perc.calls['det']}, last quality {obs.quality}")
    html = rhythm.rhythm_html(meal, t0 + 1.2) if hasattr(rhythm, "rhythm_html") else rhythm.banner_html(meal, t0 + 1.2)
    assert "<" in html
    steps.append("rhythm: banner/counters/timeline rendered")
    srv = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    plate.LM_URL = f"http://127.0.0.1:{srv.server_port}/v1"
    res = plate.check(os.path.join(ROOT, "evidence", "__none__.jpg"), backend="lmstudio")     # unreadable photo -> honest error
    assert res["error"] and "cannot open" in res["error"]
    import numpy as np
    from PIL import Image
    tmp = os.path.join(tempfile.gettempdir(), "safeplate_smoke.jpg")
    Image.fromarray(np.full((200, 300, 3), 180, "uint8")).save(tmp)
    res = plate.check(tmp, backend="lmstudio")
    assert not res["error"] and res["rows"], res
    assert "Observation available" in render.plate_html(res)
    srv.shutdown()
    steps.append(f"plate: local stub (127.0.0.1) answered, {len(res['rows'])} rows, no green OK state")
    print("\n".join(steps))
    print("SMOKE OK")


if __name__ == "__main__":
    main()
