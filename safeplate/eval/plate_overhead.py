"""Plate-check cost that does NOT depend on the vision model, plus a labelled daily projection.

MEASURED here (this machine, no VLM): everything around the model for one plate check on a 12-megapixel photo:
image decode/resize/JPEG/base64 (encode_image), HTTP to a local server, strict parse, rule check, plain-text explanation,
HTML render. The "model" is a local stub that answers instantly with a fixed, valid answer, so the numbers are overhead only.
NOT measured here: the VLM itself. Its time/tokens/RAM come from the team's own runs on Arif's laptop
(evidence/measure_plate_lmstudio_*.json), quoted and labelled, never mixed into the measured overhead.
PROJECTION (arithmetic on stated inputs, not a measurement): compute seconds per day for a stated routine.

    python -m safeplate.eval.plate_overhead [--runs 15]
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import plate  # noqa: E402
from safeplate import render  # noqa: E402

ANSWER = json.dumps({"foods": [{"name": "mashed potato", "texture": "soft", "pieces_in_thin_liquid": False, "sure": True},
                               {"name": "crackers", "texture": "dry", "pieces_in_thin_liquid": False, "sure": True},
                               {"name": "tea", "texture": "liquid", "pieces_in_thin_liquid": False, "sure": True}]})


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"choices": [{"message": {"content": ANSWER}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


def make_photo(path: str, w=4032, h=3024):
    """A 12 MP photo-like JPEG (smooth gradients + texture + shapes), synthetic: no personal images."""
    import numpy as np
    from PIL import Image, ImageDraw
    y, x = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(0)
    base = np.stack([(x * 255 / w), (y * 255 / h), ((x + y) * 255 / (w + h))], -1).astype("float32")
    base += rng.normal(0, 6, base.shape).astype("float32")
    im = Image.fromarray(np.clip(base, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    for i in range(12):
        d.ellipse([300 + i * 250, 600 + (i % 3) * 500, 700 + i * 250, 1000 + (i % 3) * 500], fill=(200 - i * 10, 150, 90 + i * 8))
    im.save(path, "JPEG", quality=92)


def measure(photo: str, side: int, runs: int) -> dict:
    enc, tot, rnd = [], [], []
    payload = 0
    for _ in range(runs):
        t = time.perf_counter(); b64, _sz = plate.encode_image(photo, side); enc.append(time.perf_counter() - t)
        payload = len(b64)
        t = time.perf_counter(); res = plate.check(photo, backend="lmstudio", max_side=side); tot.append(time.perf_counter() - t)
        t = time.perf_counter(); render.plate_html(res, plate.stats_line(res)); rnd.append(time.perf_counter() - t)
        assert not res["error"] and res["foods"], res
    ms = lambda xs: round(1000 * statistics.median(xs), 1)
    p95 = lambda xs: round(1000 * sorted(xs)[min(len(xs) - 1, int(0.95 * (len(xs) - 1) + 0.5))], 1)
    return {"max_side_px": side, "runs": runs, "encode_ms_median": ms(enc), "check_total_ms_median": ms(tot),
            "check_total_ms_p95": p95(tot), "render_ms_median": round(1000 * statistics.median(rnd), 3), "payload_kb": round(payload / 1024), "payload_note": "synthetic smooth image: real photos give larger payloads",
            "overhead_ms_median_incl_render": round(1000 * (statistics.median(tot) + statistics.median(rnd)), 1)}


def team_model_runs() -> list[dict]:
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "evidence", "measure_plate_lmstudio_*.json"))):
        s = json.load(open(f, encoding="utf-8"))["summary"]
        out.append({"source": os.path.basename(f), "hardware_label": s["label"], "max_side_px": s["max_side"], "calls": s["calls"],
                    "seconds_median": s["seconds_median"], "seconds_p90": s["seconds_p90"],
                    "prompt_tokens_median": s["prompt_tokens_median"], "completion_tokens_median": s["completion_tokens_median"],
                    "peak_model_server_rss_mb": s["peak_model_server_rss_mb"]})
    return out


def projection(model_runs, bench_path):
    """Compute seconds per day: 3 meals/day, 1 plate check per meal, 30 min of live observation per meal at 10 fps."""
    meals, minutes, fps = 3, 30, 10
    live = None
    if os.path.exists(bench_path):
        rows = {r["config"]: r for r in json.load(open(bench_path, encoding="utf-8"))["results"]}
        live = {k: round(meals * minutes * 60 * fps * rows[k]["latency_ms_p50"] / 1000) for k in rows}
    plate_s = {m["max_side_px"]: round(meals * m["seconds_median"], 1) for m in model_runs}
    return {"label": "PROJECTION (arithmetic on stated inputs, not a measurement)",
            "assumed_routine": f"{meals} meals/day, 1 plate check per meal, {minutes} min live observation per meal at {fps} frames/s",
            "plate_model_seconds_per_day_from_team_medians": plate_s,
            "live_pipeline_compute_seconds_per_day_from_measured_p50": live,
            "note": "live figure = meals x minutes x 60 x fps x measured p50 latency per frame (this Mac, still frame); "
                    "plate figure = meals x team-measured median seconds (Arif's laptop). Different machines, so do not add them."}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=15); a = ap.parse_args()
    srv = HTTPServer(("127.0.0.1", 0), Stub); threading.Thread(target=srv.serve_forever, daemon=True).start()
    plate.LM_URL = f"http://127.0.0.1:{srv.server_port}/v1"
    photo = os.path.join(tempfile.gettempdir(), "safeplate_synth_12mp.jpg")
    make_photo(photo)
    size_mb = round(os.path.getsize(photo) / 1e6, 2)
    plate.check(photo, backend="lmstudio", max_side=896)                 # warm-up
    rows = [measure(photo, s, a.runs) for s in (896, 448)]
    srv.shutdown()
    mr = team_model_runs()
    res = {"label": "MEASURED overhead around a stubbed model, this machine; model numbers quoted from the team's runs (other hardware)",
           "input": f"synthetic 4032x3024 JPEG, {size_mb} MB", "stub_model": "instant canned answer: model time is zero here",
           "measured_overhead": rows, "quoted_model_runs": mr,
           "end_to_end_estimate_ms": [{"max_side_px": m["max_side_px"],
                                      "estimate_s": round(m["seconds_median"] + next(r for r in rows if r["max_side_px"] == m["max_side_px"])["render_ms_median"] / 1000, 3),
                                      "how": "team-measured median (includes encode + HTTP + model) + locally measured render; "
                                             "decide/explain run in microseconds and are inside the measured check total"} for m in mr],
           "projection": projection(mr, os.path.join(ROOT, "evidence", "bench_pipeline_arm64_darwin.json"))}
    out = os.path.join(ROOT, "evidence", "plate_overhead.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(res["label"], "|", res["input"])
    for r in rows:
        print(f"  {r['max_side_px']} px: encode {r['encode_ms_median']} ms, check total {r['check_total_ms_median']} ms (p95 {r['check_total_ms_p95']}), "
              f"render {r['render_ms_median']} ms, payload {r['payload_kb']} KB")
    for m in mr:
        print(f"  quoted model run {m['max_side_px']} px: {m['seconds_median']} s median, {m['prompt_tokens_median']}/{m['completion_tokens_median']} tokens, {m['peak_model_server_rss_mb']} MB")
    print(json.dumps(res["projection"], indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
