"""Measured live-pipeline benchmark: pose (+ cup/spoon detector) per frame, three configurations.

  Each configuration names BOTH resolutions: pose / detector, and how often the detector runs.
  A  pose 640, detector 640, every frame      (naive reference)                       historical
  B  pose 320, detector 320, every frame                                              historical
  C  pose 320, detector 320, every 3rd frame  (the OLD default; measured 5 Dec 14:05)  historical, NOT today's default
  D  pose 320, detector 640, every 2nd frame  (the CURRENT production default: VisionConfig)

A camera is emulated at --fps (default 10, the app's stream_every=0.1). One worker handles the NEWEST frame; frames that
arrive while it is busy are dropped (that is what the app's concurrency_limit=1 does). Measured on THIS machine:
processed FPS at the emulated camera rate, capacity FPS (1 / mean latency, i.e. the ceiling), per-frame latency p50/p95, peak RSS of this process, mean CPU use, dropped frames, detector calls.
Input is a still photo (ultralytics' bus.jpg, resized to 640x480): it measures compute cost, NOT gesture accuracy.
Gesture counts need annotated recordings (see safeplate/eval/gesture_eval.py --video); none are included, so none are claimed.

    python bench_pipeline.py [--seconds 20] [--fps 10] [--configs A,B,C,D] [--out evidence/<file>.json]
Weights are never downloaded: set SAFEPLATE_YOLO_DIR to a folder holding yolo11n.pt and yolo11n-pose.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# name -> (pose imgsz, detector imgsz, detector every N frames). A-C are the historical runs, now with the detector size spelled out
# (they ran the detector at the pose size). D equals the VisionConfig defaults; the test below keeps it honest.
CONFIGS = {"A": (640, 640, 1), "B": (320, 320, 1), "C": (320, 320, 3), "D": (320, 640, 2)}


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def load_frame():
    import cv2
    import ultralytics
    p = os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg")
    img = cv2.imread(p)
    if img is None:
        raise SystemExit("sample image not found in the ultralytics package")
    return cv2.cvtColor(cv2.resize(img, (640, 480)), cv2.COLOR_BGR2RGB)


class Sampler(threading.Thread):
    """Samples this process' RSS every 50 ms; keeps the peak."""
    def __init__(self):
        super().__init__(daemon=True)
        import psutil
        self.p, self.peak, self.stop = psutil.Process(), 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.05)


def run_config(name, frame, seconds, fps, models_dir):
    from safeplate.vision import FrameState, Perception, VisionConfig
    imgsz, det_imgsz, det_every = CONFIGS[name]
    perc = Perception(VisionConfig(imgsz=imgsz, det_imgsz=det_imgsz, det_every=det_every), models_dir=models_dir).load()
    st = FrameState()
    for _ in range(5):                                   # warm-up, not measured
        perc.observe(frame, time.monotonic(), st, draw=True)
    perc.calls = {"pose": 0, "det": 0}
    import psutil
    proc = psutil.Process()
    sampler = Sampler(); sampler.start()
    cpu0, t_start = sum(proc.cpu_times()[:2]), time.monotonic()
    period, lat, arrived, done = 1.0 / fps, [], 0, 0
    next_arrival = t_start
    end = t_start + seconds
    last_idx_done = -1
    while time.monotonic() < end:
        now = time.monotonic()
        if now < next_arrival:
            time.sleep(next_arrival - now)
            now = time.monotonic()
        idx = int((now - t_start) / period)              # newest frame that has arrived
        arrived = idx + 1
        t0 = time.monotonic()
        perc.observe(frame, t0, st, draw=True)
        lat.append(time.monotonic() - t0)
        done += 1
        last_idx_done = idx
        next_arrival = t_start + (int((time.monotonic() - t_start) / period) + 1) * period
        if last_idx_done + 1 >= int(seconds * fps):
            break
    wall = time.monotonic() - t_start
    sampler.stop.set(); sampler.join()
    cpu = sum(proc.cpu_times()[:2]) - cpu0
    emitted = int(seconds * fps)
    return {"config": name, "imgsz": imgsz, "det_imgsz": det_imgsz, "det_every": det_every, "device": str(getattr(perc._pose, "device", "?")),
            "frames_processed": done, "frames_emitted": emitted, "frames_dropped": max(0, emitted - done),
            "dropped_pct": round(100 * max(0, emitted - done) / emitted, 1),
            "processed_fps": round(done / wall, 2), "capacity_fps": round(len(lat) / sum(lat), 1), "latency_ms_p50": round(1000 * statistics.median(lat), 1),
            "latency_ms_p95": round(1000 * percentile(lat, 0.95), 1), "latency_ms_max": round(1000 * max(lat), 1),
            "peak_rss_mb": round(sampler.peak / 1e6), "cpu_cores_used_mean": round(cpu / wall, 2),
            "detector_calls": perc.calls["det"], "pose_calls": perc.calls["pose"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--configs", default="A,B,C,D")
    ap.add_argument("--models-dir", default=os.environ.get("SAFEPLATE_YOLO_DIR"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    import ultralytics
    frame = load_frame()
    meta = {"machine": platform.machine(), "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "ultralytics": ultralytics.__version__, "emulated_camera_fps": a.fps, "seconds": a.seconds,
            "input": "still image (ultralytics bus.jpg) 640x480: compute cost only, not accuracy", "when": time.strftime("%Y-%m-%d %H:%M")}
    rows = [run_config(c.strip().upper(), frame, a.seconds, a.fps, a.models_dir) for c in a.configs.split(",")]
    res = {"meta": meta, "results": rows}
    out = a.out or os.path.join(HERE, "evidence", f"bench_pipeline_{platform.machine().lower()}_{platform.system().lower()}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    cols = ["config", "imgsz", "det_imgsz", "det_every", "processed_fps", "capacity_fps", "latency_ms_p50", "latency_ms_p95", "dropped_pct", "peak_rss_mb",
            "cpu_cores_used_mean", "detector_calls", "pose_calls", "device"]
    print(f"{meta['machine']} {meta['platform']} | camera {a.fps} fps, {a.seconds:.0f} s per config | {meta['input']}")
    print("  ".join(f"{c:>12}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>12}" for c in cols))
    print("wrote", out)


if __name__ == "__main__":
    main()
