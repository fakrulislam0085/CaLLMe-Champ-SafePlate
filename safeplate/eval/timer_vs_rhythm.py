"""Fixed timer vs activity-aware reminders, on the SAME staged sessions (SIMULATION of the decision logic).

Baseline: a prompt every `period` seconds from the start of the meal, whatever the person is doing.
Activity-aware: the Live Rhythm engine's configured reminders (interval below setting, drink after N gestures),
which are only ever produced by an observed gesture and are never produced while tracking is unavailable.

Metrics (all counted against the staged ground truth; none says anything about real detector accuracy):
  prompts_total, prompts_per_min
  prompts_in_inactivity   prompts with no true gesture in the previous 3 s (nothing to relate them to)
  prompts_in_interruption prompts while tracking was unavailable (the system could not see the person)
  short_interval_caught   true hand gestures closer than the setting to the previous one that got a prompt within 3 s
  repeats                 prompts closer than 3 s to another prompt
  explainable             prompts that point to the observed event that caused them (timer: none by design)
Run:  python -m safeplate.eval.timer_vs_rhythm [--seeds 5] [--period 15]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics

from safeplate.eval.gesture_eval import run_engine
from safeplate.eval.protocol import staged_session

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.normpath(os.path.join(HERE, "..", "..", "evidence"))
MIN_GAP, WINDOW = 15.0, 3.0


def timer_prompts(t0: float, t1: float, period: float) -> list[float]:
    out, t = [], t0 + period
    while t <= t1:
        out.append(round(t, 3))
        t += period
    return out


def rhythm_prompts(meal) -> list[dict]:
    return [{"t": e["t"], "kind": e["kind"]} for e in meal.timeline if e["kind"] in ("short_interval", "reminder")]


def score(prompts: list[float], causes: list[bool], truth: dict, duration_s: float) -> dict:
    ev = sorted(e["t"] for e in truth["events"] if e["cls"] == "hand")
    all_ev = sorted(e["t"] for e in truth["events"])
    short = [t for i, t in enumerate(ev) if i > 0 and t - ev[i - 1] < MIN_GAP]
    gaps = [(i["t_start"], i["t_end"]) for i in truth["interruptions"]]
    inactive = sum(1 for p in prompts if not any(0 <= p - e <= WINDOW for e in all_ev))
    interrupted = sum(1 for p in prompts if any(a <= p <= b for a, b in gaps))
    caught = sum(1 for s in short if any(0 <= p - s <= WINDOW for p in prompts))
    ps = sorted(prompts)
    repeats = sum(1 for i in range(1, len(ps)) if ps[i] - ps[i - 1] < WINDOW)
    return {"prompts_total": len(prompts), "prompts_per_min": round(len(prompts) / (duration_s / 60), 2),
            "prompts_in_inactivity": inactive, "prompts_in_interruption": interrupted,
            "short_intervals_true": len(short), "short_interval_caught": caught, "repeats": repeats,
            "explainable": sum(causes)}


def run(seeds: int, period: float) -> dict:
    rows = []
    for seed in range(1, seeds + 1):
        frames, truth = staged_session(seed)
        t0, t1 = frames[0][0], frames[-1][0]
        meal = run_engine(frames)
        r = rhythm_prompts(meal)
        counted = [e["start"] for e in meal.events if e["counted"]]
        # a rhythm prompt is explainable if a counted observed gesture sits at the same time (within 1 s)
        causes = [any(abs(p["t"] - c) <= 1.0 for c in counted) for p in r]
        tp = timer_prompts(t0, t1, period)
        dur = t1 - t0
        rows.append({"seed": seed, "duration_s": round(dur, 1),
                     "fixed_timer": score(tp, [False] * len(tp), truth, dur),
                     "activity_aware": score([p["t"] for p in r], causes, truth, dur)})
    keys = rows[0]["fixed_timer"].keys()
    agg = {m: {k: round(statistics.mean(r[m][k] for r in rows), 2) for k in keys} for m in ("fixed_timer", "activity_aware")}
    return {"label": "SIMULATION of decision logic on staged sessions, not real recordings", "period_s": period,
            "min_gap_s": MIN_GAP, "seeds": seeds, "mean_per_session": agg, "sessions": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--period", type=float, default=15.0)
    a = ap.parse_args()
    res = run(a.seeds, a.period)
    os.makedirs(EVID, exist_ok=True)
    with open(os.path.join(EVID, "timer_vs_rhythm_sim.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(EVID, "timer_vs_rhythm_sim.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "method", *res["sessions"][0]["fixed_timer"].keys()])
        for r in res["sessions"]:
            for m in ("fixed_timer", "activity_aware"):
                w.writerow([r["seed"], m, *r[m].values()])
    print(res["label"], f"| {a.seeds} sessions, timer period {a.period:.0f} s")
    keys = list(res["mean_per_session"]["fixed_timer"])
    print(f"{'metric (mean per session)':28}{'fixed timer':>14}{'activity-aware':>16}")
    for k in keys:
        print(f"{k:28}{res['mean_per_session']['fixed_timer'][k]:>14}{res['mean_per_session']['activity_aware'][k]:>16}")


if __name__ == "__main__":
    main()
