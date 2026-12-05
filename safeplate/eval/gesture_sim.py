"""Paired evaluation of the live pacing logic on SCRIPTED scenarios with known ground truth.

What this is:   the decision logic only (state machine), fed synthetic per-frame observations.
What it is NOT: detector accuracy, or accuracy on real eating. No camera, no pose model, no people.
Baseline:       the original `Meal` class from the team commit 79c95ef (bite_test.py), extracted unchanged.
Run:            python -m safeplate.eval.gesture_sim      -> evidence/gesture_sim.json + .csv
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from safeplate.pacing import (CAMERA_LOST, LOW_CONFIDENCE, MULTI_PERSON, NO_PERSON, OK, Meal, Obs, PacingConfig)

ROOT = Path(__file__).resolve().parents[2]
BASELINE_COMMIT = "79c95ef"


def load_baseline_meal():
    src = subprocess.run(["git", "show", f"{BASELINE_COMMIT}:bite_test.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    a, b = src.index("# --- rules (a therapist"), src.index("def selftest():")
    ns: dict = {}
    exec(src[a:b], ns)                          # constants + class Meal, exactly as shipped
    return ns["Meal"]


# A scenario is a list of (seconds, state). state: "away" | "near" | "cup" | quality name. Gaps: ("gap", seconds).
# `truth` = (hand_to_mouth_gestures, cup_gestures) that SHOULD be counted.
def scenarios(fps=10):
    S = lambda *segs: list(segs)
    return {
        "normal_bites_x3":        (S((1, "away"), (1, "near"), (20, "away"), (1, "near"), (20, "away"), (1, "near"), (2, "away")), (3, 0)),
        "cup_sips_x2":            (S((1, "away"), (1.5, "cup"), (10, "away"), (1.5, "cup"), (2, "away")), (0, 2)),
        "repeated_fast_x3":       (S((1, "away"), (1, "near"), (4, "away"), (1, "near"), (4, "away"), (1, "near"), (2, "away")), (3, 0)),
        "brief_hand_to_face_1frame": (S((1, "away"), (0.1, "near"), (2, "away")), (0, 0)),
        "resting_chin_8s":        (S((1, "away"), (8, "near"), (2, "away")), (0, 0)),
        "hand_disappears_mid_gesture": (S((1, "away"), (1, "near"), (2, NO_PERSON), (2, "away")), (0, 0)),
        "camera_obstruction_5s":  (S((1, "away"), (1, "near"), (5, NO_PERSON), (2, "away")), (0, 0)),
        "face_hidden_mid_gesture": (S((1, "away"), (1, "near"), (2, LOW_CONFIDENCE), (2, "away")), (0, 0)),
        "multiple_people_during_gesture": (S((1, "away"), (1, "near"), (3, MULTI_PERSON), (2, "away")), (0, 0)),
        "camera_gap_during_gesture": (S((1, "away"), (1, "near"), ("gap", 6), (1, "near"), (2, "away")), (0, 0)),
        "camera_recovery_then_real_bite": (S((1, "away"), ("gap", 6), (1, "near"), (2, "away"), (1, "near"), (2, "away")), (1, 0)),
        "cup_left_at_face_30s":   (S((1, "away"), (30, "cup"), (2, "away")), (0, 0)),
        "cup_at_face_at_start_then_real_sip": (S((10, "cup"), (2, "away"), (1.5, "cup"), (2, "away")), (0, 1)),
        "flicker_inside_one_bite": (S((1, "away"), (0.5, "near"), (0.2, "away"), (0.5, "near"), (2, "away")), (1, 0)),
        "low_fps_4fps_real_bite": (S((1, "away"), (1.5, "near"), (2, "away")), (1, 0)),
        # the cost of the 2-frame rule: a REAL bite that the camera caught in one frame is now discarded (a false negative)
        "real_fast_bite_seen_in_1_frame_at_4fps": (S((1, "away"), (0.25, "near"), (2, "away")), (1, 0)),
    }, {"low_fps_4fps_real_bite": 4, "real_fast_bite_seen_in_1_frame_at_4fps": 4}


def frames(segs, fps):
    """-> list of (t, kind, quality, near, drink). Time starts at 100 s on a synthetic monotonic clock."""
    t, out = 100.0, []
    for seg in segs:
        if seg[0] == "gap":
            t += seg[1]
            continue
        n = max(1, round(seg[0] * fps))
        for _ in range(n):
            st = seg[1]
            out.append((t, st))
            t += 1.0 / fps
    return out


def run_new(fr, truth_start=None):
    m = Meal(PacingConfig(min_gap_s=15, sip_after_bites=3))
    for t, st in fr:
        if st in ("away", "near", "cup"):
            m.update(Obs(t, OK, near=st != "away", drink=st == "cup"))
        else:
            m.update(Obs(t, st))
    m.update(Obs(fr[-1][0] + 2.0, OK))         # a final clear frame, like a real session end
    return m.gestures, m.sips, [e for e in m.events if e["counted"]], dict(m.discarded)


def run_old(Meal, fr):
    m = Meal()
    for t, st in fr:
        if st == LOW_CONFIDENCE:
            m.update(t, False, False, unsure=True)     # the old code abstains on a hidden face
        elif st == NO_PERSON:
            m.update(t, False, False)                  # no wrist found: not near
        elif st == MULTI_PERSON:
            m.update(t, True, False)                   # old code silently follows the biggest person: assume it stays near
        else:
            m.update(t, st != "away", st == "cup")
    m.update(fr[-1][0] + 2.0, False, False)
    return m.bites, m.sips


def score(expected, got):
    tp = min(expected[0], got[0]) + min(expected[1], got[1])
    fp = max(0, got[0] - expected[0]) + max(0, got[1] - expected[1])
    fn = max(0, expected[0] - got[0]) + max(0, expected[1] - got[1])
    return tp, fp, fn


def main():
    Old = load_baseline_meal()
    sc, fps_over = scenarios()
    rows, tot = [], {"old": [0, 0, 0], "new": [0, 0, 0]}
    for name, (segs, truth) in sc.items():
        fr = frames(segs, fps_over.get(name, 10))
        g, s, evs, disc = run_new(fr)
        ob, os_ = run_old(Old, fr)
        for key, got in (("old", (ob, os_)), ("new", (g, s))):
            for i, v in enumerate(score(truth, got)):
                tot[key][i] += v
        rows.append({"scenario": name, "truth_hand": truth[0], "truth_cup": truth[1], "old_hand": ob, "old_cup": os_,
                     "new_hand": g, "new_cup": s, "new_discarded": json.dumps(disc),
                     "old_correct": (ob, os_) == truth, "new_correct": (g, s) == truth})

    def pr(tp, fp, fn):
        return {"TP": tp, "FP": fp, "FN": fn, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    result = {
        "kind": "SCRIPTED SIMULATION of the decision logic (no camera, no detector, no real eating)",
        "baseline": f"Meal class from team commit {BASELINE_COMMIT}", "scenarios": len(rows),
        "scenarios_correct": {"old": sum(r["old_correct"] for r in rows), "new": sum(r["new_correct"] for r in rows)},
        "gesture_level": {"old": pr(*tot["old"]), "new": pr(*tot["new"])},
        "caveats": ["Scenarios were written by the same people who wrote the fix, so they show the fixes work as designed, "
                    "not that real-world accuracy is high.",
                    "The multi-person baseline case assumes the old code keeps following the nearest person (it never reports ambiguity).",
                    "Real detector accuracy on real meals is NOT measured here."],
        "rows": rows, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0]}
    out = ROOT / "evidence"
    out.mkdir(exist_ok=True)
    (out / "gesture_sim.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with open(out / "gesture_sim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"scenarios correct: old {result['scenarios_correct']['old']}/{len(rows)}  new {result['scenarios_correct']['new']}/{len(rows)}")
    print("old", result["gesture_level"]["old"]); print("new", result["gesture_level"]["new"])
    for r in rows:
        print(f"{r['scenario']:38s} truth {r['truth_hand']}/{r['truth_cup']}  old {r['old_hand']}/{r['old_cup']}  new {r['new_hand']}/{r['new_cup']}")


if __name__ == "__main__":
    main()
