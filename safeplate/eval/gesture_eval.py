"""Gesture evaluation: one-to-one matching of predicted gestures to annotated ones, per class.

Matching: for each class, predictions and annotations are paired greedily by smallest |t_pred - t_truth| within
TOL_S (default 1.0 s); each prediction and each annotation is used at most once. Unmatched predictions are false
positives; unmatched annotations are false negatives. A false positive that lies within TOL_S of an annotation of the
same class that was already matched is also reported as a DUPLICATE. Timing error = t_pred - t_truth for matched pairs.

Modes
  python -m safeplate.eval.gesture_eval --simulate [--seeds 5]    scripted staged protocol through the real engine
                                                                  (SIMULATION: decision logic only; camera validation PENDING)
  python -m safeplate.eval.gesture_eval --video clip.mp4 --truth clip.json
                                                                  real recording through the real detector (needs weights)
Writes evidence/gesture_eval_<mode>.json and .csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from pathlib import Path

from safeplate.pacing import Meal, Obs, PacingConfig

ROOT = Path(__file__).resolve().parents[2]
TOL_S = 1.0


def predictions(meal: Meal) -> list[dict]:
    return [{"t": e["start"], "cls": "cup" if e.get("kind") == "drink" else "hand"} for e in meal.events if e["counted"]]


def match(pred_t: list[float], truth_t: list[float], tol: float = TOL_S):
    """Greedy one-to-one. Returns (pairs [(pi, ti)], unmatched_pred_idx, unmatched_truth_idx)."""
    cand = sorted(((abs(p - q), i, j) for i, p in enumerate(pred_t) for j, q in enumerate(truth_t) if abs(p - q) <= tol))
    used_p, used_t, pairs = set(), set(), []
    for _, i, j in cand:
        if i in used_p or j in used_t:
            continue
        used_p.add(i); used_t.add(j); pairs.append((i, j))
    return (pairs, [i for i in range(len(pred_t)) if i not in used_p], [j for j in range(len(truth_t)) if j not in used_t])


def evaluate(preds: list[dict], truth: dict, meal: Meal, tol: float = TOL_S) -> dict:
    out = {"tolerance_s": tol, "classes": {}}
    for cls in ("hand", "cup"):
        pt = [p["t"] for p in preds if p["cls"] == cls]
        tt = [e["t"] for e in truth["events"] if e["cls"] == cls]
        pairs, fp_i, fn_j = match(pt, tt, tol)
        matched_truth = [tt[j] for _, j in pairs]
        dups = sum(1 for i in fp_i if any(abs(pt[i] - m) <= tol for m in matched_truth))
        err = [pt[i] - tt[j] for i, j in pairs]
        tp, fp, fn = len(pairs), len(fp_i), len(fn_j)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if (prec is not None and rec is not None) else None)
        out["classes"][cls] = {"annotated": len(tt), "predicted": len(pt), "TP": tp, "FP": fp, "FN": fn,
                               "precision": None if prec is None else round(prec, 3), "recall": None if rec is None else round(rec, 3),
                               "F1": None if f1 is None else round(f1, 3), "duplicates": dups,
                               "timing_error_mean_s": round(st.mean(err), 3) if err else None,
                               "timing_error_mean_abs_s": round(st.mean(abs(x) for x in err), 3) if err else None,
                               "timing_error_max_abs_s": round(max(abs(x) for x in err), 3) if err else None}
    allp = [p["t"] for p in preds]
    out["decoy_false_positives"] = sum(1 for d in truth.get("decoys", []) if any(abs(p - d["t"]) <= tol for p in allp))
    out["decoys"] = len(truth.get("decoys", []))
    out["interruptions_annotated"] = len(truth.get("interruptions", []))
    out["gestures_counted_inside_interruptions"] = sum(
        1 for it in truth.get("interruptions", []) for p in allp if it["t_start"] - tol <= p <= it["t_end"] + tol)
    out["tracking_interruptions_detected"] = meal.tracking_loss_events
    out["discarded_incomplete_events"] = dict(meal.discarded)
    out["uncertain_seconds"] = round(meal.invalid_s, 1)
    return out


def run_engine(frames) -> Meal:
    m = Meal(PacingConfig(min_gap_s=15, sip_after_bites=3))
    for t, q, near, drink in frames:
        m.update(Obs(t, q, near=near, drink=drink))
    m.update(Obs(frames[-1][0] + 2.0))
    return m


def summarize(results: list[dict]) -> dict:
    agg = {}
    for cls in ("hand", "cup"):
        tp = sum(r["classes"][cls]["TP"] for r in results); fp = sum(r["classes"][cls]["FP"] for r in results)
        fn = sum(r["classes"][cls]["FN"] for r in results); d = sum(r["classes"][cls]["duplicates"] for r in results)
        p = tp / (tp + fp) if tp + fp else None; r_ = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r_ / (p + r_) if p and r_ else None
        errs = [r["classes"][cls]["timing_error_mean_abs_s"] for r in results if r["classes"][cls]["timing_error_mean_abs_s"] is not None]
        agg[cls] = {"TP": tp, "FP": fp, "FN": fn, "duplicates": d, "precision": None if p is None else round(p, 3),
                    "recall": None if r_ is None else round(r_, 3), "F1": None if f1 is None else round(f1, 3),
                    "timing_error_mean_abs_s": round(st.mean(errs), 3) if errs else None}
    agg["decoy_false_positives"] = f'{sum(r["decoy_false_positives"] for r in results)}/{sum(r["decoys"] for r in results)}'
    agg["counted_inside_interruptions"] = f'{sum(r["gestures_counted_inside_interruptions"] for r in results)}/{sum(r["interruptions_annotated"] for r in results)} interruptions'
    agg["tracking_interruptions_detected"] = f'{sum(r["tracking_interruptions_detected"] for r in results)} for {sum(r["interruptions_annotated"] for r in results)} annotated'
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--video"); ap.add_argument("--truth")
    a = ap.parse_args()
    out_dir = ROOT / "evidence"; out_dir.mkdir(exist_ok=True)
    if a.simulate:
        from safeplate.eval.protocol import staged_session
        results = []
        for seed in range(1, a.seeds + 1):
            frames, truth = staged_session(seed)
            m = run_engine(frames)
            r = evaluate(predictions(m), truth, m); r["seed"] = seed; results.append(r)
        doc = {"mode": "SIMULATION: scripted staged protocol through the real pacing engine; NOT a camera or detector result",
               "camera_validation": "PENDING (no recorded clips with annotations yet)", "protocol": "20 hand + 10 cup + 10 decoys + 5 interruptions per seed, seeded noise",
               "tolerance_s": TOL_S, "seeds": a.seeds, "summary": summarize(results), "per_seed": results,
               "caveats": ["The generator and the engine were written by the same people; noise is injected but a real detector's errors are not modelled.",
                           "Decoys that the detector would report as 'not near' (forehead, hair) are fed as 'not near', so they cannot fail here."],
               "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out_dir / "gesture_eval_sim.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        with open(out_dir / "gesture_eval_sim.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["seed", "class", "annotated", "predicted", "TP", "FP", "FN", "precision", "recall", "F1", "duplicates", "timing_mae_s"])
            for r in results:
                for cls in ("hand", "cup"):
                    c = r["classes"][cls]
                    w.writerow([r["seed"], cls, c["annotated"], c["predicted"], c["TP"], c["FP"], c["FN"], c["precision"], c["recall"], c["F1"], c["duplicates"], c["timing_error_mean_abs_s"]])
        print(json.dumps(doc["summary"], indent=1))
        return
    if a.video and a.truth:
        import cv2
        from safeplate.vision import FrameState, Perception, PerceptionUnavailable
        try:
            perc = Perception().load()
        except PerceptionUnavailable as e:
            print("PENDING: cannot run the real detector:", e); sys.exit(2)
        truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
        cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or truth.get("fps", 30)
        meal, fs, i = Meal(PacingConfig(min_gap_s=15, sip_after_bites=3)), FrameState(), 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = i / fps                                   # video time, not wall time: repeatable
            obs, _ = perc.observe(bgr[..., ::-1], t, fs, draw=False)
            meal.update(obs); i += 1
        meal.update(Obs(i / fps + 2.0))
        res = evaluate(predictions(meal), truth, meal)
        doc = {"mode": "REAL RECORDING", "video": Path(a.video).name, "frames": i, "result": res, "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out_dir / f"gesture_eval_{Path(a.video).stem}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8"); print(json.dumps(res, indent=1))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
