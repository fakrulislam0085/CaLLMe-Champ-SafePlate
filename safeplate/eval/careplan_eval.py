"""Extraction correctness against hand-made ground truth on the FICTIONAL care-plan fixture.

  python -m safeplate.eval.careplan_eval            # text path (deterministic parser) + image path through the real local VLM if one answers
Writes evidence/careplan_extraction.json. If no local vision model is reachable the image path is reported as NOT RUN: nothing is simulated here.
Scoring (normalised case/punctuation): texture, liquid, interval exact; avoid / pacing / supervision lists as exact-set matches, with
precision/recall over items; conditional items must stay one item and flagged; no IDDSI level may appear.
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import plate  # noqa: E402
from safeplate import careplan as C  # noqa: E402

FIX = os.path.join(ROOT, "safeplate", "fixtures")


def n(s):
    return C._norm(s or "")


def score(plan, truth) -> dict:
    def lst(items):
        return {n(i.text) for i in items}

    def pr(got, want):
        got, want = set(got), {n(x) for x in want}
        tp = len(got & want)
        return {"got": len(got), "want": len(want), "TP": tp, "precision": round(tp / len(got), 2) if got else None, "recall": round(tp / len(want), 2) if want else None}

    # the label line ("Avoid: nuts") may come back with or without its label: compare on the part after the label
    strip = lambda s: n(s.split(":", 1)[1]) if ":" in s and s.split(":", 1)[0].lower() in ("supervision", "texture", "liquids", "avoid") else n(s)
    sup_got = {strip(i.text) for i in plan.supervision}
    res = {"texture_exact": n(plan.texture.text if plan.texture else "") == n(truth["texture"]),
           "liquid_exact": n(plan.liquid.text if plan.liquid else "") == n(truth["liquid"]),
           "interval_exact": plan.interval_s == truth["interval_s"],
           "prohibited": pr(lst(plan.prohibited), truth["prohibited"]),
           "pacing": pr(lst(plan.pacing), truth["pacing"]),
           "supervision": pr(sup_got, [strip(x) for x in truth["supervision"]]),
           "conditional_preserved": {n(i.text) for i in plan.prohibited if i.conditional} == {n(x) for x in truth["prohibited_conditional"]},
           "invented_iddsi": any("iddsi" in (i.text or "").lower() for i in plan.prohibited + plan.pacing + plan.supervision + plan.other)
           or bool(plan.texture and "iddsi" in plan.texture.text.lower()),
           "warnings": plan.warnings}
    return res


def main():
    truth = json.load(open(os.path.join(FIX, "careplan_fictional_truth.json"), encoding="utf-8"))
    out = {"label": "Fictional document, hand-made ground truth. Text path = deterministic parser (MEASURED, no model). Image path = real local VLM only if reachable.",
           "when": time.strftime("%Y-%m-%d %H:%M")}
    t = time.perf_counter()
    plan = C.parse_text(C.FICTIONAL_EXAMPLE)
    out["text_path"] = {"seconds": round(time.perf_counter() - t, 4), "score": score(plan, truth)}
    try:
        backend = plate.pick_backend()
    except Exception:
        backend = None
    r = C.extract_image(os.path.join(FIX, "careplan_fictional.png"))
    if r["plan"] is None:
        out["image_path"] = {"status": "NOT RUN", "reason": r["error"], "note": "no local vision model reachable on this machine; nothing was simulated"}
    else:
        out["image_path"] = {"status": "RUN", "model": r["model"], "backend": r["backend"], "seconds": r["seconds"], "prompt_tokens": r["prompt_tokens"],
                             "completion_tokens": r["completion_tokens"], "score": score(r["plan"], truth), "transcription_chars": len(r["plan"].document_text)}
    path = os.path.join(ROOT, "evidence", "careplan_extraction.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(json.dumps({"text_path": out["text_path"], "image_path": out["image_path"]}, indent=1, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
