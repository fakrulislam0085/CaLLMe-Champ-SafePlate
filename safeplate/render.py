"""HTML for the SafePlate UI. Pure functions (no Gradio, no models). Every model-derived string is escaped here.

Colour is never the only signal: each state also carries a text label.
There is deliberately no green "OK / safe" state anywhere.
"""
from __future__ import annotations

from html import escape as e

from .pacing import Meal

# ---- plate states --------------------------------------------------------------------------------------
REVIEW_REQUIRED, INCOMPLETE, CONFLICTING = "REVIEW_REQUIRED", "INCOMPLETE", "CONFLICTING"
IMAGE_UNAVAILABLE, MODEL_UNAVAILABLE, RETAKE = "IMAGE_UNAVAILABLE", "MODEL_UNAVAILABLE", "RETAKE"
STATUS_TEXT = {
    REVIEW_REQUIRED: "Observation available - review required",
    INCOMPLETE: "Information incomplete - review required",
    CONFLICTING: "Conflicting observations - review required",
    IMAGE_UNAVAILABLE: "Image unavailable",
    MODEL_UNAVAILABLE: "Model unavailable",
    RETAKE: "Retake photo",
}
_CLASS = {REVIEW_REQUIRED: "sp-info", INCOMPLETE: "sp-warn", CONFLICTING: "sp-warn",
          RETAKE: "sp-warn", IMAGE_UNAVAILABLE: "sp-muted", MODEL_UNAVAILABLE: "sp-alert"}
# plate.py verdicts -> what the user sees. "OK" is never shown as OK.
LEVEL = {"AVOID": ("sp-FLAGGED", "Matches a care-plan flag"),
         "CHECK": ("sp-REVIEW", "Needs your review"),
         "OK": ("sp-NO_FLAG", "No care-plan flag found")}

CSS = """
.gradio-container{max-width:1180px!important;margin:0 auto!important;font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif!important}
.sp-banner{border-radius:14px;padding:18px 22px;font-size:1.5rem;font-weight:700;line-height:1.3;border:3px solid #1f1633;margin-bottom:10px}
.sp-banner small{display:block;font-size:1.05rem;font-weight:500;margin-top:6px}
.sp-info{background:#f1eafe;color:#3b1d7a;border-color:#3b1d7a}
.sp-warn{background:#fff4d6;color:#4a3200;border-color:#8a5a00}
.sp-alert{background:#fde8e8;color:#5b0b0b;border-color:#8a1c1c}
.sp-muted{background:#f4effd;color:#1f1633;border-color:#8a57e0}
.sp-table{width:100%;border-collapse:collapse;font-size:1.1rem}
.sp-table th,.sp-table td{border:2px solid #ddd3f2;padding:10px 12px;text-align:left;vertical-align:top}
.sp-table th{background:#f4effd;color:#1f1633}.sp-table td{color:#1f1633}
.sp-tag{display:inline-block;padding:3px 10px;border-radius:999px;font-weight:700;border:2px solid currentColor;white-space:nowrap}
.sp-FLAGGED{color:#8a1c1c;background:#fde8e8}.sp-REVIEW{color:#7a4b00;background:#fff4d6}.sp-NO_FLAG{color:#1f1633;background:#f4effd}
.sp-note{font-size:1rem;color:#4a4063;margin-top:8px}
.sp-count{font-size:2.4rem;font-weight:800}
button{font-size:1.1rem!important;min-height:48px!important;font-weight:700!important}
button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,[tabindex]:focus-visible{outline:4px solid #7c3bed!important;outline-offset:2px}
"""


def classify_error(err: str) -> str:
    """plate.py error text -> state. Unknown problems are treated as 'retake', never as a result."""
    s = (err or "").lower()
    if "cannot open the photo" in s:
        return IMAGE_UNAVAILABLE
    if any(k in s for k in ("cannot reach", "did not answer", "http ", "not json")):
        return MODEL_UNAVAILABLE
    return RETAKE


def plate_status(res: dict) -> str:
    """State of a plate.check() result. Never returns a 'passed' state: the best case is review required."""
    if res.get("error"):
        return classify_error(res["error"])
    foods = res.get("foods") or []
    if not foods:
        return RETAKE
    seen = {}
    for f in foods:
        t = (f.get("texture") or "").strip().lower()
        if f["name"] in seen and seen[f["name"]] != t:
            return CONFLICTING
        seen.setdefault(f["name"], t)
    if any(t not in ("soft", "firm", "hard", "crunchy", "dry", "stringy", "liquid") for t in seen.values()) \
            or any(f.get("sure") is False for f in foods):
        return INCOMPLETE
    return REVIEW_REQUIRED


def plate_working(model: str = "the local vision model") -> str:
    return (f'<div class="sp-banner sp-muted" role="status">{e(model)} is looking at the photo…'
            '<small>This runs on this computer and can take up to a minute on a laptop CPU. Nothing is sent anywhere.</small></div>')


def plate_html(res: dict, stats: str = "") -> str:
    st = plate_status(res)
    detail = {
        RETAKE: "No usable food list was produced. This does not mean the plate is empty. Retake the photo closer and in good light.",
        MODEL_UNAVAILABLE: "The local vision model did not answer. Check that it is running, then try again.",
        IMAGE_UNAVAILABLE: "The photo could not be opened.",
    }.get(st, "The model's description is a visual impression. Check every item against your care plan before eating.")
    out = [f'<div class="sp-banner {_CLASS[st]}" role="status">{e(STATUS_TEXT[st])}<small>{e(detail)}</small></div>']
    if res.get("error"):
        out.append(f'<p class="sp-note">Reason: {e(res["error"])}</p>')
    rows = res.get("rows") or []
    if rows and not res.get("error"):
        out.append('<table class="sp-table"><caption class="sp-note">What the model saw, checked against the care plan</caption>'
                   "<tr><th>Food (as described by the model)</th><th>Check</th><th>Why</th><th>Care plan lists instead</th></tr>")
        for name, verdict, why, alt in rows:
            cls, label = LEVEL[verdict]
            if verdict == "OK":
                why = "not on the care-plan avoid list; 'soft' is only a visual impression, check it yourself"
            out.append(f'<tr><td>{e(name)}</td><td><span class="sp-tag {cls}">{e(label)}</span></td>'
                       f"<td>{e(why)}</td><td>{e(alt) or '&ndash;'}</td></tr>")
        out.append("</table>")
    if stats:
        out.append(f'<p class="sp-note">{e(stats)}</p>')
    return "".join(out)


# ---- live meal -----------------------------------------------------------------------------------------
def live_html(meal: Meal | None, state: str, now: float) -> str:
    if meal is None or state == "idle":
        return '<div class="sp-banner sp-muted" role="status">Not started<small>Press “Start meal”, then allow the camera.</small></div>'
    if state == "ended":
        return '<div class="sp-banner sp-muted" role="status">Meal ended<small>See the summary below.</small></div>'
    if state == "paused":
        return '<div class="sp-banner sp-muted" role="status">Paused<small>No gestures are counted while paused.</small></div>'
    p = meal.pacing(now)
    counts = (f'<p class="sp-note">Estimated hand-to-mouth gestures: <span class="sp-count">{meal.gestures}</span> &nbsp; '
              f'Estimated cup-to-mouth gestures: <span class="sp-count">{meal.sips}</span></p>')
    if p["state"] == "unavailable":
        return (f'<div class="sp-banner sp-alert" role="status">Tracking unavailable<small>{e(p["reason"])}. '
                f"Nothing is counted and no timer is shown until the view is clear again.</small></div>{counts}")
    lines = []
    if not p["interval_configured"] and not meal.cfg.sip_after_bites:
        lines.append("No confirmed care plan: gestures are counted, no reminders are set.")
    if p["interval_configured"]:
        if p["wait_s"] > 0:
            lines.append(f"Configured interval: next hand-to-mouth gesture suggested in {p['wait_s']:.0f} s.")
        else:
            lines.append("Configured interval: the configured time since the last gesture has passed.")
    if p["sip_reminder_due"]:
        lines.append(f"A drink reminder is configured after {meal.cfg.sip_after_bites} gestures: "
                     f"{meal.bites_since_sip} estimated since the last cup gesture.")
    slow = p["wait_s"] > 0 and "closer than the plan" in meal.message
    return (f'<div class="sp-banner {"sp-warn" if slow else "sp-info"}" role="status">Tracking OK &mdash; {e(meal.message)}'
            f"<small>{e(' '.join(lines))}</small></div>{counts}")


def summary_html(meal: Meal | None) -> str:
    if meal is None:
        return '<div class="sp-banner sp-muted">No meal recorded yet.</div>'
    s = meal.summary()
    disc = s["discarded_or_uncertain_events"]
    med = s["median_gap_between_gestures_s"]
    ivs = s["observed_intervals_s"]
    rows = [
        ("Observation duration", f"{s['observation_duration_s']:.0f} s"),
        ("Estimated hand-to-mouth gestures", s["estimated_hand_to_mouth_gestures"]),
        ("Estimated cup-to-mouth gestures", s["estimated_cup_to_mouth_gestures"]),
        ((f"Gestures closer together than the plan's {s['plan_min_gap_s']:.0f} s gap" if s["plan_min_gap_s"] is not None
          else "Interval reminders"), s["gestures_closer_than_plan_gap"] if s["plan_min_gap_s"] is not None else "none configured"),
        ("Median time between gestures", "not enough data" if med is None else f"{med:.0f} s"),
        ("Observed gesture intervals", ", ".join(f"{v:.0f} s" for v in ivs) if ivs else "not enough gestures"),
        ("Drink reminders shown", s["configured_reminder_events"]),
        ("Incomplete observations discarded", s["discarded_total"]),
        ("Events discarded or uncertain", ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in disc.items()) or "none"),
        ("Times tracking was lost", s["tracking_loss_events"]),
        ("Camera interruptions", s["camera_gap_events"]),
        ("Time tracking was clear / unavailable", f"{s['seconds_tracking_valid']:.0f} s / {s['seconds_tracking_unavailable']:.0f} s"),
    ]
    body = "".join(f"<tr><th>{e(str(k))}</th><td>{e(str(v))}</td></tr>" for k, v in rows)
    return (f'<table class="sp-table"><caption class="sp-note">Meal summary (estimates)</caption>{body}</table>'
            f'<p class="sp-note">{e(s["note"])} Uncertain gestures were left out of the counts, so the counts may be too low.</p>')
