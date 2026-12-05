"""SafePlate Live Rhythm: observation state banner, counters, and a rolling activity timeline (inline SVG).

Pure functions (no Gradio, no models, no network, no external fonts/scripts). It only READS the pacing engine
(`Meal.observation_state`, `Meal.timeline`, counters), so there is one state machine, not two.
Colour is never the only signal: every event has its own SHAPE, a text label in the legend, and a <title>.
Palette: Okabe-Ito (colour-blind safe). Model/event strings are escaped.
"""
from __future__ import annotations

from html import escape as e

from . import pacing as P

WINDOW_S = 120.0
BANNER_GRACE_S = 1.0     # tracking must be unavailable this long before the BANNER changes (no flicker on 1-frame dropouts)

STATE_VIEW = {   # state -> (glyph, label, css class, one-line meaning)
    P.IDLE: ("○", "IDLE", "rh-muted", "Waiting. Press Start meal."),
    P.OBSERVING: ("◉", "OBSERVING", "rh-info", "Watching for hand-to-mouth and cup-to-mouth movements."),
    P.GESTURE_IN_PROGRESS: ("▶", "GESTURE IN PROGRESS", "rh-info", "A movement toward the mouth is being observed. It is not counted yet."),
    P.GESTURE_RECORDED: ("✔", "GESTURE RECORDED (estimated)", "rh-info", "An estimated gesture was added. It is not proof of eating or swallowing."),
    P.INTERVAL_REMINDER: ("◆", "CONFIGURED REMINDER", "rh-warn", "A configured setting applies right now."),
    P.TRACKING_UNCERTAIN: ("▲", "TRACKING UNCERTAIN", "rh-alert", "The view is not clear enough. Nothing is counted and no timing is shown until it recovers."),
    P.PAUSED: ("❚❚", "PAUSED", "rh-muted", "Paused. Nothing is observed or counted."),
}

RHYTHM_CSS = """
.rh-banner{border-radius:16px;padding:16px 22px;border:3px solid #1f1633;margin-bottom:8px}
.rh-banner b{font-size:2rem;letter-spacing:.02em}.rh-banner small{display:block;font-size:1.05rem;margin-top:4px}
.rh-info{background:#f1eafe;color:#3b1d7a;border-color:#3b1d7a}.rh-warn{background:#fff4d6;color:#4a3200;border-color:#8a5a00}
.rh-alert{background:#fde8e8;color:#5b0b0b;border-color:#8a1c1c}.rh-muted{background:#f4effd;color:#1f1633;border-color:#8a57e0}
.rh-sim{background:#1f1633;color:#fde68a;border:4px dashed #fde68a;border-radius:12px;padding:10px 16px;font-size:1.3rem;font-weight:800;margin-bottom:8px}
.rh-counters{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:8px 0}
.rh-counter{border:2px solid #9ca3af;border-radius:12px;padding:8px 12px;background:#fff;color:#1f1633}
.rh-counter span{display:block;font-size:2.1rem;font-weight:800;line-height:1.1}.rh-counter small{font-size:.95rem}
.rh-local{display:inline-block;font-size:.9rem;color:#4a4063;border:1px solid #9ca3af;border-radius:999px;padding:2px 10px;margin:4px 0}
.rh-legend{font-size:.95rem;color:#1f1633;margin:4px 0}
.rh-legend li{display:inline-block;margin-right:14px}
.rh-recent{font-size:1rem;color:#1f1633}
.rh-why{display:block;font-size:1.5rem;font-weight:800;line-height:1.25;margin-top:6px}
.rh-legend-box{margin:4px 0;font-size:.95rem;color:#1f1633}.rh-legend-box summary{cursor:pointer;font-weight:700}
"""

# What each reminder says: a short, friendly line in big letters, and the care-plan numbers in small letters
# underneath (the numbers are the CARE-PLAN settings, not advice invented by the system).
HEADLINE = {"close": "Let's slow down a little",
            "drink": "Time for a sip of water",
            "both": "Let's slow down, and have a sip of water"}


def _why_lines(meal: P.Meal, why: str) -> list[str]:
    out = []
    if why in ("close", "both"):
        last = meal.intervals[-1] if meal.intervals else None
        gap = meal.cfg.min_gap_s
        out.append(f"Take a breath and swallow first. That bite came {last:.0f} s after the last one; "
                   f"the plan suggests {gap:.0f} s."
                   if last is not None and gap is not None else
                   "Take a breath and swallow first. That bite came sooner than the plan suggests.")
    if why in ("drink", "both"):
        out.append(f"A small sip helps. The plan suggests a drink every {meal.cfg.sip_after_bites} bites.")
    return out

C = {"hand": "#0072B2", "cup": "#E69F00", "lost": "#D55E00", "reminder": "#CC79A7", "grey": "#6b7280", "ok": "#009E73"}
W, H, PAD_L, PAD_R = 1000, 215, 175, 24
LANES = {"hand": 40, "cup": 80, "track": 120, "cfg": 160}      # y centres


def _x(t: float, now: float, window_s: float = WINDOW_S) -> float:
    frac = 1.0 - (now - t) / window_s
    return PAD_L + max(0.0, min(1.0, frac)) * (W - PAD_L - PAD_R)


_LANE_OF = {"gesture": "hand", "cup": "cup", "short_interval": "hand", "reminder": "cfg", "discarded": "track",
            "pause": "cfg", "resume": "cfg", "recovered": "track"}


def _mark(kind: str, x: float, label: str) -> str:
    """Draw one marker, enlarged 1.4x about its own lane position so it stays readable on a projector."""
    inner = _mark_raw(kind, x, label)
    if not inner:
        return ""
    ly = LANES[_LANE_OF.get(kind, "hand")]
    return f'<g transform="translate({x:.1f} {ly}) scale(1.4) translate({-x:.1f} {-ly})">{inner}</g>'


def _mark_raw(kind: str, x: float, label: str) -> str:
    t = f"<title>{e(label)}</title>"
    if kind == "gesture":      # filled circle on the hand lane
        return f'<g>{t}<circle cx="{x:.1f}" cy="{LANES["hand"]}" r="9" fill="{C["hand"]}" stroke="#fff" stroke-width="2"/></g>'
    if kind == "cup":          # filled square on the cup lane
        return f'<g>{t}<rect x="{x - 9:.1f}" y="{LANES["cup"] - 9}" width="18" height="18" fill="{C["cup"]}" stroke="#fff" stroke-width="2"/></g>'
    if kind == "short_interval":   # triangle above the hand lane
        y = LANES["hand"] - 20
        return f'<g>{t}<polygon points="{x:.1f},{y - 9} {x - 9:.1f},{y + 7} {x + 9:.1f},{y + 7}" fill="{C["lost"]}" stroke="#fff" stroke-width="1.5"/></g>'
    if kind == "reminder":     # diamond on the configured lane
        y = LANES["cfg"]
        return f'<g>{t}<polygon points="{x:.1f},{y - 11} {x + 11:.1f},{y} {x:.1f},{y + 11} {x - 11:.1f},{y}" fill="{C["reminder"]}" stroke="#111" stroke-width="1.5"/></g>'
    if kind == "discarded":    # hollow cross on the tracking lane
        y = LANES["track"]
        return (f'<g>{t}<path d="M{x - 7:.1f},{y - 7} L{x + 7:.1f},{y + 7} M{x + 7:.1f},{y - 7} L{x - 7:.1f},{y + 7}" '
                f'stroke="{C["grey"]}" stroke-width="3" fill="none"/></g>')
    if kind in ("pause", "resume"):   # two bars / one bar on the configured lane
        y = LANES["cfg"]
        d = (f'M{x - 4:.1f},{y - 9} v18 M{x + 4:.1f},{y - 9} v18' if kind == "pause" else f'M{x:.1f},{y - 9} v18')
        return f'<g>{t}<path d="{d}" stroke="#1f1633" stroke-width="3.5" fill="none"/></g>'
    if kind == "recovered":
        y = LANES["track"]
        return f'<g>{t}<polyline points="{x - 7:.1f},{y} {x - 2:.1f},{y + 6} {x + 8:.1f},{y - 7}" stroke="{C["ok"]}" stroke-width="3.5" fill="none"/></g>'
    return ""


def timeline_svg(events: list[dict], now: float, window_s: float = WINDOW_S) -> str:
    """Rolling window ending at `now`. Tracking interruptions are drawn as hatched spans, open ones run to `now`."""
    evs = [ev for ev in events if now - ev["t"] <= window_s + 1]
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg" '
           f'aria-label="Activity timeline of the last {int(window_s)} seconds. {len(evs)} events." '
           'style="background:#fff;border:2px solid #9ca3af;border-radius:12px;max-width:100%">'
           '<defs><pattern id="rh-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
           f'<rect width="8" height="8" fill="#fde8e8"/><path d="M0,0 v8" stroke="{C["lost"]}" stroke-width="3"/></pattern></defs>']
    for lane, label in (("hand", "Hand to mouth"), ("cup", "Cup to mouth"), ("track", "Tracking"), ("cfg", "Configured")):
        y = LANES[lane]
        out.append(f'<line x1="{PAD_L}" y1="{y}" x2="{W - PAD_R}" y2="{y}" stroke="#d1d5db" stroke-width="1"/>'
                   f'<text x="8" y="{y + 7}" font-size="22" font-weight="700" fill="#12292f" font-family="system-ui,sans-serif">{label}</text>')
    step = max(5, int(window_s // 4))
    for k in range(0, int(window_s) + 1, step):      # time axis: seconds ago
        x = _x(now - k, now, window_s)
        out.append(f'<line x1="{x:.1f}" y1="20" x2="{x:.1f}" y2="{H - 30}" stroke="#e5e7eb"/>'
                   f'<text x="{x:.1f}" y="{H - 8}" font-size="18" text-anchor="middle" fill="#3f545b" font-family="system-ui,sans-serif">'
                   f'{"now" if k == 0 else f"-{k}s"}</text>')
    # tracking-interruption spans
    start = None
    for ev in evs:
        if ev["kind"] == "lost":
            start = ev["t"]
        elif ev["kind"] == "recovered" and start is not None:
            x1, x2 = _x(start, now, window_s), _x(ev["t"], now, window_s)
            out.append(f'<g><title>Tracking interrupted</title><rect x="{x1:.1f}" y="{LANES["track"] - 10}" width="{max(3, x2 - x1):.1f}" '
                       f'height="20" fill="url(#rh-hatch)" stroke="{C["lost"]}" stroke-width="1.5"/></g>')
            start = None
    if start is not None:
        x1 = _x(start, now, window_s)
        out.append(f'<g><title>Tracking interrupted (ongoing)</title><rect x="{x1:.1f}" y="{LANES["track"] - 10}" width="{max(3, _x(now, now, window_s) - x1):.1f}" '
                   f'height="20" fill="url(#rh-hatch)" stroke="{C["lost"]}" stroke-width="1.5"/></g>')
    for ev in evs:
        out.append(_mark(ev["kind"], _x(ev["t"], now, window_s), f'{ev["label"]} ({now - ev["t"]:.0f} s ago)'))
    out.append("</svg>")
    return "".join(out)


LEGEND = ('<ul class="rh-legend" style="list-style:none;padding:0">'
          f'<li><b style="color:{C["hand"]}">●</b> estimated hand-to-mouth gesture</li>'
          f'<li><b style="color:{C["cup"]}">■</b> estimated cup-to-mouth gesture</li>'
          f'<li><b style="color:{C["lost"]}">▲</b> interval below the configured setting</li>'
          f'<li><b style="color:{C["lost"]}">▨</b> tracking interrupted &nbsp; <b style="color:{C["ok"]}">✓</b> recovered &nbsp; <b>✕</b> discarded as uncertain</li>'
          f'<li><b style="color:{C["reminder"]}">◆</b> configured reminder &nbsp; <b>❚❚</b> pause &nbsp; <b>❘</b> resume</li></ul>')


def banner_html(meal: P.Meal | None, now: float, *, simulation: bool = False, state_override: str | None = None) -> str:
    sim = '<div class="rh-sim" role="note">SIMULATION — scripted replay, not live camera data</div>' if simulation else ""
    if meal is None:
        g, lab, cls, why = STATE_VIEW[P.IDLE]
        return f'{sim}<div class="rh-banner {cls}" role="status"><b>{g} {lab}</b><small>{e(why)}</small></div>'
    st = state_override or meal.observation_state(now, quality_grace_s=BANNER_GRACE_S)
    g, lab, cls, why = STATE_VIEW[st]
    extra = ""
    p = meal.pacing(now)
    if st not in (P.TRACKING_UNCERTAIN, P.PAUSED, P.IDLE) and p.get("state") == "ok" and meal.last_gesture_start is not None and meal.cfg.min_gap_s is not None:
        gap = meal.cfg.min_gap_s
        since = now - meal.last_gesture_start
        extra = (f"<small>Configured interval {gap:.0f} s &middot; {since:.0f} s since the last gesture "
                 "(a timer, not a sign that swallowing has finished).</small>")
    if st == P.TRACKING_UNCERTAIN:
        extra = (f'<span class="rh-why">{e(P.QUALITY_TEXT.get(meal.quality, "Tracking unavailable"))}</span>'
                 "<small>Nothing is counted until the view is clear again.</small>")
    if st == P.INTERVAL_REMINDER:
        why_k = meal.reminder_why(now)
        lines = _why_lines(meal, why_k)
        if lines:    # the friendly sentence IS the big line; the care-plan numbers sit underneath, small
            return (f'{sim}<div class="rh-banner {cls}" role="alert" aria-live="assertive"><b>{e(HEADLINE[why_k])}</b>'
                    + "".join(f'<small>{e(x)}</small>' for x in lines) + "</div>")
    role = 'role="alert" aria-live="assertive"' if st == P.TRACKING_UNCERTAIN else 'role="status" aria-live="polite"'
    return (f'{sim}<div class="rh-banner {cls}" {role}><b>{g} {lab}</b>'
            f'<small>{e(why)}</small>{extra}</div>')


def counters_html(meal: P.Meal | None) -> str:
    n = (meal.gestures, meal.sips, meal.too_fast, meal.tracking_loss_events) if meal else (0, 0, 0, 0)
    return (f'<div class="rh-counters" role="group" aria-label="Observation counters (estimates)">'
            f'<div class="rh-counter"><span>{n[0]}</span><small>Estimated hand-to-mouth gestures</small></div>'
            f'<div class="rh-counter"><span>{n[1]}</span><small>Estimated cup-to-mouth gestures</small></div>'
            f'<div class="rh-counter"><span>{n[2]}</span><small>Shorter than the configured interval</small></div>'
            f'<div class="rh-counter"><span>{n[3]}</span><small>Tracking interruptions</small></div></div>')


def timeline_html(meal: P.Meal | None, now: float) -> str:
    evs = list(meal.timeline) if meal else []
    elapsed = (now - meal._first_t) if (meal and meal._first_t is not None) else 0.0
    window = float(min(WINDOW_S, max(30.0, 15.0 * -(-elapsed * 1.1 // 15))))     # fits short sessions, caps at 120 s
    rec = "".join(f"<li>{now - ev['t']:.0f} s ago: {e(ev['label'])}</li>" for ev in reversed(evs[-5:])) or "<li>No events yet.</li>"
    return (f'{timeline_svg(evs, now, window)}'
            f'<details class="rh-legend-box"><summary>What do the symbols mean?</summary>{LEGEND}</details>'
            f'<details class="rh-recent"><summary>Recent events (text)</summary><ul>{rec}</ul></details>')


def rhythm_html(meal: P.Meal | None, now: float, *, simulation: bool = False, state_override: str | None = None) -> str:
    """Everything in one block (used for the SIMULATION replay and tests)."""
    return (banner_html(meal, now, simulation=simulation, state_override=state_override)
            + counters_html(meal) + timeline_html(meal, now))
