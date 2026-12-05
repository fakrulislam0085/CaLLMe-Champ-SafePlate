r"""SafePlate - live pacing coach + plate check (Gradio app).

Live part: YOLO11n-pose (wrists, nose, shoulders) + YOLO11n (cup/spoon, 1 frame in 3) -> safeplate.vision -> Obs
-> safeplate.pacing.Meal (a state machine: no models, no wall clock). No language model runs in the camera loop.
The numbers are ESTIMATED hand-to-mouth / cup-to-mouth gestures, not swallows and not proof of eating.

Run:   python bite_test.py               # http://127.0.0.1:7860 (SAFEPLATE_PORT to change)
Test:  python bite_test.py --selftest    # pacing + geometry tests, no camera, no models
"""
import atexit
import collections
import inspect
import os
import shutil
import sys
import tempfile
import html
import threading
import time

os.environ["POLARS_SKIP_CPU_CHECK"] = "1"  # needed on Snapdragon, before gradio/ultralytics
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# --- care-plan values (a therapist would set these; EXAMPLE values for the demo) ---
MIN_GAP_S = 15       # suggested minimum time between two bites
BITES_PER_SIP = 3    # drink reminder after this many gestures without a cup gesture (0 = off)


def selftest():
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames(["safeplate.tests.test_pacing", "safeplate.tests.test_vision",
                                                           "safeplate.tests.test_render",
                                                           "safeplate.tests.test_rhythm", "safeplate.tests.test_speech_gate",
                                                           "safeplate.tests.test_theme", "safeplate.tests.test_timer_vs_rhythm", "safeplate.tests.test_careplan",
                                                           "safeplate.tests.test_speak", "safeplate.tests.test_portability"])
    res = unittest.TextTestRunner(verbosity=0).run(suite)
    if not res.wasSuccessful():
        sys.exit(1)
    print("selftest OK")


if __name__ == "__main__" and "--selftest" in sys.argv:
    selftest()
    sys.exit()

if os.environ.get("SAFEPLATE_ALLOW_NET") != "1":   # offline proof: block + log outside hosts
    import offline_guard  # noqa: E402
    offline_guard.install("app")

# Gradio keeps uploaded photos in its cache: put it in a private folder that is deleted on exit
_TMP = tempfile.mkdtemp(prefix="safeplate_")
os.environ.setdefault("GRADIO_TEMP_DIR", _TMP)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)

import gradio as gr  # noqa: E402

import plate  # noqa: E402
import speak  # noqa: E402  (offline voice)
from safeplate import careplan, careplan_ui, render, replay, rhythm, theme  # noqa: E402
from safeplate.speech_gate import SpeechGate  # noqa: E402
from safeplate.pacing import Meal, PacingConfig  # noqa: E402
from safeplate.vision import FrameState, Perception, PerceptionUnavailable  # noqa: E402

SPEAK = speak.available()      # False where no offline voice exists: never pretend to speak
# Neutral wording. The interval and the drink reminder are the CARE-PLAN settings above, not advice from the system.
SAY = {"short_interval": "Let's slow down a little. Swallow first, then take the next bite.",
       "reminder": "Time for a sip of water.",
       "gesture": "Gesture recorded.", "cup": "Cup gesture recorded.",
       "lost": "Tracking unavailable.", "summary": "Meal ended."}
speak.warm(list(SAY.values()))
CONFIRMATIONS = False


def set_speak(on):
    global SPEAK
    SPEAK = bool(on)


def set_confirm(on):
    global CONFIRMATIONS
    CONFIRMATIONS = bool(on)


def maybe_speak(sess, now):
    """Speak NEW timeline events through the gate: debounced, rate-limited, never queued, never outdated."""
    if not SPEAK or sess is None:
        return
    sess.gate.confirmations = CONFIRMATIONS
    for ev in list(sess.meal.timeline):
        if ev["t"] <= sess.spoken_t:
            continue
        sess.spoken_t = ev["t"]
        if now - ev["t"] > 3.0:          # outdated: never speak an old event
            continue
        kind = ev["kind"]
        if kind in SAY and sess.gate.allow(kind, now):
            speak.say(SAY[kind])
    if sess.meal.quality != "ok" and sess.meal.timeline:
        lost = next((ev for ev in reversed(sess.meal.timeline) if ev["kind"] == "lost"), None)
        if lost and sess.gate.allow("lost", now, lost_for_s=now - lost["t"]):
            speak.say(SAY["lost"])


# --- shared models (loaded on first Start, never downloaded) and per-meal sessions -----------------------
_PERC, _PERC_ERR, _PERC_LOCK = None, None, threading.Lock()


def get_perception():
    """-> (Perception or None, error text or None). A missing weight file is a status message, not a crash."""
    global _PERC, _PERC_ERR
    with _PERC_LOCK:
        if _PERC is None and _PERC_ERR is None:
            try:
                import numpy as np
                p = Perception().load()
                p.observe(np.zeros((240, 320, 3), np.uint8), time.monotonic(), FrameState(), draw=False)   # warm-up
                p.calls = {"pose": 0, "det": 0}
                _PERC = p
            except PerceptionUnavailable as e:
                _PERC_ERR = str(e)
            except Exception as e:   # ultralytics/torch problem: same, a message
                _PERC_ERR = f"Tracking could not start ({type(e).__name__}: {e})"
        return _PERC, _PERC_ERR


class Session:
    """Everything that belongs to ONE meal in ONE browser tab."""

    def __init__(self, mode, plan=None):
        # a CONFIRMED care plan replaces the built-in example setting; a draft never gets here
        kw = careplan.pacing_config_kwargs(plan) or {"min_gap_s": MIN_GAP_S, "sip_after_bites": BITES_PER_SIP}
        self.plan = plan
        self.cfg = PacingConfig(require_utensil=mode.startswith("Spoon"), **kw)
        self.meal, self.fs = Meal(self.cfg), FrameState()
        self.state = "idle"            # idle | running | paused | ended
        self.lat = collections.deque(maxlen=300)
        self.frames = 0
        self.gate = SpeechGate()
        self.spoken_t = -1e9
        self.error = None
        self.lock = threading.RLock()  # the camera stream and the 0.5 s timer both drive the (not thread-safe) engine
        self.shown = {}                # what the browser already shows, per panel: send only what changed (no flashing)


def start(mode, sess, pstate=None):
    perc, err = get_perception()
    plan = careplan.active(pstate)
    sess = Session(mode, plan)
    if err:
        sess.error = err
    else:
        sess.state = "running"
    return (sess, *panels(sess), render.summary_html(None), gr.update(), careplan.live_notes_html(plan))


def panels(sess):
    """(banner, counters, timeline) HTML from the engine state. Cheap: no model calls."""
    now = time.monotonic()
    if sess is not None and sess.error:
        return (f'<div class="sp-banner sp-alert" role="status">Tracking unavailable<small>{html.escape(str(sess.error))}</small></div>',
                rhythm.counters_html(None), rhythm.timeline_html(None, now))
    meal = sess.meal if sess else None
    if sess is not None and sess.state == "ended":
        return ('<div class="rh-banner rh-muted" role="status"><b>Meal ended</b><small>See the summary below.</small></div>',
                rhythm.counters_html(meal), rhythm.timeline_html(meal, now))
    return rhythm.banner_html(meal, now), rhythm.counters_html(meal), rhythm.timeline_html(meal, now)


def pause_resume(sess):
    if sess is None or sess.state not in ("running", "paused"):
        return (sess, *panels(sess))
    now = time.monotonic()
    with sess.lock:
        if sess.state == "running":
            sess.meal.pause(now)
            sess.state = "paused"
        else:
            sess.meal.resume(now)
            sess.state = "running"
        sess.shown.clear()                 # this click sends the panels itself: let the next tick re-compare
    return (sess, *panels(sess))


def end_meal(sess):
    if sess is None:
        return (sess, *panels(sess), render.summary_html(None))
    now = time.monotonic()
    with sess.lock:
        sess.meal.tick(now)
        sess.state = "ended"
        sess.shown.clear()
    if SPEAK and sess.gate.allow("summary", now):
        speak.say(SAY["summary"])
    return (sess, *panels(sess), render.summary_html(sess.meal))


def play_simulation():
    """Deterministic scripted replay through the real engine. Shown ONLY in its own panel, always labelled."""
    m, t = replay.simulated_meal()
    return rhythm.rhythm_html(m, t, simulation=True) + '<div class="rh-sim">SIMULATION summary</div>' + render.summary_html(m)


def process(frame, sess, show_overlay):
    """One camera frame. Only does work while a meal is running; always uses the newest frame.
    Returns the overlay image only: the status panels are refreshed by the 0.5 s timer from engine state."""
    # The session is changed in place and NOT returned: a frame queued before "Start meal" carried the old
    # (None) session and, written back, wiped the new meal, so the tracker image never appeared.
    if frame is None or sess is None or sess.state != "running" or _PERC is None:
        return gr.update()
    t0 = time.monotonic()
    obs, img = _PERC.observe(frame, t0, sess.fs, draw=bool(show_overlay))
    with sess.lock:
        sess.meal.update(obs)
        sess.frames += 1
        maybe_speak(sess, t0)
    sess.lat.append(time.monotonic() - t0)
    return img if img is not None else gr.update()


def tick(sess):
    """Timer, every 0.5 s: notices a stalled camera even when no frames arrive, refreshes the Live Rhythm panels."""
    if sess is None:
        return gr.update(), gr.update(), gr.update(), gr.update()
    now = time.monotonic()
    with sess.lock:
        if sess.state == "running":
            sess.meal.tick(now)
            maybe_speak(sess, now)
        banner_h, counters_h, timeline_h = panels(sess)
        n_timeline = len(sess.meal.timeline)
    # Re-sending identical HTML makes the text flash. The timeline moves with the clock, so it is refreshed about once a
    # second, or at once when a new event appears; the diagnostics every 3 s (they are folded away).
    # The timeline's SVG differs on every tick (marks drift with the clock), so it is keyed on "new event or new second",
    # never on its own markup. Comparing the markup would re-send it every tick.
    wanted = {"banner": (banner_h, banner_h), "counters": (counters_h, counters_h),
              "timeline": ((n_timeline, int(now)), timeline_h)}
    out = []
    for key, (cmp_key, panel_html) in wanted.items():
        if sess.shown.get(key) == cmp_key:
            out.append(gr.update())
        else:
            sess.shown[key] = cmp_key
            out.append(panel_html)
    d_key = int(now // 3)
    if sess.shown.get("diag") == d_key:
        out.append(gr.update())
    else:
        sess.shown["diag"] = d_key
        out.append(diagnostics(sess))
    return tuple(out)


def diagnostics(sess):
    lat = sorted(sess.lat) if sess else []
    q = (lambda f: round(lat[min(len(lat) - 1, int(f * len(lat)))] * 1000, 1)) if lat else (lambda f: None)
    return {"frames_processed": sess.frames if sess else 0, "latency_ms_p50": q(0.5), "latency_ms_p95": q(0.95),
            "model_calls": dict(_PERC.calls) if _PERC else {},
            "tracking_quality_now": sess.meal.quality if sess else None,
            "tracker_message": sess.meal.message if sess else None,
            "events_log_last5": sess.meal.events[-5:] if sess else []}


def check_plate(path, pstate=None):
    """Generator. Never raises: every model problem becomes an explicit state card (see safeplate.render)."""
    if path is None:
        yield render.plate_html({"error": "cannot open the photo (no photo given)"})
        return
    yield render.plate_working(plate.OLLAMA_MODEL if plate.pick_backend() == "ollama" else plate.LM_VLM)
    plan = careplan.active(pstate)        # only a CONFIRMED plan is ever used here
    try:
        res = plate.read_plate(path) if plan else plate.check(path)
        if plan and not res["error"]:
            res["rows"], res["text"], res["llm_seconds"] = plate.decide(res["foods"]), "", 0.0   # rows only feed the status; the table below is the plan's
    except Exception as e:   # plate.check never raises; belt and braces
        res = {"error": f"unexpected error ({type(e).__name__})", "rows": []}
    st = render.plate_status(res)
    if SPEAK:
        speak.say({render.REVIEW_REQUIRED: "Review needed. Please check each food against your care plan.",
                   render.INCOMPLETE: "Some information is missing. Please review each food.",
                   render.CONFLICTING: "The photo reading is inconsistent. Please review each food."}.get(
                       st, "I can't check this plate. Please take the photo again."))
    load = f" (incl. {res['load_seconds']:.0f} s model loading)" if res.get("load_seconds") else ""
    stats = "" if res.get("error") else f"Plate read: {plate.stats_line(res)}{load}. The checks come from code, not from the model."
    yield careplan.plate_html(res, plan, stats) if plan and not res.get("error") else render.plate_html(res, stats)


def theme_kwargs():
    t = gr.themes.Soft(primary_hue="violet", radius_size="lg",
                       font=["system-ui", "Segoe UI", "sans-serif"], font_mono=["ui-monospace", "Consolas", "monospace"])
    # Gradio fades gr.HTML to opacity .2 while an update is pending: with the 0.5 s timer the panels blinked
    no_blink = ".html-container.pending{opacity:1 !important;transition:none !important}"
    return {"theme": t, "css": render.CSS + rhythm.RHYTHM_CSS + theme.THEME_CSS + careplan.CSS + no_blink, "js": FIT_JS}


# Light theme, and scale the whole page to big screens and projectors (same fix as Arif's LabelGuard).
FIT_JS = """
() => {
  document.body.classList.remove('dark');
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); return; }
  const fit = () => {
    const z = Math.max(1, Math.min(window.innerWidth / 1300, window.innerHeight / 900, 2.6));
    document.body.style.zoom = z.toFixed(3);
  };
  fit(); window.addEventListener('resize', fit);
}
"""


_KW = theme_kwargs()
_BLOCKS_TAKES_THEME = "theme" in inspect.signature(gr.Blocks.__init__).parameters   # Gradio 5: yes, 6: moved to launch()

with gr.Blocks(title="SafePlate", analytics_enabled=False, delete_cache=(120, 900),
               **(_KW if _BLOCKS_TAKES_THEME else {})) as demo:
    sess_state = gr.State(None)
    gr.HTML(theme.hero_html())
    with gr.Row(equal_height=True, elem_id="sp-settings"):
        text_size = gr.Radio(["Normal", "Large", "Extra large"], value="Normal", label="Text size", scale=3)
        with gr.Accordion("Voice options", open=False, elem_classes="sp-acc"):
            speak_box = gr.Checkbox(label=("Speak configured reminders and tracking status (offline voice)" if speak.available()
                         else "Spoken reminders are not available on this computer (no offline voice found)"),
                         value=speak.available(), interactive=speak.available())
            confirm_box = gr.Checkbox(value=False, label="Also speak a short confirmation for each estimated gesture",
                                      interactive=speak.available())
    text_size.change(None, text_size, None, js=theme.TEXT_SIZE_JS)
    plan_badge = gr.HTML(careplan.badge_html(None))
    live_plan = gr.HTML("", render=False)      # shown in the During tab
    with gr.Tab("Care plan"):
        plan_state = careplan_ui.build(live_plan, plan_badge)
    with gr.Tab("1 · Before the meal"):
        # photo on top, results full width below: a 4-column table does not fit in half the page (it spilled under the photo)
        with gr.Column():
            photo = gr.Image(sources=["webcam", "upload"], type="filepath", height=320, label="Photo of the plate")
            check_btn = gr.Button("Look at my plate", variant="primary")
            plate_card = gr.HTML(elem_id="sp-plate-card", value='<div class="sp-banner sp-muted">Plate check<small>The model\'s observations will appear here, '
                                 "to be reviewed against your care plan.</small></div>")
        check_btn.click(check_plate, [photo, plan_state], plate_card)
        speak_box.change(set_speak, speak_box, None)
        confirm_box.change(set_confirm, confirm_box, None)
    with gr.Tab("2 · During the meal"):
        with gr.Row():
            mode = gr.Radio(["Spoon / fork", "Hands (finger food)"], value="Hands (finger food)", label="This meal is eaten with", scale=3)
            overlay = gr.Checkbox(value=True, label="Show tracking overlay", scale=1)
        with gr.Row():
            start_btn = gr.Button("Start meal", variant="primary")
            pause_btn = gr.Button("Pause / resume")
            end_btn = gr.Button("End meal and show summary")
        banner = gr.HTML(rhythm.banner_html(None, 0))
        live_plan.render()
        with gr.Row(equal_height=True):
            cam = gr.Image(sources=["webcam"], type="numpy", streaming=True, height=320, label="Camera")
            out = gr.Image(height=320, label="What the tracker sees (only you, never saved)")
        counters = gr.HTML(rhythm.counters_html(None))
        timeline = gr.HTML(rhythm.timeline_html(None, 0))
        with gr.Accordion("Backup: SIMULATION replay (scripted, not live)", open=False, elem_classes="sp-acc"):
            sim_btn = gr.Button("Play SIMULATION replay")
            sim_view = gr.HTML("")
    with gr.Tab("3 · After the meal"):
        summary = gr.HTML(render.summary_html(None))
    with gr.Accordion("Developer diagnostics (measured live)", open=False, elem_id="sp-diag"):
        diag = gr.JSON(label="Per-frame latency, model calls, tracking state")
    gr.HTML(theme.note_html())   # the limits note sits at the end of the page

    panel_out = [banner, counters, timeline]
    start_btn.click(start, [mode, sess_state, plan_state], [sess_state, *panel_out, summary, out, live_plan])
    pause_btn.click(pause_resume, sess_state, [sess_state, *panel_out])
    end_btn.click(end_meal, sess_state, [sess_state, *panel_out, summary])
    sim_btn.click(play_simulation, None, sim_view)
    cam.stream(process, [cam, sess_state, overlay], out, stream_every=0.1, time_limit=None,
               concurrency_limit=1, concurrency_id="infer", show_progress="hidden")
    gr.Timer(0.5).tick(tick, sess_state, [*panel_out, diag], show_progress="hidden")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("SAFEPLATE_PORT", "7860")), share=False,
                show_error=False, **({} if _BLOCKS_TAKES_THEME else _KW))
