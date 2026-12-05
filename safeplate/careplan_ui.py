"""Gradio wiring for the care-plan tab. All logic lives in careplan.py; this file only connects it to components.
State is per browser session (gr.State) and is never written to disk. Nothing here logs document contents."""
from __future__ import annotations

from html import escape as e

import gradio as gr

from . import careplan as C

FIELDS = ("texture", "liquid", "interval", "prohibited", "pacing", "supervision", "other")


def _banner(cls: str, title: str, small: str = "") -> str:
    return f'<div class="sp-banner {cls}" role="status">{e(title)}' + (f"<small>{e(small)}</small>" if small else "") + "</div>"


CLEAR_PHOTO = gr.update(value=None)      # an explicit "empty the photo box" (a bare None would mean "no change" in ret())


def meal_in_progress(sess) -> bool:
    """True while a meal is running or paused: the active plan must not change under a meal that already started with another one."""
    return sess is not None and getattr(sess, "state", "") in ("running", "paused")


def _locked():
    return _banner("sp-warn", "A meal is in progress: the care plan was not changed",
                   "The running meal keeps the plan it started with. End the meal first, then confirm, load or clear a plan for the next meal.")


def build(live_plan, badge, sess_state):
    """Create the tab's components and wire them. Returns the plan state."""
    state = gr.State(C.new_state())
    kind = gr.State("webcam")
    gr.HTML('<div class="sp-note-card"><b>Optional, and everything stays on this computer.</b> Import the care plan your doctor or speech-language '
            "therapist gave you, check what was read, and confirm it. Only a plan you confirm is used. Please leave out names and dates of birth. "
            "Nothing is saved when you close this page.</div>")
    with gr.Row(equal_height=False):
        with gr.Column():
            text = gr.Textbox(lines=9, label="Type or paste the instructions")
            with gr.Row():
                example = gr.Button("Insert a fictional example", variant="secondary")
                demo = gr.Button("Use the demo plan (fictional)", variant="primary")
        with gr.Column():
            img = gr.Image(sources=["upload", "webcam"], type="filepath", height=300, label="Or a photo of the printed plan (upload or webcam)")
    extract = gr.Button("Extract instructions", variant="primary")
    status = gr.HTML(_banner("sp-muted", "Nothing extracted yet",
                             "If a photo is given, the local vision model reads it; otherwise the typed text is read by simple rules. "
                             "You can also type straight into the boxes below."))
    review = gr.HTML(C.review_html(None))
    gr.HTML("<h3>Check and edit</h3>")
    f_tex = gr.Textbox(label="Texture (exactly as written; empty if the document gives none)")
    f_liq = gr.Textbox(label="Liquids (exactly as written; empty if none)")
    f_int = gr.Textbox(label="Minimum time between bites, with units (for example “20 seconds”; empty if none)")
    f_pro = gr.Textbox(lines=4, label="Foods or properties to avoid (one per line, keep any exceptions in the same line)")
    f_pac = gr.Textbox(lines=3, label="Pacing instructions (one per line)")
    f_sup = gr.Textbox(lines=3, label="Supervision instructions (one per line)")
    f_oth = gr.Textbox(lines=3, label="Other instructions, kept as written (one per line)")
    fields = [f_tex, f_liq, f_int, f_pro, f_pac, f_sup, f_oth]
    ack = gr.Checkbox(label="I have compared these entries with the original document and they are correct.")
    confirm = gr.Button("Confirm and use this care plan", variant="primary")
    with gr.Row():
        edit = gr.Button("Edit the active plan", variant="secondary")
        clear = gr.Button("Clear everything (draft, active plan, photo, text)", variant="secondary")

    OUT = [state, status, review, badge, live_plan, text, img, ack, *fields]
    NOP = gr.update()

    def ret(st, status_html=None, review_html=None, plan_for_fields="keep", live=None, text_v=None, img_v=None, ack_v=None):
        fv = [NOP] * 7 if plan_for_fields == "keep" else [C.fields_of(plan_for_fields)[k] for k in FIELDS]
        return (st, status_html if status_html is not None else NOP, review_html if review_html is not None else NOP, C.badge_html(st),
                live if live is not None else NOP, text_v if text_v is not None else NOP, img_v if img_v is not None else NOP,
                ack_v if ack_v is not None else NOP, *fv)

    def do_extract(st, t, path, k):
        yield ret(st, _banner("sp-muted", "Reading the document on this computer…", "A photo can take up to a minute on a laptop CPU. Nothing is sent anywhere."))
        note, plan, used_photo = "", None, bool(path)
        if path:
            r = C.extract_image(path, k if k in C.SOURCES else "image_upload")
            plan = r["plan"]
            if plan is not None:
                note = f"Read by {r['model']} ({r['backend']}) in {r['seconds']:.0f} s, {r['prompt_tokens']} tokens in / {r['completion_tokens']} out. "
            elif (t or "").strip():
                note = f"The photo could not be read ({r['error']}). The typed text was read instead. "
                plan = C.parse_text(t, "manual_text")
            else:
                yield ret(st, _banner("sp-alert", "The photo could not be read", f"{r['error']}. Nothing was changed. You can type or paste the "
                                      "instructions instead, or retake the photo."))
                return
        elif (t or "").strip():
            plan = C.parse_text(t, "manual_text")
        else:
            yield ret(st, _banner("sp-warn", "Nothing to read", "Type or paste the instructions, or add a photo."))
            return
        st = C.set_draft(st, plan)
        act = C.active(st)
        extra = " The currently active plan stays in force until you confirm this draft." if act else ""
        yield ret(st, _banner("sp-warn", "Draft ready: not active yet", note + "Compare each line with the original, edit if needed, tick the box and confirm." + extra),
                  C.review_html(plan), plan, ack_v=False)      # a new draft always needs a fresh, deliberate confirmation

    def do_confirm(st, ok, sess, *vals):
        if meal_in_progress(sess):
            return ret(st, _locked())
        f = dict(zip(FIELDS, vals))
        base = st.get("draft")
        if not ok:
            return ret(st, _banner("sp-warn", "Please tick the box first", "Confirm only after comparing the entries with the original document."))
        plan, err = C.plan_from_fields(f, base)
        if err:
            return ret(st, _banner("sp-alert", "Not confirmed", err))
        st2, err = C.confirm(st, plan)
        if err:
            return ret(st, _banner("sp-warn", "Not confirmed", err))
        a = C.active(st2)
        return ret(st2, _banner("sp-info", "Care plan confirmed and active",
                                "It is now used for the plate check and Live Rhythm. Change or clear it at any time."),
                   C.review_html(a, "Active care plan (confirmed by you)"), a, C.live_notes_html(a), None, None, False)

    def do_demo(st, sess):
        """One click: the built-in FICTIONAL plan becomes the active plan, clearly labelled DEMO. Explicit action, never automatic."""
        if meal_in_progress(sess):
            return ret(st, _locked())
        cur = C.active(st)
        if cur is not None and not cur.demo:       # never replace a real, confirmed plan with the fictional one
            return ret(st, _banner("sp-warn", "A confirmed care plan is active",
                                   "The demo plan was not loaded. Press “Clear everything” first if you want the demo."))
        st2, err = C.confirm(C.set_draft(st, C.demo_plan()))
        a = C.active(st2)
        if err or a is None:
            return ret(st, _banner("sp-alert", "The demo plan could not be loaded", err or ""))
        return ret(st2, _banner("sp-info", "DEMO care plan active (a fictional example)",
                                "It is used for the plate check and Live Rhythm exactly like a confirmed plan. It is not a real plan: "
                                "press “Clear everything” to remove it."),
                   C.review_html(a, "DEMO care plan (fictional example, not a real clinical record)"), a, C.live_notes_html(a), None, None, False)

    def do_edit(st):
        st2 = C.edit_active(st)
        if st2.get("draft") is None:
            return ret(st, _banner("sp-muted", "No active plan to edit"))
        return ret(st2, _banner("sp-warn", "Editing a copy of the active plan", "The active plan stays in force until you confirm your changes."),
                   C.review_html(st2["draft"]), st2["draft"], None, None, None, False)

    def do_clear(st, sess):
        if meal_in_progress(sess):
            return ret(st, _locked())
        st = C.clear()
        return ret(st, _banner("sp-muted", "Cleared", "No care plan is active. The draft, the photo and the typed text were removed from this page."),
                   C.review_html(None), None, "", "", CLEAR_PHOTO, False)

    extract.click(do_extract, [state, text, img, kind], OUT)
    confirm.click(do_confirm, [state, ack, sess_state, *fields], OUT)
    edit.click(do_edit, state, OUT)
    demo.click(do_demo, [state, sess_state], OUT)
    clear.click(do_clear, [state, sess_state], OUT)
    example.click(lambda: C.FICTIONAL_EXAMPLE, None, text)
    img.upload(lambda: "image_upload", None, kind)
    img.clear(lambda: "webcam", None, kind)
    return state
