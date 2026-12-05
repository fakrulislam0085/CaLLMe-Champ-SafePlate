"""Care-plan tab behaviour that needs the Gradio wiring: photo clear, confirmation reset, no plan changes during a meal."""
import unittest

import gradio as gr

from safeplate import careplan as C
from safeplate import careplan_ui as U


class Sess:
    def __init__(self, state):
        self.state = state


def _blocks():
    with gr.Blocks() as demo:
        sess = gr.State(None)
        badge = gr.HTML("")
        live = gr.HTML("")
        U.build(live, badge, sess)
    return demo


def _fn(demo, name):
    return next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name)


class TestCarePlanUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = _blocks()
        cls.F = {n: _fn(cls.demo, n) for n in ("do_clear", "do_confirm", "do_demo", "do_extract")}   # plain functions: keep them off the class

    def test_clear_empties_the_photo_explicitly_and_resets_the_checkbox(self):
        out = self.F['do_clear'](C.new_state(), None)
        img, ack = out[6], out[7]
        self.assertEqual(img, {"__type__": "update", "value": None})     # not a bare "no change"
        self.assertIs(ack, False)

    def test_new_draft_resets_the_confirmation_checkbox(self):
        outs = list(self.F['do_extract'](C.new_state(), "Texture: soft", None, "webcam"))
        self.assertIs(outs[-1][7], False)

    def test_plan_changes_are_refused_while_a_meal_is_running_or_paused(self):
        st = C.confirm(C.set_draft(C.new_state(), C.parse_text("Wait at least 20 seconds between bites")))[0]
        for state in ("running", "paused"):
            s = Sess(state)
            for out in (self.F['do_clear'](st, s), self.F['do_demo'](st, s), self.F['do_confirm'](st, True, s, "", "", "", "", "", "", "")):
                self.assertIn("meal is in progress", out[1])
                self.assertEqual(C.active(out[0]).interval_s, 20.0)      # the active plan is untouched

    def test_plan_changes_work_before_and_after_a_meal(self):
        st = C.confirm(C.set_draft(C.new_state(), C.parse_text("Wait at least 20 seconds between bites")))[0]
        for state in (None, "idle", "ended"):
            out = self.F['do_clear'](st, None if state is None else Sess(state))
            self.assertNotIn("meal is in progress", out[1])
            self.assertIsNone(C.active(out[0]))


if __name__ == "__main__":
    unittest.main()
