import re
import unittest

from safeplate import pacing as P
from safeplate import rhythm as R
from safeplate.replay import simulated_meal


class TestRhythm(unittest.TestCase):
    def test_replay_is_deterministic_and_exercises_the_engine(self):
        (a, ta), (b, tb) = simulated_meal(), simulated_meal()
        self.assertEqual((a.gestures, a.sips, a.too_fast, a.tracking_loss_events),
                         (b.gestures, b.sips, b.too_fast, b.tracking_loss_events))
        self.assertEqual(list(a.timeline), list(b.timeline))
        self.assertEqual((a.gestures, a.sips), (3, 1))
        self.assertGreaterEqual(a.too_fast, 1)
        self.assertEqual(a.tracking_loss_events, 1)
        kinds = {e["kind"] for e in a.timeline}
        self.assertTrue({"gesture", "cup", "short_interval", "lost", "recovered", "discarded", "reminder"} <= kinds)

    def test_simulation_is_labelled_and_live_is_not(self):
        m, t = simulated_meal()
        self.assertIn("SIMULATION", R.rhythm_html(m, t, simulation=True))
        self.assertNotIn("SIMULATION", R.rhythm_html(m, t))

    def test_every_state_renders_with_text_label_and_glyph(self):
        m, t = simulated_meal()
        for st in (P.IDLE, P.OBSERVING, P.GESTURE_IN_PROGRESS, P.GESTURE_RECORDED, P.INTERVAL_REMINDER, P.TRACKING_UNCERTAIN, P.PAUSED):
            html = R.rhythm_html(m, t, state_override=st)
            g, lab, _, _ = R.STATE_VIEW[st]
            self.assertIn(lab, html)
            self.assertIn(g, html)

    def test_shapes_are_distinct_per_event_kind(self):
        m, t = simulated_meal()
        svg = R.timeline_svg(list(m.timeline), t)
        self.assertIn("<circle", svg)      # gesture
        self.assertIn("<rect", svg)        # cup / tracking span
        self.assertIn("<polygon", svg)     # interval triangle
        self.assertIn("rh-hatch", svg)     # interruption span is hatched, not only coloured
        self.assertIn("<title>", svg)

    def test_no_external_resources(self):
        m, t = simulated_meal()
        html = R.rhythm_html(m, t, simulation=True) + R.RHYTHM_CSS
        self.assertNotRegex(html, r"(src|href)=")
        self.assertNotIn("@import", html)
        self.assertNotIn("<script", html)
        self.assertEqual(set(re.findall(r"https?://[^\"' )]+", html)), {"http://www.w3.org/2000/svg"})

    def test_countdown_is_never_presented_as_swallowing_complete(self):
        m, t = simulated_meal()
        html = R.rhythm_html(m, t, state_override=P.OBSERVING)
        self.assertIn("not a sign that swallowing has finished", html)

    def test_no_countdown_while_tracking_uncertain(self):
        m = P.Meal()
        m.update(P.Obs(1.0, P.OK)); m.update(P.Obs(1.1, P.NO_PERSON))
        html = R.rhythm_html(m, 2.5)                  # lost for 1.4 s: past the banner's 1 s grace
        self.assertIn("TRACKING UNCERTAIN", html)
        self.assertNotIn("Configured interval", html)

    def test_event_text_is_escaped(self):
        m = P.Meal()
        m._tl(10.0, "gesture", "<img src=x onerror=alert(1)>")
        html = R.rhythm_html(m, 11.0)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img", html)

    def test_window_drops_old_events_from_the_drawing(self):
        evs = [{"t": 0.0, "kind": "gesture", "label": "old"}, {"t": 990.0, "kind": "gesture", "label": "new"}]
        svg = R.timeline_svg(evs, 1000.0)
        self.assertEqual(svg.count("<circle"), 1)


class TestReminderWording(unittest.TestCase):
    """The reminder banner must say WHICH reminder it is, with the care-plan numbers, not a generic label."""

    def _banner(self, d):
        return R.banner_html(d.m, d.t - 0.5)       # still inside the 4 s the reminder stays up

    def test_short_gap_banner_names_the_gap_and_the_plan_interval(self):
        from safeplate.tests.test_pacing import Driver
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        html = self._banner(d)
        self.assertIn("Shorter than the configured interval", html)
        self.assertIn("after the last one", html)
        self.assertIn("configured interval is 15 s", html)
        self.assertNotIn("drink reminder", html.lower())
        self.assertEqual(d.m.reminder_why(d.t - 0.5), "close")

    def test_drink_reminder_banner_is_distinct_from_the_short_gap_one(self):
        from safeplate.tests.test_pacing import Driver
        d = Driver(min_gap_s=None, sip_after_bites=3).ready()
        for _ in range(3):
            d.gesture(1.0); d.away(2.0)
        html = self._banner(d)
        self.assertIn("Configured drink reminder", html)
        self.assertIn("after 3 gestures", html)
        self.assertNotIn("after the last one", html)
        self.assertEqual(d.m.reminder_why(d.t - 0.5), "drink")

    def test_reminder_is_an_assertive_alert_and_clears_after_it_expires(self):
        from safeplate.tests.test_pacing import Driver
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        self.assertIn('role="alert"', self._banner(d))
        self.assertEqual(d.m.reminder_why(d.t + 30), "")

    def test_tracking_lost_banner_is_an_alert_and_says_nothing_is_counted(self):
        m = P.Meal()
        m.update(P.Obs(1.0, P.OK)); m.update(P.Obs(1.1, P.NO_PERSON))
        html = R.banner_html(m, 2.5)
        self.assertIn('role="alert"', html)
        self.assertIn("Nothing is counted", html)

    def test_no_advice_wording_anywhere(self):
        from safeplate.tests.test_pacing import Driver
        banned = ("swallow first", "sip of water", "slow down", "take a breath", "water")
        for kw in ({"min_gap_s": 15, "sip_after_bites": 0}, {"min_gap_s": None, "sip_after_bites": 3}):
            d = Driver(**kw).ready()
            for _ in range(3):
                d.gesture(1.0); d.away(0.5)
            low = (self._banner(d) + R.banner_html(d.m, d.t)).lower()
            for b in banned:
                self.assertNotIn(b, low)

    def test_symbol_legend_is_folded_and_still_present(self):
        m, t = simulated_meal()
        html = R.timeline_html(m, t)
        self.assertIn("<details", html)
        self.assertIn("What do the symbols mean?", html)
        self.assertIn("estimated hand-to-mouth gesture", html)


if __name__ == "__main__":
    unittest.main()


class TestWindow(unittest.TestCase):
    def test_short_session_uses_a_short_window(self):
        m, t = simulated_meal()
        html = R.timeline_html(m, t)
        self.assertNotIn("-120s", html)           # a ~45 s session is not drawn on a 120 s axis

    def test_long_session_caps_at_120s(self):
        m = P.Meal()
        m.update(P.Obs(0.0)); m.update(P.Obs(0.5))
        self.assertIn("-120s", R.timeline_html(m, 400.0))

    def test_one_frame_dropout_does_not_flip_the_reminder_banner(self):
        from safeplate.tests.test_pacing import Driver
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        d.run(0.2, quality=P.LOW_CONFIDENCE)          # a hand crosses the face for 2 frames
        html = R.banner_html(d.m, d.t - 0.05)
        self.assertIn("Shorter than the configured interval", html)
        self.assertNotIn("TRACKING UNCERTAIN", html)
        self.assertEqual(d.m.observation_state(d.t - 0.05), P.TRACKING_UNCERTAIN)   # the engine itself is not softened

    def test_a_real_loss_still_shows_after_the_grace(self):
        from safeplate.tests.test_pacing import Driver
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        d.run(1.6, quality=P.LOW_CONFIDENCE)
        self.assertIn("TRACKING UNCERTAIN", R.banner_html(d.m, d.t - 0.05))

    def test_dropouts_never_create_a_gesture_or_count(self):
        from safeplate.tests.test_pacing import Driver
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        n = d.m.gestures
        d.run(0.3, quality=P.LOW_CONFIDENCE)
        self.assertEqual(d.m.gestures, n)
