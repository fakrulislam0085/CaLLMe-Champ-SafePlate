import unittest

from safeplate.pacing import (CAMERA_LOST, LOW_CONFIDENCE, MULTI_PERSON, OK, NO_PERSON, Meal, Obs, PacingConfig)


class Driver:
    """Feeds a Meal at a fixed frame rate with a synthetic monotonic clock."""

    def __init__(self, fps=10, **cfg):
        self.m = Meal(PacingConfig(**cfg))
        self.t = 100.0
        self.dt = 1.0 / fps

    def run(self, seconds, **kw):
        n = max(1, round(seconds / self.dt))
        for _ in range(n):
            self.m.update(Obs(self.t, **kw))
            self.t += self.dt

    def away(self, s=1.0):
        self.run(s, near=False)

    def gesture(self, s=1.0, **kw):
        self.run(s, near=True, **kw)
        self.away(1.0)

    def ready(self):
        self.away(1.0)          # arms the machine
        return self


class TestPacing(unittest.TestCase):
    def test_normal_gesture_counts_once(self):
        d = Driver().ready()
        d.gesture(1.0)
        self.assertEqual(d.m.gestures, 1)
        self.assertEqual(d.m.sips, 0)

    def test_cup_gesture_is_sip(self):
        d = Driver().ready()
        d.gesture(1.5, drink=True)
        self.assertEqual((d.m.gestures, d.m.sips), (0, 1))

    def test_single_noisy_frame_is_not_counted(self):
        d = Driver().ready()
        d.run(0.1, near=True)       # exactly one frame at 10 fps
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)
        self.assertEqual(d.m.discarded.get("too_brief"), 1)

    def test_two_stray_frames_close_together_are_not_a_gesture(self):
        d = Driver().ready()
        d.run(0.1, near=True); d.run(0.3, near=False); d.run(0.1, near=True)   # 2 near frames, not consecutive, <0.7 s apart
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)
        self.assertEqual(d.m.discarded.get("too_brief"), 1)

    def test_flicker_does_not_double_count(self):
        d = Driver().ready()
        d.run(0.5, near=True); d.run(0.2, near=False); d.run(0.5, near=True)   # 0.2 s gap < end_gap 0.7 s
        d.away(1.0)
        self.assertEqual(d.m.gestures, 1)

    def test_two_separate_gestures_are_two(self):
        d = Driver().ready()
        d.gesture(1.0); d.gesture(1.0)
        self.assertEqual(d.m.gestures, 2)

    def test_too_fast_uses_start_to_start(self):
        d = Driver(min_gap_s=15).ready()
        d.gesture(1.0)              # start ~1 s
        d.away(3.0)
        d.gesture(1.0)              # ~6 s after the first start
        self.assertEqual((d.m.gestures, d.m.too_fast), (2, 1))
        d.away(20.0)
        d.gesture(1.0)
        self.assertEqual((d.m.gestures, d.m.too_fast), (3, 1))

    def test_resting_chin_is_discarded(self):
        d = Driver().ready()
        d.gesture(8.0)
        self.assertEqual(d.m.gestures, 0)
        self.assertEqual(d.m.discarded.get("too_long"), 1)

    def test_cup_left_at_face_is_not_counted_and_not_recounted(self):
        d = Driver().ready()
        d.run(30.0, near=True, drink=True)          # cup stays at the mouth
        self.assertEqual(d.m.sips, 0)
        d.away(1.0)
        self.assertEqual(d.m.sips, 0)
        self.assertEqual(d.m.discarded.get("too_long"), 1)   # logged once, not every frame

    def test_cup_already_at_face_when_session_starts_is_ignored(self):
        d = Driver()
        d.run(10.0, near=True, drink=True)
        d.away(1.0)
        self.assertEqual((d.m.sips, d.m.gestures), (0, 0))
        d.gesture(1.0, drink=True)                   # a real sip afterwards counts
        self.assertEqual(d.m.sips, 1)

    def test_tracking_loss_mid_gesture_is_discarded(self):
        d = Driver().ready()
        d.run(1.0, near=True)
        d.run(2.0, quality=NO_PERSON)                # longer than loss_grace_s
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)
        self.assertEqual(d.m.discarded.get("tracking_lost"), 1)
        self.assertEqual(d.m.tracking_loss_events, 1)

    def test_short_tracking_blip_inside_gesture_keeps_it(self):
        d = Driver().ready()
        d.run(1.0, near=True); d.run(0.2, quality=LOW_CONFIDENCE); d.run(0.5, near=True)
        d.away(1.0)
        self.assertEqual(d.m.gestures, 1)

    def test_recovery_after_loss_needs_away_time(self):
        d = Driver().ready()
        d.run(2.0, quality=NO_PERSON)
        d.run(3.0, near=True)                        # comes back already at the mouth
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)

    def test_camera_stall_discards_open_gesture(self):
        d = Driver().ready()
        d.run(1.0, near=True)
        d.t += 5.0                                   # no frames for 5 s
        d.run(1.0, near=True)
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)
        self.assertEqual(d.m.camera_gap_events, 1)

    def test_tick_detects_disconnected_camera_without_frames(self):
        d = Driver().ready()
        d.run(1.0, near=True)
        d.m.tick(d.t + 3.0)
        self.assertEqual(d.m.quality, CAMERA_LOST)
        self.assertEqual(d.m.gestures, 0)
        self.assertEqual(d.m.pacing(d.t + 3.0)["state"], "unavailable")

    def test_clock_going_backwards_is_a_gap(self):
        d = Driver().ready()
        d.run(1.0, near=True)
        d.t -= 50
        d.run(1.0, near=True)
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)

    def test_multiple_people_discards_and_blocks(self):
        d = Driver().ready()
        d.run(1.0, near=True)
        d.run(0.1, quality=MULTI_PERSON)
        self.assertEqual(d.m.discarded.get("multiple_people"), 1)
        d.run(3.0, quality=MULTI_PERSON, near=True)
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)

    def test_utensil_mode(self):
        d = Driver(require_utensil=True).ready()
        d.gesture(1.0)
        self.assertEqual(d.m.gestures, 0)
        d.gesture(1.0, utensil=True)
        self.assertEqual(d.m.gestures, 1)

    def test_sip_reminder_and_off_switch(self):
        d = Driver(sip_after_bites=3, min_gap_s=0).ready()
        for _ in range(3):
            d.gesture(1.0)
        self.assertTrue(d.m.pacing(d.t)["sip_reminder_due"])
        d2 = Driver(sip_after_bites=0, min_gap_s=0).ready()
        for _ in range(5):
            d2.gesture(1.0)
        self.assertFalse(d2.m.pacing(d2.t)["sip_reminder_due"])

    def test_no_countdown_while_tracking_unavailable(self):
        d = Driver().ready()
        d.gesture(1.0)
        d.run(0.3, quality=NO_PERSON)
        self.assertEqual(d.m.pacing(d.t)["state"], "unavailable")

    def test_pause_discards_and_resume_is_unarmed(self):
        d = Driver().ready()
        d.run(1.0, near=True)
        d.m.pause(d.t)
        d.run(2.0, near=True)                        # ignored while paused
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)
        d.m.resume(d.t)
        d.run(1.0, near=True)                        # at mouth right at resume -> not armed
        d.away(1.0)
        self.assertEqual(d.m.gestures, 0)
        d.gesture(1.0)
        self.assertEqual(d.m.gestures, 1)

    def test_new_meal_is_clean_and_independent(self):
        a = Driver().ready(); a.gesture(1.0)
        b = Driver().ready()
        self.assertEqual((a.m.gestures, b.m.gestures), (1, 0))
        self.assertEqual(b.m.events, [])

    def test_low_frame_rate_still_counts_a_real_gesture(self):
        d = Driver(fps=4).ready()
        d.gesture(1.5)                                # 6 near frames at 4 fps
        self.assertEqual(d.m.gestures, 1)

    def test_summary_separates_discarded(self):
        d = Driver().ready()
        d.gesture(1.0)
        d.run(0.1, near=True); d.away(1.0)
        s = d.m.summary()
        self.assertEqual(s["estimated_hand_to_mouth_gestures"], 1)
        self.assertEqual(s["discarded_or_uncertain_events"], {"too_brief": 1})
        self.assertIn("Not a measure of swallowing", s["note"])


class TestNoReminderWithoutPlan(unittest.TestCase):
    """No confirmed care plan -> no interval reminder and no drink reminder, however fast the gestures come."""

    def test_defaults_are_off(self):
        c = PacingConfig()
        self.assertIsNone(c.min_gap_s)
        self.assertEqual(c.sip_after_bites, 0)

    def test_rapid_gestures_raise_nothing_by_default(self):
        d = Driver().ready()
        for _ in range(8):
            d.gesture(1.0)
        self.assertEqual(d.m.gestures, 8)
        self.assertEqual(d.m.too_fast, 0)
        self.assertEqual(d.m.reminder_why(d.t), "")
        self.assertEqual(d.m.summary()["configured_reminder_events"], 0)
        self.assertFalse(d.m.pacing(d.t)["sip_reminder_due"])

    def test_session_without_plan_has_no_reminders(self):
        import bite_test
        s = bite_test.Session("Hand")
        self.assertIsNone(s.cfg.min_gap_s)
        self.assertEqual(s.cfg.sip_after_bites, 0)


class TestReminderStaysUp(unittest.TestCase):
    def test_short_gap_reminder_stays_up_longer_than_a_plain_gesture(self):
        from safeplate.pacing import INTERVAL_REMINDER, OBSERVING, SHOW_RECORDED_S, SHOW_REMINDER_S
        self.assertGreater(SHOW_REMINDER_S, SHOW_RECORDED_S)
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        d.away(SHOW_RECORDED_S + 1.0)                 # a plain gesture banner would be gone by now
        self.assertEqual(d.m.observation_state(d.t), INTERVAL_REMINDER)
        d.away(SHOW_REMINDER_S)
        self.assertEqual(d.m.observation_state(d.t), OBSERVING)

    def test_reminder_stays_up_while_the_next_gesture_starts(self):
        from safeplate.pacing import INTERVAL_REMINDER
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        d.run(0.6, near=True)                          # next gesture in progress, still inside the reminder window
        self.assertEqual(d.m.observation_state(d.t), INTERVAL_REMINDER)

    def test_tracking_loss_and_pause_still_beat_a_reminder(self):
        from safeplate.pacing import PAUSED, TRACKING_UNCERTAIN
        d = Driver(min_gap_s=15, sip_after_bites=0).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        d.run(0.3, quality=NO_PERSON)
        self.assertEqual(d.m.observation_state(d.t), TRACKING_UNCERTAIN)
        d.away(1.0)
        d.m.pause(d.t)
        self.assertEqual(d.m.observation_state(d.t), PAUSED)


if __name__ == "__main__":
    unittest.main()


from safeplate.pacing import (GESTURE_IN_PROGRESS, GESTURE_RECORDED, IDLE, INTERVAL_REMINDER, OBSERVING, PAUSED,
                              TRACKING_UNCERTAIN)


class TestStatesAndTimeline(unittest.TestCase):
    def kinds(self, d):
        return [e["kind"] for e in d.m.timeline]

    def test_states_walk(self):
        d = Driver()
        self.assertEqual(d.m.observation_state(d.t), IDLE)
        d.away(1.0)
        self.assertEqual(d.m.observation_state(d.t), OBSERVING)
        d.run(0.6, near=True)
        self.assertEqual(d.m.observation_state(d.t), GESTURE_IN_PROGRESS)
        d.away(1.0)
        self.assertEqual(d.m.observation_state(d.t), GESTURE_RECORDED)
        d.away(6.0)
        self.assertEqual(d.m.observation_state(d.t), OBSERVING)
        d.run(0.3, quality=NO_PERSON)
        self.assertEqual(d.m.observation_state(d.t), TRACKING_UNCERTAIN)
        d.m.pause(d.t)
        self.assertEqual(d.m.observation_state(d.t), PAUSED)

    def test_interval_reminder_state_when_below_configured_gap(self):
        d = Driver(min_gap_s=15).ready()
        d.gesture(1.0); d.away(1.0); d.gesture(1.0)
        self.assertEqual(d.m.observation_state(d.t), INTERVAL_REMINDER)
        self.assertIn("short_interval", self.kinds(d))

    def test_timeline_has_loss_recovery_pause_resume_with_engine_timestamps(self):
        d = Driver().ready()
        d.gesture(1.0)
        t_loss = d.t
        d.run(1.0, quality=NO_PERSON)
        d.away(1.0)
        d.m.pause(d.t); d.m.resume(d.t)
        ks = self.kinds(d)
        for k in ("gesture", "lost", "recovered", "pause", "resume"):
            self.assertIn(k, ks)
        lost = next(e for e in d.m.timeline if e["kind"] == "lost")
        self.assertAlmostEqual(lost["t"], t_loss, places=1)

    def test_configured_reminder_is_logged_once_per_threshold(self):
        d = Driver(sip_after_bites=3, min_gap_s=0).ready()
        for _ in range(3):
            d.gesture(1.0)
        self.assertEqual(self.kinds(d).count("reminder"), 1)
        self.assertEqual(d.m.reminder_events, 1)

    def test_no_reminder_when_not_configured(self):
        d = Driver(sip_after_bites=0, min_gap_s=0).ready()
        for _ in range(5):
            d.gesture(1.0)
        self.assertEqual(d.m.reminder_events, 0)

    def test_timeline_is_bounded(self):
        d = Driver(fps=10, min_gap_s=0, sip_after_bites=0).ready()
        for _ in range(400):
            d.gesture(0.5)
        self.assertLessEqual(len(d.m.timeline), 300)

    def test_summary_fields(self):
        d = Driver().ready()
        d.gesture(1.0); d.run(0.1, near=True); d.away(1.0)
        s = d.m.summary()
        self.assertGreater(s["observation_duration_s"], 0)
        self.assertEqual(s["discarded_total"], 1)
        self.assertIn("configured_reminder_events", s)
