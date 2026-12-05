"""SafePlate pacing state machine (no camera, no models, no wall clock).

It consumes one Obs per processed frame and produces ESTIMATED hand-to-mouth / cup-to-mouth gestures.
A gesture is not a swallow and not proof that food was eaten.

Safeguards (each one has a test in tests/test_pacing.py):
  * a gesture needs `min_frames` near-mouth frames: one noisy frame is recorded as discarded, not counted
  * tracking loss / several people / camera gap while a gesture is open: it is discarded, never completed
  * a gesture longer than max_gesture_s (resting chin, cup left at the face) is discarded and not re-counted
  * after reset, resume, or tracking recovery the machine is "unarmed": something already at the mouth is
    ignored until the hand/cup has been seen away from the mouth for arm_away_s
  * flicker shorter than end_gap_s does not split one gesture into two
  * time comes from the caller (use time.monotonic()); a clock that goes backwards counts as a camera gap
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

# tracking quality of one frame
OK, NO_PERSON, MULTI_PERSON, LOW_CONFIDENCE, CAMERA_LOST = (
    "ok", "no_person", "multiple_people", "low_confidence", "camera_lost")
QUALITY_TEXT = {
    NO_PERSON: "No person in view",
    MULTI_PERSON: "Several people in view - tracking paused",
    LOW_CONFIDENCE: "Face or shoulders not clearly visible",
    CAMERA_LOST: "Camera not delivering frames",
}


# observation states shown to the user (derived from the engine, never a second state machine)
IDLE, OBSERVING, GESTURE_IN_PROGRESS, GESTURE_RECORDED, INTERVAL_REMINDER, TRACKING_UNCERTAIN, PAUSED = (
    "IDLE", "OBSERVING", "GESTURE_IN_PROGRESS", "GESTURE_RECORDED", "INTERVAL_REMINDER", "TRACKING_UNCERTAIN", "PAUSED")
SHOW_RECORDED_S = 4.0       # how long GESTURE_RECORDED stays on screen
SHOW_REMINDER_S = 10.0      # how long a care-plan reminder stays on screen (a new reminder restarts it)
TIMELINE_MAX = 300          # rolling buffer: old events fall off


@dataclass
class Obs:
    t: float                    # monotonic seconds
    quality: str = OK
    near: bool = False          # a wrist (or a cup) is at the mouth
    drink: bool = False         # a cup/bottle is at the mouth or the wrist
    utensil: bool = False       # a spoon/fork is at the mouth or the wrist


@dataclass
class PacingConfig:
    end_gap_s: float = 0.7          # hand must be away this long before a gesture ends (bridges flicker)
    min_frames: int = 2             # near-mouth frames needed to count a gesture
    max_gesture_s: float = 4.0      # hand-to-mouth longer than this is not a bite (resting chin)
    max_drink_s: float = 6.0        # cup-to-mouth longer than this is a cup resting at the face
    stale_gap_s: float = 1.0        # no frame for this long = camera interruption
    loss_grace_s: float = 1.5       # tracking may drop this long inside a gesture (hand or bottle hides the face); 0.5 dropped real sips
    arm_away_s: float = 0.5         # away-time needed before gestures are counted again
    min_gap_s: float | None = None  # care plan: suggested time between two bites (start to start). None = no interval configured (default: nothing is flagged)
    sip_after_bites: int = 0        # care plan: 0 = no drink reminder (default: none without a confirmed care plan)
    require_utensil: bool = False


@dataclass
class _Open:
    start: float
    last_near: float
    frames: int = 0
    run: int = 0               # current run of consecutive near frames
    max_run: int = 0
    drink_frames: int = 0
    utensil_frames: int = 0
    discarded: str = ""            # reason once it can no longer count


MAX_LOG = 500


class Meal:
    """One meal / one session. Create a new instance for every meal (that is what reset means)."""

    def __init__(self, cfg: PacingConfig | None = None):
        self.cfg = cfg or PacingConfig()
        self.gestures = 0          # estimated hand-to-mouth gestures (counted)
        self.sips = 0              # estimated cup-to-mouth gestures (counted)
        self.too_fast = 0
        self.bites_since_sip = 0
        self.last_gesture_start: float | None = None
        self.events: list[dict] = []         # counted and discarded, in order
        self.discarded: dict[str, int] = {}
        self.tracking_loss_events = 0
        self.camera_gap_events = 0
        self.valid_s = 0.0
        self.invalid_s = 0.0
        self.intervals: list[float] = []     # start-to-start gaps between counted gestures
        self.paused = False
        self.quality = OK
        self.message = "Waiting for the camera"
        self.timeline: deque = deque(maxlen=TIMELINE_MAX)   # {"t","kind","label"} with observation-engine timestamps
        self.reminder_events = 0
        self._loss_open = False
        self._recorded_until = -1e9
        self._recorded_close = False
        self._recorded_why = ""        # why the reminder banner is up: "close" (gap below plan), "drink", "both", or ""
        self._first_t: float | None = None
        self._ev: _Open | None = None
        self._armed = False
        self._away_since: float | None = None
        self._invalid_since: float | None = None
        self._last_t: float | None = None
        self._started_at: float | None = None

    def _tl(self, t: float, kind: str, label: str):
        self.timeline.append({"t": round(t, 3), "kind": kind, "label": label})

    # ---- control ----
    def pause(self, now: float):
        self._drop_open("paused", now)
        self.paused = True
        self._tl(now, "pause", "Session paused")
        self.message = "Paused"

    def resume(self, now: float):
        self.paused = False
        self._tl(now, "resume", "Session resumed")
        self._armed, self._away_since, self._last_t, self._invalid_since = False, None, None, None
        self.message = "Resumed - waiting for a clear view"

    # ---- input ----
    def update(self, o: Obs):
        if self.paused:
            return
        now = o.t
        if self._started_at is None:
            self._started_at = now
        self._first_t = self._first_t if self._first_t is not None else now
        if self._last_t is not None:
            dt = now - self._last_t
            if dt < 0:                                   # clock went backwards: do not trust anything open
                self._interrupt("camera_gap", self._last_t)
                self.camera_gap_events += 1
                dt = 0.0
            elif dt > self.cfg.stale_gap_s:
                self._interrupt("camera_gap", self._last_t)
                self.camera_gap_events += 1
                self.invalid_s += dt
                dt = 0.0
            if self.quality == OK and o.quality == OK:
                self.valid_s += dt
            else:
                self.invalid_s += dt
        self._last_t = now
        self.quality = o.quality
        if o.quality != OK:
            self._invalid(o)
            return
        self._invalid_since = None
        if self._loss_open:
            self._loss_open = False
            self._tl(now, "recovered", "Tracking recovered")
        if o.near:
            self._on_near(o)
        else:
            self._on_away(o)

    def tick(self, now: float):
        """Call periodically even when no frames arrive (UI timer). Detects a stalled or disconnected camera."""
        if self.paused or self._last_t is None:
            return
        if now - self._last_t > self.cfg.stale_gap_s and self.quality != CAMERA_LOST:
            self._interrupt("camera_gap", self._last_t)
            self.camera_gap_events += 1
            self.tracking_loss_events += 1
            self.quality = CAMERA_LOST
            self._loss_open = True
            self._tl(now, "lost", "Tracking interrupted: " + QUALITY_TEXT[CAMERA_LOST])
            self.message = QUALITY_TEXT[CAMERA_LOST]

    # ---- internals ----
    def _invalid(self, o: Obs):
        if self._invalid_since is None:
            self._invalid_since = o.t
            self.tracking_loss_events += 1
            self._loss_open = True
            self._tl(o.t, "lost", "Tracking interrupted: " + QUALITY_TEXT.get(o.quality, "unavailable"))
        self._armed, self._away_since = False, None
        self.message = QUALITY_TEXT.get(o.quality, "Tracking unavailable")
        if self._ev is not None:
            self._ev.run = 0
            if o.quality == MULTI_PERSON or o.t - self._invalid_since >= self.cfg.loss_grace_s:
                self._drop_open("multiple_people" if o.quality == MULTI_PERSON else "tracking_lost", o.t)

    def _on_near(self, o: Obs):
        if not self._armed:                              # already at the mouth when we started looking
            self._away_since = None
            self.message = "Hand or cup already at the mouth - waiting for it to move away"
            return
        if self._ev is None:
            self._ev = _Open(start=o.t, last_near=o.t)
            self.message = "Possible gesture in progress"
        ev = self._ev
        ev.last_near = o.t
        ev.frames += 1
        ev.run += 1
        ev.max_run = max(ev.max_run, ev.run)
        ev.drink_frames += o.drink
        ev.utensil_frames += o.utensil
        limit = self.cfg.max_drink_s if ev.drink_frames else self.cfg.max_gesture_s
        if not ev.discarded and o.t - ev.start > limit:
            ev.discarded = "too_long"
            self._log(ev, False, "too_long")

    def _on_away(self, o: Obs):
        ev = self._ev
        if ev is not None:
            ev.run = 0                                   # a far frame breaks the consecutive run
            if o.t - ev.last_near < self.cfg.end_gap_s:
                return                                   # flicker: the gesture is still open
            self._ev = None
            if not ev.discarded:
                self._finish(ev, o.t)
            self._away_since = o.t
            return
        if self._away_since is None:
            self._away_since = o.t
        if not self._armed and o.t - self._away_since >= self.cfg.arm_away_s:
            self._armed = True
            self.message = "Ready"

    def _finish(self, ev: _Open, now: float):
        c = self.cfg
        if ev.max_run < c.min_frames:                    # needs consecutive frames: two stray frames do not add up
            self._log(ev, False, "too_brief")
            self.message = "Brief movement ignored"
            return
        kind = "drink" if ev.drink_frames >= 1 else "gesture"
        if kind == "gesture" and c.require_utensil and not ev.utensil_frames:
            self._log(ev, False, "no_utensil")
            self.message = "Hand at face without a spoon or fork - not counted"
            return
        if kind == "drink":
            self.sips += 1
            self.bites_since_sip = 0
            self._tl(ev.start, "cup", "Estimated cup-to-mouth gesture")
            self._recorded_until, self._recorded_close = now + SHOW_RECORDED_S, False
            self._recorded_why = ""
            self.message = "Estimated cup-to-mouth gesture"
        else:
            close = False
            if self.last_gesture_start is not None:
                gap = ev.start - self.last_gesture_start
                self.intervals.append(round(gap, 2))
                if c.min_gap_s is not None and gap < c.min_gap_s:
                    self.too_fast += 1
                    close = True
            self.gestures += 1
            self.bites_since_sip += 1
            self.last_gesture_start = ev.start
            self._tl(ev.start, "gesture", "Estimated hand-to-mouth gesture")
            self._recorded_until, self._recorded_close = now + (SHOW_REMINDER_S if close else SHOW_RECORDED_S), close
            self._recorded_why = "close" if close else ""
            if close:
                self._tl(ev.start, "short_interval", "Observed interval below the configured care-plan setting")
            if c.sip_after_bites and self.bites_since_sip == c.sip_after_bites:
                self.reminder_events += 1
                self._recorded_until, self._recorded_close = now + SHOW_REMINDER_S, True
                self._recorded_why = "both" if close else "drink"
                self._tl(ev.start, "reminder", f"Configured reminder: drink after {c.sip_after_bites} gestures")
            self.message = ("Estimated hand-to-mouth gesture, closer than the plan's gap" if close
                            else "Estimated hand-to-mouth gesture")
        self._log(ev, True, kind)

    def _drop_open(self, reason: str, now: float):
        if self._ev is not None:
            if not self._ev.discarded:
                self._log(self._ev, False, reason)
            self._ev = None

    def _interrupt(self, reason: str, now: float):
        self._drop_open(reason, now)
        self._armed, self._away_since = False, None

    def _log(self, ev: _Open, counted: bool, why: str):
        if not counted:
            self.discarded[why] = self.discarded.get(why, 0) + 1
            self._tl(ev.last_near, "discarded", "Discarded as uncertain: " + why.replace("_", " "))
        if len(self.events) < MAX_LOG:
            self.events.append({"start": round(ev.start, 3), "duration": round(ev.last_near - ev.start, 3),
                                "frames": ev.frames, "counted": counted, "kind" if counted else "reason": why})

    # ---- output ----
    def invalid_for(self, now: float) -> float:
        """Seconds tracking has been continuously unavailable (0 when it is fine; inf once the camera itself stalled)."""
        if self.quality == OK:
            return 0.0
        return float("inf") if self._invalid_since is None else max(0.0, now - self._invalid_since)

    def observation_state(self, now: float, quality_grace_s: float = 0.0) -> str:
        """The user-facing state, derived from the engine. Order matters: uncertainty beats everything else.

        `quality_grace_s` is for DISPLAY only: a one-frame dropout (a hand crossing the face while eating) must not flip the
        banner to "tracking uncertain" and back. Counting never uses it: the engine still ignores every bad frame."""
        if self.paused:
            return PAUSED
        if self._last_t is None:
            return IDLE
        if self.quality != OK and self.invalid_for(now) >= quality_grace_s:
            return TRACKING_UNCERTAIN
        if now < self._recorded_until and self._recorded_close:
            return INTERVAL_REMINDER        # a care-plan reminder stays up even while the next gesture starts
        if self._ev is not None and not self._ev.discarded:
            return GESTURE_IN_PROGRESS
        if now < self._recorded_until:
            return INTERVAL_REMINDER if self._recorded_close else GESTURE_RECORDED
        return OBSERVING

    def reminder_why(self, now: float) -> str:
        """While the reminder state is up: "close", "drink" or "both" (else ""). Lets the banner say WHICH reminder."""
        return self._recorded_why if (now < self._recorded_until and self._recorded_close) else ""

    def recent_timeline(self, now: float, window_s: float = 120.0) -> list[dict]:
        return [e for e in self.timeline if now - e["t"] <= window_s]

    def pacing(self, now: float) -> dict:
        """Care-plan timing reminders. Shown only while tracking is valid; never invented while it is not."""
        c = self.cfg
        if self.paused:
            return {"state": "paused"}
        if self.quality != OK:
            return {"state": "unavailable", "reason": QUALITY_TEXT.get(self.quality, "Tracking unavailable")}
        wait = 0.0
        if self.last_gesture_start is not None and c.min_gap_s is not None:
            wait = max(0.0, c.min_gap_s - (now - self.last_gesture_start))
        sip_due = bool(c.sip_after_bites) and self.bites_since_sip >= c.sip_after_bites
        return {"state": "ok", "wait_s": wait, "sip_reminder_due": sip_due, "interval_configured": c.min_gap_s is not None}

    def summary(self) -> dict:
        iv_raw = list(self.intervals)
        iv = sorted(self.intervals)
        n = len(iv)
        median = (iv[n // 2] if n % 2 else (iv[n // 2 - 1] + iv[n // 2]) / 2) if n else None
        return {
            "estimated_hand_to_mouth_gestures": self.gestures,
            "estimated_cup_to_mouth_gestures": self.sips,
            "gestures_closer_than_plan_gap": self.too_fast,
            "plan_min_gap_s": self.cfg.min_gap_s,
            "median_gap_between_gestures_s": median,
            "discarded_or_uncertain_events": dict(self.discarded),
            "observation_duration_s": round((self._last_t - self._first_t), 1) if self._first_t is not None and self._last_t is not None else 0.0,
            "observed_intervals_s": list(iv_raw),
            "configured_reminder_events": self.reminder_events,
            "discarded_total": sum(self.discarded.values()),
            "tracking_loss_events": self.tracking_loss_events,
            "camera_gap_events": self.camera_gap_events,
            "seconds_tracking_valid": round(self.valid_s, 1),
            "seconds_tracking_unavailable": round(self.invalid_s, 1),
            "note": "Estimated from camera pose only. Not a measure of swallowing or of how much was eaten.",
        }
