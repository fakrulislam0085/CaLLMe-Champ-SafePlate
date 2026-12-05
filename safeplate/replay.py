"""Deterministic SIMULATION replay for backup / testing. Never mixed into the live view.

Builds a Meal from a fixed scripted frame sequence on a synthetic clock. The UI shows it in its own panel
with a permanent "SIMULATION" banner. It exercises the real pacing engine, not a canned picture.
"""
from __future__ import annotations

from .pacing import NO_PERSON, OK, Meal, Obs, PacingConfig

# (seconds, state). Deterministic. states: away | near | cup | <tracking quality>
SCRIPT = [
    (2, "away"), (1.2, "near"), (6, "away"),            # gesture 1
    (1.2, "near"), (6, "away"),                         # gesture 2: only ~7 s after gesture 1 -> below the 15 s setting
    (1.5, "cup"), (4, "away"),                          # cup gesture
    (1.0, "near"), (2.5, NO_PERSON), (2, "away"),       # tracking lost mid-gesture -> discarded, interruption
    (0.1, "near"), (2, "away"),                         # one noisy frame -> discarded
    (1.2, "near"), (3, "away"),                         # gesture 3 after recovery
]


def simulated_meal(fps: int = 10, t0: float = 1000.0) -> tuple[Meal, float]:
    m = Meal(PacingConfig(min_gap_s=15, sip_after_bites=2))
    t, dt = t0, 1.0 / fps
    for secs, st in SCRIPT:
        for _ in range(max(1, round(secs * fps))):
            if st in ("away", "near", "cup"):
                m.update(Obs(t, OK, near=st != "away", drink=st == "cup"))
            else:
                m.update(Obs(t, st))
            t += dt
    m.update(Obs(t, OK))
    return m, t
