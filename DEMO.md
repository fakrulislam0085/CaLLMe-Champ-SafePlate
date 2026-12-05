# SafePlate demo (60–90 s) and pre-presentation checklist

**Rule: say "live" only for what is running live. Say "recorded" for anything pre-recorded.** Never present a fixed result as live inference.

## Care-plan demo (one uninterrupted run, ~2 min; do this first, then continue with the script below)
Fictional document only: `safeplate/fixtures/careplan_fictional.png` (also printable; its text is `careplan.FICTIONAL_EXAMPLE`).
| # | Do | Say | If it fails |
|---|---|---|---|
| A | Show the printed/on-screen fictional care plan | "This is a made-up clinician document. No real patient data is used or stored." | — |
| B | Tab **Care plan** → upload the PNG (or webcam) → **Extract instructions** | "The local vision model reads it on this laptop. One call, no cloud." | VLM down → red card "The photo could not be read": paste the text or press **Insert a fictional example** → **Extract** (deterministic parser) |
| C | Read the yellow **Draft ready: not active yet** card and the table: each extracted line next to its original wording; point at the conditional "popcorn unless softened in milk" kept whole and at the warnings | "Nothing is active yet. The 20-second interval was computed by code from the words 'at least 20 seconds between bites', not by the model." | Edit any box; an interval without units is refused |
| D | Tick the box → **Confirm and use this care plan**; the top badge turns to **✔ Care plan active** | "Only a confirmed plan is ever used. Importing another plan will not replace this one until I confirm it." | — |
| E | Tab **1 · Before the meal** → plate photo → **Look at my plate** | "Results say *Matches a care-plan flag*, *Needs your review* or *No care-plan flag found*, with 'review required' on top. Never 'safe', and no other foods suggested. A photo cannot judge thickness or texture." | — |
| F | Tab **2 · During the meal** → **Start meal**: the caregiver card shows the pacing/supervision wording as written; the banner uses the 20 s interval | "Live Rhythm uses only the interval the plan states. A plan with no number gives observation only." | — |
| G | Do two gestures closer than 20 s apart, then **End meal and show summary** | "Estimates and what it discarded. It does not decide safety." | — |
Finish with **Clear everything** to show the reset.

## Script (live, on the demo laptop, ~90 s). Ten steps
| # | Do | Say | If it fails |
|---|---|---|---|
| 1 | Open the app (light theme, projector zoom). Point at the header and the "Please note" card | "Everything here runs on this laptop. It shows what a camera can observe; it does not decide what is safe." | App will not open → recorded clip |
| 2 | Tab **1 · Before the meal** → known-good plate photo → **Look at my plate** | "A small vision-language model reads the plate on this laptop; code checks the care plan." | Model server down → card **Model unavailable**: "it refuses to guess" |
| 3 | Point at the state card, the tags ("Needs your review", "Matches a care-plan flag") and the seconds + tokens line | "Nothing is called safe. The best answer is 'review required'." | — |
| 4 | Tab **2 · During the meal** → mode **Hands** → **Start meal** → allow camera | "Only a small pose model and plain rules run here. No language model in the camera loop." | Missing weights → "Tracking unavailable" card; fix before the pitch |
| 5 | Do 2 hand-to-mouth gestures: the state card shows **GESTURE RECORDED (estimated)**, counters move, the timeline gets a dot | "Estimated gestures, not swallows." | — |
| 6 | Do the second gesture sooner than the configured interval. **Needs a confirmed plan or the DEMO plan; with none, nothing is flagged** | "This gesture was closer than the care plan's configured interval: a triangle, and a neutral spoken line. The app gives no advice of its own." | No plan loaded → say so, press **Use the demo plan (fictional)** on the Care plan tab and repeat |
| 7 | One cup-to-mouth gesture (square on the timeline) | "Cups are a separate count." | — |
| 8 | Cover the camera or step away for 2 s | "Tracking interrupted: timer stops, nothing is invented, and a gesture cut by the loss is discarded." | — |
| 9 | Press **Pause / resume** once, then **Play SIMULATION replay** only if time allows | "That panel is a scripted simulation, labelled as such." | Skip it |
| 10 | **End meal and show summary** (tab 3) | "Estimates, intervals, and what it threw away as uncertain. It does not replace the care plan or a clinician." | — |

Use **Text size → Large / Extra large** (top of the page) if the room is far from the screen.

Evidence slide (all in `EVAL.md` / `EVIDENCE.md`, each labelled measured / quoted / simulation): live pipeline, current default (configuration D) 51.3 ms p50 / 66.3 ms p95 and 421 MB on an Apple M1 CPU vs 76.6 / 84.6 ms and 430 MB for the naive reference A (one machine, still photo, compute only; the old 25.9 ms / 152 MB figure is historical configuration C, not the default);
plate read 896 px vs 448 px (3.43 s vs 2.22 s, fewer foods at 448 px, Arif's laptop); fixed timer 50.8 prompts vs 7.4 on the same staged sessions (simulation); 140 + 71 checks passing;
offline smoke test with outbound traffic blocked at OS level. Do **not** present the staged gesture numbers as accuracy, and do not say SafePlate detects swallowing or that anything is safe.

## Backup
A screen recording of the full script on the demo laptop, saved before the pitch and labelled **"recorded"** on screen and aloud. Use it only if the live run fails.

## Checklist (tick on the demo laptop, ~10 min before)
- [ ] Right model loaded: Ollama `gemma3:4b` **or** LM Studio `qwen3-vl-4b-instruct`; `SAFEPLATE_VLM` and `SAFEPLATE_LM_URL` set for this laptop (Ayşe's: port 1235)
- [ ] Local server reachable (the plate card is the test); **warm-up**: run one plate photo before going on stage (first call loads the model)
- [ ] `yolo11n.pt` and `yolo11n-pose.pt` in `models/`; press **Start meal** once: no "Tracking unavailable"
- [ ] Camera permission allowed in the browser, correct camera selected, face and both shoulders in frame, one person in frame
- [ ] `python bite_test.py --selftest` and `python plate.py --selftest` pass
- [ ] Care plan: **Use the demo plan (fictional)** pressed (or a plan confirmed) before the meal if you want reminders; confirm the badge says DEMO. Do not change the plan during a meal: it is refused until the meal ends
- [ ] Browser tab: http://127.0.0.1:7860 only; page zoom / resolution readable on the projector; light theme
- [ ] Audio: volume up, "Speak reminders" on or off as intended
- [ ] Network state decided: Wi-Fi on or off, and say which. Do not claim "verified offline" unless Wi-Fi is off during the run
- [ ] Known-good plate photo ready; app freshly started (a new meal = a fresh session); no old tabs open
- [ ] Recorded backup open in another window
