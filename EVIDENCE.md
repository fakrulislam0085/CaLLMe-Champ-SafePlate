# SafePlate evidence (what is measured, what is not)

Every number below traces to a file in `evidence/` or to a command you can re-run. Nothing here is a clinical result.
Written 5 Dec 2026 by Uluhan on a MacBook (Apple M1, 8 GB, Python 3.13, Gradio 6.33). **That Mac has no Ollama / LM Studio, so the real VLM was NOT run by me.** Real YOLO11n-pose / YOLO11n inference WAS run here (benchmark and smoke test, still photos only; no recorded meal). Teammates' numbers are labelled as quoted.

## Claims

| Claim | Evidence | Conditions | Limitations |
|---|---|---|---|
| The plate check never crashes and never guesses on a model problem (server down, timeout, HTTP error, broken / empty / cut-off / oversized JSON, wrong types, missing photo) | `python plate.py --selftest` → 71 checks pass; `python bite_test.py --selftest` → 140 tests pass (incl. state cards, escaping of model text) | Mocked servers and fake responses, on my Mac | Not run against a real VLM by me. A real model can still be wrong about what it sees |
| No food is ever shown as "OK / safe": best case is "Observation available - review required"; liquid, firm, unknown, unsure, or invented textures need review | `safeplate/tests/test_render.py`, `plate.py --selftest` | Rule logic | Texture comes from a photo; the VLM can call a hard food "soft" and it would only get "No care-plan flag found". That error is **not measured** |
| The care-plan sentence is built by code; no language model is called by default (1 model call per plate instead of up to 2) | `test_sentence_is_deterministic_and_makes_no_model_call`; `plate.explain` code (LLM only with `SAFEPLATE_LLM_SENTENCE=1`) | By construction | Token count of the removed Qwen call was not measured |
| No language model runs in the camera loop | Code: `bite_test.process` calls only `Perception.observe` and `Meal.update` | By construction | A reading of the code, not a runtime measurement |
| Live logic fixes: noisy single frame, tracking loss, camera gap, several people, cup left at the face, resume/recovery no longer produce false counts | `evidence/gesture_sim.json` / `.csv`; re-run `python -m safeplate.eval.gesture_sim` | **Scripted simulation** of the decision logic, 16 scenarios, old `Meal` (commit 79c95ef) vs new. Old 10/16 correct, new 15/16. Gesture-level precision 0.68 → 1.00, recall 1.00 → 0.92 | Scenarios written by the people who wrote the fix. Says nothing about detector accuracy on real meals. The one new miss is deliberate: a real bite caught in a single frame is now discarded (see "Trade-off") |
| Plate photo of 896 px reads all foods; 448 px is faster but misses foods, so 896 px is kept | `evidence/measure_plate_lmstudio_896px_133257.json`, `..._448px_133319.json` (Arif) | Arif's Intel Core Ultra 7, 16 GB, iGPU, LM Studio `qwen3-vl-4b-instruct`, 3 photos × 3 runs, **contended** (another app running) | Small sample; 896 px: 3.43 s median / 4.64 s p90; 448 px: 2.22 s / 3.06 s; tokens in 783 vs 335 |
| Gemma 3 4B plate read takes ~53–64 s on a CPU-only Snapdragon X laptop | `README.md` (Ayşe, self-reported) | Ayşe's Zenbook A14, plugged in | Not reproduced by us; different model and laptop from the row above, so **not a like-for-like speed comparison** |
| Live loop ~14–16 FPS (**historical configuration C**: pose every frame, detector 1 frame in 3, 320 px; not the current default); battery drops YOLO from 14.2 to 4.6 FPS | `README.md` (Ayşe, self-reported) | Still test image, not a recorded meal | No per-frame p50/p95 on a real meal; effect of 4.6 FPS on counts not measured on real video (only simulated at 4 FPS) |
| Our code makes no outside connection in the logged runs | `evidence/offline_check_*.json` (Arif: 0 attempts; app 6 local connections) and `offline_check_app_uluhan_m1_launch_only.json` (mine: UI served, 0 attempts, **no model inference**) | `offline_guard.py` watches Python-level sockets only | Not a Wi-Fi-off run; native code and the browser are not watched. Say "no outside connection attempts in our logged runs", not "verified offline" |
| Live pipeline cost, configurations A to D (A, B, C historical; **D = current default**: pose 320 px, detector 640 px every 2nd frame) | `evidence/bench_pipeline_arm64_darwin.json` (A–C), `bench_pipeline_D_arm64_darwin.json`, `bench_pipeline_C_rerun_arm64_darwin.json`, `python bench_pipeline.py` | MEASURED, Apple M1 CPU, 10 fps emulated camera, 20 s per config, still photo. D: 51.3 ms p50 / 66.3 ms p95, 24 FPS capacity, 2.5 % dropped, 421 MB peak RSS (unstable p50; see `EVAL.md` §3). C (historical): 25.9 / 47.4 ms, 152 MB (re-run today: 25.9 / 47.9 ms, 352 MB, so the 152 MB did not reproduce); A: 76.6 / 84.6 ms, 430 MB | Compute only; accuracy effect of 320 px on real gestures not measured; peak RSS sampled every 50 ms |
| Activity-aware reminders vs a fixed 15 s timer | `evidence/timer_vs_rhythm_sim.json`, `EVAL.md` §2 | SIMULATION, 5 staged sessions: 7.4 vs 50.8 prompts per session; 0.2 vs 45.4 with no gesture nearby; 0 vs 1.2 during lost tracking | Timer is a simple baseline; depends on detector really seeing gestures |
| Gesture logic on a staged protocol (20 hand, 10 cup, 10 decoys, 5 interruptions × 5 seeds) | `evidence/gesture_eval_sim.json`, `EVAL.md` §1 | SIMULATION through the real engine: 100/100 hand, 50/50 cup, 0/50 decoys, 0/25 counted in interruptions | Perfect only on our own noise model. Camera validation PENDING |
| Code around the plate model costs ~0.13 s of a ~3.4 s check; request ~60 KB at 896 px | `evidence/plate_overhead.json` | MEASURED here with an instant stub; model time QUOTED from Arif | Synthetic image; real photos give larger requests |
| Offline smoke test passes with outbound traffic blocked | `evidence/offline_smoke_os_sandbox.json`, `offline_check_offline_smoke.json` | MEASURED: real pose + detector inference, rhythm render, plate against a local stub; Python guard (0 outside attempts) and macOS `sandbox-exec` outbound block (control to 1.1.1.1 refused) | Not Wi-Fi off; real VLM not part of it |
| Care-plan import: nothing is inferred; draft never active; confirmed plan drives plate review and the Live Rhythm interval | `safeplate/tests/test_careplan.py` (27 tests; the interval parser has regression tests for negative, conditional, chewing, maximum and ambiguous wording; complete, missing, conflicting, negation/exceptions, IDDSI verbatim, malformed model JSON, unreadable image, VLM down, draft inert, plate review, no-number = no interval reminders, interval reaches Live Rhythm, replace/clear, injected text inert) | Deterministic tests; model replies are SIMULATED by a local stub | Not a test of any real model |
| Text extraction matches hand-made truth on the fictional document | `evidence/careplan_extraction.json` (`python -m safeplate.eval.careplan_eval`) | MEASURED, deterministic parser, no model: texture, liquid, interval exact; avoid 4/4, pacing 2/2, supervision 2/2; conditional kept whole; no IDDSI invented; 1.4 ms | The fixture was written alongside the parser, so this shows the parser works on its target format, **not** that it generalises to real clinic letters |
| Image extraction with a real local VLM | same file, `image_path` | **NOT RUN**: no Ollama / LM Studio on this Mac. Latency, tokens and correctness for the image path are therefore **unknown** | Run `python -m safeplate.eval.careplan_eval` on a laptop with the VLM loaded; it records seconds, tokens and the same scores |
| Missing model files / servers give a status card, not a crash; weights are never downloaded | Clicked "Start meal" with no `yolo11n-pose.pt` → "Tracking unavailable: Missing model file…" (manual, Gradio 6.33 on my Mac) | One manual check | — |

## Not measured (do not claim)
- Bite / sip counting accuracy on real eating video (no annotated recordings exist). Only simulated logic.
- Pose behaviour on real eating video (only still photos were run). Latency / FPS / RAM of the **integrated Gradio app** (the benchmark times the pipeline, not the UI).
- GPU memory; any accelerator (everything measured here is CPU).
- A Wi-Fi-off run of the full app with a real VLM.
- Anything about people with swallowing difficulties: no user testing, no clinician review. Avoid lists and timings come only from a confirmed care plan (or the fictional demo plan).
- Whether the VLM's texture word is right.

## Care-plan import: limits (do not claim more)
- It copies and checks wording; it does **not** verify that a plan is correct, current or clinically appropriate, and it gives no advice. The person or carer confirms every entry.
- The vision model may misread a photo. Mitigations that exist: quoted text must appear in the model's own transcription, the original wording is shown beside every item, and nothing is active before confirmation. Misreads that look plausible can still pass a careless review.
- Plate comparison only matches words in the plan's avoid list with the model's food names (and a pure property word such as "hard"). A food described under a different name, or a hidden ingredient, is not caught. Texture, liquid thickness and IDDSI level are **never** judged from a photo.
- Only a minimum time between bites/mouthfuls/gestures with explicit units becomes a number. Rates ("3 per minute"), ranges, maxima, times between sips, and negative ("Do not wait 20 seconds"), conditional ("only if instructed"), chewing-duration ("chew each bite for 20 seconds") or approximate wording are kept verbatim as text for the caregiver and never become an interval (regression tests in `test_careplan.py`).
- Live loop is unchanged: no extra model call. Qualitative pacing and supervision text is displayed, not enforced.
- Privacy: plans live in the browser session's memory only; no file or log is written by this code; uploaded photos sit in the app's private Gradio temp folder until the cache cleanup (≤ 15 min) or restart. **Clear everything** removes the draft, the active plan, the typed text and the photo from the page, but does not shred the temp file immediately.

## Trade-off we chose (live counting)
A gesture needs **2 near-mouth frames**. This removes one-frame noise (6 false counts in the simulation) but a real bite seen in only one frame
(e.g. very fast, at ~4 FPS) is discarded, so counts can be **too low**. Discarded events are listed in the meal summary instead of vanishing.

## Why local matters (argument, not measurement)
Meal video of a vulnerable person is sensitive; a pacing reminder is only useful before the next bite; a 20–40 min meal three times a day is a lot to
stream; and the core features must not stop when Wi-Fi does. The expensive semantic step (VLM) runs once per plate; the continuous part is a small pose model plus plain rules.

## Against realistic alternatives (what we can and cannot say)
| Alternative | What SafePlate may add | Not shown |
|---|---|---|
| Printed rules sheet | Reminders during the meal, in the person's own language, spoken | That people follow reminders better |
| A kitchen timer | Starts from the person's own movement, not a fixed interval | That it is more accurate or preferred |
| A carer at the table | Support when no carer is there | It does not replace a carer or clinician |

## Rubric coverage (my conservative estimate, not the organisers' score)
| Criterion | Max | Evidence available | Remaining gaps | Estimate |
|---|---:|---|---|---:|
| Efficiency | 30 | VLM seconds + tokens at 2 resolutions with the quality trade-off (Arif); one LM call removed; measured A/B/C pipeline on one device (p50/p95, RAM, CPU, drops); fixed-timer comparison | Pipeline accuracy effect not measured; no integrated-app UI timing; Gemma vs Qwen3-VL not like-for-like | 20–24 |
| Technical quality | 20 | Failure handling, 211 checks (140 + 71), deterministic rules, staged-protocol evaluation, real pose inference run, offline smoke test | Detector accuracy on real meals; no annotated clips | 13–16 |
| Presentation | 20 | Redesigned large-type, high-contrast UI; Live Rhythm view; 10-step demo; JURY.md | Live demo not yet rehearsed end to end on the demo laptop | 13–17 |
| Novelty and impact | 20 | Real need; during-meal support vs printed sheet | No user test; no measured comparison with alternatives | 11–15 |
| **Base total** | **90** | | | **≈ 57–72** (an estimate, not an achieved score) |
| Genuine VLM bonus | ? | A real VLM (Gemma 3 4B or Qwen3-VL 4B) reads the plate, once per meal | Bonus amount unconfirmed | — |
