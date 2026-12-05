# SafePlate: answers for the jury (short, honest)

**What it is.** A local aid that (1) reads a plate photo with a small vision-language model and checks the food names against the care plan the user imported and confirmed (a fictional demo plan is one click away), and (2) while eating, uses a small pose model and plain rules to
show estimated hand-to-mouth and cup-to-mouth gestures, with a live "Live Rhythm" view and an on-screen session summary. Reminders exist only if a confirmed plan sets a time between bites; with no plan nothing is flagged. It supports a person or carer. It does not detect swallowing, judge safety, or replace a clinician.

**Why local?** Meal video of a vulnerable person is sensitive; reminders must arrive before the next bite; a 30-minute meal several times a day is a lot to stream; and the core must keep working if Wi-Fi does not.
Evidence we have: the app's code made no outside connection attempts in our logged runs, and an offline smoke test (real pose/detector inference) passed with all outbound traffic blocked by the OS.
Evidence we do not have: a full run with the real VLM and Wi-Fi off.

**Why these models?** The expensive semantic step (what food is on the plate) runs once per meal on a 4B vision-language model (Gemma 3 4B or Qwen3-VL 4B, whichever is installed). The continuous part is YOLO11n-pose
(6 MB) plus YOLO11n for cups/spoons (current default: pose at 320 px, detector at 640 px on every 2nd frame). No language model sits in the camera loop. Pose gives wrist and nose positions, which is exactly what a gesture rule needs.

**What did optimisation save, and what did it cost?** Measured on an Apple M1 CPU (still photo, 10 fps emulated camera, compute only): the **current default, configuration D** (pose 320 px, detector 640 px every 2nd frame)
took 51.3 ms p50 / 66.3 ms p95 per frame with 24 FPS capacity and 421 MB peak RSS (an earlier, unsaved run in a shared process showed 21.9 / 64.4 ms and 204 MB: p50 is unstable because about half the frames carry the detector, and RSS depends on what else the process loaded; trust p95 and capacity more).
The naive reference A (640 px everywhere, detector every frame) took 76.6 ms p50 / 84.6 ms p95 and 430 MB at 14:05 on Python 3.13. **Configuration C** (detector 320 px every 3rd frame; 25.9 ms p50, historical) is **not** the current default. One measured machine, no accuracy measurement:
cost not measured on real video; small or fast gestures may be missed at 320 px, which would make counts too low. The plate image stays at 896 px: 448 px was 1.2 s faster
(2.22 vs 3.43 s, Arif's laptop) but found fewer foods. One model call per plate (the care-plan sentence is built by code).

**How accurate is gesture counting?** On real people: **unknown**; we have no annotated recordings. On a staged simulation of the decision logic, noise-injected, 5 seeds: hand 100/100, cup 50/50, 0 of 50 decoys counted, 0 gestures counted inside
25 interruptions. That tests the rules, not the camera. We say "estimated gestures" everywhere.

**Why not just a timer?** On the same staged sessions a fixed 15 s timer produced 50.8 prompts per session, 45 of them with no gesture nearby and 1.2 while the camera could not see; the activity-aware engine produced 7.4, each with a
stated cause, none while tracking was lost. A timer is also not a bad idea for some users; the point is that this one follows the person. (Simulation; the timer is a simple baseline.)

**What if the camera fails or the view is blocked?** The state banner says "Tracking uncertain" (or "unavailable"), the pacing timer stops, nothing is counted, a gesture cut by the loss is discarded and listed, and no reminder is spoken while it cannot see.
Multiple people in frame: it says so and does not guess whose hand it is.

**Would anyone adopt it?** Unknown, we did not test with users or clinicians. Plausible adopters are carers and speech-language therapists who already give pacing advice; the avoid list and the timing come only from a care plan the user confirmed; nothing is built in except a fictional demo plan.

**What it does not claim.** No swallowing detection (counts are estimated gestures, not verified swallows); no "safe" or "fine to eat" verdict anywhere (best case is "Observation available - review required"); no suggested alternative foods (it only repeats alternatives the care plan itself lists); no advice such as "slow down" or "drink water" of its own; no clinical validation; no claim that reminders improve safety; counts may be too low; the VLM can misjudge a texture and we have not measured how often.

**Numbers and where they come from:** `EVAL.md`, `EVIDENCE.md`, `evidence/`. Each is labelled MEASURED (this Mac), QUOTED (teammate's laptop) or SIMULATION. Anything not in those files, such as gesture accuracy on real video, is **unverified**.
