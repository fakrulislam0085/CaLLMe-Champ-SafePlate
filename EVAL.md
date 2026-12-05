# SafePlate evaluation (what each test is, and what it can and cannot show)

Run by Uluhan on an Apple M1 MacBook (8 GB), 5 Dec 2026. **SIMULATION** = the real decision code fed scripted/staged frames. **MEASURED** = a
real run on this Mac. **QUOTED** = a teammate's run on their hardware. A simulation never says anything about camera or detector accuracy.

## 1. Gesture counting: staged protocol (SIMULATION, real engine)
`python -m safeplate.eval.gesture_eval --simulate --seeds 5` → `evidence/gesture_eval_sim.json/.csv`
Protocol per seed: 20 hand-to-mouth, 10 cup-to-mouth, 10 decoys (brief touch, chin rest, forehead/hair), 5 tracking interruptions, random order, noise injected
(5 % frame flicker inside movements, spurious single near-mouth frames, jittered durations). One-to-one matching, tolerance 1.0 s.

| Class (5 seeds pooled) | TP | FP | FN | Precision | Recall | Mean abs timing error |
|---|---:|---:|---:|---:|---:|---:|
| Hand-to-mouth (100 annotated) | 100 | 0 | 0 | 1.00 | 1.00 | 0.01 s |
| Cup-to-mouth (50 annotated) | 50 | 0 | 0 | 1.00 | 1.00 | 0.014 s |
| Decoys counted as gestures | – | 0 / 50 | – | – | – | – |
| Gestures counted inside an interruption | – | 0 / 25 | – | – | – | – |

**Read this carefully.** These perfect numbers come from a staged input whose noise model *we* wrote. They show the state machine does what it was designed to
do (rejects one-frame noise, drops gestures cut by tracking loss, never double-counts). They are **not** a measure of how well pose keypoints track a real
person eating. Camera validation is **PENDING**: `gesture_eval.py --video clip.mp4 --truth clip.json` is ready and uses the same truth format, but there are
no annotated recordings yet. Do not quote these as accuracy.

Earlier paired check (old `Meal` from commit 79c95ef vs new, 16 scripted scenarios, `evidence/gesture_sim.json`): correct scenarios 10 → 15, gesture precision
0.68 → 1.00, recall 1.00 → 0.92. The one new miss is deliberate (a bite visible in a single frame is discarded and listed as uncertain).

## 2. Fixed timer vs activity-aware reminders (SIMULATION, same 5 staged sessions)
`python -m safeplate.eval.timer_vs_rhythm` → `evidence/timer_vs_rhythm_sim.json/.csv`. Timer = a prompt every 15 s from the start. Means per session (about 12.9 min):

| Metric | Fixed 15 s timer | Activity-aware |
|---|---:|---:|
| Prompts | 50.8 (3.95 / min) | 7.4 (0.58 / min) |
| Prompts with no gesture in the previous 3 s | 45.4 | 0.2 |
| Prompts while tracking was unavailable | 1.2 | 0 |
| True short intervals (< 15 s) that got a prompt within 3 s | 0.6 of 3.8 | 3.6 of 3.8 |
| Prompts closer than 3 s to another prompt | 0 | 1 |
| Prompts that point to the observed event that caused them | 0 | 7.4 of 7.4 |

Caveats: the timer is a deliberately simple baseline and by design cannot react to a gesture; the metric "no gesture in the previous 3 s" favours any
event-driven method; the activity-aware method's own repeat (1 per session) is a real, small cost; and everything depends on the detector actually seeing the gestures.
What it does show: the reminder count falls by ~85 % on the same sessions, every reminder has a stated cause, and none is spoken while the camera cannot see.

## 3. Live pipeline cost (MEASURED, Apple M1 CPU, `python bench_pipeline.py`) → `evidence/bench_pipeline_arm64_darwin.json`
Emulated 10 fps camera, 20 s per configuration, one worker that always takes the newest frame, still photo 640×480 (compute only). Device: CPU (PyTorch, no GPU).

| Config | Model input | Detector | Processed FPS | Capacity FPS | p50 / p95 latency | Dropped | Peak RSS | CPU cores used |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | 640 px | every frame | 9.9 | 12.9 | 76.6 / 84.6 ms | 1.0 % | 430 MB | 1.67 |
| B | 320 px | every frame | 10.0 | 29.0 | 34.0 / 35.5 ms | 0.5 % | 216 MB | 0.64 |
| C (default) | 320 px | every 3rd frame | 10.0 | 32.2 | 25.9 / 47.4 ms | 0.0 % | 152 MB | 0.60 |

Detector calls over 200 frames: 198 / 199 / 67. C uses about 3× less latency per frame than A and 2.8× less memory. **Not measured:** whether 320 px loses real
gestures that 640 px sees (needs annotated video), and gesture counts per configuration. Peak RSS is sampled every 50 ms for this process only.

## 4. Plate check (MEASURED overhead here; QUOTED model numbers)
`python -m safeplate.eval.plate_overhead` → `evidence/plate_overhead.json`. With an instant stub in place of the model, a 12 MP photo costs 135 ms (896 px) /
124 ms (448 px) for decode, resize, JPEG, base64, HTTP, parse, rules, explanation; rendering is ~0.02 ms. So the code around the model is ~0.13 s of a ~3.4 s check. Request size is
~60 KB at 896 px vs ~18 KB at 448 px (synthetic image; real photos are larger). The model itself is QUOTED from Arif's laptop (contended, 3 photos × 3 runs): 896 px 3.43 s median /
4.64 s p90, 783 → 83 tokens, 2049 MB server RSS, all foods found; 448 px 2.22 s / 3.06 s, 335 → 47 tokens, 1493 MB, fewer foods found. **896 px is kept**: the 1.2 s saved is not worth a missed food.
No second language model is called by default, so one plate check is one model call.

Daily compute PROJECTION (arithmetic, not a measurement; assumes 3 meals, 1 plate check each, 30 min live observation at 10 fps): plate ≈ 10 s/day (896 px) vs ≈ 7 s/day (448 px) of model time on Arif's laptop;
live pipeline ≈ 1399 s/day (C) vs 4136 s/day (A) of compute on this Mac, i.e. about 3× less. These are different machines; do not add them.

## 5. Offline (MEASURED, see `evidence/offline_smoke_os_sandbox.json`)
`safeplate/eval/offline_smoke.py` runs real pose + detector inference, the rhythm renderers, and a plate check against a local stub: it passes under (a) the Python-level
guard (0 outside attempts, 1 local connection) and (b) a macOS `sandbox-exec` rule that blocks all outbound traffic except localhost (a control connection to 1.1.1.1 was refused). **Not done:** the full app
with the real VLM and Wi-Fi switched off. Say "no outside connection attempts in our logged runs", never "verified offline", until that is done on the demo laptop.

## 6. Tests
`python bite_test.py --selftest` → 82 unit tests pass (pacing, vision geometry, render escaping, rhythm, speech gate, theme, timer comparison); `python plate.py --selftest` → 71 checks pass.
These use mocks and fakes; they prove failure handling, not model quality.
