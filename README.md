# SafePlate · a local pacing coach for people with swallowing difficulties

**Track:** Health (CaLLMe Champ, 5 Dec 2026) · **Status:** working prototype, built in one day · **Runs:** on the laptop, models included: no outside connection attempts in our logged runs (`evidence/`)

**Team Token Mafia:** Ayşe Naz Karakuyu, Fakrul Islam (Arif), Uluhan Simsek

## Who it is for
People with **dysphagia** (swallowing difficulty) who eat at home, often alone:
- after a **stroke**, with **Parkinson's disease**, **dementia**, **MS** or **ALS**, after **head and neck cancer** treatment, or in old age;
- and the **family carers** and **speech and language therapists (SLTs)** who look after them.

**The moment it helps:** every meal at home, when the therapist is not there.

## The problem
After a diagnosis, the therapist gives rules that differ from person to person: for example how long to leave between bites, which textures are allowed and which foods to avoid. The care plan is the authority, not this app.
At home these rules are easy to forget, especially when hungry, tired or alone. Eating too fast can raise the risk of food going into the airway (**aspiration**), which a clinician can explain. SafePlate does not assess that risk.
**Today** people have a printed sheet of rules and, at best, a carer sitting at the table.

## What SafePlate does
1. **Check the plate (before the meal).** Take a photo. A vision-language model describes each food and a texture impression. **Code** compares the food names with the avoid list of the care plan **you confirmed** and shows one of three labels: *Matches a care-plan flag*, *Needs your review* or *No care-plan flag found*. It never says a food is safe or fine to eat, and it does not suggest other foods; the last column only repeats alternatives that the care plan itself lists. Thin liquids, firm, unknown or unrecognised textures always need review.
2. **Eat (during the meal).** The webcam watches the hand and the mouth. **Code** counts **estimated** hand-to-mouth and cup-to-mouth gestures. It is a gesture estimate from body pose, **not** a detection of swallowing or of how much was eaten. Reminders exist **only if a confirmed care plan sets them**: a minimum time between bites, if the plan states one with units. With no confirmed plan, gestures are counted and nothing is flagged. Reminder wording is neutral ("Shorter than the configured interval"); the app gives no advice of its own. Reminders can be **spoken** (offline Windows or macOS voice).
3. **Care plan (optional, before the meal).** Type, paste or photograph the plan, check each extracted line against the original, tick the box and confirm. Only a confirmed plan is ever used; a draft is inert. A one-click **demo plan** (fictional) is labelled DEMO. Plan changes are refused while a meal is running or paused and apply to the next meal.
4. **Session summary (after the meal).** The screen shows the estimated counts, observed intervals, gestures closer than the plan's interval, what was discarded as uncertain and tracking losses. It is shown on screen only: nothing is saved to disk and there is no report file yet.

## How it works: each model does the one job it is good at

![How SafePlate works. Before the meal: a photo of the plate goes to a local vision-language model that describes each food; code compares the names with the confirmed care plan's avoid list. During the meal: the live webcam goes to YOLO11n-pose and YOLO11n; code counts estimated gestures and applies only the intervals a confirmed care plan sets. Models perceive, code decides, the small LLM only explains.](assets/how-it-works.png)
*The diagram predates care-plan import and uses its earlier wording; where it says Avoid / OK / "slow down", read it as the labels and neutral reminders described above.*

| Step | Model / method | Why this one |
|---|---|---|
| Name foods and texture on the plate | **Gemma 3 4B** (Ollama) **or qwen3-vl-4b-instruct** (LM Studio): `SAFEPLATE_VLM` | Reads any food without training; runs once per meal. Same JSON contract and the same code rules for both; the laptop uses whichever model server it has |
| Find the wrists, nose and shoulders, live | **YOLO11n-pose** (17 body keypoints) | Fast enough for live video on a CPU |
| Find a cup, bottle, spoon or fork at the mouth | **YOLO11n** (COCO classes 39, 41, 42, 44 only) | Only 4 of 80 classes, at 640 px on every 2nd frame (current default, configuration D below) |
| **Decide**: estimated gesture or cup gesture, shorter than the configured interval, matches a care-plan flag or not | **Plain Python rules** (`Meal` class, `plate.decide`) | Health decisions must be predictable and testable, not guessed by a model |
| Turn a decision into a sentence | **Plain Python** (`plate.explain`) | Built from the validated rows and the care-plan list; no model call and no model-written advice. An optional Qwen rewrite exists behind `SAFEPLATE_LLM_SENTENCE=1` (off) |
| Say the reminder out loud | **Windows System.Speech** or **macOS `say`** (built in, offline; no voice on other systems, and the app says so) | No download, no cloud voice; cached per sentence; never blocks the camera loop |

**Design rule: the models perceive, the code decides, the small LLM only explains.**
We learned it the hard way today: in our first test Qwen *invented* advice ("moisten your food with water"). Since then it only rewrites facts the code gives it, with an example answer, and when nothing is risky the code writes the message and the LLM is not called at all.

## Why it must run locally
- **Privacy:** a camera watching a vulnerable person eat at home. Video and health data never leave the laptop, and the video is never saved. (The plate photo goes through Gradio's temporary upload folder on the laptop.) The app blocks and logs any connection to a host that is not this laptop: `evidence/offline_check_*.json`.
- **Latency:** a reminder is only useful *before* the next bite, not after a round trip to a server.
- **Cost and availability:** a meal is 20–40 minutes of video, three times a day. Streaming that to a cloud model would be expensive and would stop when the Wi-Fi does.

## Efficiency, measured today
### Ayşe's laptop (measured by Ayşe)
ASUS Zenbook A14, Snapdragon X (Windows on ARM), 16 GB RAM, **CPU only, no GPU**, plugged in.

| What | Measured |
|---|---|
| YOLO11n detection alone (640 px, benchmark) | 70 ms · 14.2 FPS · 489 MB RAM |
| YOLO11n-pose alone (640 px, benchmark) | 71 ms · 14.0 FPS · 475 MB RAM |
| SafePlate live loop, **historical configuration C** (pose every frame at 320 px + detector 1 frame in 3 at 320 px; not the current default) | ~14–16 FPS on a test image |
| Gemma 3 4B, one plate photo (resized to 896 px) | ~53–64 s |
| Qwen 2.5 3B, one warning sentence | 2.5–8.7 s (first call includes loading) |
| On battery instead of plugged in | YOLO drops from 14.2 to 4.6 FPS |

### Arif's laptop (measured with `measure_plate.py`, 13:32, 5 Dec)
Intel Core Ultra 7, 16 GB RAM, integrated GPU, LM Studio with `qwen3-vl-4b-instruct`. Contended: Arif's other app was running on the same laptop. 3 restaurant food photos (not in the repo), 3 runs each, 9 calls per row, 0 errors. Files: `evidence/measure_plate_lmstudio_*.json`.

| Plate photo sent at | Seconds, median · p90 | Tokens in / out (median) | Peak RSS of LM Studio | Foods found |
|---|---|---|---|---|
| **896 px** (default) | 3.43 s · 4.64 s | 783 / 83 | 2049 MB | all 6 foods, same in 3 of 3 runs |
| 448 px | 2.22 s · 3.06 s | 335 / 47 | 1493 MB | **missed 2 of 6** (fried onions, pepper slices) in every run |

So 448 px saves 57 % of the prompt tokens but misses foods, and a missed food is never checked: **we keep 896 px.** These are a different model and a different laptop from Gemma's 53–64 s above, so the two are not a like-for-like speed comparison. The RSS may not include memory the model holds on the integrated GPU.

**Optimisations and their cost:** pose at 320 px for live video (faster, smaller objects harder to see); the cup/spoon detector on every 2nd frame at 640 px (the current default, configuration D; a short flicker can be missed, so the code remembers a cup briefly); Gemma once per meal, not per frame; the LLM skipped when there is nothing to say.

## What is measured, simulated or not verified
| Status | What |
|---|---|
| **Measured** | YOLO speed and memory on Ayşe's and Arif's laptops (tables above, self-reported); plate-check seconds and tokens (Arif); pipeline cost on an Apple M1 CPU with a still photo, configurations A to D (`evidence/bench_pipeline_*.json`, `EVAL.md` §3); unit and self-tests (mocks, they test logic not model quality); offline-guard logs (no outside connection attempts in logged runs) |
| **Simulated** | Gesture-counting logic on scripted scenarios (`evidence/gesture_*sim*.json`), fixed timer vs reminders (`timer_vs_rhythm_sim.json`), the **SIMULATION replay** panel in the app. These test the rules, not the camera |
| **Not verified** | Gesture accuracy on real eating video; whether 320 px loses real gestures; whether the plate model's texture word is right; reminders improving anything for real users; behaviour with Wi-Fi off and the real vision model; spoken-voice quality on every laptop; any clinical use. No user or clinician has tested it |

**The configuration C benchmark is historical.** C (pose 320 / detector 320 / detector every 3rd frame) was the default at 14:05 on 5 Dec. The current default is **configuration D** (pose 320 / detector 640 / detector every 2nd frame); numbers are in `EVAL.md` §3.

## Edge cases: how wrong or uncertain outputs are handled
- **The model server is down, too slow, or answers with broken, empty or cut-off JSON** → no guess and no crash: "Can't check this plate: retake the photo, or check the model is running", with the reason. A cut-off answer is refused because a food could be missing. Timeouts: `SAFEPLATE_VLM_TIMEOUT`, `SAFEPLATE_LLM_TIMEOUT`. Every case has a self-test that runs without a server.
- **A food is not on the therapist's list but looks hard, dry or stringy** → *Needs your review*, never "no flag".
- **A thin liquid, a firm food, a texture the model did not name or a word outside the 7 textures, or the model says it is not sure** → *Needs your review*, never "no flag". Thin liquids are a classic swallowing risk, and many patients are prescribed thickened drinks.
- **The camera sees a person but not their face and shoulders clearly** → "not sure": nothing is counted, no warning, and the card says so quietly (abstain, never guess).
- **Detection boxes flicker** → an event ends only after 0.7 s without the hand or cup at the mouth, so one sip is not counted six times.
- **Other people in the frame** → if a second person is at least half as big as the closest one, the app says "several people in view", counts nothing and discards any open gesture (it no longer silently picks one). A small person far behind is ignored.
- **Tracking lost / camera stalls or disconnects mid-gesture** → the open gesture is discarded and listed as uncertain; no timer is shown while tracking is unavailable. After a reset, a resume or a recovery, something already at the mouth is ignored until it has moved away once.
- **One noisy frame** → a gesture needs 2 near-mouth frames. Cost: a real bite caught in only one frame is discarded, so counts can be too low (`evidence/gesture_sim.json`).
- **A cup left near the face** → not counted as drinking (cup-to-mouth needs the cup to arrive, and longer than 6 s is discarded).
- **Resting the chin on the hand** (> 4 s) → not a bite. **Hand at the forehead or eyes** → not a bite (the wrist must be below the nose).
- **Known limit:** the pose model sees wrists, not fingers, so in *finger-food* mode touching the nose can count as a bite. In *spoon/fork* mode a bite needs a spoon or fork at the mouth, which removes this.
- **What we do not claim:** SafePlate cannot see swallowing and does not prevent choking. It never says a food or a meal is safe, suggests no other foods, and gives no medical advice. Intervals and the avoid list come only from a care plan the user confirmed; the built-in demo plan is fictional. Gesture counts are estimates and may be too low.

## What is original
Today's help sits outside the meal: a printed sheet, a therapy session, a carer if one is free. SafePlate works **during the meal**, on the person's own laptop or tablet, and applies the timing from a care plan the user confirmed as live, private reminders. The rules are written as code, so they can be read, and every flag can be explained. Whether this helps real users is **not tested**.

## Run it (any laptop)
Use **Python 3.10, 3.11 or 3.12** (the pinned PyTorch has no wheel for newer versions). From the repo root:

**Windows (PowerShell)**: or just double-click `run_windows.bat`, which does the same
```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python bite_test.py --selftest      # pacing state machine, pose geometry, UI states, care plan, portability: no camera
.venv\Scripts\python plate.py --selftest          # plate rules + every model failure, no server
.venv\Scripts\python bite_test.py                 # the app: http://127.0.0.1:7860
```
**macOS / Linux**
```
python3.12 -m venv .venv          # or: uv venv --python 3.12 .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python bite_test.py --selftest
.venv/bin/python plate.py --selftest
.venv/bin/python bite_test.py     # the app: http://127.0.0.1:7860
```
Windows notes: the app listens on `127.0.0.1` only, so Windows Firewall does not ask anything. Allow the camera in the browser when you press **Start meal**.
Spoken reminders use the built-in Windows voice (macOS uses its built-in `say`; on any other system the Voice options say it is unavailable). All text files the code
reads or writes are UTF-8, and `safeplate/tests/test_portability.py` fails the self-test if that, or a hard-coded Unix path, slips back in.
Needs:
- **A vision model server:** Ollama with `gemma3:4b`, or LM Studio serving `qwen3-vl-4b-instruct`. With the default `SAFEPLATE_VLM=auto` the app uses Ollama if it is running with the model, otherwise LM Studio.
- **LM Studio** with `qwen2.5-3b-instruct` for the kind sentence (optional: without it the code's own sentence is shown).
- **`yolo11n.pt` and `yolo11n-pose.pt`** in `models\` (next to the code), or the folder in `SAFEPLATE_YOLO_DIR`. They are never downloaded during the demo: if they are missing the app stops and says where to put them.

| Setting (environment variable) | Default | Ayşe's laptop |
|---|---|---|
| `SAFEPLATE_VLM` | `auto` (Ollama if it has the model, else LM Studio) | `ollama` |
| `SAFEPLATE_OLLAMA_URL` · `SAFEPLATE_OLLAMA_MODEL` | `http://127.0.0.1:11434` · `gemma3:4b` | |
| `SAFEPLATE_LM_URL` | `http://127.0.0.1:1234/v1` | `http://127.0.0.1:1235/v1` |
| `SAFEPLATE_LM_VLM` · `SAFEPLATE_LLM` | `qwen3-vl-4b-instruct` · `qwen2.5-3b-instruct` | |
| `SAFEPLATE_IMG_SIDE` | `896` (px, long side of the photo sent) | |
| `SAFEPLATE_VLM_TIMEOUT` · `SAFEPLATE_LLM_TIMEOUT` | `180` · `30` s | |
| `SAFEPLATE_YOLO_DIR` | `models\` next to the code | |
| `SAFEPLATE_PORT` | `7860` | |
| `SAFEPLATE_ALLOW_NET` | off (the offline guard is on) | |

Always `127.0.0.1`, never `localhost` (name lookup costs about 2 s on Windows).
PowerShell example for Ayşe's laptop: `$env:SAFEPLATE_LM_URL="http://127.0.0.1:1235/v1"; .venv\Scripts\python bite_test.py`
macOS / Linux: `SAFEPLATE_LM_URL=http://127.0.0.1:1235/v1 .venv/bin/python bite_test.py`

**Measure the plate check:** `python measure_plate.py --backend lmstudio --side 896 --runs 3 --label "<device, conditions>" photo1.jpg photo2.jpg` → median and p90 seconds, tokens, peak memory, JSON in `evidence\`.
**Offline proof:** `python offline_guard.py plate.py photo.jpg` (or any script) → `evidence\offline_check_plate.json`. The app installs the same guard itself at start-up → `evidence\offline_check_app.json`. Today on Arif's laptop: 0 outside attempts, in the self-tests, in a real plate check against LM Studio, and while the app was serving.

## Files
- `bite_test.py`: the app (Gradio UI, one session per meal)
- `safeplate/careplan.py`, `careplan_ui.py`: care-plan import, review and confirmation (draft → confirm; only a confirmed plan is used)
- `safeplate/`: the live part. `pacing.py` (state machine, no models, no wall clock), `vision.py` (pose geometry), `render.py` (UI states), `tests/`, `eval/gesture_sim.py` (paired simulation)
- `EVIDENCE.md`: every claim with its evidence and limits · `DEMO.md`: 90 s script and checklist
- `plate.py`: the plate check (vision model → rules → Qwen), both backends, the therapist's food list (`AVOID`)
- `speak.py`: offline spoken reminders
- `offline_guard.py`: blocks and logs every non-local connection
- `measure_plate.py`: speed, tokens and memory of the plate check
- `evidence/`: offline checks and measurements

## How we built it: three builds in parallel, then the best ideas merged
Each of us built a solo version of a local health app in the morning. Our own red-team agents (jury scorer, devil's advocate, failure hunter) attacked all three, and the team chose SafePlate as the base. We then merged the best ideas of the other two into it:

- **Ayşe:** the base. The idea, the plate check, the live bite and sip counter, the pacing rules and their tuned values, the UI, and the measurements on her laptop.
- **Arif:** from his LabelGuard: never crash on a model problem, the second vision backend (LM Studio, image downscaled before sending), tokens and seconds on every call, the offline voice, and the measurement script.
- **Uluhan:** from his REACH: the offline guard, and the "abstain, never guess" rule for the live detector.

The red team's top finding (liquid, firm and unknown textures were passed without review) is fixed in this merged build. The three original solo builds are in the Git history of this repo, at tag [`solo-builds-2026-12-05`](../../tree/solo-builds-2026-12-05); only SafePlate is in the current tree.
