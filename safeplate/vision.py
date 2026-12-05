"""SafePlate perception: YOLO11n-pose (wrists, nose, shoulders) + YOLO11n (cup/bottle/spoon/fork) -> pacing.Obs.

No language model is involved here. Geometry is in pure functions so it is testable without weights.
Weights are never downloaded: a missing file raises PerceptionUnavailable with the exact path to provision.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

import numpy as np

from .config import find_weight, weight_dirs
from .pacing import CAMERA_LOST, LOW_CONFIDENCE, MULTI_PERSON, NO_PERSON, OK, Obs

DRINKS = (39, 41)        # COCO: bottle, cup
UTENSILS = (42, 44)      # COCO: fork, spoon
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 5, 6, 7, 8, 9, 10
ELBOW_OF = {L_WR: L_EL, R_WR: R_EL}


class PerceptionUnavailable(RuntimeError):
    pass


@dataclass
class VisionConfig:
    imgsz: int = 320
    # 5 Dec (3): a water bottle at the mouth was missed and the sip counted as a bite. The detector now runs on
    # 1 frame in 2 (was 3), accepts cups/bottles from 0.15 (was 0.25), and a bottle seen in the hand on the way up
    # still counts 2 s later (was 1 s). Cost: a bite taken right after touching a bottle may be counted as a sip.
    det_every: int = 2               # cup/spoon detector on 1 frame in N
    det_ttl_s: float = 0.7           # cached detector boxes older than this are ignored (stale)
    drink_memory_s: float = 2.0      # a cup stays "seen" this long after its last detection (box flicker)
    # 5 Dec: only the two CONFIDENCE thresholds were relaxed (kp_conf 0.5->0.4, wrist_conf 0.3->0.2): a hand half hidden at
    # the mouth was dropped as "tracking lost". Widening the GEOMETRY (near_sw 0.9, min_below_nose_sw 0.10) was tried and
    # reverted: a hand resting at desk height probably counted as "always at the mouth", so no gesture or sip was counted.
    near_sw: float = 0.8             # wrist-to-nose distance, in shoulder widths, that counts as at the mouth
    min_below_nose_sw: float = 0.15  # wrist must be below the nose (forehead/eyes/hair do not count)
    # 5 Dec (2): the pose model sees the WRIST, but food goes in with the fingers, about a hand length further on.
    # The hand tip is estimated by extending the elbow->wrist line by hand_ext of the forearm; the bite test uses
    # whichever of wrist and hand tip is closer to the nose. A hand resting on the table still points away from
    # the face, so (unlike widening near_sw) it does not turn a resting hand into "at the mouth".
    hand_ext: float = 0.4
    kp_conf: float = 0.4             # nose and shoulders
    wrist_conf: float = 0.2          # lower: the wrist is often half hidden at the mouth
    reach_sw: float = 1.0            # a cup/spoon box within this distance of the nose/wrist is "there"
    multi_ratio: float = 0.5         # second person with >= this fraction of the biggest area = ambiguous
    det_conf: float = 0.15           # cups and bottles
    # 5 Dec: a spoon at the mouth was never detected at 320 px / 0.25 (thin, small, half in the mouth), so in
    # spoon mode no bite was counted. The detector (1 frame in 3) now runs at 640 px, spoons/forks need only 0.10,
    # and a spoon stays "seen" for 2 s. Cost: ~+50 ms on every 3rd frame on Ayse's laptop.
    # 5 Dec: drinking from a bottle hides the nose, so every sip became "tracking lost" and was discarded.
    # While both shoulders are clear, the nose is placed where it last was relative to the shoulders, for up to
    # nose_memory_s (as long as the longest allowed drink).
    nose_memory_s: float = 6.0
    det_imgsz: int = 640
    utensil_conf: float = 0.10
    # A spoon is easiest to see on the way up from the plate, not in the mouth: once seen near the hand it counts
    # for 5 s, and a spoon box up to 1.5 shoulder widths from the wrist/nose counts (2 s / 1.0 missed most bites).
    utensil_memory_s: float = 5.0
    utensil_reach_sw: float = 1.5


@dataclass
class FrameState:
    """Per-session perception memory (frame counter, cached boxes, last cup time)."""
    frame_no: int = 0
    boxes: list = field(default_factory=list)       # (x1,y1,x2,y2,cls)
    boxes_t: float = -1e9
    last_drink_t: float = -1e9
    last_utensil_t: float = -1e9
    nose_off: tuple | None = None    # nose position relative to the shoulder midpoint, in shoulder widths
    nose_t: float = -1e9


def fill_hidden_nose(xy: np.ndarray, conf: np.ndarray, now: float, st: FrameState, cfg: VisionConfig):
    """Remember where the nose sits relative to the shoulders; if a cup or hand hides it, put it back there.
    Only while BOTH shoulders are clear and only for nose_memory_s. Returns (xy, conf), copies if changed."""
    if min(conf[L_SH], conf[R_SH]) < cfg.kp_conf:
        return xy, conf
    mid = (xy[L_SH] + xy[R_SH]) / 2
    sw = float(np.linalg.norm(xy[L_SH] - xy[R_SH])) or 1.0
    if conf[NOSE] >= cfg.kp_conf:
        st.nose_off, st.nose_t = tuple((xy[NOSE] - mid) / sw), now
        return xy, conf
    if st.nose_off is not None and now - st.nose_t <= cfg.nose_memory_s:
        xy, conf = xy.copy(), conf.copy()
        xy[NOSE] = mid + np.array(st.nose_off) * sw
        conf[NOSE] = cfg.kp_conf
    return xy, conf


# ---- pure geometry -----------------------------------------------------------------------------------
def pick_subject(boxes_xyxy: np.ndarray, multi_ratio: float) -> tuple[int | None, bool]:
    """Index of the biggest person and whether another person is big enough to make that choice ambiguous."""
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return None, False
    area = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    order = np.argsort(-area)
    me = int(order[0])
    ambiguous = len(order) > 1 and area[order[1]] >= multi_ratio * area[me]
    return me, ambiguous


def mouth_geometry(xy: np.ndarray, conf: np.ndarray, cfg: VisionConfig):
    """-> (quality, near, nose_xy, wrist_xy_near, shoulder_w). xy: (17,2) px, conf: (17,)."""
    if min(conf[NOSE], conf[L_SH], conf[R_SH]) < cfg.kp_conf:
        return LOW_CONFIDENCE, False, None, None, None
    sw = float(np.linalg.norm(xy[L_SH] - xy[R_SH])) or 1.0
    best = None
    for w in (L_WR, R_WR):
        if conf[w] < cfg.wrist_conf:
            continue
        if (xy[w][1] - xy[NOSE][1]) / sw < cfg.min_below_nose_sw:      # image y grows downwards
            continue
        d = float(np.linalg.norm(xy[w] - xy[NOSE])) / sw
        el = ELBOW_OF[w]
        if conf[el] >= cfg.wrist_conf and cfg.hand_ext > 0:          # estimated hand tip, past the wrist
            tip = xy[w] + cfg.hand_ext * (xy[w] - xy[el])
            if (tip[1] - xy[NOSE][1]) / sw >= -0.1:                 # fingers may reach the lips, not the forehead
                d = min(d, float(np.linalg.norm(tip - xy[NOSE])) / sw)
        if best is None or d < best[0]:
            best = (d, xy[w])
    near = best is not None and best[0] < cfg.near_sw
    return OK, near, xy[NOSE], (best[1] if best else None), sw


def box_reaches(box, points, sw: float, reach_sw: float) -> bool:
    x1, y1, x2, y2 = box[:4]
    for p in points:
        if p is None:
            continue
        if np.hypot(p[0] - np.clip(p[0], x1, x2), p[1] - np.clip(p[1], y1, y2)) < reach_sw * sw:
            return True
    return False


def build_obs(now: float, quality: str, near_wrist: bool, nose, wrist, sw, boxes, st: FrameState, cfg: VisionConfig) -> Obs:
    """Combine pose geometry with (fresh) detector boxes.

    - `near`: the wrist is at the mouth, OR a cup/bottle box reaches the NOSE (a cup hides the wrist).
      A cup that only reaches the wrist (held low, on the table) does not make `near` true.
    - `drink`: a cup/bottle reached the nose or the wrist within drink_memory_s.
    """
    if quality != OK:
        return Obs(now, quality)
    fresh = (now - st.boxes_t) <= cfg.det_ttl_s
    cup_at_mouth = False
    if fresh:
        for b in boxes:
            c = int(b[4])
            if c in DRINKS:
                if box_reaches(b, [nose], sw, cfg.reach_sw):
                    cup_at_mouth = True
                    st.last_drink_t = now
                elif box_reaches(b, [wrist], sw, cfg.reach_sw):
                    st.last_drink_t = now
            elif c in UTENSILS and box_reaches(b, [nose, wrist], sw, cfg.utensil_reach_sw):
                st.last_utensil_t = now
    return Obs(now, OK, near=near_wrist or cup_at_mouth,
               drink=(now - st.last_drink_t) <= cfg.drink_memory_s,
               utensil=(now - st.last_utensil_t) <= cfg.utensil_memory_s)


# ---- model wrapper -----------------------------------------------------------------------------------
class Perception:
    """Shared, stateless-per-session wrapper around the two YOLO models. Call observe() per frame."""

    def __init__(self, cfg: VisionConfig | None = None, models_dir=None, pose=None, det=None):
        self.cfg = cfg or VisionConfig()
        self.dir = os.fspath(models_dir) if models_dir else None     # None: use config.weight_dirs()
        self._pose, self._det = pose, det
        self._lock = threading.Lock()          # one inference at a time on the shared models
        self.calls = {"pose": 0, "det": 0}

    def load(self):
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics import YOLO
        for attr, fname in (("_pose", "yolo11n-pose.pt"), ("_det", "yolo11n.pt")):
            if getattr(self, attr) is None:
                p = os.path.join(self.dir, fname) if self.dir else find_weight(fname)
                if not p or not os.path.exists(p):
                    where = self.dir or " or ".join(str(d) for d in weight_dirs())
                    raise PerceptionUnavailable(
                        f"Missing model file {fname} (looked in {where}). Copy it there before the demo "
                        "(SafePlate never downloads during use).")
                setattr(self, attr, YOLO(str(p)))
                self._try_openvino(attr, fname, YOLO)
        return self

    # On Intel laptops the built-in GPU runs these models ~6x faster than PyTorch on the CPU (5 Dec, Arif's
    # Core Ultra 7 256V: 47 -> 7 ms per frame, pose 320 + detector 640 every 2nd frame). Used only when an
    # OpenVINO export with the SAME image size exists next to the .pt and an Intel GPU is present; any failure
    # keeps the PyTorch model. SAFEPLATE_YOLO_BACKEND=torch forces the old path.
    _kw = None

    def _try_openvino(self, attr, fname, YOLO):
        if self._kw is None:
            self._kw = {"_pose": {}, "_det": {}}
            self.backend = {"_pose": "torch-cpu", "_det": "torch-cpu"}
        if os.environ.get("SAFEPLATE_YOLO_BACKEND", "auto").lower() == "torch":
            return
        size = self.cfg.imgsz if attr == "_pose" else self.cfg.det_imgsz
        stem = fname[:-3]
        try:
            import openvino, yaml
            if not any(d.startswith("GPU") for d in openvino.Core().available_devices):
                return
            dirs = [self.dir] if self.dir else [str(d) for d in weight_dirs()]
            for base in dirs:
                for name in (f"{stem}_{size}_openvino_model", f"{stem}_openvino_model"):   # ultralytics needs the _openvino_model suffix
                    d = os.path.join(base, name)
                    meta = os.path.join(d, "metadata.yaml")
                    if not os.path.exists(meta):
                        continue
                    with open(meta, encoding="utf-8") as fh:
                        if list(yaml.safe_load(fh).get("imgsz", [])) != [size, size]:
                            continue
                    m = YOLO(d, task="pose" if attr == "_pose" else "detect")
                    m(np.zeros((480, 640, 3), np.uint8), imgsz=size, verbose=False, device="intel:gpu")  # warm-up
                    setattr(self, attr, m)
                    self._kw[attr] = {"device": "intel:gpu"}
                    self.backend[attr] = f"openvino-gpu ({name})"
                    return
        except Exception:
            return   # keep the PyTorch model

    def observe(self, frame_rgb: np.ndarray, now: float, st: FrameState, draw: bool = True):
        """-> (Obs, annotated RGB frame or None). `now` must be time.monotonic()."""
        if frame_rgb is None:
            return Obs(now, CAMERA_LOST), None
        cfg = self.cfg
        bgr = np.ascontiguousarray(frame_rgb[..., ::-1])
        with self._lock:
            kw = self._kw or {"_pose": {}, "_det": {}}
            r = self._pose(bgr, imgsz=cfg.imgsz, verbose=False, **kw["_pose"])[0]
            self.calls["pose"] += 1
            run_det = st.frame_no % cfg.det_every == 0
            if run_det:
                lo = min(cfg.det_conf, cfg.utensil_conf)
                d = self._det(bgr, imgsz=cfg.det_imgsz, classes=list(DRINKS + UTENSILS), conf=lo, verbose=False, **kw["_det"])[0]
                self.calls["det"] += 1
        if run_det:
            # cups keep the normal threshold; only spoons/forks are accepted at the lower one
            xyxy_all, cls_all = d.boxes.xyxy.cpu().numpy(), d.boxes.cls.cpu().numpy()
            conf_all = d.boxes.conf.cpu().numpy() if hasattr(d.boxes, "conf") else np.ones(len(cls_all))
            st.boxes = [(*xyxy, c) for xyxy, c, p in zip(xyxy_all, cls_all, conf_all)
                        if p >= (cfg.utensil_conf if int(c) in UTENSILS else cfg.det_conf)]
            st.boxes_t = now
        st.frame_no += 1
        out = frame_rgb.copy() if draw else None
        kp = r.keypoints
        if kp is None or len(kp) == 0 or kp.conf is None or r.boxes is None or len(r.boxes) == 0:
            return Obs(now, NO_PERSON), out
        me, ambiguous = pick_subject(r.boxes.xyxy.cpu().numpy(), cfg.multi_ratio)
        if ambiguous:
            return Obs(now, MULTI_PERSON), out
        xy, conf = kp.xy[me].cpu().numpy(), kp.conf[me].cpu().numpy()
        xy, conf = fill_hidden_nose(xy, conf, now, st, cfg)
        quality, near, nose, wrist, sw = mouth_geometry(xy, conf, cfg)
        obs = build_obs(now, quality, near, nose, wrist, sw, st.boxes, st, cfg)
        if draw:
            self._draw(out, xy, conf, st.boxes, obs)
        return obs, out

    @staticmethod
    def _draw(img, xy, conf, boxes, obs):
        import cv2
        for i, col in ((NOSE, (255, 255, 0)), (L_WR, (0, 255, 0)), (R_WR, (0, 255, 0)), (L_SH, (180, 180, 180)), (R_SH, (180, 180, 180))):
            if conf[i] > 0.3:
                cv2.circle(img, (int(xy[i][0]), int(xy[i][1])), 6, col, -1)
        for x1, y1, x2, y2, c in boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 160, 0), 2)
            name = {39: "bottle", 41: "cup", 42: "fork", 44: "spoon"}.get(int(c), "")
            cv2.putText(img, name, (int(x1), max(14, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 160, 0), 2)
        if obs.near:
            cv2.putText(img, "AT MOUTH", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
