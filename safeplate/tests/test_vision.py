import unittest

import numpy as np

from safeplate import vision as v
from safeplate.pacing import LOW_CONFIDENCE, MULTI_PERSON, NO_PERSON, OK


class T:                                    # tiny stand-in for a torch tensor
    def __init__(self, a): self.a = np.asarray(a, dtype=float)
    def cpu(self): return self
    def numpy(self): return self.a
    def __getitem__(self, i): return T(self.a[i])
    def __len__(self): return len(self.a)


def person(wrist_dy=60, wrist_dx=0, conf=0.9, nose=(100, 100), sw=100):
    xy = np.zeros((17, 2)); c = np.full(17, conf)
    xy[v.NOSE] = nose
    xy[v.L_SH] = (nose[0] - sw / 2, nose[1] + 120); xy[v.R_SH] = (nose[0] + sw / 2, nose[1] + 120)
    xy[v.L_WR] = (nose[0] + wrist_dx, nose[1] + wrist_dy); xy[v.R_WR] = (nose[0] + 400, nose[1] + 400)
    return xy, c


class Holder:
    def __init__(self, n, **kw):
        self._n = n
        self.__dict__.update(kw)

    def __len__(self):
        return self._n


class R:
    """Fake ultralytics Results. people: [(xy, conf, box)], dets: [(x1,y1,x2,y2,cls)]."""
    def __init__(self, people, dets=None):
        n = len(people)
        self.keypoints = Holder(n, xy=T([p[0] for p in people]), conf=T([p[1] for p in people])) if n else None
        if dets is None:
            self.boxes = Holder(n, xyxy=T([p[2] for p in people] if n else np.zeros((0, 4))))
        else:
            self.boxes = Holder(len(dets), xyxy=T([d[:4] for d in dets] if dets else np.zeros((0, 4))),
                                cls=T([d[4] for d in dets]))


class FakeModel:
    def __init__(self, result): self.result = result; self.calls = 0
    def __call__(self, *a, **k): self.calls += 1; return [self.result]


class TestGeometry(unittest.TestCase):
    cfg = v.VisionConfig()

    def test_near_and_far(self):
        xy, c = person(wrist_dy=40)                            # 0.4 shoulder widths below the nose
        q, near, *_ = v.mouth_geometry(xy, c, self.cfg)
        self.assertEqual((q, near), (OK, True))
        xy, c = person(wrist_dy=150)
        self.assertFalse(v.mouth_geometry(xy, c, self.cfg)[1])

    def test_fingers_at_mouth_count_even_when_the_wrist_is_low(self):
        xy, c = person(wrist_dy=95)                             # wrist under the chin: 0.95 sw, too far by itself
        self.assertFalse(v.mouth_geometry(xy, c, v.VisionConfig(hand_ext=0))[1])
        xy[v.L_EL] = (100, 300)                                 # forearm pointing up at the face
        self.assertTrue(v.mouth_geometry(xy, c, self.cfg)[1])

    def test_hand_resting_on_the_table_is_not_at_the_mouth(self):
        xy, c = person(wrist_dy=200, wrist_dx=-60)              # hand low, forearm flat on the table
        xy[v.L_EL] = (-100, 300)
        self.assertFalse(v.mouth_geometry(xy, c, self.cfg)[1])

    def test_wrist_above_nose_is_not_a_bite(self):
        xy, c = person(wrist_dy=-20)                           # forehead
        self.assertFalse(v.mouth_geometry(xy, c, self.cfg)[1])

    def test_low_confidence_face(self):
        xy, c = person(conf=0.2)
        self.assertEqual(v.mouth_geometry(xy, c, self.cfg)[0], LOW_CONFIDENCE)

    def test_subject_ambiguity(self):
        big, small, mid = [0, 0, 100, 200], [0, 0, 40, 60], [0, 0, 90, 180]
        self.assertEqual(v.pick_subject(np.array([big, small]), 0.5), (0, False))
        self.assertEqual(v.pick_subject(np.array([small, big]), 0.5), (1, False))
        self.assertEqual(v.pick_subject(np.array([big, mid]), 0.5), (0, True))
        self.assertEqual(v.pick_subject(np.zeros((0, 4)), 0.5), (None, False))


class TestObs(unittest.TestCase):
    cfg = v.VisionConfig()

    def obs(self, boxes, wrist_dy=150, now=10.0, st=None):
        st = st or v.FrameState(boxes=boxes, boxes_t=now)
        xy, c = person(wrist_dy=wrist_dy)
        q, near, nose, wrist, sw = v.mouth_geometry(xy, c, self.cfg)
        return v.build_obs(now, q, near, nose, wrist, sw, boxes, st, self.cfg), st

    def test_cup_at_nose_counts_as_near_and_drink(self):
        o, _ = self.obs([(90, 80, 130, 130, 41)])
        self.assertTrue(o.near and o.drink)

    def test_cup_only_at_wrist_is_drink_but_not_near(self):
        o, _ = self.obs([(60, 400, 120, 460, 41)], wrist_dy=150)    # wrist ~ (100,250); cup far from nose
        self.assertFalse(o.near)

    def test_cup_far_away_is_nothing(self):
        o, _ = self.obs([(900, 900, 950, 950, 41)])
        self.assertFalse(o.near or o.drink)

    def test_stale_boxes_are_ignored(self):
        st = v.FrameState(boxes=[(90, 80, 130, 130, 41)], boxes_t=1.0)
        o, _ = self.obs(st.boxes, now=10.0, st=st)
        self.assertFalse(o.near or o.drink)

    def test_drink_memory_expires(self):
        st = v.FrameState()
        st.last_drink_t = 9.0
        o, _ = self.obs([], now=9.5, st=st)
        self.assertTrue(o.drink)
        o, _ = self.obs([], now=9.0 + v.VisionConfig().drink_memory_s + 0.5, st=st)
        self.assertFalse(o.drink)

    def test_spoon_sets_utensil(self):
        o, _ = self.obs([(90, 80, 130, 130, 44)])
        self.assertTrue(o.utensil)


class TestHiddenNose(unittest.TestCase):
    """A bottle in front of the face hides the nose: keep tracking from the shoulders, but not forever."""

    def _kp(self, nose_conf):
        xy = np.zeros((17, 2), np.float32); conf = np.zeros(17, np.float32)
        xy[v.L_SH], xy[v.R_SH], xy[v.NOSE] = (100, 200), (200, 200), (150, 120)
        conf[v.L_SH] = conf[v.R_SH] = 0.9; conf[v.NOSE] = nose_conf
        return xy, conf

    def test_hidden_nose_is_restored_from_the_shoulders(self):
        cfg, st = v.VisionConfig(), v.FrameState()
        v.fill_hidden_nose(*self._kp(0.9), 0.0, st, cfg)
        xy, conf = v.fill_hidden_nose(*self._kp(0.05), 2.0, st, cfg)
        self.assertGreaterEqual(conf[v.NOSE], cfg.kp_conf)
        self.assertTrue(np.allclose(xy[v.NOSE], (150, 120)))
        self.assertEqual(v.mouth_geometry(xy, conf, cfg)[0], OK)

    def test_memory_expires(self):
        cfg, st = v.VisionConfig(), v.FrameState()
        v.fill_hidden_nose(*self._kp(0.9), 0.0, st, cfg)
        xy, conf = v.fill_hidden_nose(*self._kp(0.05), cfg.nose_memory_s + 1, st, cfg)
        self.assertEqual(v.mouth_geometry(xy, conf, cfg)[0], LOW_CONFIDENCE)


class TestPerception(unittest.TestCase):
    def mk(self, people, dets=None):
        return v.Perception(pose=FakeModel(R(people)), det=FakeModel(R([], dets if dets is not None else [])))

    frame = np.zeros((240, 320, 3), np.uint8)

    def test_no_person(self):
        o, _ = self.mk([]).observe(self.frame, 1.0, v.FrameState())
        self.assertEqual(o.quality, NO_PERSON)

    def test_two_similar_people_is_ambiguous_not_silently_switched(self):
        p1 = (*person(), [0, 0, 100, 200]); p2 = (*person(), [150, 0, 250, 190])
        o, _ = self.mk([p1, p2]).observe(self.frame, 1.0, v.FrameState())
        self.assertEqual(o.quality, MULTI_PERSON)

    def test_small_background_person_is_ignored(self):
        p1 = (*person(wrist_dy=40), [0, 0, 100, 200]); p2 = (*person(), [150, 0, 190, 60])
        o, _ = self.mk([p1, p2]).observe(self.frame, 1.0, v.FrameState())
        self.assertEqual((o.quality, o.near), (OK, True))

    def test_detector_runs_one_frame_in_n(self):
        p = (*person(), [0, 0, 100, 200])
        per, st = self.mk([p]), v.FrameState()
        n = per.cfg.det_every
        for i in range(3 * n):
            per.observe(self.frame, float(i), st)
        self.assertEqual((per.calls["pose"], per.calls["det"]), (3 * n, 3))

    def test_missing_frame_is_camera_lost(self):
        o, _ = self.mk([]).observe(None, 1.0, v.FrameState())
        self.assertEqual(o.quality, "camera_lost")

    def test_missing_weights_raise_clear_error(self):
        with self.assertRaises(v.PerceptionUnavailable) as cm:
            v.Perception(models_dir="/nonexistent").load()
        self.assertIn("never downloads", str(cm.exception))




class TestBenchConfigD(unittest.TestCase):
    def test_benchmark_config_d_is_the_production_default(self):
        import bench_pipeline
        from safeplate.vision import VisionConfig
        v = VisionConfig()
        self.assertEqual(bench_pipeline.CONFIGS["D"], (v.imgsz, v.det_imgsz, v.det_every))
        self.assertEqual(bench_pipeline.CONFIGS["D"], (320, 640, 2))
        for name, cfg in bench_pipeline.CONFIGS.items():
            self.assertEqual(len(cfg), 3, name)       # every configuration states pose size, detector size and detector cadence


if __name__ == "__main__":
    unittest.main()
