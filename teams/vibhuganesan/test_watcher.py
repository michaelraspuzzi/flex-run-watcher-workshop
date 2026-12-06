"""Behavior and observability tests; run with Python's standard unittest."""
import copy
import unittest

import cv2
import numpy as np

from catch_respond import Vision, Watcher, budget, load_run, replay, PACK


class WatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (PACK / "runs/train_02_normal/photos/00_start.jpg").is_file():
            raise unittest.SkipTest("Image/replay tests require the workshop pack; set FLEX_WATCHER_PACK.")
        cls.vision = Vision()

    def image(self, name):
        r = load_run(name)
        return cv2.imread(r["photos"].get("00_start", r["photos"].get("robot_camera")))

    def watcher(self, **kwargs):
        return Watcher("unit_test", vision=self.vision, **kwargs)

    def test_normal_runs_no_false_alarm(self):
        for n in ("train_01_normal_12col", "train_02_normal", "train_03_normal", "train_04_normal"):
            with self.subTest(run=n):
                self.assertEqual(replay(load_run(n), self.vision, 1)["prediction"]["fault"], "normal")

    def test_selected_tip_missing_rows_across_exposures(self):
        im = self.image("train_06_missing_tips")
        for gain in (.65, 1., 1.25):
            with self.subTest(gain=gain):
                changed = np.clip(im.astype(float) * gain, 0, 255).astype(np.uint8)
                prepared, _ = self.vision.prepare(changed)
                self.assertIsNotNone(prepared)
                status, evidence = self.vision.tips(prepared, 8)
                self.assertEqual(status, "fault_detected")
                self.assertEqual(evidence["empty_rows"], ["B", "D", "G"])

    def test_clipped_bright_tip_region_abstains(self):
        im = self.image("train_06_missing_tips")
        bright = np.clip(im.astype(float) * 1.5, 0, 255).astype(np.uint8)
        prepared, _ = self.vision.prepare(bright)
        status, evidence = self.vision.tips(prepared, 8)
        self.assertEqual(status, "not_observable")
        self.assertTrue(evidence["uncertain_rows"])

    def test_normal_brightening_never_creates_missing_tip(self):
        for name, column in (("train_02_normal", 4), ("train_03_normal", 5), ("train_04_normal", 6)):
            im = self.image(name)
            for gain in (.65, 1., 1.25, 1.5, 2.):
                with self.subTest(run=name, gain=gain):
                    changed = np.clip(im.astype(float) * gain, 0, 255).astype(np.uint8)
                    prepared, _ = self.vision.prepare(changed)
                    if prepared is not None:
                        self.assertNotEqual(self.vision.tips(prepared, column)[0], "fault_detected")
                        self.assertNotEqual(self.vision.deck(prepared)[0], "fault_detected")

    def test_swapped_plates_across_exposures(self):
        im = self.image("train_08_plates_swapped_photo_only")
        for gain in (1., 1.5, 2.):
            prepared, _ = self.vision.prepare(np.clip(im.astype(float) * gain, 0, 255).astype(np.uint8))
            self.assertIsNotNone(prepared)
            self.assertEqual(self.vision.deck(prepared)[0], "fault_detected")

    def test_purple_source_does_not_change_setup_decision(self):
        im = self.image("train_02_normal")
        # Synthetic hue shift restricted to the reservoir: tests color independence,
        # not optical realism or real-world purple-dye performance.
        hsv = cv2.cvtColor(im[600:670, 920:1015], cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = 145
        hsv[:, :, 1] = 100
        im[600:670, 920:1015] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        prepared, _ = self.vision.prepare(im)
        self.assertEqual(self.vision.deck(prepared)[0], "verified_ok")
        self.assertEqual(self.vision.tips(prepared, 4)[0], "verified_ok")

    def test_clipped_or_wrong_pose_not_reported_as_empty(self):
        self.assertIsNone(self.vision.prepare(np.full((1080, 1920, 3), 255, np.uint8))[0])
        self.assertIsNone(self.vision.prepare(np.zeros((1080, 1920, 3), np.uint8))[0])
        self.assertIsNone(self.vision.prepare(np.zeros((720, 1280, 3), np.uint8))[0])
        im = self.image("train_02_normal")
        moved = cv2.warpAffine(im, np.float32([[1, 0, 70], [0, 1, 30]]), (1920, 1080))
        self.assertIsNone(self.vision.prepare(moved)[0])

    def test_small_camera_translation_is_corrected(self):
        im = self.image("train_06_missing_tips")
        moved = cv2.warpAffine(im, np.float32([[1, 0, 5], [0, 1, -4]]), (1920, 1080))
        prepared, _ = self.vision.prepare(moved)
        self.assertEqual(self.vision.tips(prepared, 8)[1]["empty_rows"], ["B", "D", "G"])

    def test_alarm_time_and_action_follow_available_evidence(self):
        run = load_run("train_06_missing_tips")
        early = replay(run, self.vision, 1)
        late = replay(run, self.vision, 30)
        self.assertTrue(early["timing_review"]["alarm_before_aspiration"])
        self.assertFalse(early["timing_review"]["alarm_before_pickup"])
        self.assertEqual(early["prediction"]["action"], "pause")
        self.assertEqual(late["prediction"]["action"], "call_human")
        self.assertGreater(late["prediction"]["alarm_s"], early["prediction"]["alarm_s"])

    def measurement(self, **kwargs):
        return {"type": "source_measurement", "t_s": 1, "source": "water_2", "calibrated": True,
                "sensor": "synthetic_test_balance", "volume_ul": 3000, "uncertainty_ul": 50,
                "dead_volume_ul": 500, **kwargs}

    def test_insufficient_source_detected_before_motion(self):
        w = self.watcher()
        w.feed(self.measurement())
        p = w.report()["prediction"]
        self.assertEqual((p["fault"], p["action"], p["alarm_s"]), ("low_water", "pause", 1))

    def test_budget_accounts_for_peak_and_twelve_column_sources(self):
        self.assertEqual(budget(6), {"water_2": 8160, "dye": 3200})
        self.assertEqual(budget(12), {"water_2": 9760, "water_3": 8160, "dye": 3200})

    def test_unmeasured_or_uncertain_source_is_not_certified(self):
        for measurement in (self.measurement(calibrated=False), self.measurement(volume_ul=8660, uncertainty_ul=100)):
            w = self.watcher()
            w.feed(measurement)
            self.assertFalse(w.alarms)
            self.assertFalse(w.source_verified)
            self.assertEqual(w.observations[-1]["status"], "not_observable")

    def test_late_source_measurement_does_not_compare_to_initial_budget(self):
        w = self.watcher()
        w.feed({"type": "step_start", "t_s": .5, "command": "aspirate"})
        w.feed(self.measurement())
        self.assertFalse(w.alarms)
        self.assertEqual(w.observations[-1]["status"], "not_observable")

    def test_aggregate_sensor_does_not_certify_eight_tips(self):
        w = self.watcher()
        w.feed({"type": "sensor", "t_s": 1, "tip_detected": True, "door": "closed", "run_status": "running"})
        self.assertFalse(w.observations)

    def test_prefill_requires_external_evidence_before_transfer(self):
        w = self.watcher()
        w.feed({"type": "well_presence", "t_s": 1, "validated": True,
                "sensor": "synthetic_test_probe", "unexpected_wet_wells": ["B2", "D3"]})
        self.assertEqual(w.report()["prediction"]["fault"], "prefilled_wells")
        self.assertEqual(w.alarms[0]["detail"], "B2 D3")

    def test_heartbeat_releases_result_without_future_observations(self):
        w = self.watcher(tip_column=8, processing_delay_s=1)
        w.feed({"type": "photo", "t_s": 0, "checkpoint": "00_start",
                "path": str(PACK / "runs/train_06_missing_tips/photos/00_start.jpg")})
        self.assertFalse(w.alarms)
        w.feed({"type": "tick", "t_s": .5})
        self.assertFalse(w.alarms)
        w.feed({"type": "tick", "t_s": 2})
        self.assertEqual(w.alarms[0]["fault"], "missing_tips")

    def test_outcome_and_labels_do_not_feed_detector(self):
        run = load_run("train_06_missing_tips")
        expected = replay(run, self.vision, 1)["prediction"]
        changed = copy.deepcopy(run)
        changed["info"]["label"] = {"fault": "normal"}
        changed["info"]["run_status"] = "failed"
        self.assertEqual(replay(changed, self.vision, 1)["prediction"], expected)

    def test_bad_measurements_and_time_order_rejected(self):
        w = self.watcher()
        with self.assertRaises(ValueError):
            w.feed(self.measurement(volume_ul=float("nan")))
        with self.assertRaises(ValueError):
            w.feed({"type": "tick", "t_s": 0})


if __name__ == "__main__":
    unittest.main()
