"""Boundary, timing and trust tests. Synthetic fixtures do not validate vision."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from catch_respond import PACK, Watcher, budget, load_run, replay_events
from detection_plan import DetectionPlan
from liquid_height import to_source_reading, LABWARE
from protocol_profiles import CURRENT, LEGACY
from video_inspection import TipInspector, VideoTimeline, consensus, quality


class ProfileTests(unittest.TestCase):
    def test_twelve_requires_selection_and_current_supports_twelve(self):
        self.assertFalse(DetectionPlan("run", 12, 3).sequence_valid)
        m = DetectionPlan("run", 12, 3, CURRENT)
        self.assertTrue(m.sequence_valid)
        self.assertEqual(m.plan[1]["volume_ul"], 620)
        with self.assertRaises(ValueError):
            DetectionPlan("run", 12, 3, "made-up")
        with self.assertRaises(ValueError):
            DetectionPlan("run", 7, 3)

    def test_candidate_is_explicit_and_cannot_diagnose_fault(self):
        with self.assertRaises(ValueError):
            DetectionPlan("run", 12, 3, LEGACY)
        m = DetectionPlan("run", 12, 3, LEGACY, True)
        out = m.consume({"type": "proposed_step", "command": "aspirate", "labware": "Dye and water", "well": "A2", "volume_ul": 999}, 0)
        comparison = next(o for o in out if o[0] == "command_sequence")
        self.assertEqual(comparison[1], "not_observable")
        self.assertEqual(comparison[2]["candidate_result"], "fault_detected")
        self.assertIsNone(comparison[3])

    def test_profile_specific_water_mix_and_budget(self):
        m = DetectionPlan("run", 12, 3, LEGACY, True)
        self.assertEqual([(s["command"], s["labware"], s["well"], s["volume_ul"]) for s in m.plan[1:4]],
                         [("aspirate", "Dye and water", "A2", 200), ("dispense", "Dilution plate", "A2", 200), ("blowout", "Dilution plate", "A2", None)])
        self.assertEqual(sum(s["command"] == "aspirate" and s["volume_ul"] == 150 for s in m.plan), 36)
        self.assertEqual(budget(12, LEGACY, True), {"water_2": 9600, "water_3": 8000, "dye": 3200})

    def test_selected_current_detects_wrong_proposed_water_transfer(self):
        m = DetectionPlan("run", 12, 3, CURRENT)
        m.consume({"type": "step_start", "t_s": 0, "command_id": "p", **m.plan[0]}, 0)
        m.consume({"type": "step_end", "command": "pickUpTip", "command_id": "p", "status": "succeeded"}, 1)
        out = m.consume({"type": "proposed_step", **m.plan[1], "volume_ul": 200}, 2)
        self.assertEqual(out[0][3], "other")
        self.assertEqual(m.index, 1)

    @unittest.skipUnless((PACK/"runs/train_01_normal_12col/steps.csv").is_file(), "Requires workshop pack")
    def test_recording_matches_candidate_but_not_supplied_profile(self):
        run = load_run("train_01_normal_12col")
        candidate = DetectionPlan(run["name"], 12, 3, LEGACY, True)
        current = DetectionPlan(run["name"], 12, 3, CURRENT)
        results, deviations = [], []
        for e in replay_events(run):
            results.extend(candidate.consume(e, e["t_s"]))
            deviations.extend(current.consume(e, e["t_s"]))
        self.assertEqual(candidate.index, len(candidate.plan))
        self.assertFalse(any(o[0] == "command_sequence" for o in results))
        self.assertTrue(any(o[0] == "command_sequence" and o[3] for o in deviations))


class MeasurementTests(unittest.TestCase):
    def reading(self, **changes):
        return {"type": "liquid_height", "t_s": 1, "observed_at_s": 1, "status": "ok", "source": "water_2", "target": "D2:A2",
                "sensor": "synthetic_height", "measurement_id": "sample1", "calibrated": True, "labware": LABWARE,
                "height_mm": 3, "height_uncertainty_mm": .1, "channels": ["A", "H"],
                "calibration": {"id": "synthetic-curve", "validated": True, "sensor": "synthetic_height", "labware": LABWARE,
                                "target": "D2:A2", "points_mm_ul": [[0, 0], [5, 5000], [15, 15000]],
                                "volume_uncertainty_ul": 50, "dead_volume_ul": 500}, **changes}

    def test_height_bounds_and_early_low_water_action(self):
        e, reason = to_source_reading(self.reading())
        self.assertIsNone(reason)
        self.assertEqual(e["volume_ul"], 3000)
        self.assertAlmostEqual(e["uncertainty_ul"], 150)
        w = Watcher("run", vision=object())
        w.feed(self.reading())
        self.assertEqual((w.alarms[0]["fault"], w.alarms[0]["action"]), ("low_water", "pause"))
        self.assertFalse(w.detector.tips_verified)

    def test_sufficient_and_threshold_crossing_are_distinct(self):
        for height, expected in ((11, "verified_ok"), (8.82, "not_observable")):
            w = Watcher("run", vision=object())
            w.feed(self.reading(height_mm=height))
            self.assertEqual(w.observations[-1]["status"], expected)
            self.assertFalse(w.alarms)

    def test_failed_out_of_range_wrong_target_and_no_calibration_abstain(self):
        for changes in ({"status": "no_surface"}, {"height_mm": 16}, {"height_mm": float("nan")},
                        {"target": "D2:A3"}, {"calibrated": False}, {"channels": []}, {"calibration": {}}):
            with self.subTest(changes=changes):
                w = Watcher("run", vision=object())
                w.feed(self.reading(**changes))
                self.assertEqual(w.observations[-1]["status"], "not_observable")
                self.assertFalse(w.alarms)

    def test_nonmonotonic_curve_abstains(self):
        event = self.reading()
        event["calibration"]["points_mm_ul"] = [[0,0], [5,5000], [4,6000]]
        self.assertIsNone(to_source_reading(event)[0])

    def test_reading_before_completed_aspiration_cannot_certify_remaining(self):
        w = Watcher("run", tip_column=3, vision=object())
        for i in (0, 1):
            step = w.detector.plan[i]
            w.feed({"type": "step_start", "t_s": i*2, "command_id": str(i), **step})
            w.feed({"type": "step_end", "t_s": i*2+1, "command_id": str(i), "command": step["command"], "status": "succeeded"})
        w.feed(self.reading(t_s=4, observed_at_s=1, height_mm=11))
        self.assertEqual(w.observations[-1]["status"], "not_observable")
        self.assertIn("after this measurement", w.observations[-1]["evidence"]["reason"])

    def picked_up(self):
        w = Watcher("run", tip_column=3, vision=object())
        w.feed({"type": "step_start", "t_s": 0, "command_id": "pickup", **w.detector.plan[0]})
        w.feed({"type": "step_end", "t_s": 1, "command_id": "pickup", "command": "pickUpTip", "status": "succeeded"})
        return w

    def inspection(self, **changes):
        return {"type": "tip_inspection", "t_s": 2, "observed_at_s": 1.8, "pickup_command_id": "pickup",
                "validated": True, "validation_id": "synthetic-validation", "clock_verified": True, "sensor": "synthetic-camera",
                "channels": dict.fromkeys("ABCDEFGH", "present"), **changes}

    def test_partial_visible_missing_tip_can_alarm_without_certifying_hidden_rows(self):
        w = self.picked_up()
        states = dict.fromkeys("ABCDEFGH", "unobservable")
        states["B"] = "absent"
        w.feed(self.inspection(channels=states))
        self.assertEqual(w.alarms[0]["detail"], "B")
        self.assertFalse(w.detector.tips_verified)
        self.assertEqual(len(w.observations[-1]["evidence"]["unobservable_rows"]), 7)

    def test_unknown_or_unvalidated_tips_never_become_missing(self):
        for changes in ({"validated": False}, {"clock_verified": False}, {"pickup_command_id": "wrong"},
                        {"observed_at_s": .5}, {"channels": dict.fromkeys("ABCDEFGH", "unobservable")}):
            w = self.picked_up()
            w.feed(self.inspection(**changes))
            self.assertFalse(w.alarms)
            self.assertFalse(w.detector.tips_verified)
            self.assertEqual(w.observations[-1]["status"], "not_observable")

    def test_new_unknown_inspection_revokes_prior_attachment_verification(self):
        w = self.picked_up()
        w.feed(self.inspection())
        self.assertTrue(w.detector.tips_verified)
        w.feed(self.inspection(t_s=2.1, validated=False))
        self.assertFalse(w.detector.tips_verified)


class VideoTests(unittest.TestCase):
    def test_unconfigured_or_clipped_view_abstains(self):
        inspector = TipInspector()
        for image in (None, np.full((48, 64, 3), 255, np.uint8)):
            result = inspector.assess(image, "iphone")
            self.assertEqual({r["state"] for r in result["channels"].values()}, {"unobservable"})
            self.assertFalse(result["validated"])
            self.assertFalse(quality(image)["usable"])

    def test_temporal_consensus_requires_repetition_without_conflict(self):
        frame = {"channels": {r: {"state": "present"} for r in "ABCDEFGH"}}
        self.assertEqual(consensus([frame, frame])["A"], "unobservable")
        self.assertEqual(consensus([frame, frame, frame])["A"], "present")
        other = copy.deepcopy(frame)
        other["channels"]["A"]["state"] = "absent"
        self.assertEqual(consensus([frame, frame, frame, other])["A"], "unobservable")

    def test_video_segments_gaps_and_no_future_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for name in ("a.avi", "b.avi"):
                writer = cv2.VideoWriter(str(path/name), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
                self.assertTrue(writer.isOpened())
                for k in range(10):
                    writer.write(np.full((48,64,3), 50+k*10, np.uint8))
                writer.release()
            (path/"info.json").write_text(json.dumps({"robot_video_parts": [
                {"file": "a.avi", "starts_at_s": 2}, {"file": "b.avi", "starts_at_s": 4}]}))
            timeline = VideoTimeline(path, "robot")
            for t in (1, 3.5, 5):
                self.assertIsNone(timeline.frame(t)[0])
            image, record = timeline.frame(4.29)
            self.assertIsNotNone(image)
            self.assertEqual(record["file"], "b.avi")
            self.assertEqual(record["frame_index"], 2)
            self.assertLessEqual(record["frame_s"], 4.29)


if __name__ == "__main__":
    unittest.main()
