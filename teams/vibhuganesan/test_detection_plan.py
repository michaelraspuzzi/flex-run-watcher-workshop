import unittest
from detection_plan import DetectionPlan, expected_steps, EXPECTED
from response_policy import recommend


class PlanTests(unittest.TestCase):
    def monitor(self):
        return DetectionPlan("test", 6, 8)

    def start(self, m, i, **changes):
        e = {"type": "step_start", "t_s": i*2., "command_id": str(i), **m.plan[i], **changes}
        return m.consume(e, e["t_s"])

    def complete(self, m, i):
        return m.consume({"type": "step_end", "command": m.plan[i]["command"], "command_id": str(i), "status": "succeeded"}, i*2.+1)

    def test_expected_sequence_completes_without_alarm(self):
        m = self.monitor()
        for i in range(len(m.plan)):
            self.assertFalse(self.start(m, i))
            self.assertFalse(self.complete(m, i))
        self.assertFalse(m.consume({"type": "run_end", "status": "succeeded"}, 999))
        self.assertEqual(m.index, len(m.plan))

    def test_wrong_proposed_destination_detected_before_command(self):
        m = self.monitor()
        i = 0
        while m.plan[i]["command"] != "dispense":
            self.start(m, i); self.complete(m, i); i += 1
        out = m.consume({"type": "proposed_step", **m.plan[i], "well": "A12"}, 10)
        self.assertEqual(out[0][3], "other")
        self.assertEqual(m.index, i)
        self.assertIsNone(m.current)

    def test_duplicate_omission_volume_and_order_changes(self):
        for changes in ({"command": "dispense"}, {"volume_ul": 999}, {"well": "A12"}, {"labware": "Copy plate"}):
            with self.subTest(changes=changes):
                m = self.monitor(); self.start(m, 0); self.complete(m, 0)
                out = self.start(m, 1, **changes)
                self.assertTrue(any(o[0] == "command_sequence" and o[3] == "other" for o in out))

    def test_duplicate_command_id_and_interruption(self):
        m = self.monitor(); self.start(m, 0); self.complete(m, 0)
        self.assertEqual(self.start(m, 0)[0][0], "duplicate_command")
        self.assertTrue(m.uncertain)
        m = self.monitor(); self.start(m, 0)
        self.assertTrue(any(o[0] == "interrupted_command" for o in self.start(m, 1)))

    def test_failed_dispense_still_marks_potentially_affected_wells(self):
        m = self.monitor()
        for i in (0, 1): self.start(m, i); self.complete(m, i)
        self.start(m, 2)
        m.consume({"type": "step_end", "command": "dispense", "command_id": "2", "status": "failed"}, 5)
        self.assertTrue(m.uncertain)
        self.assertEqual(m.touched, {f"D1:{r}2" for r in "ABCDEFGH"})

    def test_timeout_is_explicit_and_emitted_once(self):
        m = self.monitor(); self.start(m, 0, timeout_s=5)
        self.assertFalse(m.consume({"type": "tick"}, 4))
        self.assertEqual(m.consume({"type": "tick"}, 6)[0][0], "command_timeout")
        self.assertFalse(m.consume({"type": "tick"}, 7))

    def test_run_end_detects_missing_tail(self):
        m = self.monitor(); self.start(m, 0); self.complete(m, 0)
        self.assertEqual(m.consume({"type": "run_end", "status": "succeeded"}, 10)[0][3], "other")

    def test_run_identity_staleness_future_and_duplicate_evidence(self):
        m = self.monitor()
        self.assertIsNotNone(m.accept({"run_id": "wrong"}, 1))
        self.assertIsNotNone(m.accept({"observed_at_s": 1}, 10))
        self.assertIsNotNone(m.accept({"observed_at_s": 11}, 10))
        self.assertIsNone(m.accept({"event_id": "frame-1"}, 1))
        self.assertIsNotNone(m.accept({"event_id": "frame-1"}, 2))

    def test_validated_deck_input_missing_vs_invisible(self):
        m = self.monitor()
        out = m.consume({"type": "deck_observation", "validated": True, "sensor": "synthetic",
                         "slots": {"D1": {"visible": True, "labware": None}, "D3": {"visible": False}}}, 0)
        self.assertEqual(out[0][1], "fault_detected")
        self.assertEqual(out[1][1], "not_observable")

    def test_remaining_source_measurement_is_conservative(self):
        m = self.monitor()
        # Complete pickup + first water trip, through return blowout.
        for i in range(6): self.start(m, i); self.complete(m, i)
        out = m.consume({"type": "source_reading", "source": "water_2", "calibrated": True,
                         "sensor": "synthetic", "volume_ul": 3000, "uncertainty_ul": 10, "dead_volume_ul": 100}, 20)
        self.assertEqual(out[0][2]["required_ul"], 3460)
        self.assertEqual(out[0][3], "low_water")

    def test_exhausted_source_not_a_fault_after_last_use(self):
        m = self.monitor()
        for i in range(len(m.plan)): self.start(m, i); self.complete(m, i)
        out = m.consume({"type": "source_reading", "source": "water_2", "calibrated": True,
                         "sensor": "synthetic", "volume_ul": 0, "uncertainty_ul": 0, "dead_volume_ul": 500}, 999)
        self.assertEqual(out[0][1], "verified_ok")
        self.assertEqual(out[0][2]["required_ul"], 0)

    def test_independent_transfer_evidence_requires_command_and_channels(self):
        m = self.monitor()
        for i in range(3): self.start(m, i); self.complete(m, i)
        e = {"type": "transfer_measurement", "calibrated": True, "sensor": "synthetic",
             "command_id": "2", "volume_ul_per_channel": 100, "uncertainty_ul": 2, "tolerance_ul": 10, "channels": ["B"]}
        out = m.consume(e, 10)
        self.assertEqual(out[0][3], "other")
        self.assertEqual(out[0][2]["target"]["channels"], ["B"])
        self.assertEqual(m.consume({**e, "command_id": "no-such-command"}, 11)[0][1], "not_observable")

    def test_destination_capacity_needs_all_rows_and_next_target(self):
        m = self.monitor()
        for i in range(2): self.start(m, i); self.complete(m, i)
        e = {"type": "destination_measurement", "calibrated": True, "sensor": "synthetic", "target": "D1:A2",
             "well_volumes_ul": {r: 1900 for r in "ABCDEFGH"}, "uncertainty_ul": 5, "capacity_ul": 2000, "margin_ul": 20}
        self.assertEqual(m.consume(e, 10)[0][1], "fault_detected")
        self.assertEqual(m.consume({**e, "well_volumes_ul": {"A": 0}}, 10)[0][1], "not_observable")

    def test_unspecified_twelve_column_version_abstains(self):
        m = DetectionPlan("test", 12, 3)
        out = m.consume({"type": "tick"}, 0)
        self.assertEqual(out[0][1], "not_observable")
        self.assertFalse(m.sequence_valid)

    def test_loaded_config_checked_against_independent_expectations(self):
        m = self.monitor()
        out = m.consume({"type": "protocol_config", "parameters": {"columns": 6, "dry_test": True}}, 0)
        self.assertEqual(out[0][3], "other")
        self.assertIn("dry_test", out[0][2]["mismatches"])

    def test_watcher_routes_new_events_and_rich_response(self):
        from catch_respond import Watcher
        # This path checks command dispatch only and does not require image data.
        w = Watcher("test", tip_column=8, vision=object())
        e = {"type": "proposed_step", "t_s": 0, "command": "pickUpTip", "labware": "Tips C1", "well": "A9", "volume_ul": ""}
        w.feed(e)
        alarm = w.report()["prediction"]
        self.assertEqual(alarm["action"], "pause")
        self.assertEqual(alarm["response_plan"]["target"]["well"], "A9")
        self.assertIsNone(w.detector.current)
        self.assertIn("detection_coverage", w.report())

    def test_response_grounding_and_phase(self):
        m = self.monitor()
        evidence = {"empty_rows": ["B", "D", "G"]}
        p = recommend("missing_tips", "selected_tips", evidence, m.context(), "B D G")
        self.assertEqual(p["target"], {"rack": "C1", "column": 8, "empty_rows": ["B", "D", "G"]})
        self.assertEqual(p["action"], "pause")
        self.assertIn("attachment has not", p["observation"])
        self.start(m, 0); self.complete(m, 0); self.start(m, 1)
        p = recommend("missing_tips", "selected_tips", evidence, m.context())
        self.assertEqual(p["action"], "call_human")
        self.assertIn("No destination delivery", p["reason"])
        self.assertFalse(p["automatic_resume"])
        self.assertFalse(p["retry_eligible"])
        self.assertFalse(p["skip_eligible"])


if __name__ == "__main__":
    unittest.main()
