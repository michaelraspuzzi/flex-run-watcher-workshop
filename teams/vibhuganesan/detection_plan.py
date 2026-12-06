"""Protocol expectations, evidence checks and external measurement contracts.

Plan is independently encoded from the workshop serial_dilution.py (wet, copy on,
two mix repetitions), not reconstructed from observed commands or fault labels.
"""
import math
from protocol_profiles import CURRENT, PROFILES, select_profile

LIQUID = {"aspirate", "dispense", "blowout", "mix"}
CORE = LIQUID | {"pickUpTip", "dropTip"}
SLOTS = {"Dilution plate": "D1", "Copy plate": "D3", "Dye and water": "D2",
         "Tips C1": "C1", "Tips B1": "B1", "Tips A1": "A1"}
EXPECTED = {"A1": "opentrons_flex_96_tiprack_1000ul", "B1": "opentrons_flex_96_tiprack_1000ul",
            "C1": "opentrons_flex_96_tiprack_1000ul", "D1": "nest_96_wellplate_2ml_deep",
            "D2": "nest_12_reservoir_15ml", "D3": "corning_96_wellplate_360ul_flat", "A3": "trash_bin"}


def finite(x):
    value = float(x)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Measurements must be finite and nonnegative")
    return value


def expected_steps(columns, tip_column, profile=None):
    profile = profile or PROFILES[CURRENT]
    plan = []
    rack = ("C1", "B1", "A1")[(tip_column - 1) // 12] if tip_column else None
    tip = f"A{(tip_column - 1) % 12 + 1}" if tip_column else None
    def add(command, labware, well, volume=None, **extra):
        plan.append(dict(command=command, labware=labware, well=well, volume_ul=volume, **extra))
    def mix(well):
        for _ in range(profile.mix_reps):
            add("aspirate", "Dilution plate", well, 150)
            add("dispense", "Dilution plate", well, 150)
    add("pickUpTip", f"Tips {rack}" if rack else None, tip)
    targets = list(range(2, columns + 1))
    for k in range(0, len(targets), profile.water_batch):
        batch = targets[k:k+profile.water_batch]
        src = "A2" if batch[0] <= 7 else "A3"
        add("aspirate", "Dye and water", src, 200 * len(batch) + profile.extra_ul)
        for col in batch:
            add("dispense", "Dilution plate", f"A{col}", 200)
        if profile.water_blowout == "source":
            add("blowout", "Dye and water", src)
        else:
            add("blowout", "Dilution plate", f"A{batch[-1]}")
    add("aspirate", "Dye and water", "A1", 400)
    add("dispense", "Dilution plate", "A1", 400)
    mix("A1")
    for col in range(1, columns):
        add("aspirate", "Dilution plate", f"A{col}", 200)
        add("dispense", "Dilution plate", f"A{col+1}", 200)
        mix(f"A{col+1}")
        add("blowout", "Dilution plate", f"A{col+1}")
    add("aspirate", "Dilution plate", f"A{columns}", 200)
    add("dispense", "Dye and water", "A12", 200)
    add("blowout", "Dye and water", "A12")
    for col in reversed(range(1, columns+1)):
        add("aspirate", "Dilution plate", f"A{col}", 100)
        add("dispense", "Copy plate", f"A{col}", 100)
        add("blowout", "Copy plate", f"A{col}")
    add("dropTip", f"Tips {rack}" if rack else None, tip)
    return plan


class DetectionPlan:
    def __init__(self, run, columns, tip_column, profile_id=None, allow_candidate=False):
        if tip_column is not None and (type(tip_column) is not int or not 1 <= tip_column <= 36):
            raise ValueError("tip_column must be 1..36")
        self.run, self.columns, self.tip_column = run, columns, tip_column
        self.profile = select_profile(columns, profile_id, allow_candidate)
        self.plan = expected_steps(columns, tip_column, self.profile) if self.profile else []
        self.index, self.sequence_valid = 0, self.profile is not None
        self.profile_reported = False
        self.phase = "preflight"
        self.uncertain = False
        self.current = None
        self.completed = []
        self.touched = set()
        self.event_ids = set()
        self.command_ids = set()
        self.timeouts = set()
        self.last_command = None
        self.tips_verified = False

    def context(self):
        return {"phase": self.phase, "execution_uncertain": self.uncertain,
                "protocol_profile": self.profile.describe() if self.profile else None,
                "sequence_comparison": {"valid": self.sequence_valid, "matched_operations": self.index,
                                        "expected_operations": len(self.plan),
                                        "diagnostic_only": bool(self.profile and not self.profile.approved_basis)},
                "current_command": dict(self.current) if self.current else None,
                "last_completed_command": self.completed[-1] if self.completed else None,
                "potentially_affected_wells": sorted(self.touched),
                "tip_rack": ("C1", "B1", "A1")[(self.tip_column-1)//12] if self.tip_column else None,
                "tip_column": (self.tip_column-1)%12+1 if self.tip_column else None,
                "volume_basis": "Commands only; no physical transferred volume inferred."}

    def accept(self, e, t):
        """Return rejection reason; no state mutation from stale/wrong-run events."""
        if e.get("run_id", self.run) != self.run:
            return "Event belongs to a different run."
        if "observed_at_s" in e:
            observed = float(e["observed_at_s"])
            if not math.isfinite(observed) or observed > t or t-observed > 5:
                return "Observation time is invalid or more than five seconds old."
        identity = e.get("event_id")
        if identity is not None:
            if identity in self.event_ids:
                return "Duplicate event ID."
            self.event_ids.add(identity)
        return None

    def consume(self, e, t):
        """Yield (check, status, evidence, fault, detail). Missing evidence is not a fault."""
        out = []
        def emit(check, status, evidence, fault=None, detail=""):
            if self.profile and not self.profile.approved_basis and check in (
                    "command_sequence", "protocol_config", "incomplete_run", "remaining_source", "destination_measurement"):
                evidence = {**evidence, "candidate_result": status, "profile": self.profile.id,
                            "reason": "Diagnostic comparison to an unconfirmed recorded protocol; not an approved expectation.",
                            "diagnostic_evidence": evidence}
                status, fault = "not_observable", None
            out.append((check, status, evidence, fault, detail))
        kind = e["type"]
        if (not self.profile or not self.profile.approved_basis) and not self.profile_reported:
            self.profile_reported = True
            emit("protocol_profile", "not_observable", {"reason": "No confirmed protocol profile selected. Candidate comparisons, if enabled, are diagnostic only."})
        if kind in ("step_start", "proposed_step"):
            command = e["command"]
            if kind == "step_start":
                cid = e.get("command_id")
                if cid is not None and cid in self.command_ids:
                    self.uncertain = True
                    emit("duplicate_command", "fault_detected", {"reason": "Command ID started more than once.", "target": cid}, "other")
                    return out
                if cid is not None:
                    self.command_ids.add(cid)
                if self.current:
                    self.uncertain = True
                    emit("interrupted_command", "fault_detected", {"reason": "New command began without completion of the prior command."}, "other")
                self.current = dict(e)
                if command == "pickUpTip":
                    self.tips_verified = False
                    if self.phase == "preflight":
                        self.phase = "pickup"
                elif command in LIQUID:
                    if self.phase in ("preflight", "pickup"):
                        self.phase = "aspiration_started"
                    if command in ("dispense", "mix", "blowout"):
                        self.phase = "destination_contact_possible"
                        slot = SLOTS.get(e.get("labware"), e.get("labware", "unknown_labware"))
                        well = e.get("well")
                        if well and well.startswith("A") and well[1:].isdigit() and slot in ("D1", "D3"):
                            self.touched.update(f"{slot}:{r}{well[1:]}" for r in "ABCDEFGH")
                        else:
                            self.touched.add(f"{slot}:{well or 'unknown_well'}")
            if command in CORE and self.sequence_valid:
                expected = self.plan[self.index] if self.index < len(self.plan) else None
                if any(k not in e for k in ("labware", "well", "volume_ul")):
                    self.sequence_valid = False
                    emit("command_sequence", "not_observable", {"reason": "Missing command location/volume metadata; sequence comparison disabled."})
                else:
                    actual = {k: e[k] for k in ("command", "labware", "well", "volume_ul")}
                    actual["volume_ul"] = finite(actual["volume_ul"]) if actual["volume_ul"] not in (None, "") else None
                    mismatches = [] if expected else ["unexpected_extra_operation"]
                    if expected:
                        mismatches = [k for k in actual if expected[k] is not None and actual[k] != expected[k]]
                    if mismatches:
                        emit("command_sequence", "fault_detected", {"reason": "Operation differs from the approved workshop sequence.",
                             "expected": expected, "actual": actual, "mismatches": mismatches, "target": actual}, "other")
                        if kind == "step_start":
                            self.sequence_valid = False
                    elif kind == "step_start":
                        self.index += 1
        elif kind == "step_end":
            if self.current and (e.get("command_id") is not None and self.current.get("command_id") != e["command_id"] or self.current["command"] != e["command"]):
                self.uncertain = True
                emit("completion_mismatch", "fault_detected", {"reason": "Completion does not match the in-flight command."}, "other")
            elif self.current:
                if e.get("status") == "succeeded":
                    self.completed.append({**self.current, "end_s": t, "status": "command_succeeded_physical_outcome_unverified"})
                else:
                    self.uncertain = self.uncertain or self.current["command"] in LIQUID
                self.last_command = self.current
                self.current = None
        elif kind == "tick":
            if self.current and self.current.get("timeout_s") is not None:
                limit = finite(self.current["timeout_s"])
                key = self.current.get("command_id", self.current["t_s"])
                if t-self.current["t_s"] > limit and key not in self.timeouts:
                    self.timeouts.add(key)
                    self.uncertain = True
                    emit("command_timeout", "fault_detected", {"reason": "Host-specified command duration exceeded; completion is unresolved.", "target": self.current}, "other")
        elif kind == "run_end":
            if self.current or e.get("status") == "succeeded" and self.sequence_valid and self.index != len(self.plan):
                self.uncertain = True
                emit("incomplete_run", "fault_detected", {"reason": "Run ended with unfinished or missing operations."}, "other")
        elif kind == "protocol_config":
            if not self.profile:
                emit("protocol_config", "not_observable", {"reason": "Select a confirmed protocol profile first."})
                return out
            expected = {"columns": self.columns, "tip_column": self.tip_column, "dry_test": False, "copy_step": True, "mix_reps": self.profile.mix_reps}
            if "profile_id" in e and e["profile_id"] != self.profile.id:
                emit("protocol_config", "fault_detected", {"reason": "Host profile identity differs from selected profile.", "expected": self.profile.id, "actual": e["profile_id"]}, "other")
                return out
            actual = e.get("parameters", {})
            missing = [k for k in expected if k not in actual]
            mismatch = [k for k in expected if k in actual and expected[k] is not None and actual[k] != expected[k]]
            if mismatch:
                emit("protocol_config", "fault_detected", {"reason": "Loaded parameters conflict with the configured workshop protocol.",
                     "expected": expected, "actual": actual, "mismatches": mismatch}, "other")
            elif missing:
                emit("protocol_config", "not_observable", {"reason": "Incomplete loaded-parameter evidence.", "missing": missing})
            else:
                emit("protocol_config", "verified_ok", {"scope": "Configured parameters only; code identity and offsets not verified."})
        elif kind == "deck_observation":
            if e.get("validated") is not True or not e.get("sensor"):
                emit("deck_identity", "not_observable", {"reason": "External identity/pose observation needs validation and provenance."})
            else:
                for slot, observed in e.get("slots", {}).items():
                    if observed.get("visible") is not True:
                        emit("deck_identity", "not_observable", {"target": slot, "reason": "Slot is not visible."})
                    elif "labware" not in observed:
                        emit("deck_identity", "not_observable", {"target": slot, "reason": "Missing identity evidence."})
                    elif observed["labware"] != EXPECTED.get(slot) or any(observed.get(k) is False for k in ("seated", "orientation_ok", "clearance_ok")):
                        emit("deck_identity", "fault_detected", {"target": slot, "expected": EXPECTED.get(slot), "observed": observed,
                             "reason": "Labware identity or placement conflicts with expected setup."}, "other")
                    else:
                        emit("deck_identity", "verified_ok", {"target": slot, "observed": observed, "scope": "Only supplied fields verified."})
        elif kind == "source_reading":
            if e.get("calibrated") is not True or not e.get("sensor") or not self.sequence_valid or self.current:
                emit("remaining_source", "not_observable", {"reason": "Requires calibrated reading, valid sequence and no in-flight command."})
            elif "observed_at_s" in e and any(c["command"] in LIQUID and c["end_s"] > float(e["observed_at_s"]) for c in self.completed):
                emit("remaining_source", "not_observable", {"reason": "Liquid handling occurred after this measurement; acquire a fresh reading at the held command position."})
            else:
                source = e["source"]
                well = {"water_2": "A2", "water_3": "A3", "dye": "A1"}.get(source)
                if well is None:
                    raise ValueError("Unknown source")
                withdrawn, peak = 0., 0.
                for step in self.plan[self.index:]:
                    if step["labware"] == "Dye and water" and step["well"] == well:
                        if step["command"] == "aspirate":
                            withdrawn += step["volume_ul"] * 8
                            peak = max(peak, withdrawn)
                        # Do not credit future blowout returns as measured source
                        # volume. Summing future withdrawals is conservative.
                v, u, dead = [finite(e[k]) for k in ("volume_ul", "uncertainty_ul", "dead_volume_ul")]
                required = peak + dead if peak > 0 else 0
                data = {"source": source, "target": f"D2:{well}", "required_ul": required,
                        "measured_ul": v, "uncertainty_ul": u, "sensor": e["sensor"]}
                if v+u < required:
                    emit("remaining_source", "fault_detected", data, "low_dye" if source == "dye" else "low_water")
                else:
                    emit("remaining_source", "verified_ok" if v-u >= required else "not_observable", data)
        elif kind in ("transfer_measurement", "destination_measurement"):
            if e.get("calibrated") is not True or not e.get("sensor"):
                emit(kind, "not_observable", {"reason": "Requires calibrated independent measurement and sensor provenance."})
            elif kind == "transfer_measurement":
                command = next((c for c in self.completed if c.get("command_id") == e.get("command_id") and e.get("command_id") is not None), None)
                if not command or command["command"] != "dispense" or command.get("volume_ul") in (None, ""):
                    emit(kind, "not_observable", {"reason": "Measurement cannot be matched to a completed dispense."})
                else:
                    actual, uncertainty, tolerance = [finite(e[k]) for k in ("volume_ul_per_channel", "uncertainty_ul", "tolerance_ul")]
                    expected = finite(command["volume_ul"])
                    channels = e.get("channels", [])
                    if not channels or any(c not in "ABCDEFGH" or len(c) != 1 for c in channels):
                        raise ValueError("Transfer measurement requires explicit channel coverage")
                    difference = abs(actual-expected)
                    status = "fault_detected" if difference-uncertainty > tolerance else "verified_ok" if difference+uncertainty <= tolerance else "not_observable"
                    emit(kind, status, {"target": {"labware": command["labware"], "well": command["well"], "channels": channels},
                         "expected_ul_per_channel": expected, "measured_ul_per_channel": actual,
                         "reason": "Independent delivered-volume check; scope limited to reported channels."}, "other" if status == "fault_detected" else None)
            else:
                following = self.plan[self.index] if self.sequence_valid and self.index < len(self.plan) else None
                target = f"{SLOTS.get(following['labware'])}:{following['well']}" if following else None
                if self.current or not following or following["command"] != "dispense" or e["target"] != target:
                    emit(kind, "not_observable", {"reason": "Capacity reading is not tied to the next planned dispense."})
                else:
                    volumes = e.get("well_volumes_ul", {})
                    if set(volumes) != set("ABCDEFGH"):
                        emit(kind, "not_observable", {"reason": "Capacity check requires measured volumes for all eight destination rows."})
                        return out
                    v = max(finite(x) for x in volumes.values())
                    u, capacity, margin = [finite(e[k]) for k in ("uncertainty_ul", "capacity_ul", "margin_ul")]
                    status = "fault_detected" if v-u+following["volume_ul"] > capacity-margin else "verified_ok" if v+u+following["volume_ul"] <= capacity-margin else "not_observable"
                    emit(kind, status, {"target": target, "well_volumes_ul": volumes, "reason": "Destination capacity checked for all eight rows of the next dispense."}, "other" if status == "fault_detected" else None)
        return out

    def coverage(self):
        return {
            "D01": "implemented: narrow D1/D3 appearance check",
            "D02_D03": "external validated deck identity/pose input; automatic broad classifier unavailable",
            "D04_E01_E03_E05": "approved wet-protocol command sequence; physical identity/mixing/outcome not verified",
            "T01_T02": "implemented: C1 rack occupancy",
            "T03": "per-channel video prototype and validated external attachment input; real video calibration/validation pending",
            "T04_E02": "external delivered-volume measurements; leak/blockage cause unresolved",
            "T05_L03_E04": "not observable: tip cleanliness, reagent identity and invisible carryover; gross spill detector unavailable",
            "L01": "calibrated volume/height input; no recorded readings or integrated live sensor",
            "L02": "fresh remaining-source reading plus valid command position; no recorded readings",
            "L04": "external well-presence input; clear prefills not camera-verified",
            "L05": "calibrated destination input; no recorded readings",
            "L06": "not observable: no validated bubble/immersion detector",
            "R01": "failed commands; timeouts only with host-specified timeout_s",
            "R02": "door/run event check; collision/physical intervention detector unavailable",
            "R03": "command ID, completion and interruption consistency; no automatic recovery",
            "M01": "camera alignment, clipping/darkness; limited blur check, not full occlusion recognition",
            "M02": "optional run/event IDs and observed_at_s freshness; no claim of absent-stream detection",
            "M03": "domain-dependent evidence may remain unknown; no general OOD classifier",
            "M04": "timed recommendations; host acknowledgment and real stop latency unmeasured"}
