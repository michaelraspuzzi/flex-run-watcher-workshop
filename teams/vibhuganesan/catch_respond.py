"""Early, evidence-based workshop watcher. NumPy + OpenCV; no robot writes.

Run offline: python catch_respond.py
Stream timestamped JSON events: python catch_respond.py --events events.jsonl
See README.md for the event contract and observability limits.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from detection_plan import DetectionPlan, expected_steps
from protocol_profiles import CURRENT, PROFILES, select_profile
from liquid_height import to_source_reading
from response_policy import recommend

ROOT = Path(__file__).resolve().parent


def resolve_pack():
    """Accept an explicit data root or discover common workshop layouts."""
    configured = os.environ.get("FLEX_WATCHER_PACK")
    if configured:
        return Path(configured).expanduser().resolve()
    for parent in (ROOT, *list(ROOT.parents)[:3]):
        for candidate in (parent, parent / "pack", parent / "flex-run-watcher-pack" / "pack"):
            if (candidate / "runs").is_dir() and (candidate / "tips/grid_C1_zoom.json").is_file():
                return candidate
    return ROOT.parents[1]


PACK = resolve_pack()


def run_names():
    return sorted(p.name for p in (PACK / "runs").iterdir() if p.is_dir())


def load_run(name):
    directory = PACK / "runs" / name
    def rows(filename):
        path = directory / filename
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    photos = list((directory / "photos").glob("*.jpg")) + list(directory.glob("*.jpg"))
    return {"name": name, "info": json.loads((directory / "info.json").read_text(encoding="utf-8")),
            "steps": rows("steps.csv"), "sensors": rows("sensors.csv"),
            "photos": {p.stem: str(p) for p in photos}}

ROWS = "ABCDEFGH"
LIMITS = {
    "source_volume": "No calibrated liquid-level or mass readings in the pack. Add calibrated source-volume sensing; presence alone is insufficient.",
    "prefilled_wells": "Small clear-water prefills are not reliably observable in these views. Scan individual wells with liquid-presence/level sensing.",
    "attached_tips": "Rack occupancy does not verify attachment. Add a validated close-up inspection or individual tip-presence sensors; the aggregate sensor is insufficient.",
    "concentration": "No calibrated color-to-concentration model. Dye hue and illumination may change; no pink/red intensity rule is used.",
}
EXPECTED_DECK = {
    "A1": "opentrons_flex_96_tiprack_1000ul", "B1": "opentrons_flex_96_tiprack_1000ul",
    "C1": "opentrons_flex_96_tiprack_1000ul", "D1": "nest_96_wellplate_2ml_deep",
    "D2": "nest_12_reservoir_15ml", "D3": "corning_96_wellplate_360ul_flat", "A3": "trash_bin",
}


def number(value, name):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def budget(columns, profile_id=CURRENT, allow_candidate=False):
    """Conservative withdrawals: no credit for unmeasured future blowout returns."""
    profile = select_profile(columns, profile_id, allow_candidate)
    if profile is None:
        return {}
    sources = {"A1": "dye", "A2": "water_2", "A3": "water_3"}
    result = {}
    for step in expected_steps(columns, None, profile):
        if step["command"] == "aspirate" and step["labware"] == "Dye and water":
            source = sources[step["well"]]
            result[source] = result.get(source, 0) + step["volume_ul"] * 8
    return result


class Vision:
    """Fixed-camera calibration guarded by a static-deck registration check."""
    def __init__(self, reference=None):
        self.reference = Path(reference or PACK / "runs/train_02_normal/photos/00_start.jpg")
        ref = cv2.imread(str(self.reference), cv2.IMREAD_GRAYSCALE)
        if ref is None:
            raise ValueError(f"Cannot read camera reference: {self.reference}")
        self.anchor = ref[375:575, 945:1090]
        grid = json.loads((PACK / "tips/grid_C1_zoom.json").read_text(encoding="utf-8"))
        self.centers = {k: (960 + (x - 960) / 2, 540 + (y - 540) / 2)
                        for k, (x, y) in grid["centers"].items()}

    def prepare(self, image):
        if image is None or image.shape != (1080, 1920, 3):
            return None, {"reason": "Requires a readable 1920x1080 default robot-camera image."}
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        search = g[363:587, 933:1102]
        scores = cv2.matchTemplate(search, self.anchor, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(scores)
        dx, dy = loc[0] - 12, loc[1] - 12
        if score < .65 or abs(dx) >= 12 or abs(dy) >= 12:
            return None, {"reason": "Camera pose/occlusion outside calibration; recalibrate or inspect manually.", "alignment_score": score}
        aligned = cv2.warpAffine(image, np.float32([[1, 0, -dx], [0, 1, -dy]]), (1920, 1080))
        sharpness = float(cv2.Laplacian(g[375:575, 945:1090], cv2.CV_64F).var())
        if sharpness < 3:
            return None, {"reason": "Static deck details are too blurred for calibrated checks.", "sharpness": sharpness}
        return aligned, {"alignment_score": round(score, 4), "shift_px": [dx, dy]}

    @staticmethod
    def usable(patch):
        # A gain-invariant ratio cannot recover information lost to clipping.
        return (float(np.median(patch)) >= 12 and
                float(np.mean(np.max(patch, axis=2) >= 250)) < .15)

    def deck(self, im):
        boxes = {"D1": (800, 602, 887, 654), "D3": (1042, 613, 1094, 658)}
        values = {}
        for slot, (x0, y0, x1, y1) in boxes.items():
            patch = im[y0:y1, x0:x1]
            if not self.usable(patch):
                return "not_observable", {"reason": f"{slot} too dark or clipped."}
            g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(float)
            values[slot] = float(np.abs(np.diff(g, axis=0)).mean() / (g.mean() + 1))
        # Opaque deep-well side is smooth; clear plate exposes well texture.
        # Both slots must agree; brightness alone is never a plate identity.
        if values["D1"] < .010 and values["D3"] > .018:
            return "verified_ok", values
        if values["D3"] < .010 and values["D1"] > .018:
            return "fault_detected", values
        return "not_observable", {**values, "reason": "Plate texture does not confidently match either arrangement."}

    def tips(self, im, column):
        if column is None or not 1 <= column <= 12:
            return "not_observable", {"reason": "Only rack C1 is calibrated; selected column is missing or belongs to another rack."}
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
        readings, empty, uncertain = {}, [], []
        for row in ROWS:
            x, y = [int(round(v)) for v in self.centers[f"{row}{column}"]]
            p = g[y-3:y+4, x-3:x+4]
            color = im[y-3:y+4, x-3:x+4]
            ratio = float(p[2:5, 2:5].mean() / (np.percentile(p, 85) + 1))
            readings[row] = round(ratio, 4)
            if not self.usable(color) or .38 <= ratio <= .50:
                uncertain.append(row)
            elif ratio < .38:
                empty.append(row)
        return ("fault_detected" if empty else "not_observable" if uncertain else "verified_ok"), {
            "empty_rows": empty, "uncertain_rows": uncertain, "contrast_ratios": readings,
            "scope": "Rack occupancy only; does not establish sterility or attachment."}


class Watcher:
    def __init__(self, name, columns=6, tip_column=None, vision=None, processing_delay_s=1.0,
                 profile_id=None, allow_candidate=False):
        self.name, self.columns, self.tip_column = name, columns, tip_column
        self.detector = DetectionPlan(name, columns, tip_column, profile_id, allow_candidate)
        self.requirements = budget(columns, self.detector.profile.id, allow_candidate) if self.detector.profile else {}
        self.vision = vision or Vision()
        self.delay = number(processing_delay_s, "processing delay")
        if self.delay < 0:
            raise ValueError("processing delay cannot be negative")
        self.last_t = -math.inf
        self.stage = "preflight"
        self.reviews = []
        self.observations, self.alarms, self.gates = [], [], []
        self.source_verified = set()
        self.started = set()
        self.pending = []
        self.compute_ms = []

    def observe(self, t, check, status, evidence, fault=None, detail=""):
        o = {"t_s": round(t, 3), "check": check, "status": status, "evidence": evidence}
        self.observations.append(o)
        if status == "not_observable":
            self.reviews.append({"t_s": round(t, 3), "check": check, "action": "pause",
                                 "reason": evidence.get("reason", "Required evidence is inconclusive."),
                                 "fault_diagnosed": False, "automatic_resume": False,
                                 "instruction": "Request host review before the next affected operation; obtain fresh evidence or documented operator verification."})
        if fault:
            policy = recommend(fault, check, evidence, self.detector.context(), detail)
            alarm = {"run": self.name, "fault": fault, "detail": detail, "alarm_s": round(t, 3),
                     "action": policy["action"], "reason": policy["reason"], "check": check, "stage": self.detector.phase,
                     "response_plan": policy}
            self.alarms.append(alarm)
        return o

    def finish_photo(self, t, result):
        for check, status, evidence, fault, detail in result:
            self.observe(t, check, status, evidence, fault, detail)
        statuses = {x[0]: x[1] for x in result}
        self.gates.append({"t_s": round(t, 3), "before": "pickUpTip",
                           "decision": "pass_visual_checks" if all(statuses.get(k) == "verified_ok" for k in ("deck", "selected_tips")) else "hold_for_review",
                           "note": "Recommendation only. Requires host-controlled hold; does not control the robot or authorize aspiration."})
        self.gates.append({"t_s": round(t, 3), "before": "aspirate", "decision": "hold_for_review",
                           "note": "Before aspiration, verify source sufficiency, attached tips and destination preparation. Visual deck/rack checks alone do not release this hold."})

    def flush(self, t):
        while self.pending and self.pending[0][0] <= t:
            due, result = self.pending.pop(0)
            self.finish_photo(due, result)

    def feed(self, event):
        t = number(event["t_s"], "t_s")
        if t < self.last_t:
            raise ValueError("Events must be in nondecreasing acquisition/availability time order")
        rejection = self.detector.accept(event, t)
        if rejection:
            self.observe(t, "event_integrity", "not_observable", {"reason": rejection})
            return
        self.flush(t)
        self.last_t = t
        kind = event["type"]
        if kind == "liquid_height":
            converted, reason = to_source_reading(event)
            if converted is None:
                self.observe(t, "liquid_height", "not_observable", {"reason": reason})
                return
            for check, status, evidence, fault, detail in self.detector.consume(converted, t):
                self.observe(t, check, status, {**evidence, "height_measurement": converted}, fault, detail)
            return
        if kind == "tip_inspection":
            self.inspect_tips(event, t)
            return
        for observation in self.detector.consume(event, t):
            self.observe(t, *observation)
        if kind in ("proposed_step", "run_end", "protocol_config", "deck_observation", "source_reading", "transfer_measurement", "destination_measurement"):
            return
        if kind == "tick":
            return  # Host heartbeat advances pending photo results without future data.
        elif kind == "photo":
            if event.get("checkpoint") != "00_start":
                return  # No uncalibrated dye-color claims from later photos.
            before = time.perf_counter()
            im, evidence = self.vision.prepare(cv2.imread(str(event["path"])))
            result = []
            if im is None:
                result = [(k, "not_observable", evidence, None, "") for k in ("deck", "selected_tips")]
            else:
                status, e = self.vision.deck(im)
                result.append(("deck", status, {**evidence, **e}, "plates_swapped" if status == "fault_detected" else None, "D1 D3"))
                status, e = self.vision.tips(im, self.tip_column)
                empty = e.get("empty_rows", [])
                fault = ("tip_miss" if len(empty) == 8 else "missing_tips") if empty else None
                result.append(("selected_tips", status, {**evidence, **e}, fault, " ".join(empty) if fault == "missing_tips" else ""))
            elapsed = time.perf_counter() - before
            self.compute_ms.append(round(elapsed * 1000, 2))
            self.pending.append((t + max(self.delay, elapsed), result))
            self.pending.sort(key=lambda x: x[0])
        elif kind == "step_start":
            command = event["command"]
            self.started.add(command)
            if command == "pickUpTip" and self.stage == "preflight":
                self.stage = "pickup"
            if command in ("aspirate", "dispense", "mix", "blowout"):
                self.stage = "liquid_handling"
            if command == "aspirate":
                missing = sorted(set(self.requirements) - self.source_verified)
                if missing and not any(g.get("before") == "aspirate" for g in self.gates):
                    self.gates.append({"t_s": t, "before": "aspirate", "decision": "hold_for_review",
                                       "note": "Source sufficiency not verified: " + ", ".join(missing) + ". This is missing evidence, not a diagnosed low-volume fault."})
        elif kind == "step_end":
            if event.get("status") == "failed":
                fault = "tip_miss" if event.get("command") == "pickUpTip" else "other"
                self.observe(t, "command_failure", "fault_detected", {"error": event.get("error", "")}, fault)
        elif kind == "sensor":
            if event.get("door") == "open" and event.get("run_status") == "running":
                self.observe(t, "door", "fault_detected", {"door": "open"}, "other")
            # tip_detected=True deliberately never certifies eight attached tips.
        elif kind == "source_measurement":
            if not self.detector.profile or not self.detector.profile.approved_basis:
                self.observe(t, "source_measurement", "not_observable", {"reason": "Source budget requires a confirmed protocol profile."})
                return
            source = event["source"]
            if source not in self.requirements:
                raise ValueError(f"Unexpected source {source}")
            # Accept only pre-transfer measurements so an initial budget is not
            # incorrectly compared to a depleted source later in the run.
            if self.stage == "liquid_handling":
                self.observe(t, source, "not_observable", {"reason": "Initial-budget measurement arrived after liquid handling began; operator reconciliation required."})
                return
            fields = ("volume_ul", "uncertainty_ul", "dead_volume_ul")
            if event.get("calibrated") is not True or not event.get("sensor") or any(k not in event for k in fields):
                self.observe(t, source, "not_observable", {"reason": "Requires calibrated volume, uncertainty, dead volume and sensor provenance."})
                return
            volume, uncertainty, dead = [number(event[k], k) for k in fields]
            if min(volume, uncertainty, dead) < 0:
                raise ValueError("Volume, uncertainty and dead volume must be nonnegative")
            required = self.requirements[source] + dead
            e = {**{k: event[k] for k in fields}, "sensor": event["sensor"], "source": source, "required_ul": required}
            self.source_verified.discard(source)
            if volume + uncertainty < required:
                self.observe(t, source, "fault_detected", e, "low_dye" if source == "dye" else "low_water")
            elif volume - uncertainty >= required:
                self.source_verified.add(source)
                self.observe(t, source, "verified_ok", e)
            else:
                self.observe(t, source, "not_observable", {**e, "reason": "Uncertainty interval crosses required volume."})
        elif kind in ("attached_tips", "well_presence"):
            if event.get("validated") is not True or not event.get("sensor"):
                self.observe(t, kind, "not_observable", {"reason": "Requires a validated external measurement and sensor provenance."})
                return
            if kind == "attached_tips":
                present = event["present"]
                if set(present) != set(ROWS) or any(type(v) is not bool for v in present.values()):
                    raise ValueError("attached_tips requires Boolean presence for all eight rows")
                missing = [r for r in ROWS if not present[r]]
                self.detector.tips_verified = not missing
                self.observe(t, kind, "fault_detected" if missing else "verified_ok", {"sensor": event["sensor"], "present": present},
                             ("tip_miss" if len(missing) == 8 else "missing_tips") if missing else None, " ".join(missing))
            else:
                if self.stage == "liquid_handling":
                    self.observe(t, kind, "not_observable", {"reason": "A later wet well does not prove a prefill."})
                    return
                wells = event["unexpected_wet_wells"]
                self.observe(t, kind, "fault_detected" if wells else "verified_ok", {"sensor": event["sensor"], "wells": wells},
                             "prefilled_wells" if wells else None, " ".join(wells))
        else:
            raise ValueError(f"Unknown event type: {kind}")

    def inspect_tips(self, event, t):
        """Trusted host result for a completed pickup, with explicit unknown rows."""
        self.detector.tips_verified = False
        pickup = next((c for c in reversed(self.detector.completed) if c["command"] == "pickUpTip"), None)
        observed = event.get("observed_at_s")
        evidence = {k: event.get(k) for k in ("sensor", "validation_id", "pickup_command_id", "channels")}
        reason = None
        if event.get("validated") is not True or not event.get("validation_id") or not event.get("sensor"):
            reason = "Tip inspection requires validated camera/pose/lighting evidence."
        elif event.get("clock_verified") is not True or observed is None:
            reason = "Video-to-run clock alignment and observation timestamp must be verified."
        elif not pickup or pickup.get("command_id") != event.get("pickup_command_id") or observed < pickup["end_s"]:
            reason = "Inspection is not tied to the latest completed pickup."
        elif any(c["command"] == "dropTip" and c["t_s"] >= pickup["end_s"] for c in self.detector.completed):
            reason = "Tip state changed after the inspected frame."
        elif self.detector.current and self.detector.current["command"] in ("dropTip", "pickUpTip"):
            reason = "Tip attachment is currently changing."
        states = event.get("channels", {})
        if set(states) != set(ROWS) or any(v not in ("present", "absent", "unobservable") for v in states.values()):
            reason = "All eight channel states must be explicit: present, absent or unobservable."
        if reason:
            self.observe(t, "attached_tips", "not_observable", {**evidence, "reason": reason})
            return
        absent = [r for r in ROWS if states[r] == "absent"]
        unknown = [r for r in ROWS if states[r] == "unobservable"]
        self.detector.tips_verified = not absent and not unknown
        evidence.update(absent_rows=absent, unobservable_rows=unknown, scope="Attachment only; seating seal, sterility and delivered volume unverified.")
        self.observe(t, "attached_tips", "fault_detected" if absent else "not_observable" if unknown else "verified_ok",
                     evidence, ("tip_miss" if len(absent) == 8 else "missing_tips") if absent else None, " ".join(absent))

    def report(self):
        self.flush(math.inf)
        first = self.alarms[0] if self.alarms else {
            "run": self.name, "fault": "normal", "detail": "", "alarm_s": None, "action": "none"}
        deck = {slot: {"expected": expected, "observed": None, "status": "not_observable"}
                for slot, expected in EXPECTED_DECK.items()}
        deck_checks = [o for o in self.observations if o["check"] == "deck"]
        if deck_checks and deck_checks[-1]["status"] != "not_observable":
            swapped = deck_checks[-1]["status"] == "fault_detected"
            for slot, shape in (("D1", "clear_plate_like" if swapped else "opaque_deep_well_like"),
                                ("D3", "opaque_deep_well_like" if swapped else "clear_plate_like")):
                deck[slot].update(observed=shape, status="wrong_slot" if swapped else "appearance_consistent",
                                  identity_verified=False)
        return {"prediction": first, "overall": "fault_detected" if self.alarms else "no_fault_detected_in_observable_checks",
                "deck_state": deck,
                "observations": self.observations, "alarms": self.alarms, "gate_recommendations": self.gates,
                "review_recommendations": self.reviews, "detection_coverage": self.detector.coverage(),
                "execution_context": self.detector.context(),
                "capability_limits": LIMITS, "verified_source_measurements": sorted(self.source_verified),
                "source_conservative_withdrawal_ul": self.requirements,
                "photo_compute_ms": self.compute_ms,
                "note": "CSV normal means no detected fault, not proof of a fault-free run. No robot actions are executed."}


def replay_events(run):
    events = []
    for s in run["steps"]:
        metadata = {"command_id": str(s["step"]), "labware": s["labware"], "well": s["well"], "volume_ul": s["volume_ul"]}
        if s.get("t_start_s"):
            events.append({"type": "step_start", "t_s": float(s["t_start_s"]), "command": s["command"], **metadata})
        if s.get("t_end_s"):
            t = float(s["t_end_s"])
            events.append({"type": "step_end", "t_s": t, "command": s["command"], "status": s["status"], "error": s["error"], **metadata})
            if s["command"] == "comment" and s["message"] == "RUN COMPLETE" and s["status"] == "succeeded":
                events.append({"type": "run_end", "t_s": t, "status": "succeeded"})
            if s["command"] == "captureImage" and s["message"] == "00_start" and "00_start" in run["photos"]:
                events.append({"type": "photo", "t_s": t, "checkpoint": "00_start", "path": run["photos"]["00_start"]})
    if not run["steps"] and "robot_camera" in run["photos"]:
        events.append({"type": "photo", "t_s": 0., "checkpoint": "00_start", "path": run["photos"]["robot_camera"]})
    for s in run["sensors"]:
        events.append({"type": "sensor", "t_s": float(s["t_s"]), "door": s["door"], "run_status": s["run_status"]})
    return sorted(events, key=lambda e: e["t_s"])


def replay(run, vision, delay, profile_id=None, allow_candidate=False):
    # Never pass labels or recorded outcome into the detector.
    info = run["info"]
    w = Watcher(run["name"], info.get("columns", 6), info.get("tip_column_used"), vision, delay, profile_id, allow_candidate)
    for event in replay_events(run):
        w.feed(event)
    report = w.report()
    first = report["prediction"]["alarm_s"]
    starts = {c: min((float(s["t_start_s"]) for s in run["steps"] if s["command"] == c), default=None)
              for c in ("pickUpTip", "aspirate")}
    report["timing_review"] = {"first_command_start_s": starts,
        "alarm_before_pickup": first is not None and starts["pickUpTip"] is not None and first < starts["pickUpTip"],
        "alarm_before_aspiration": first is not None and starts["aspirate"] is not None and first < starts["aspirate"],
        "photo_only": not bool(run["steps"]), "assumed_processing_delay_s": delay}
    if "label" in info:
        report["evaluation_only"] = {"truth": info["label"], "fault_correct": report["prediction"]["fault"] == info["label"]["fault"],
            "scope": "Development-set check; thresholds were inspected on these examples, not an independent accuracy estimate."}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--delay", type=float, default=1.0, help="Conservative minimum photo-processing latency, seconds")
    parser.add_argument("--events", type=str, help="Timestamped JSONL file, or - for host stream; host must send tick heartbeats")
    parser.add_argument("--name", default="live")
    parser.add_argument("--columns", type=int, default=6, choices=[6, 12])
    parser.add_argument("--tip-column", type=int)
    parser.add_argument("--run", help="Replay only this run directory")
    parser.add_argument("--profile", choices=sorted(PROFILES), help="Explicit protocol selection; never inferred from observed commands")
    parser.add_argument("--allow-candidate-profile", action="store_true", help="Permit diagnostic replay of an unconfirmed profile")
    args = parser.parse_args()
    if args.allow_candidate_profile and args.events:
        parser.error("Candidate profiles are for offline diagnostic replay only")
    if not (PACK / "runs").is_dir() or not (PACK / "tips/grid_C1_zoom.json").is_file():
        parser.error("Workshop data not found. Set FLEX_WATCHER_PACK to the directory containing runs/ and tips/.")
    args.out.mkdir(parents=True, exist_ok=True)
    vision = Vision()
    if args.events:
        watcher = Watcher(args.name, args.columns, args.tip_column, vision, args.delay, args.profile)
        stream = sys.stdin if args.events == "-" else open(args.events, encoding="utf-8")
        for line in stream:
            if not line.strip():
                continue
            n, a, g, v = len(watcher.observations), len(watcher.alarms), len(watcher.gates), len(watcher.reviews)
            watcher.feed(json.loads(line))
            for observation in watcher.observations[n:]:
                print(json.dumps({"type": "observation", **observation}), flush=True)
            for alarm in watcher.alarms[a:]:
                print(json.dumps({"type": "alarm", **alarm}), flush=True)
            for gate in watcher.gates[g:]:
                print(json.dumps({"type": "gate_recommendation", **gate}), flush=True)
            for review in watcher.reviews[v:]:
                print(json.dumps({"type": "review_recommendation", **review}), flush=True)
        reports = {args.name: watcher.report()}
        print(json.dumps({"type": "final_report", "report": reports[args.name]}), flush=True)
    else:
        reports = {n: replay(load_run(n), vision, args.delay, args.profile, args.allow_candidate_profile)
                   for n in ([args.run] if args.run else run_names())}
    (args.out / "evidence.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    with (args.out / "early_runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "fault", "detail", "alarm_s", "action"], extrasaction="ignore")
        writer.writeheader()
        for n, report in reports.items():
            p = report["prediction"]
            if args.events or n.startswith("test"):
                writer.writerow(p)
            if not args.events:
                print(f"{n:36} {p['fault']:16} {str(p['alarm_s']):>8} {p['action']:12}")
    if not args.events:
        print(f"Wrote {args.out / 'early_runs.csv'} and evidence.json")


if __name__ == "__main__":
    main()
