#!/usr/bin/env python3
"""CATCH & RESPOND watcher: 3-layer AEGIS/VERID-style digital twin for Opentrons Flex.

Architecture (pure numpy + opencv-python + stdlib; works both offline and live):
  Layer 1 (`telemetry.py`):
    Deterministic step, sensor, motion-log, and protocol-conformance state machine
    (tip_miss, door open, dropped/stuck tips, dry_test=True, hardware errors, aborts).
  Layer 2 (`deck_setup.py`):
    Glare- & exposure-invariant `00_start` (and `01_water`) deck validation:
    `plates_swapped` (log-Laplacian D3/D1 texture) and C1/B1/A1 tip-grid occupancy
    (`missing_tips` with exact A-H row detail and pre-pickup `tip_miss`).
  Layer 3 (`vision_liquid.py` + `synth_classifier.py`):
    Self-calibrated `00_start`-referenced Beer-Lambert Chromatic OD (dye-color-agnostic
    for pink, purple, blue, etc. + glare-masked), early `01_water` D2 meniscus drop,
    optional `video_iphone.mp4` lifted-tip & high-res D3 analysis, and a pure-numpy MLP
    trained on physics-simulated synthetic fault runs.
  Respond (`decide()`):
    Time-aware policy: chooses `pause` when caught before liquid damage (e.g., pre-start
    `plates_swapped`/`missing_tips`, or `low_water` caught at `01_water` before dye),
    `retry` for `tip_miss`, and `call_human` once plates are already altered or unsafe.

Usage:
  python3 catch_respond.py   # verifies on train_01..train_08 + purple/glare stress test, then writes my_runs.csv
"""
import os
import sys
import time
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
_STARTER = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "starter")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _STARTER not in sys.path:
    sys.path.append(_STARTER)

from common import load_run, run_names, write_run_predictions
from deck_setup import build_deck_reference, check_deck_setup
from protocol_twin import check_protocol_twin
from synth_classifier import (
    full_feature_vector,
    recolor_and_glare_image,
    robot_feature_vector,
    train_liquid_classifiers,
)
from telemetry import check_telemetry, phase_at_time
from vision_liquid import (
    build_iphone_reference,
    extract_iphone_features,
    extract_robot_features,
)

ROWS = "ABCDEFGH"

# Details that represent pre-transfer / safe-to-hold conditions (never retry buggy code!)
PAUSEABLE_DETAILS = {
    "door_opened",
    "dry_test_enabled",
    "trough_reversed",
    "dirty_plate_D3",
    "lighting_or_camera_fault",
    "aspirate_without_tips",
    "air_aspirate_z",
}


def _transfer_started(run, alarm_s):
    """Partner's liquid-transfer check: True iff any aspirate/dispense completed by `alarm_s`."""
    for step in run.get("steps", []):
        cmd = str(step.get("command", "")).lower()
        status = str(step.get("status", "")).lower()
        try:
            end_time = float(step.get("t_end_s") or 0)
        except (ValueError, TypeError):
            continue
        if (
            status in ("completed", "succeeded", "success")
            and end_time <= float(alarm_s)
            and ("aspirate" in cmd or "dispense" in cmd)
        ):
            return True
    return False


def decide(fault, alarm_s=None, run=None, detail=""):
    """RESPOND: consolidated time- & transfer-aware policy.

    Combines the partner's `transfer_started` safety gate (never blindly resume
    once partial liquid transfers have altered the plate) with pre-transfer
    recoverability and software-bug safety (never `retry` a protocol bug).
    """
    # Rule 1: Normal run -> stay quiet
    if fault == "normal":
        return "none"

    # Rule 2: Missing context -> safest default is call_human
    if run is None or alarm_s is None:
        return "call_human"

    started = _transfer_started(run, alarm_s)
    phase = phase_at_time(run, alarm_s)

    # Rule 3: Tip pickup failure (empty column / unseated)
    if fault == "tip_miss":
        # Before liquid transfer: retry pickup on the next unused tip column (zero liquid touched).
        # Once transfers started: escalate to human.
        return "retry" if not started else "call_human"

    # Rule 4: Swapped deck plates (D1 <-> D3)
    if fault == "plates_swapped":
        return "pause" if not started else "call_human"

    # Rule 5: Missing tips in target column
    if fault == "missing_tips":
        # Caught at 00_start BEFORE any transfer -> pause so human inserts tips (nothing ruined).
        # Caught after transfers started -> plate already has missing rows -> call_human.
        return "pause" if (not started and phase == "pre_start") else "call_human"

    # Rule 6: Low water
    if fault == "low_water":
        # Partner's safety gate: if water dispenses have already run (e.g., 01_water at 75s),
        # D1 cols 2-6 already have unknown partial volumes -> call_human instead of blind resume.
        return "pause" if not started else "call_human"

    # Rule 7: Low dye
    if fault == "low_dye":
        return "pause" if not started else "call_human"

    # Rule 8: Prefilled wells / contaminated plate
    if fault == "prefilled_wells":
        return "pause" if (detail == "dirty_plate_D3" and not started) else "call_human"

    # Rule 9: ProtocolTwin software bugs & physical surprise faults (`other`)
    # Never retry buggy software! Pause only if safe/recoverable before liquid corrupts plate.
    if detail in PAUSEABLE_DETAILS and not started:
        return "pause"
    if detail in ("door_opened", "lighting_or_camera_fault"):
        return "pause"
    return "call_human"


class RunWatcher:
    """Streaming/offline digital-twin watcher that fuses Layers 1, 2, and 3."""

    def __init__(self, ref_robot_patch=None, ref_iphone_patch=None, rob_clf=None, full_clf=None):
        self.ref_robot = ref_robot_patch
        self.ref_iphone = ref_iphone_patch
        self.rob_clf = rob_clf
        self.full_clf = full_clf

    @classmethod
    def fit_from_train(cls, train_runs, n_synth_per_class=220, seed=42):
        normals = [r for r in train_runs if r["info"].get("label", {}).get("fault") == "normal"]
        ref_run = next((r for r in normals if r["info"].get("columns") == 6 and "00_start" in r["photos"]), normals[0])
        ref_robot = build_deck_reference(ref_run["photos"]["00_start"])
        ref_iphone = build_iphone_reference(ref_run)
        rob_clf, full_clf, _ = train_liquid_classifiers(
            real_normal_runs=normals,
            ref_patch=ref_robot,
            n_per_class=n_synth_per_class,
            seed=seed,
        )
        return cls(
            ref_robot_patch=ref_robot,
            ref_iphone_patch=ref_iphone,
            rob_clf=rob_clf,
            full_clf=full_clf,
        )

    def watch(self, run, live=False, use_iphone=True, img_override=None):
        """Evaluate a run (full or live-partial) and return the earliest reliable alarm."""
        # --- Layers 1, 1b (ProtocolTwin) & 2: deterministic telemetry + protocol twin + deck setup ---
        candidates = []
        candidates.extend(check_telemetry(run, live=live))
        candidates.extend(check_protocol_twin(run, live=live))
        if img_override is None:
            candidates.extend(check_deck_setup(run, ref_patch=self.ref_robot))

        # High-priority deterministic setup/telemetry/protocol faults fire immediately
        if candidates:
            candidates.sort(key=lambda e: (e["alarm_s"] is None, e["alarm_s"] or 0.0))
            best = candidates[0]
            return self._format(run, best["fault"], best.get("detail", ""), best["alarm_s"], best["source"], best["reason"])

        # --- Layer 3: dye-color-agnostic, glare-robust liquid vision ---
        rf = extract_robot_features(run, ref_patch=self.ref_robot, img_override=img_override)
        ip = {}
        if use_iphone and not live and img_override is None:
            ip = extract_iphone_features(run, iphone_ref_patch=self.ref_iphone)

        wd = rf.get("water_drop")
        d1 = rf.get("d1")
        d3 = rf.get("d3")
        id3 = ip.get("iphone_d3")

        # 3a-0) Surprise physical guards at 01_water:
        #   - Lighting / camera occlusion failure (wild exposure gain outside [0.4, 2.5])
        #   - Dye dispensed into D1 during water step (dye & water swapped in D2!)
        if "gain_01" in rf and not (0.4 <= rf["gain_01"] <= 2.5):
            return self._format(
                run, "other", "lighting_or_camera_fault", rf["t_water"], "vision:01_water",
                f"extreme exposure shift at 01_water (gain={rf['gain_01']:.2f}; lights off or camera occluded?)",
            )
        if rf.get("d1_water_chr_p90", 0.0) > 0.042:
            return self._format(
                run, "other", "dye_in_water_step", rf["t_water"], "vision:01_water",
                f"D1 turned colored during water step (p90={rf['d1_water_chr_p90']:.3f} > 0.042; dye & water swapped in D2?)",
            )

        # 3a) Early low_water at 01_water (t ~ 75s) via D2 trough-2/3 water meniscus drop
        if wd is not None:
            strong_water_drop = (wd["t23_ratio"] < 2.8) and (wd["t23_mean"] < 9.5)
            # If D3 is already available (offline), verify D3 doesn't strongly show a normal decay
            d3_contradicts = (
                d3 is not None
                and d3["mid_ratio"] < 0.88
                and d3["c4_c2"] < 0.72
                and (id3 is None or id3["mid_ratio"] < 0.60)
            )
            if strong_water_drop and not d3_contradicts:
                return self._format(
                    run, "low_water", "", rf["t_water"], "vision:01_water",
                    f"D2 water meniscus flat (t23_ratio={wd['t23_ratio']:.2f}, t23_mean={wd['t23_mean']:.1f})",
                )

        # 3b) Early low_dye at dye_lift (t ~ 86s) via iPhone 400 uL hanging tips
        if "dye400_tip_od" in ip and ip["dye400_tip_od"] < 0.14:
            # Cross-check D1/D3 if already available so camera occlusion cannot false-alarm
            plate_has_dye = (d3 is not None and d3["c1"] > 0.055) or (d1 is not None and d1["c1"] > 0.040)
            if not plate_has_dye:
                return self._format(
                    run, "low_dye", "", ip["t_dye_lift"], "vision:iphone_dye_lift",
                    f"low 400 uL dye column in tips (OD={ip['dye400_tip_od']:.3f})",
                )

        # 3c) Mid-run low_dye at 03_dilution (t ~ 185s, works live without iPhone!)
        if d1 is not None and d1["c1"] < 0.024:
            water_ok = (wd is None) or (wd["t23_ratio"] >= 3.2)
            plate_d3_bright = d3 is not None and d3["c1"] > 0.055
            if water_ok and not plate_d3_bright:
                return self._format(
                    run, "low_dye", "", rf["t_dilution"], "vision:03_dilution",
                    f"D1 col 1 nearly colorless (OD={d1['c1']:.3f}) despite normal water fill",
                )

        # 3d) Full D3 plate + pure-numpy synthetic-trained MLP fusion (t ~ 287s)
        if d3 is not None:
            has_ip = bool(id3)
            if has_ip and self.full_clf is not None:
                pred_cls, pred_p, probs = self.full_clf.predict(full_feature_vector(rf, ip))
                clf_src = "mlp:full"
            elif self.rob_clf is not None:
                pred_cls, pred_p, probs = self.rob_clf.predict(robot_feature_vector(rf))
                clf_src = "mlp:robot"
            else:
                pred_cls, pred_p, probs = "normal", 1.0, {"normal": 1.0}
                clf_src = "vision:d3"

            # Physics + MLP low_water confirmation (require gradient support when D3 is available)
            phys_low_water = (
                (d3["mid_ratio"] > 0.96 and d3["c4_c2"] > 0.85)
                or (has_ip and id3["mid_ratio"] > 0.70 and id3["c4_c2"] > 0.52)
            )
            gradient_supports_low_water = (
                (d3["mid_ratio"] > 0.92)
                or (has_ip and id3["mid_ratio"] > 0.66)
            )
            if phys_low_water or (pred_cls == "low_water" and pred_p >= 0.75 and gradient_supports_low_water):
                # Attribute earliest confirming timestamp
                if wd is not None and wd["t23_ratio"] < 3.4:
                    t_alarm = rf["t_water"]
                elif ip.get("tip_c5_c1", 0.0) > 0.48 and "t_tip_c5" in ip:
                    t_alarm = ip["t_tip_c5"]
                else:
                    t_alarm = rf["t_d3"]
                return self._format(
                    run, "low_water", "", t_alarm, clf_src,
                    f"flat/dark dilution gradient (robot mid={d3['mid_ratio']:.2f}, c4/c2={d3['c4_c2']:.2f}, p={probs.get('low_water', 0):.2f})",
                )

            # Physics + MLP low_dye confirmation
            phys_low_dye = (d3["c1"] < 0.032) and (d1 is None or d1["c1"] < 0.030)
            if phys_low_dye or (pred_cls == "low_dye" and pred_p >= 0.75):
                t_alarm = ip["t_dye_lift"] if (ip.get("dye400_tip_od", 1.0) < 0.18 and "t_dye_lift" in ip) else (rf.get("t_dilution") or rf["t_d3"])
                return self._format(
                    run, "low_dye", "", t_alarm, clf_src,
                    f"collapsed dye signal (d3_c1={d3['c1']:.3f}, p={probs.get('low_dye', 0):.2f})",
                )

            # High-res iPhone D3 prefilled_wells check (avoids 5px robot-D3 rim false alarms)
            if has_ip:
                ip_outliers = [
                    w for w in id3["well_outliers"]
                    if w[1] < -0.35 and w[2] < -3.5
                ]
                if (1 <= len(ip_outliers) <= 4) or (pred_cls == "prefilled_wells" and pred_p >= 0.80 and len(id3["well_outliers"]) >= 1):
                    wells = sorted(w[0] for w in (ip_outliers or id3["well_outliers"]))
                    return self._format(
                        run, "prefilled_wells", " ".join(wells), ip["t_iphone_d3"], "vision:iphone_d3",
                        f"isolated over-diluted well(s) on iPhone D3: {wells} (min_z={id3['min_well_z']:.2f})",
                    )

            # Late backup missing_tips (only if tips broke mid-run after 01_water)
            if pred_cls == "missing_tips" and pred_p >= 0.80 and probs.get("normal", 0.0) < 0.15:
                row_src = id3["row_ratios"] if has_ip else d3["row_ratios"]
                pale = [ROWS[i] for i, v in enumerate(row_src) if v < 0.55]
                if 1 <= len(pale) <= 5:
                    return self._format(
                        run, "missing_tips", " ".join(pale), rf["t_d3"], clf_src,
                        f"pale row dropout on D3: {pale} (p={pred_p:.2f})",
                    )

            # High-confidence unknown/other plate anomaly
            if pred_cls == "other" and pred_p >= 0.82 and probs.get("normal", 0.0) < 0.12:
                return self._format(
                    run, "other", "", rf["t_d3"], clf_src,
                    f"non-standard D3 pattern (p_other={pred_p:.2f}, p_normal={probs.get('normal', 0):.2f})",
                )

        return self._format(run, "normal", "", None, "clean", "all telemetry, setup, and liquid checks normal")

    @staticmethod
    def _format(run, fault, detail, alarm_s, source, reason):
        action = decide(fault, alarm_s=alarm_s, run=run, detail=detail)
        return {
            "run": run["name"],
            "fault": fault,
            "detail": detail,
            "alarm_s": alarm_s,
            "action": action,
            "source": source,
            "reason": reason,
        }


def run_purple_glare_stress_test(watcher, train_runs):
    """Verify robustness when real train photos are re-rendered to PURPLE dye + 6 glare spots + 0.8x exposure."""
    print("\n=== STRESS TEST: PURPLE DYE + 6 GLARE HOTSPOTS + 0.8x EXPOSURE (ROBOT-ONLY / LIVE MODE) ===")
    ok = 0
    total = 0
    for idx, r in enumerate(train_runs):
        if "04_copy" not in r["photos"]:
            continue
        truth = r["info"]["label"]["fault"]
        if truth == "missing_tips":
            # missing_tips is caught at 00_start before any dye exists; test liquid runs here
            continue
        img0 = cv2.imread(r["photos"]["00_start"])
        img1 = cv2.imread(r["photos"]["01_water"])
        img3 = cv2.imread(r["photos"]["03_dilution"])
        img4 = cv2.imread(r["photos"]["04_copy"])
        ov = {
            "00_start": img0,
            "01_water": img1,
            "03_dilution": recolor_and_glare_image(img3, img0, "purple", n_glare=6, exposure_scale=0.80, seed=700 + idx),
            "04_copy": recolor_and_glare_image(img4, img0, "purple", n_glare=6, exposure_scale=0.80, seed=800 + idx),
        }
        p = watcher.watch(r, live=False, use_iphone=False, img_override=ov)
        hit = p["fault"] == truth
        ok += int(hit)
        total += 1
        mark = "OK" if hit else "MISS"
        print(f"  [{mark}] {r['name']:<24} truth={truth:<12} pred={p['fault']:<12} at={str(p['alarm_s']):<7} -> {p['action']:<10} ({p['reason']})")
    print(f"Purple + glare stress test: {ok}/{total} exact")


def main():
    t0 = time.time()
    train_runs = [load_run(n) for n in run_names("train")]
    watcher = RunWatcher.fit_from_train(train_runs)
    print(f"Initialized digital-twin RunWatcher (real + synthetic MLP) in {time.time() - t0:.2f}s\n")

    print("=== TRAIN EVALUATION (OFFLINE FULL: TELEMETRY + SETUP + ROBOT + IPHONE) ===")
    correct = 0
    for r in train_runs:
        truth = r["info"]["label"]["fault"]
        truth_detail = r["info"]["label"].get("detail", "")
        p = watcher.watch(r, live=False, use_iphone=True)
        hit = p["fault"] == truth
        correct += int(hit)
        mark = "OK" if hit else "MISS"
        t_str = f"{p['alarm_s']:.1f}s" if p["alarm_s"] is not None else "None"
        print(
            f"  [{mark}] {r['name']:<35} truth={truth:<14} pred={p['fault']:<14} "
            f"detail={p['detail']!r:<10} at={t_str:<7} -> {p['action']:<10} [{p['source']}]"
        )
    print(f"Train exact fault accuracy: {correct}/{len(train_runs)}\n")

    print("=== TRAIN EVALUATION (LIVE MODE: ROBOT PHOTOS + TELEMETRY ONLY, NO IPHONE VIDEO) ===")
    live_ok = 0
    for r in train_runs:
        truth = r["info"]["label"]["fault"]
        p = watcher.watch(r, live=False, use_iphone=False)
        hit = p["fault"] == truth
        live_ok += int(hit)
        mark = "OK" if hit else "MISS"
        t_str = f"{p['alarm_s']:.1f}s" if p["alarm_s"] is not None else "None"
        print(
            f"  [{mark}] {r['name']:<35} truth={truth:<14} pred={p['fault']:<14} "
            f"detail={p['detail']!r:<10} at={t_str:<7} -> {p['action']:<10} [{p['source']}]"
        )
    print(f"Live-mode exact fault accuracy: {live_ok}/{len(train_runs)}")

    run_purple_glare_stress_test(watcher, train_runs)

    print("\n=== TEST PREDICTIONS (test_A .. test_D) ===")
    rows = []
    for n in run_names("test"):
        r = load_run(n)
        p = watcher.watch(r, live=False, use_iphone=True)
        t_str = f"{p['alarm_s']:.1f}s" if p["alarm_s"] is not None else "None"
        print(
            f"  {n:<8} fault={p['fault']:<15} detail={p['detail']!r:<10} "
            f"at={t_str:<7} -> {p['action']:<10} [{p['source']}]  {p['reason']}"
        )
        rows.append(p)
    out_csv = os.path.join(_HERE, "ansh-jaee_runs.csv")
    write_run_predictions(rows, out_csv)


if __name__ == "__main__":
    main()
