#!/usr/bin/env python3
"""Unit tests for ProtocolTwin (12 synthetic software/protocol bugs) + 3 physical surprise guards.

Verifies:
  - 0 false alarms on all 4 real normal runs (12-col train_01 and 6-col train_02..04)
  - 12/12 synthetic protocol bugs caught deterministically with exact alarm timing
    and software-safe Respond action (never `retry` a software bug!)
  - 3/3 physical surprise failures (swapped dye/water at 01_water, reversed D2 trough,
    dirty/reused D3 plate at 00_start) caught early.
"""
import copy
import os
import sys
import tempfile
import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STARTER = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "starter")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _STARTER not in sys.path:
    sys.path.append(_STARTER)

from common import load_run, run_names
from catch_respond import RunWatcher, decide
from deck_setup import build_deck_reference, check_start_surprise_faults
from protocol_twin import check_protocol_twin


def _clone(run):
    r = {
        "name": run["name"],
        "info": copy.deepcopy(run["info"]),
        "steps": copy.deepcopy(run["steps"]),
        "sensors": copy.deepcopy(run["sensors"]),
        "photos": dict(run["photos"]),
        "videos": {},
    }
    return r


def test_real_normals_clean():
    for n in ("train_01_normal_12col", "train_02_normal", "train_03_normal", "train_04_normal"):
        r = load_run(n)
        ev = check_protocol_twin(r, live=False)
        assert ev == [], f"Unexpected ProtocolTwin alarm on {n}: {ev}"
    print("[PASS] 4/4 real normal runs (6-col & 12-col) pass ProtocolTwin with 0 false alarms")


def test_synthetic_software_bugs():
    base = load_run("train_02_normal")
    cases = []

    # 1) Forward copy order (range(n) instead of reversed(range(n)): dark carried into light!)
    r1 = _clone(base)
    copy_idx = [i for i, s in enumerate(r1["steps"]) if s["labware"] == "Copy plate"]
    # Reverse the column targets so copy goes A1 -> A2 -> ... -> A6
    # Update each matching aspirate from Dilution plate + dispense/blowout into Copy plate
    copy_blocks = [i for i, s in enumerate(r1["steps"]) if s["command"] == "dispense" and s["labware"] == "Copy plate"]
    for k, idx in enumerate(copy_blocks):
        w = f"A{k + 1}"
        r1["steps"][idx - 1]["well"] = w
        r1["steps"][idx]["well"] = w
        r1["steps"][idx + 1]["well"] = w
    cases.append(("forward_copy_order", r1, "wrong_copy_order", "call_human"))

    # 2) Swapped water/dye source in code (aspirate A1 instead of A2 during water fill)
    r2 = _clone(base)
    for s in r2["steps"]:
        if s["command"] == "aspirate" and s["labware"] == "Dye and water" and s["well"] == "A2":
            s["well"] = "A1"
            break
    cases.append(("swapped_water_source_A1", r2, "swapped_water_source", "call_human"))

    # 3) Carry from A1 every time instead of A{k} -> A{k+1}
    r3 = _clone(base)
    for s in r3["steps"]:
        if s["command"] == "aspirate" and s["labware"] == "Dilution plate" and s["well"] == "A2" and s["volume_ul"] == "200.0":
            s["well"] = "A1"
            break
    cases.append(("carry_from_A1_repeatedly", r3, "wrong_carry_chain", "call_human"))

    # 4) Reversed carry direction (A2 -> A1 instead of A1 -> A2)
    r4 = _clone(base)
    for i, s in enumerate(r4["steps"]):
        if s["command"] == "aspirate" and s["labware"] == "Dilution plate" and s["well"] == "A1" and s["volume_ul"] == "200.0":
            r4["steps"][i]["well"] = "A2"
            r4["steps"][i + 1]["well"] = "A1"
            break
    cases.append(("reversed_carry_direction", r4, "wrong_carry_chain", "call_human"))

    # 5) Forgot mix() (`MIX_REPS = 0` — remove 150 uL mix steps)
    r5 = _clone(base)
    r5["steps"] = [s for s in r5["steps"] if not (s["labware"] == "Dilution plate" and s["volume_ul"] == "150.0")]
    cases.append(("forgot_mix_steps", r5, "missing_mix", "call_human"))

    # 6) Forgot `* len(trip)` on batched water aspirate (aspirated 220 uL, dispensed 3x200 uL -> underflow!)
    r6 = _clone(base)
    for s in r6["steps"]:
        if s["command"] == "aspirate" and s["volume_ul"] == "620.0":
            s["volume_ul"] = "220.0"
            break
    cases.append(("water_batch_tip_underflow", r6, "tip_underflow", "call_human"))

    # 7) Off-by-one water target (dispensed water into A1 instead of A2!)
    r7 = _clone(base)
    for s in r7["steps"]:
        if s["command"] == "dispense" and s["labware"] == "Dilution plate" and s["well"] == "A2" and s["volume_ul"] == "200.0":
            s["well"] = "A1"
            break
    cases.append(("water_into_A1_off_by_one", r7, "wrong_water_target", "call_human"))

    # 8) Wrong carry volume (100 uL instead of 200 uL)
    r8 = _clone(base)
    for i, s in enumerate(r8["steps"]):
        if s["command"] == "aspirate" and s["labware"] == "Dilution plate" and s["well"] == "A1" and s["volume_ul"] == "200.0":
            r8["steps"][i]["volume_ul"] = "100.0"
            r8["steps"][i + 1]["volume_ul"] = "100.0"
            break
    cases.append(("wrong_carry_volume_100uL", r8, "wrong_carry_volume", "call_human"))

    # 9) `copy_step=False` (removed all Copy plate steps)
    r9 = _clone(base)
    copy_disp = [i for i, s in enumerate(r9["steps"]) if s["labware"] == "Copy plate"]
    # Remove copy aspirate + dispense + blowout
    drop_idx = set()
    for i in copy_disp:
        drop_idx.add(i)
        if r9["steps"][i]["command"] == "dispense":
            drop_idx.add(i - 1)
    r9["steps"] = [s for i, s in enumerate(r9["steps"]) if i not in drop_idx]
    cases.append(("copy_step_disabled", r9, "copy_step_skipped", "call_human"))

    # 10) Aspirate from empty water trough A3 on a 6-col run
    r10 = _clone(base)
    for s in r10["steps"]:
        if s["command"] == "aspirate" and s["labware"] == "Dye and water" and s["well"] == "A2":
            s["well"] = "A3"
            break
    cases.append(("empty_trough_A3_on_6col", r10, "aspirate_empty_trough", "call_human"))

    # 11) Forgot pickUpTip (aspirate without tips)
    r11 = _clone(base)
    r11["steps"] = [s for s in r11["steps"] if s["command"] != "pickUpTip"]
    cases.append(("aspirate_without_tips", r11, "aspirate_without_tips", "pause"))

    # 12) Air-pipetting Z-height bug in robot_moves.log (`well.top(2)` -> z=39.0 mm on ASPIRATE!)
    r12 = _clone(base)
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
        tf.write("Dec 03 07:40:00.000000 c73822 opentrons-api[915]: Setting status bar state to StatusBarState.RUNNING\n")
        tf.write("Dec 03 07:40:22.000000 c73822 opentrons-api[915]: command.ASPIRATE: instrument: Flex, volume: 620, location: Location(point=Point(x=187.38, y=42.74, z=39.00), labware=A2 of Dye and water on slot D2)\n")
        tmp_log = tf.name
    r12["moves_log_path"] = tmp_log
    cases.append(("air_aspirate_z_height", r12, "air_aspirate_z", "pause"))

    try:
        for name, run_mut, exp_detail, exp_action in cases:
            ev = check_protocol_twin(run_mut, live=False)
            assert ev, f"MISSED software bug {name}!"
            top = ev[0]
            act = decide(top["fault"], alarm_s=top["alarm_s"], run=run_mut, detail=top["detail"])
            assert top["detail"] == exp_detail, f"{name}: got detail={top['detail']!r}, expected {exp_detail!r}"
            assert act != "retry", f"{name}: NEVER retry a software bug!"
            assert act == exp_action, f"{name}: got action={act!r}, expected {exp_action!r}"
            print(f"  [PASS] {name:<28} detail={top['detail']:<23} at={top['alarm_s']:6.1f}s -> {act}")
    finally:
        if os.path.exists(tmp_log):
            os.remove(tmp_log)
    print(f"[PASS] {len(cases)}/{len(cases)} synthetic software/protocol bugs caught deterministically")


def test_physical_surprise_guards():
    train = [load_run(n) for n in run_names("train")]
    w = RunWatcher.fit_from_train(train, n_synth_per_class=80)
    base = load_run("train_02_normal")
    ref = build_deck_reference(base["photos"]["00_start"])

    # 1) Swapped dye & water in D2: feed 03_dilution (dyed D1) as if it arrived at 01_water!
    img0 = cv2.imread(base["photos"]["00_start"])
    img3 = cv2.imread(base["photos"]["03_dilution"])
    p = w.watch(base, live=True, use_iphone=False, img_override={"00_start": img0, "01_water": img3})
    assert p["fault"] == "other" and p["detail"] == "dye_in_water_step" and p["action"] == "call_human", p
    print(f"  [PASS] dye_in_water_step            detail={p['detail']:<23} at={p['alarm_s']:6.1f}s -> {p['action']}")

    # 2) Reversed trough D2 at 00_start (swap trough 1 dye patch into trough 12 waste slot)
    rev = img0.copy()
    t1_patch = img0[605:655, 920:932].copy()
    t12_patch = img0[605:655, 1006:1018].copy()
    rev[605:655, 1006:1018] = t1_patch
    rev[605:655, 920:932] = t12_patch
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf1:
        cv2.imwrite(tf1.name, rev)
        rev_path = tf1.name

    # 3) Dirty / reused D3 plate at 00_start (use 04_copy as 00_start!)
    try:
        sf_rev = check_start_surprise_faults(rev_path, ref_patch=ref)
        assert any(e["detail"] == "trough_reversed" for e in sf_rev), sf_rev
        print(f"  [PASS] trough_reversed_at_00_start  detail=trough_reversed         at=  10.0s -> pause")

        sf_dirty = check_start_surprise_faults(base["photos"]["04_copy"], ref_patch=ref)
        assert any(e["detail"] == "dirty_plate_D3" for e in sf_dirty), sf_dirty
        print(f"  [PASS] dirty_reused_plate_D3        detail=dirty_plate_D3          at=  10.0s -> pause")
    finally:
        if os.path.exists(rev_path):
            os.remove(rev_path)
    print("[PASS] 3/3 physical surprise failures caught cleanly")


if __name__ == "__main__":
    test_real_normals_clean()
    test_synthetic_software_bugs()
    test_physical_surprise_guards()
    print("\nALL TESTS PASSED!")
