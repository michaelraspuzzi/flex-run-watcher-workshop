#!/usr/bin/env python3
"""CATCH & RESPOND track starter: did something go wrong in this run, what kind, when,
and what should happen next?

Part 1, CATCH. Baseline, two rules:
  1. A step failed in the robot's own log -> the robot already knew (tip_miss is the usual one).
  2. Otherwise compare the end photo of the clear plate (slot D3) with the normal train runs.
     If its colour is far from normal, call it "other" at the end of the run.

Rule 2 catches problems only at the very end and cannot name them. Beat it by:
  - naming the fault: low water leaves later columns too dark; missing tips leave whole ROWS pale
  - catching it sooner: the robot photos at 01_water and 03_dilution, or the videos
  - using the tip sensor and step times (does anything differ when tips are missing?)

Part 2, RESPOND. Once the watcher raises an alarm, pick one action:
  pause       stop and wait for a person to look (nothing is lost yet)
  retry       do the last step again (a one-off slip, e.g. a tip that did not seat)
  skip        carry on without that step (the result is still usable)
  call_human  stop and get a person now (the plate is already wrong, or it is unsafe)
"Call a human" is a good answer, not a failure. The baseline is a lookup table in decide().
Beat it: does the right action change if the fault is caught at 20 s versus at the end?
In the live round, a host approves any action before it reaches the robot.

  python3 catch_respond.py     # checks itself on the train runs, then writes my_runs.csv for the test runs
"""
import cv2, numpy as np
from common import load_run, run_names, write_run_predictions

# where things sit in the robot's default photo (x0, y0, x1, y1). Check them on one photo.
PLATE_D3 = (1035, 610, 1075, 665)   # the dyed part of the clear plate
TROUGH_DYE = (915, 615, 945, 665)   # trough well 1, where the dye starts
TOLERANCE = 3.0  # how many standard deviations from normal counts as a fault


def plate_colour(path):
    img = cv2.imread(path).astype(float)
    pink = img[..., 2] - img[..., 1]      # dye is red, so red minus green is "how much dye"
    x0, y0, x1, y1 = PLATE_D3
    plate = pink[y0:y1, x0:x1]
    bands = [b.mean() for b in np.array_split(plate, 6, axis=0)]   # 6 bands across the plate
    x0, y0, x1, y1 = TROUGH_DYE
    return np.array(bands + [pink[y0:y1, x0:x1].mean()])


ACTIONS = {
    "normal": "none",
    "tip_miss": "retry",           # pick up from the next column instead
    "missing_tips": "call_human",
    "low_water": "pause",          # top up trough 2 and resume, if caught early enough
    "low_dye": "call_human",
    "prefilled_wells": "call_human",
    "plates_swapped": "pause",     # do not start; a person swaps them back
    "other": "pause",
}


def decide(fault, alarm_s=None, run=None):
    """RESPOND: what to do about this alarm. run gives you the steps if you want to know how far it got."""
    return ACTIONS.get(fault, "pause")


def watch(run, normal_mean, normal_std):
    end = max(float(s["t_end_s"] or 0) for s in run["steps"]) if run["steps"] else None
    for s in run["steps"]:
        if s["status"] == "failed":
            fault = "tip_miss" if "tip" in s["error"].lower() else "other"
            return {"run": run["name"], "fault": fault, "alarm_s": float(s["t_start_s"])}
    photo = run["photos"].get("05_end")
    if photo is None:
        return {"run": run["name"], "fault": "other", "alarm_s": None}
    z = np.abs(plate_colour(photo) - normal_mean) / (normal_std + 0.5)
    if z.max() > TOLERANCE:
        return {"run": run["name"], "fault": "other", "alarm_s": end}
    return {"run": run["name"], "fault": "normal", "alarm_s": None}


def main():
    train = [load_run(n) for n in run_names("train")]
    normal = [plate_colour(r["photos"]["05_end"]) for r in train
              if r["info"].get("label", {}).get("fault") == "normal" and r["info"]["columns"] == 6 and "05_end" in r["photos"]]
    mean, std = np.mean(normal, 0), np.std(normal, 0)
    print(f"{len(normal)} normal runs used as the reference")
    for r in train:
        if not r["steps"]:
            continue  # photo-only example
        p = watch(r, mean, std)
        print(f"{r['name']:<26} truth {r['info']['label']['fault']:<14} watcher said {p['fault']:<10} at {p['alarm_s']}"
              f"  -> {decide(p['fault'], p['alarm_s'], r)}")
    rows = []
    for n in run_names("test"):
        r = load_run(n)
        p = watch(r, mean, std)
        p["action"] = decide(p["fault"], p["alarm_s"], r)
        rows.append(p)
    write_run_predictions(rows, "my_runs.csv")


if __name__ == "__main__":
    main()
