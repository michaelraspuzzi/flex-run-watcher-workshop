"""Helpers shared by every starter. Read the README in the pack folder first."""
import csv, glob, json, os

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(PACK, "runs")
TIPS = os.path.join(PACK, "tips")
FAULTS = ["normal", "tip_miss", "missing_tips", "low_water", "low_dye", "prefilled_wells", "plates_swapped", "other"]


def run_names(kind="all"):
    """kind: 'train', 'test' or 'all'. Folder names in pack/runs."""
    names = sorted(os.listdir(RUNS))
    return [n for n in names if kind == "all" or n.startswith(kind)]


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_run(name):
    """Everything about one run, as plain Python.

    steps   list of dicts: step, t_start_s, t_end_s, command, labware, well, volume_ul, message, status, error
    sensors list of dicts: t_s, run_status, tip_detected, door  (polled about twice a second)
    info    dict: columns, iPhone/robot video offsets, and 'label' for train runs
    photos  dict: checkpoint name -> path (00_start, 01_water, 03_dilution, 04_copy, 05_end)
    videos  dict: 'iphone' and 'robot_1', 'robot_2', ... -> path
    All times are seconds after the run was started.
    """
    d = os.path.join(RUNS, name)
    r = {"name": name, "info": json.load(open(os.path.join(d, "info.json")))}
    r["steps"] = _csv(os.path.join(d, "steps.csv")) if os.path.exists(os.path.join(d, "steps.csv")) else []
    r["sensors"] = _csv(os.path.join(d, "sensors.csv")) if os.path.exists(os.path.join(d, "sensors.csv")) else []
    r["photos"] = {os.path.basename(p)[:-4]: p for p in sorted(glob.glob(os.path.join(d, "photos", "*.jpg")) + glob.glob(os.path.join(d, "*.jpg")))}
    r["videos"] = {os.path.basename(p)[6:-4]: p for p in sorted(glob.glob(os.path.join(d, "video_*.mp4")))}
    return r


def write_run_predictions(rows, path):
    """rows: list of dicts with run, fault, detail, alarm_s (None = never alarmed), action."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "fault", "detail", "alarm_s", "action"])
        for r in rows:
            a = r.get("alarm_s")
            w.writerow([r["run"], r["fault"], r.get("detail", ""), "" if a is None else round(float(a), 1), r.get("action", "")])
    print(f"wrote {path}")


def tip_labels():
    """Train tip labels: list of dicts photo, slot, tips, empty_holes."""
    return _csv(os.path.join(TIPS, "train_labels.csv"))


def tip_photos(kind="train", zoom=False):
    """{photo id: path}. zoom=True gives the zoomed, brightened robot photo (train only; test photos are default)."""
    suffix = "_robot_zoom.jpg" if zoom else "_robot.jpg"
    out = {}
    for p in sorted(glob.glob(os.path.join(TIPS, "photos", f"{kind}_*{suffix}"))):
        out[os.path.basename(p).split("_")[1]] = p
    return out


def c1_hole_centers(zoom=False):
    """{'A1': (x, y), ...}: where each hole of the box in slot C1 sits in the photos.
    The zoomed photo is the middle of the default photo blown up 2x, so the default-photo
    position is just halfway from the image centre (960, 540)."""
    g = json.load(open(os.path.join(TIPS, "grid_C1_zoom.json")))
    c = {k: tuple(v) for k, v in g["centers"].items()}
    return c if zoom else {k: (960 + (x - 960) / 2, 540 + (y - 540) / 2) for k, (x, y) in c.items()}


def write_tip_predictions(rows, path):
    """rows: list of dicts with photo, slot, tips, and optional empty_holes (space separated)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["photo", "slot", "tips", "empty_holes"])
        for r in rows:
            w.writerow([r["photo"], r["slot"], int(r["tips"]), r.get("empty_holes", "")])
    print(f"wrote {path}")
