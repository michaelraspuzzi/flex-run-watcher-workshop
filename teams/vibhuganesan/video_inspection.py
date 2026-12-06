"""Timestamped video windows and a conservative, calibrated tip-pose prototype.

No detector weights, camera calibration or real-world validation are bundled.
Run this module to export reviewable windows; unknown channels remain unknown.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROWS = "ABCDEFGH"


def crop(image, box):
    x, y, w, h = map(int, box)
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
        return None
    return image[y:y+h, x:x+w]


def quality(image, previous=None):
    if image is None or not image.size:
        return {"usable": False, "reason": "ROI outside image"}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    clipped = float(np.mean(gray >= 250))
    median = float(np.median(gray))
    motion = None
    if previous is not None and previous.shape == image.shape:
        # A screening metric, not an optical-flow or occlusion classifier.
        motion = float(np.mean(cv2.absdiff(image, previous))) / 255
    return {"usable": median >= 12 and clipped < .15 and sharpness >= 3,
            "sharpness": round(sharpness, 3), "clipped_fraction": round(clipped, 4),
            "median_gray": median, "frame_difference": motion,
            "visibility_verified": False}


class VideoTimeline:
    """Map run time to independent video segments; never concatenate over gaps."""
    def __init__(self, directory, camera):
        self.directory, self.camera = Path(directory), camera
        info = json.loads((self.directory / "info.json").read_text(encoding="utf-8"))
        if camera == "iphone":
            parts = ([{"file": "video_iphone.mp4", "starts_at_s": info["iphone_video_starts_at_s"]}]
                     if "iphone_video_starts_at_s" in info else [])
        elif camera == "robot":
            parts = info.get("robot_video_parts", [])
        else:
            raise ValueError("camera must be iphone or robot")
        self.parts = []
        for part in parts:
            path = self.directory / part["file"]
            cap = cv2.VideoCapture(str(path))
            fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
            cap.release()
            if fps > 0 and count > 0:
                start = float(part["starts_at_s"])
                self.parts.append({"file": part["file"], "start_s": start,
                                   "end_s": start + count/fps, "fps": fps, "frames": count, "size": size})

    def frame(self, t_s):
        parts = [p for p in self.parts if p["start_s"] <= t_s < p["end_s"]]
        if len(parts) != 1:
            return None, {"requested_s": t_s, "status": "not_observable",
                          "reason": "Video gap or ambiguous overlapping segments"}
        part = parts[0]
        index = int(math.floor((t_s - part["start_s"]) * part["fps"] + 1e-8))
        cap = cv2.VideoCapture(str(self.directory / part["file"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        decoded = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
        cap.release()
        if not ok or decoded != index:
            return None, {"requested_s": t_s, "status": "not_observable", "reason": "Video seek/decode failed"}
        return image, {"requested_s": t_s, "frame_s": part["start_s"] + index / part["fps"],
                       "frame_index": index, "file": part["file"], "camera": self.camera,
                       "clock_basis": "pack info.json offset; flash alignment not independently verified"}


class TipInspector:
    """Locate a known inspection pose; compare per-channel edge templates.

    Calibration is for one camera, pose and lighting condition. A confidence
    score cannot establish visibility: the calibration must certify that each
    evaluated ROI exposes one channel and separates present from absent tips.
    """
    def __init__(self, calibration_path=None):
        self.config, self.root = {}, Path(".")
        if calibration_path:
            path = Path(calibration_path)
            self.config = json.loads(path.read_text(encoding="utf-8"))
            self.root = path.parent

    @staticmethod
    def similarity(image, template):
        if template is None or image.shape != template.shape:
            return None
        def edges(im):
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
            # Contrast normalization reduces dependence on hue/global exposure.
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            return cv2.Canny(gray, 50, 120).astype(np.float32)
        a, b = edges(image), edges(template)
        if a.std() < 1 or b.std() < 1:
            return None
        return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])

    def assess(self, image, camera, lighting_id=None):
        result = {r: {"state": "unobservable", "reason": "No validated inspection-pose calibration"} for r in ROWS}
        cfg = self.config
        metadata = {"channels": result, "validated": False, "quality": quality(image)}
        if not cfg or image is None:
            return metadata
        if (cfg.get("camera") != camera or cfg.get("frame_size") != list(image.shape[1::-1])
                or cfg.get("lighting_id") != lighting_id or not lighting_id):
            metadata["reason"] = "Camera, frame dimensions or lighting condition differs from calibration"
            return metadata
        search = crop(image, cfg["pose_search_box"])
        template = cv2.imread(str(self.root / cfg["pose_template"]))
        if search is None or template is None or any(a < b for a, b in zip(search.shape[:2], template.shape[:2])):
            return metadata
        gray_search = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        if gray_template.std() < 3:
            return metadata
        scores = cv2.matchTemplate(gray_search, gray_template, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(scores)
        # Reject competing pose matches outside a small localization tolerance.
        competitors = scores.copy()
        x, y = loc
        competitors[max(0,y-3):y+4, max(0,x-3):x+4] = -1
        if best < cfg.get("pose_min_score", .85) or best-float(competitors.max()) < cfg.get("pose_margin", .08):
            metadata["reason"] = "Inspection pose not uniquely located"
            return metadata
        anchor = [x+cfg["pose_search_box"][0], y+cfg["pose_search_box"][1]]
        metadata.update(pose_anchor=anchor, pose_score=best)
        calibrated = cfg.get("validated") is True and bool(cfg.get("validation_id"))
        boxes = {r: c["box"] for r, c in cfg.get("channels", {}).items() if r in ROWS and "box" in c}
        for row in ROWS:
            channel = cfg.get("channels", {}).get(row, {})
            if row not in boxes or channel.get("visibility_validated") is not True:
                continue
            x, y, w, h = boxes[row]
            overlap = any(other != row and max(x, b[0]) < min(x+w, b[0]+b[2])
                          and max(y, b[1]) < min(y+h, b[1]+b[3]) for other, b in boxes.items())
            if overlap:
                result[row]["reason"] = "Channel ROIs overlap; independent visibility unresolved"
                continue
            patch = crop(image, [anchor[0]+x, anchor[1]+y, w, h])
            q = quality(patch)
            if not q["usable"]:
                result[row] = {"state": "unobservable", "reason": "Channel crop fails quality screening", "quality": q}
                continue
            similarity = {}
            for state in ("present", "absent"):
                path = channel.get(state + "_template")
                similarity[state] = self.similarity(patch, cv2.imread(str(self.root/path))) if path else None
            candidate = "unobservable"
            if all(v is not None for v in similarity.values()):
                winner = max(similarity, key=similarity.get)
                loser = "absent" if winner == "present" else "present"
                if similarity[winner] >= cfg.get("channel_min_score", .8) and similarity[winner]-similarity[loser] >= cfg.get("channel_margin", .2):
                    candidate = winner
            result[row] = {"state": candidate if calibrated else "unobservable", "candidate_state": candidate,
                           "scores": similarity, "quality": q,
                           "reason": "Calibrated template comparison" if calibrated else "Prototype calibration has no validation record"}
        metadata.update(validated=calibrated, validation_id=cfg.get("validation_id"))
        return metadata


def consensus(frames, min_frames=3):
    """Require repeated, non-conflicting visible evidence; never majority-vote away a fault."""
    states = {}
    for row in ROWS:
        values = [f["channels"][row]["state"] for f in frames]
        visible = [v for v in values if v != "unobservable"]
        states[row] = visible[0] if len(visible) >= min_frames and len(set(visible)) == 1 else "unobservable"
    return states


def export_window(timeline, start, end, out, inspector=None, lighting_id=None,
                  step_s=.5, roi=None, deadline=None):
    if not all(math.isfinite(x) for x in (start, end, step_s)) or end < start or step_s <= 0:
        raise ValueError("Invalid video window")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records, tiles, previous = [], [], None
    inspector = inspector or TipInspector()
    seen = set()
    for t in np.arange(start, end + 1e-8, step_s):
        image, record = timeline.frame(float(t))
        if image is not None:
            identity = (record["file"], record["frame_index"])
            if identity in seen:
                continue
            seen.add(identity)
            view = crop(image, roi) if roi else image
            record["quality"] = quality(view, previous)
            previous = view
            record["tip_assessment"] = inspector.assess(image, timeline.camera, lighting_id)
            record["before_next_operation"] = record["frame_s"] < deadline if deadline is not None else None
            filename = f"frame_{len(records):03d}.jpg"
            cv2.imwrite(str(out / filename), image)
            record["image"] = filename
            if view is not None:
                tile = cv2.resize(view, (384, 288))
                cv2.putText(tile, f"run t={record['frame_s']:.3f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
                tiles.append(tile)
        records.append(record)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k+4]) for k in range(0, len(tiles), 4)])
        cv2.imwrite(str(out / "contact_sheet.jpg"), sheet)
    report = {"camera": timeline.camera, "segments": timeline.parts, "window_s": [start, end],
              "next_operation_start_s": deadline, "frames": records,
              "channel_consensus": consensus([r["tip_assessment"] for r in records if "tip_assessment" in r]),
              "status": "review_only", "clock_verified": False,
              "note": "Offline review window may include later operations. No early alarm or live event is inferred."}
    (out / "window.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def command_windows(directory, commands=("pickUpTip", "aspirate", "dispense"), first_only=True):
    with (Path(directory)/"steps.csv").open(encoding="utf-8", newline="") as f:
        steps = list(csv.DictReader(f))
    seen = set()
    for i, step in enumerate(steps):
        command = step["command"]
        if command not in commands or first_only and command in seen or not step.get("t_end_s"):
            continue
        seen.add(command)
        end = float(step["t_end_s"])
        following = next((float(s["t_start_s"]) for s in steps[i+1:]
                          if s["command"] in ("aspirate", "dispense", "pickUpTip", "dropTip") and s.get("t_start_s")), None)
        yield step["step"], command, end, following


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--camera", choices=["iphone", "robot"], default="iphone")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--lighting-id")
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--roi", nargs=4, type=int, help="Optional review crop x y width height")
    args = parser.parse_args()
    timeline = VideoTimeline(args.run_dir, args.camera)
    inspector = TipInspector(args.calibration)
    if args.start is not None or args.end is not None:
        if args.start is None or args.end is None:
            parser.error("Supply both --start and --end")
        windows = [("custom", "review", args.start+1, None, args.end)]
    else:
        windows = [(cid, cmd, end, deadline, end+4) for cid, cmd, end, deadline in command_windows(args.run_dir)]
    for cid, cmd, end, deadline, stop in windows:
        report = export_window(timeline, end-1, stop, args.out/f"{cid}_{cmd}", inspector,
                               args.lighting_id, roi=args.roi, deadline=deadline)
        print(json.dumps({"command_id": cid, "command": cmd, "frames": len(report["frames"]),
                          "channels": report["channel_consensus"], "out": str(args.out/f"{cid}_{cmd}")}))


if __name__ == "__main__":
    main()
