#!/usr/bin/env python3
"""COUNT track starter: how many tips are in each box?

Test photos are the robot's DEFAULT photos (what a protocol gets), so the baseline works on those.
Train photos also come zoomed and brightened, which are easier to look at.

Baseline: look at the centre pixel of every hole of the C1 box. An empty
hole is a dark pit; a hole with a tip in it is the bright tip top. Count the bright ones.
It assumes A1 and B1 are untouched, which is the first thing to improve.

  python3 count_tips.py          # checks itself on the train photos, then writes my_tips.csv for the test photos

Ideas to beat it:
  - find the hole grid yourself for slots A1 and B1 (only C1 is given)
  - holes are only ~8 px apart here: sample a small area, not one pixel
  - pick the threshold per photo instead of a fixed number (lights on/off changes brightness)
  - ask a vision model, then check its answer against the hole grid
"""
import cv2, numpy as np
from common import c1_hole_centers, tip_labels, tip_photos, write_tip_predictions

THRESHOLD = 19  # hole-centre brightness below this = empty (the default photos are dark)


def hole_brightness(path, centers):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(float)
    return {h: g[int(round(y)), int(round(x))] for h, (x, y) in centers.items()}


def count_c1(path, centers):
    b = hole_brightness(path, centers)
    empty = [h for h, v in b.items() if v < THRESHOLD]
    return 96 - len(empty), empty


def main():
    centers = c1_hole_centers()
    truth = {(r["photo"], r["slot"]): int(r["tips"]) for r in tip_labels()}
    errs = []
    for photo, path in tip_photos("train").items():
        n, _ = count_c1(path, centers)
        errs.append(abs(n - truth[(photo, "C1")]))
        print(f"train {photo}: C1 said {n}, truth {truth[(photo, 'C1')]}")
    print(f"train mean error on C1: {np.mean(errs):.2f}\n")
    rows = []
    for photo, path in tip_photos("test").items():
        n, empty = count_c1(path, centers)
        rows += [{"photo": photo, "slot": "C1", "tips": n, "empty_holes": " ".join(empty)},
                 {"photo": photo, "slot": "B1", "tips": 96}, {"photo": photo, "slot": "A1", "tips": 96}]
    write_tip_predictions(rows, "my_tips.csv")


if __name__ == "__main__":
    main()
