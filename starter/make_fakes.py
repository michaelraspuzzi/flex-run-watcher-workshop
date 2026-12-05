#!/usr/bin/env python3
"""MAKE track starter: make fake tip photos, train a tiny counter on ONLY the fakes,
then see how it does on real photos.

Generator (cut and paste): start from one real photo, pick random holes that hold a tip,
and paste the look of an empty hole over them. Every fake comes with a perfect label.

Counter: looks at a small square around each hole and says tip / empty. It is a
logistic regression in numpy, so it trains in a second. Do not change the counter;
change the fakes.

  python3 make_fakes.py      # makes fakes/, trains, prints error on real train photos, writes my_tips.csv

Ideas to beat it:
  - vary brightness, blur, noise and JPEG quality on each fake (real photos differ)
  - shift the paste position by a pixel or two (the grid is not perfect)
  - paste tips INTO empty holes too, not only empties over tips
  - start from more than one real photo
"""
import os, random
import cv2, numpy as np
from common import c1_hole_centers, tip_labels, tip_photos, write_tip_predictions

PATCH = 2          # the counter looks at a 5x5 square around each hole (holes are ~8 px apart)
N_FAKES = 40
random.seed(0); np.random.seed(0)


def crop(img, x, y, r=PATCH):
    x, y = int(round(x)), int(round(y))
    return img[y - r:y + r + 1, x - r:x + r + 1]


def make_fakes(base_photo, base_empty, centers, out="fakes"):
    os.makedirs(out, exist_ok=True)
    img = cv2.imread(base_photo, cv2.IMREAD_GRAYSCALE)
    empties = [h for h in base_empty]
    tips = [h for h in centers if h not in base_empty]
    fakes = []
    for i in range(N_FAKES):
        f = img.copy()
        pull = random.sample(tips, random.randint(0, min(30, len(tips))))
        for h in pull:
            src = centers[random.choice(empties)]
            x, y = centers[h]
            f[int(round(y)) - PATCH:int(round(y)) + PATCH + 1, int(round(x)) - PATCH:int(round(x)) + PATCH + 1] = crop(img, *src)
        path = os.path.join(out, f"fake_{i:03d}.jpg")
        cv2.imwrite(path, f)
        fakes.append((path, set(base_empty) | set(pull)))
    return fakes


def features(path, centers):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    X = np.array([crop(g, *centers[h]).ravel() for h in centers])
    return X


def train(X, y, steps=500, lr=0.5):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * X.T @ (p - y) / len(y); b -= lr * (p - y).mean()
    return w, b


def predict(w, b, path, centers):
    p = 1 / (1 + np.exp(-(features(path, centers) @ w + b)))
    return [h for h, v in zip(centers, p) if v > 0.5]  # empty holes


def main():
    centers = c1_hole_centers()
    labels = {r["photo"]: r for r in tip_labels() if r["slot"] == "C1"}
    train_photos = tip_photos("train")
    base = "000"  # the fakes all start from this one real photo
    fakes = make_fakes(train_photos[base], labels[base]["empty_holes"].split(), centers)
    X = np.vstack([features(p, centers) for p, _ in fakes])
    y = np.concatenate([[h in emp for h in centers] for _, emp in fakes]).astype(float)
    w, b = train(X, y)
    errs = []
    for photo, path in train_photos.items():  # REAL photos the counter never trained on
        n = 96 - len(predict(w, b, path, centers))
        errs.append(abs(n - int(labels[photo]["tips"])))
        print(f"real {photo}: said {n}, truth {labels[photo]['tips']}")
    print(f"trained on {len(fakes)} fakes; mean error on real photos: {np.mean(errs):.2f}")
    rows = []
    for photo, path in tip_photos("test").items():
        empty = predict(w, b, path, centers)
        rows += [{"photo": photo, "slot": "C1", "tips": 96 - len(empty), "empty_holes": " ".join(empty)},
                 {"photo": photo, "slot": "B1", "tips": 96}, {"photo": photo, "slot": "A1", "tips": 96}]
    write_tip_predictions(rows, "my_tips.csv")


if __name__ == "__main__":
    main()
