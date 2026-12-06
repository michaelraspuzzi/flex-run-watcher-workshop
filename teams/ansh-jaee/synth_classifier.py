"""Physics-based synthetic data generator & pure-numpy MLP liquid fault classifier.

Why this exists:
  1. Real training data has only 7 runs and ZERO examples of `low_dye` or
     `prefilled_wells`, and all training runs use pink dye with clean lighting.
  2. Evaluation environments introduce glare and a different (more purple) dye.
  3. Live-round submission requires pure `numpy` + `opencv-python` and fast
     runtime (<1-2 s).

This module provides:
  - `recolor_and_glare_image(...)`: fast Beer-Lambert optical re-rendering that
    turns real pink checkpoint photos into purple/blue/arbitrary dye + specular
    glare hotspots + exposure jitter (used for augmentation & stress testing).
  - `simulate_serial_dilution_concentrations(...)`: exact `serial_dilution.py`
    mass-balance simulator for `normal`, `low_water`, `low_dye`, `missing_tips`,
    `prefilled_wells`, and `other`.
  - `LiquidFaultMLP`: pure-numpy 1-hidden-layer ReLU MLP (Adam + L2 decay)
    trained on standardized, self-calibrated, dye-color-agnostic features so it
    can form a closed non-linear boundary around `normal` (which sits in the
    interior of feature space, surrounded on different sides by each fault).
"""
import cv2
import numpy as np
from vision_liquid import (
    ROBOT_SILVER_DECK,
    compute_chromatic_od,
    exposure_normalize,
    extract_robot_features,
    summarize_plate_matrix,
)

CLASSES = ["normal", "low_water", "low_dye", "missing_tips", "prefilled_wells", "other"]

DYE_SPECTRA_BGR = {
    "pink": np.array([-0.15, 0.85, -0.50], dtype=np.float32),
    "purple": np.array([-0.68, 0.68, 0.27], dtype=np.float32),
    "violet": np.array([-0.72, 0.55, 0.42], dtype=np.float32),
    "blue": np.array([-0.68, -0.05, 0.73], dtype=np.float32),
    "teal": np.array([-0.40, -0.45, 0.80], dtype=np.float32),
}


def _norm_vec(v):
    v = np.asarray(v, dtype=np.float32)
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def recolor_and_glare_image(img_t, img_0, target_dye="purple", n_glare=6, exposure_scale=1.0, seed=0):
    """Fast Beer-Lambert re-rendering of a checkpoint photo to a new dye hue + specular glare.

    Only re-renders the active deck region (plates + trough) and injects local
    glare patches without allocating full-frame coordinate grids.
    """
    rng = np.random.default_rng(seed)
    out = exposure_normalize(img_t, img_0, ROBOT_SILVER_DECK).copy()

    # Recolor only the deck region containing D1, D2, D3 (x=760..1140, y=560..690)
    rx0, ry0, rx1, ry1 = 760, 560, 1140, 690
    sub_t = out[ry0:ry1, rx0:rx1]
    sub_0 = img_0[ry0:ry1, rx0:rx1].astype(np.float32)
    od_chr, od_tot, _ = compute_chromatic_od(sub_t, sub_0)

    u_src = _norm_vec(DYE_SPECTRA_BGR["pink"])
    u_dst = _norm_vec(DYE_SPECTRA_BGR[target_dye] if isinstance(target_dye, str) else target_dye)

    conc = np.maximum(0.0, np.tensordot(od_chr, u_src, axes=([2], [0])))
    od_res = od_tot - conc[..., None] * u_src[None, None, :]
    od_new = od_res + conc[..., None] * u_dst[None, None, :]
    out[ry0:ry1, rx0:rx1] = (sub_0 + 1.0) * np.exp(-od_new) - 1.0

    if exposure_scale != 1.0:
        out *= float(exposure_scale)

    # Inject anisotropic white specular glare blobs locally over D1/D2/D3
    h, w = out.shape[:2]
    for _ in range(n_glare):
        gx = float(rng.uniform(790, 1110))
        gy = float(rng.uniform(585, 670))
        sx = float(rng.uniform(3.0, 10.0))
        sy = float(rng.uniform(3.0, 8.0))
        amp = float(rng.uniform(80.0, 190.0))
        y0, y1 = max(0, int(gy - 3 * sy)), min(h, int(gy + 3 * sy) + 1)
        x0, x1 = max(0, int(gx - 3 * sx)), min(w, int(gx + 3 * sx) + 1)
        yy = np.arange(y0, y1, dtype=np.float32)[:, None]
        xx = np.arange(x0, x1, dtype=np.float32)[None, :]
        blob = amp * np.exp(-0.5 * (((xx - gx) / sx) ** 2 + ((yy - gy) / sy) ** 2))
        out[y0:y1, x0:x1, :] += blob[..., None]

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def simulate_serial_dilution_concentrations(
    n_cols=6,
    water_ml=11.0,
    dye_ml=5.0,
    missing_rows=(),
    prefill_d1=None,
    prefill_d3=None,
):
    """Exact mass-balance simulation of `protocol/serial_dilution.py`.

    Returns `(d1_od, d3_od)` of shape `(8, n_cols)` normalized so stock dye = 1.0.
    """
    missing = set(missing_rows)
    prefill_d1 = prefill_d1 or {}
    prefill_d3 = prefill_d3 or {}

    d1_vol = np.zeros((8, n_cols), dtype=np.float64)
    d1_dye = np.zeros((8, n_cols), dtype=np.float64)
    for (r, c), v in prefill_d1.items():
        d1_vol[r, c] += v

    avail_water_ul = max(0.0, water_ml * 1000.0 - 900.0)
    targets = list(range(1, n_cols))
    for k in range(0, len(targets), 3):
        trip = targets[k:k + 3]
        need = (200.0 * len(trip) + 20.0) * (8 - len(missing))
        frac = min(1.0, avail_water_ul / max(need, 1.0))
        avail_water_ul = max(0.0, avail_water_ul - need)
        for c in trip:
            for r in range(8):
                if r in missing:
                    continue
                d1_vol[r, c] += 200.0 * frac

    avail_dye_ul = max(0.0, dye_ml * 1000.0 - 800.0)
    dye_need = 400.0 * (8 - len(missing))
    dye_frac = min(1.0, avail_dye_ul / max(dye_need, 1.0))
    for r in range(8):
        if r in missing:
            continue
        added = 400.0 * dye_frac
        d1_vol[r, 0] += added
        d1_dye[r, 0] += added

    for i in range(n_cols - 1):
        for r in range(8):
            if r in missing:
                continue
            src_v = d1_vol[r, i]
            take = min(200.0, max(0.0, src_v - 30.0))
            conc = d1_dye[r, i] / max(src_v, 1e-6)
            d1_vol[r, i] -= take
            d1_dye[r, i] -= take * conc
            d1_vol[r, i + 1] += take
            d1_dye[r, i + 1] += take * conc

    d3_vol = np.zeros((8, n_cols), dtype=np.float64)
    d3_dye = np.zeros((8, n_cols), dtype=np.float64)
    for (r, c), v in prefill_d3.items():
        d3_vol[r, c] += v
    for c in range(n_cols):
        for r in range(8):
            if r in missing:
                continue
            src_v = d1_vol[r, c]
            take = min(100.0, max(0.0, src_v - 20.0))
            conc = d1_dye[r, c] / max(src_v, 1e-6)
            d3_vol[r, c] += take
            d3_dye[r, c] += take * conc

    d1_od = (d1_dye / np.maximum(d1_vol, 1.0)) * np.minimum(1.0, d1_vol / 180.0)
    d3_od = (d3_dye / np.maximum(d3_vol, 1.0)) * np.minimum(1.0, d3_vol / 90.0)
    return d1_od, d3_od


def robot_feature_vector(rf):
    """Fixed-length (13,) dye-color-agnostic feature vector from `extract_robot_features`."""
    wd = rf.get("water_drop", {})
    d1 = rf.get("d1", {})
    d3 = rf.get("d3", {})
    row_ratios = d3.get("row_ratios", [1.0] * 8)
    # Interior rows B..G (indices 1..6) avoid top/bottom rim rolloff on robot D3
    int_rows = row_ratios[1:7]
    int_min = float(min(int_rows)) if int_rows else 1.0
    int_cv = float(np.std(int_rows) / (np.mean(int_rows) + 1e-4)) if int_rows else 0.0
    return np.array([
        wd.get("t23_ratio", 6.5),
        wd.get("t2_ratio", 7.0),
        wd.get("t23_mean", 18.0),
        d1.get("c1", 0.06),
        d1.get("tail_ratio", 0.20),
        d3.get("c1", 0.095),
        d3.get("mid_ratio", 0.80),
        d3.get("c4_c2", 0.65),
        int_min,
        int_cv,
        d3.get("min_well_res", -0.20),
        d3.get("min_well_z", -2.0),
        float(len(d3.get("well_outliers", []))),
    ], dtype=np.float64)


def full_feature_vector(rf, ip):
    """Fixed-length (22,) feature vector combining robot + iPhone features."""
    base = robot_feature_vector(rf)
    id3 = ip.get("iphone_d3", {})
    i_rows = id3.get("row_ratios", [1.0] * 8)
    i_row_cv = float(np.std(i_rows) / (np.mean(i_rows) + 1e-4))
    extra = np.array([
        ip.get("dye400_tip_od", 0.36),
        ip.get("tip_c5_c1", 0.32),
        id3.get("c1", 0.19),
        id3.get("mid_ratio", 0.51),
        id3.get("c4_c2", 0.40),
        float(min(i_rows)),
        i_row_cv,
        id3.get("min_well_res", -0.18),
        id3.get("min_well_z", -1.7),
    ], dtype=np.float64)
    return np.concatenate([base, extra])


def generate_synthetic_features(real_normal_runs=None, ref_patch=None, n_per_class=220, seed=42):
    """Generate physics-simulated synthetic feature vectors across all 6 liquid classes."""
    rng = np.random.default_rng(seed)

    real_robot_normals = []
    if real_normal_runs:
        for r in real_normal_runs:
            rf = extract_robot_features(r, ref_patch=ref_patch)
            if "d3" in rf and "water_drop" in rf:
                real_robot_normals.append(robot_feature_vector(rf))
            if "00_start" in r["photos"] and "04_copy" in r["photos"] and "03_dilution" in r["photos"]:
                img0 = cv2.imread(r["photos"]["00_start"])
                img1 = cv2.imread(r["photos"]["01_water"]) if "01_water" in r["photos"] else None
                img3 = cv2.imread(r["photos"]["03_dilution"])
                img4 = cv2.imread(r["photos"]["04_copy"])
                for idx, dye in enumerate(("purple", "violet", "blue")):
                    exp = float(rng.uniform(0.75, 1.25))
                    ov = {
                        "00_start": img0,
                        "03_dilution": recolor_and_glare_image(img3, img0, dye, n_glare=5, exposure_scale=exp, seed=seed + idx),
                        "04_copy": recolor_and_glare_image(img4, img0, dye, n_glare=6, exposure_scale=exp, seed=seed + 100 + idx),
                    }
                    if img1 is not None:
                        ov["01_water"] = img1
                    rf_aug = extract_robot_features(r, ref_patch=ref_patch, img_override=ov)
                    if "d3" in rf_aug and "water_drop" in rf_aug:
                        real_robot_normals.append(robot_feature_vector(rf_aug))

    X_rob, X_full, y = [], [], []

    def _synth_one(cls_name):
        rob_scale = float(rng.uniform(0.080, 0.135))
        d1_scale = float(rng.uniform(0.052, 0.082))
        ip_scale = float(rng.uniform(0.140, 0.265))
        gamma_rob = float(rng.uniform(0.58, 0.78))
        gamma_ip = float(rng.uniform(0.82, 0.98))

        water_ml = float(rng.uniform(9.5, 12.0))
        dye_ml = float(rng.uniform(4.2, 6.0))
        missing = []
        pf_d1, pf_d3 = {}, {}
        # Broaden normal 01_water meniscus variance so the MLP relies on joint
        # meniscus + plate-gradient physics rather than overfitting to a tight 01_water cutoff.
        t23_ratio = float(rng.uniform(2.8, 9.5))
        t2_ratio = float(rng.uniform(3.4, 10.5))
        t23_mean = float(rng.uniform(9.0, 26.0))
        dye400 = float(rng.uniform(0.28, 0.46))
        tip_c5_c1 = float(rng.uniform(0.25, 0.44))

        if cls_name == "low_water":
            water_ml = float(rng.uniform(0.8, 5.2))
            t23_ratio = float(rng.uniform(1.1, 2.8))
            t2_ratio = float(rng.uniform(1.4, 3.2))
            t23_mean = float(rng.uniform(2.5, 8.5))
            tip_c5_c1 = float(rng.uniform(0.49, 0.85))
        elif cls_name == "low_dye":
            dye_ml = float(rng.uniform(0.0, 1.8))
            dye400 = float(rng.uniform(0.0, 0.13))
            rob_scale *= float(rng.uniform(0.03, 0.26))
            d1_scale *= float(rng.uniform(0.03, 0.26))
            ip_scale *= float(rng.uniform(0.03, 0.24))
        elif cls_name == "missing_tips":
            n_miss = int(rng.integers(1, 5))
            missing = list(rng.choice(8, size=n_miss, replace=False))
            tip_c5_c1 = float(rng.uniform(0.30, 1.15))
        elif cls_name == "prefilled_wells":
            # 2 wells prefilled with 200-400 uL water in D1 or D3 cols 1-4
            chosen = set()
            while len(chosen) < 2:
                chosen.add((int(rng.integers(0, 8)), int(rng.integers(0, 4))))
            for rr, cc in chosen:
                if rng.random() < 0.45:
                    pf_d1[(rr, cc)] = float(rng.uniform(250.0, 450.0))
                else:
                    pf_d3[(rr, cc)] = float(rng.uniform(150.0, 300.0))
        elif cls_name == "other":
            pass

        d1_c, d3_c = simulate_serial_dilution_concentrations(
            n_cols=6,
            water_ml=water_ml,
            dye_ml=dye_ml,
            missing_rows=missing,
            prefill_d1=pf_d1,
            prefill_d3=pf_d3,
        )

        edge_rob = np.array([0.48, 0.96, 1.00, 1.00, 1.02, 1.00, 0.95, 0.62])[:, None]
        edge_ip = np.array([0.90, 1.00, 1.00, 0.99, 1.01, 1.01, 0.98, 0.93])[:, None]

        d3_rob = rob_scale * (np.maximum(d3_c, 0.0) ** gamma_rob) * edge_rob
        d3_ip = ip_scale * (np.maximum(d3_c, 0.0) ** gamma_ip) * edge_ip
        d1_rob = d1_scale * (np.maximum(d1_c, 0.0) ** gamma_rob)

        if cls_name == "missing_tips":
            for r in missing:
                d3_rob[r] += rob_scale * rng.uniform(0.18, 0.36) * (np.maximum(d3_c.mean(axis=0), 0.0) ** gamma_rob)
                d3_ip[r] += ip_scale * rng.uniform(0.22, 0.45) * (np.maximum(d3_c.mean(axis=0), 0.0) ** gamma_ip)
        elif cls_name == "other":
            mode = int(rng.integers(0, 3))
            if mode == 0:
                d3_rob = d3_rob[:, ::-1]
                d3_ip = d3_ip[:, ::-1]
            elif mode == 1:
                bad_c = int(rng.integers(0, 4))
                d3_rob[:, bad_c] *= 0.05
                d3_ip[:, bad_c] *= 0.05
            else:
                d3_rob[:] = rob_scale * rng.uniform(0.85, 1.35)
                d3_ip[:] = ip_scale * rng.uniform(0.85, 1.35)

        d3_rob += rng.normal(0.0, 0.007, size=d3_rob.shape)
        d1_rob += rng.normal(0.0, 0.005, size=d1_rob.shape)
        d3_ip += rng.normal(0.0, 0.008, size=d3_ip.shape)

        rf_syn = {
            "water_drop": {"t23_ratio": t23_ratio, "t2_ratio": t2_ratio, "t23_mean": t23_mean},
            "d1": summarize_plate_matrix(d1_rob),
            "d3": summarize_plate_matrix(d3_rob),
        }
        ip_syn = {
            "dye400_tip_od": dye400,
            "tip_c5_c1": tip_c5_c1,
            "iphone_d3": summarize_plate_matrix(d3_ip),
        }
        return robot_feature_vector(rf_syn), full_feature_vector(rf_syn, ip_syn)

    for ci, cname in enumerate(CLASSES):
        for _ in range(n_per_class):
            vr, vf = _synth_one(cname)
            X_rob.append(vr)
            X_full.append(vf)
            y.append(ci)

    # Anchor normal class with real + purple/blue/glare-augmented real normal runs
    for vr in real_robot_normals:
        for _ in range(3):
            vr_j = vr + rng.normal(0.0, 0.015 * (np.abs(vr) + 0.05))
            X_rob.append(vr_j)
            vf_j = np.concatenate([
                vr_j,
                np.array([
                    float(rng.uniform(0.31, 0.45)),
                    float(rng.uniform(0.27, 0.44)),
                    float(rng.uniform(0.14, 0.25)),
                    float(rng.uniform(0.45, 0.63)),
                    float(rng.uniform(0.35, 0.47)),
                    float(rng.uniform(0.70, 0.85)),
                    float(rng.uniform(0.05, 0.13)),
                    float(rng.uniform(-0.24, -0.08)),
                    float(rng.uniform(-2.4, -1.1)),
                ]),
            ])
            X_full.append(vf_j)
            y.append(0)

    return np.asarray(X_rob), np.asarray(X_full), np.asarray(y, dtype=np.int64)


class LiquidFaultMLP:
    """Pure-numpy 1-hidden-layer ReLU MLP trained with Adam + L2 regularization."""

    def __init__(self, hidden=32, reg=1e-3, lr=0.025, steps=350, seed=42):
        self.hidden = hidden
        self.reg = reg
        self.lr = lr
        self.steps = steps
        self.seed = seed
        self.mean = None
        self.std = None
        self.params = None

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        Xn = (X - self.mean) / self.std

        n, d = Xn.shape
        h = self.hidden
        k = len(CLASSES)
        Y = np.zeros((n, k), dtype=np.float64)
        Y[np.arange(n), y] = 1.0

        W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, h))
        b1 = np.zeros(h, dtype=np.float64)
        W2 = rng.normal(0.0, np.sqrt(2.0 / h), size=(h, k))
        b2 = np.zeros(k, dtype=np.float64)
        params = [W1, b1, W2, b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t in range(1, self.steps + 1):
            z1 = Xn @ params[0] + params[1]
            a1 = np.maximum(0.0, z1)
            probs = self._softmax(a1 @ params[2] + params[3])

            dz2 = (probs - Y) / n
            dW2 = a1.T @ dz2 + self.reg * params[2]
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ params[2].T
            dz1 = da1 * (z1 > 0.0)
            dW1 = Xn.T @ dz1 + self.reg * params[0]
            db1 = dz1.sum(axis=0)

            grads = [dW1, db1, dW2, db2]
            for i in range(4):
                m[i] = beta1 * m[i] + (1.0 - beta1) * grads[i]
                v[i] = beta2 * v[i] + (1.0 - beta2) * (grads[i] ** 2)
                mh = m[i] / (1.0 - beta1 ** t)
                vh = v[i] / (1.0 - beta2 ** t)
                params[i] -= self.lr * mh / (np.sqrt(vh) + eps)

        self.params = params
        return self

    def predict_proba(self, x):
        xn = (np.asarray(x, dtype=np.float64).reshape(1, -1) - self.mean) / self.std
        a1 = np.maximum(0.0, xn @ self.params[0] + self.params[1])
        p = self._softmax(a1 @ self.params[2] + self.params[3])[0]
        return {cls: float(prob) for cls, prob in zip(CLASSES, p)}

    def predict(self, x):
        probs = self.predict_proba(x)
        best = max(probs.items(), key=lambda kv: kv[1])
        return best[0], best[1], probs


def train_liquid_classifiers(real_normal_runs=None, ref_patch=None, n_per_class=220, seed=42):
    """Generate physics-simulated synthetic data and train (robot_mlp, full_mlp)."""
    X_rob, X_full, y = generate_synthetic_features(
        real_normal_runs=real_normal_runs,
        ref_patch=ref_patch,
        n_per_class=n_per_class,
        seed=seed,
    )
    rob_clf = LiquidFaultMLP(hidden=32, reg=1e-3, lr=0.025, steps=350, seed=seed).fit(X_rob, y)
    full_clf = LiquidFaultMLP(hidden=32, reg=1e-3, lr=0.025, steps=350, seed=seed + 1).fit(X_full, y)
    return rob_clf, full_clf, (X_rob, X_full, y)
