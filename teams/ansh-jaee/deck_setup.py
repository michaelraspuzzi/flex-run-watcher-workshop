"""Layer 2: Pre-run (`00_start`) and post-pickup (`01_water`) deck setup validator.

Glare-robust, exposure-invariant, and dye-color-agnostic checks on the default
1920x1080 robot camera photo:
  1. `plates_swapped` (D1 deep-well vs D3 clear flat plate) via glare-masked
     log-Laplacian 40th-percentile texture ratio `log(D3/D1)`.
  2. `missing_tips` (with exact row detail A-H) and pre-pickup `tip_miss` across
     slots C1 (cols 1-12), B1 (cols 13-24), and A1 (cols 25-36), using static
     left-deck phase correlation, local ring-minus-core contrast, and per-box
     bimodal Otsu with unimodal fallback.
  3. Post-pickup tip-seat verification at `01_water`: if any hole in the target
     column is STILL occupied after `pickUpTip`, that tip failed to seat.
"""
import cv2
import numpy as np
from common import c1_hole_centers
from telemetry import infer_tip_column, step_checkpoint_time

# Static aluminum left deck patch for sub-pixel jitter registration (x0, y0, x1, y1)
LEFT_DECK_ROI = (580, 260, 770, 740)

# Plate interiors excluding latches, clips, and outer rims (x0, y0, x1, y1)
D1_INTERIOR = (792, 588, 888, 652)
D3_INTERIOR = (1042, 605, 1106, 653)

# Black frame reference on left deck for glare-safe black-level floor
DECK_BLACK_ROI = (610, 680, 690, 740)

# Projective corner calibration (A1, A12, H1, H12) for B1 and A1 in default 1920x1080
SLOT_CORNERS = {
    "B1": np.array([[831.1, 366.4], [917.0, 390.5], [828.2, 424.0], [916.2, 444.0]], dtype=np.float64),
    "A1": np.array([[835.0, 276.5], [918.0, 306.0], [832.8, 329.5], [917.0, 355.5]], dtype=np.float64),
}

# Hole sampling radii (r_core, r_ring_in, r_ring_out) tuned to perspective pitch
SLOT_RADII = {
    "C1": (2.1, 3.2, 4.6),
    "B1": (1.9, 2.9, 4.2),
    "A1": (1.7, 2.6, 3.8),
}

# D2 trough 1 (dye), empty troughs 5-9, and trough 12 (waste) for reversed-trough check
D2_T1_ROI = (920, 605, 933, 655)
D2_EMPTY_ROI = (962, 600, 998, 660)
D2_T12_ROI = (1006, 600, 1018, 655)

# Rack front-skirt ROI per slot for local black-level floor
RACK_SKIRT_ROI = {
    "C1": (820, 548, 920, 560),
    "B1": (825, 446, 920, 458),
    "A1": (830, 357, 920, 369),
}

ROWS = "ABCDEFGH"
COLS = range(1, 13)


def _grid_from_corners(corners):
    """Build 96-hole projective grid {'A1': (x, y), ...} from [A1, A12, H1, H12]."""
    src = np.array([[0.0, 0.0], [11.0, 0.0], [0.0, 7.0], [11.0, 7.0]], dtype=np.float64)
    H, _ = cv2.findHomography(src, corners)
    centers = {}
    for r_i, r_ch in enumerate(ROWS):
        for c in COLS:
            pt = H @ np.array([float(c - 1), float(r_i), 1.0])
            centers[f"{r_ch}{c}"] = (float(pt[0] / pt[2]), float(pt[1] / pt[2]))
    return centers


def slot_hole_centers(slot):
    """Return 96-hole centers {'A1': (x, y), ...} for slot 'C1', 'B1', or 'A1'."""
    if slot == "C1":
        return c1_hole_centers(zoom=False)
    return _grid_from_corners(SLOT_CORNERS[slot])


def build_deck_reference(ref_photo_path):
    """Extract normalized left-deck reference patch for sub-pixel registration."""
    gray = cv2.imread(ref_photo_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    x0, y0, x1, y1 = LEFT_DECK_ROI
    patch = gray[y0:y1, x0:x1]
    patch = patch - patch.mean()
    std = patch.std()
    return patch / (std + 1e-6)


def estimate_camera_shift(gray, ref_patch=None, max_shift=8.0):
    """Estimate (dx, dy) pixel shift of `gray` relative to `ref_patch` via phase correlation."""
    if ref_patch is None:
        return 0.0, 0.0
    x0, y0, x1, y1 = LEFT_DECK_ROI
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    patch = patch - patch.mean()
    patch = patch / (patch.std() + 1e-6)
    win = cv2.createHanningWindow((patch.shape[1], patch.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(ref_patch * win, patch * win)
    if response < 0.15 or abs(dx) > max_shift or abs(dy) > max_shift:
        return 0.0, 0.0
    return float(dx), float(dy)


def _glare_masked_lap_p40(gray, roi, dx=0.0, dy=0.0):
    """Exposure- and glare-invariant 40th-percentile log-Laplacian texture inside `roi`."""
    x0, y0, x1, y1 = roi
    h, w = gray.shape
    ix0 = max(0, int(round(x0 + dx)))
    iy0 = max(0, int(round(y0 + dy)))
    ix1 = min(w, int(round(x1 + dx)))
    iy1 = min(h, int(round(y1 + dy)))
    patch = gray[iy0:iy1, ix0:ix1].astype(np.float32)
    if patch.size == 0:
        return 0.0

    # Mask saturated glare pixels dilated by 3x3, plus 2 px border
    glare = (patch >= 245.0).astype(np.uint8)
    glare = cv2.dilate(glare, np.ones((3, 3), np.uint8)) > 0
    valid = ~glare
    valid[:2, :] = False
    valid[-2:, :] = False
    valid[:, :2] = False
    valid[:, -2:] = False

    log_img = np.log(patch + 8.0)
    smooth = cv2.GaussianBlur(log_img, (0, 0), sigmaX=0.8)
    lap = np.abs(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3))

    vals = lap[valid] if valid.sum() >= 30 else lap[2:-2, 2:-2].ravel()
    return float(np.percentile(vals, 40))


def check_plates_swapped(img_path, ref_patch=None):
    """Detect D1 <-> D3 plate swap from a default 1920x1080 robot camera photo.

    Returns dict with `swapped` bool, `score` = log((D3 + 1e-4)/(D1 + 1e-4)),
    `d1_tex`, and `d3_tex`. Normal layout has score > 0 (typically +1.7..+2.4);
    swapped has score < 0 (typically -1.9) AND d1_tex > 0.015.
    """
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"swapped": False, "score": 0.0, "d1_tex": 0.0, "d3_tex": 0.0}
    dx, dy = estimate_camera_shift(gray, ref_patch)
    d1_tex = _glare_masked_lap_p40(gray, D1_INTERIOR, dx, dy)
    d3_tex = _glare_masked_lap_p40(gray, D3_INTERIOR, dx, dy)
    score = float(np.log((d3_tex + 1e-4) / (d1_tex + 1e-4)))
    # Require both relative flip AND clear-plate texture actually present in D1
    swapped = (score < 0.0) and (d1_tex > 0.015)
    return {"swapped": swapped, "score": score, "d1_tex": d1_tex, "d3_tex": d3_tex}


def _otsu_1d(vals):
    """Exact 1D Otsu threshold on continuous values, returning (thresh, fisher_sep, mu_lo, mu_hi)."""
    v = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(v)
    if n < 2 or float(v[-1] - v[0]) < 1e-6:
        return float(v[0]), 0.0, float(v[0]), float(v[-1])

    best_var = -1.0
    best_t = float(v[n // 2])
    best_stats = (float(v[0]), float(v[-1]), 0.0)
    for i in range(1, n):
        if v[i] == v[i - 1]:
            continue
        lo, hi = v[:i], v[i:]
        w0, w1 = i / n, (n - i) / n
        m0, m1 = float(lo.mean()), float(hi.mean())
        between = w0 * w1 * (m1 - m0) ** 2
        if between > best_var:
            best_var = between
            best_t = 0.5 * (v[i - 1] + v[i])
            s0 = float(lo.var()) if len(lo) > 1 else 0.0
            s1 = float(hi.var()) if len(hi) > 1 else 0.0
            fisher = (m1 - m0) / (np.sqrt(0.5 * (s0 + s1)) + 1e-3)
            best_stats = (m0, m1, float(fisher))
    return best_t, best_stats[2], best_stats[0], best_stats[1]


def inspect_tip_box(img_path, slot="C1", ref_patch=None):
    """Classify all 96 holes of `slot` ('C1', 'B1', or 'A1') as empty or occupied.

    Uses local ring-minus-core contrast `d_i = r_p75 - c_mean` so smooth additive
    glare cancels out, plus bimodal Otsu with a glare-safe unimodal fallback so
    100%-full boxes never get spuriously split.
    """
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"empty": [], "tips": 96, "scores": {}, "bimodal": False, "fisher": 0.0}
    gray_f = gray.astype(np.float32)
    dx, dy = estimate_camera_shift(gray, ref_patch)

    centers = slot_hole_centers(slot)
    r_core, r_in, r_out = SLOT_RADII[slot]
    rad = int(np.ceil(r_out)) + 1
    h, w = gray_f.shape

    holes = list(centers.keys())
    drops = {}
    rings = {}
    for hole in holes:
        cx = centers[hole][0] + dx
        cy = centers[hole][1] + dy
        ix, iy = int(round(cx)), int(round(cy))
        x0, x1 = max(0, ix - rad), min(w, ix + rad + 1)
        y0, y1 = max(0, iy - rad), min(h, iy + rad + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.hypot(xx - cx, yy - cy)
        patch = gray_f[y0:y1, x0:x1]
        core_vals = patch[dist <= r_core]
        ring_vals = patch[(dist >= r_in) & (dist <= r_out)]
        c_mean = float(core_vals.mean()) if core_vals.size else float(gray_f[iy, ix])
        r_p75 = float(np.percentile(ring_vals, 75)) if ring_vals.size else c_mean
        drops[hole] = r_p75 - c_mean
        rings[hole] = r_p75

    # Glare-safe black-level and rack scale
    sx0, sy0, sx1, sy1 = RACK_SKIRT_ROI[slot]
    bx0, by0, bx1, by1 = DECK_BLACK_ROI
    skirt = gray_f[
        max(0, int(round(sy0 + dy))):min(h, int(round(sy1 + dy))),
        max(0, int(round(sx0 + dx))):min(w, int(round(sx1 + dx))),
    ]
    black = gray_f[
        max(0, int(round(by0 + dy))):min(h, int(round(by1 + dy))),
        max(0, int(round(bx0 + dx))):min(w, int(round(bx1 + dx))),
    ]
    bl_skirt = float(np.percentile(skirt, 15)) if skirt.size else 0.0
    bl_deck = float(np.percentile(black, 10)) + 15.0 if black.size else bl_skirt
    black_level = min(bl_skirt, bl_deck)
    ring_p25 = float(np.percentile(list(rings.values()), 25))
    scale = max(ring_p25 - black_level, 8.0)

    d_arr = np.array([drops[h] for h in holes], dtype=np.float64)
    s_arr = d_arr / scale
    thresh, fisher, mu_lo, mu_hi = _otsu_1d(d_arr)
    bimodal = (fisher > 4.0) and ((mu_hi - mu_lo) > max(6.0, 0.15 * scale))

    if bimodal:
        empty = [h for h in holes if drops[h] >= thresh]
    else:
        empty = list(holes) if float(np.median(s_arr)) >= 0.60 else []

    return {
        "empty": empty,
        "tips": 96 - len(empty),
        "scores": {h: float(drops[h] / scale) for h in holes},
        "drops": drops,
        "bimodal": bimodal,
        "fisher": fisher,
        "scale": scale,
    }


def _tip_column_to_slot_col(tip_col):
    """Convert 1-based tip_column (1..36) -> (slot, col_in_slot 1..12)."""
    idx = int(tip_col) - 1
    slot = ("C1", "B1", "A1")[idx // 12]
    return slot, (idx % 12) + 1


def _start_photo(run):
    photos = run.get("photos", {})
    for key in ("00_start", "robot_camera"):
        if key in photos:
            return key, photos[key]
    return None, None


def check_start_surprise_faults(img_path, ref_patch=None):
    """Pre-run (`00_start`) dye-agnostic guards for reversed D2 trough and reused/dirty D3 plate."""
    bgr = cv2.imread(img_path)
    if bgr is None:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dx, dy = estimate_camera_shift(gray, ref_patch)
    h, w = bgr.shape[:2]

    def _crop(roi):
        x0, y0, x1, y1 = roi
        return bgr[
            max(0, int(round(y0 + dy))):min(h, int(round(y1 + dy))),
            max(0, int(round(x0 + dx))):min(w, int(round(x1 + dx))),
        ]

    # Only run color-based guards when rail lights are on (bright run photo, not dim photo-only)
    if float(gray.mean()) < 45.0:
        return []

    out = []
    # 1) Reversed trough D2 (180 deg rotation puts dye in waste well 12 instead of well 1)
    t1 = _crop(D2_T1_ROI).astype(np.float32)
    t12 = _crop(D2_T12_ROI).astype(np.float32)
    emp = _crop(D2_EMPTY_ROI).astype(np.float32)
    if t1.size and t12.size and emp.size:
        me = np.median(emp.reshape(-1, 3), axis=0)
        def _chr_od(patch):
            mp = np.median(patch.reshape(-1, 3), axis=0)
            od = -np.log((mp + 1.0) / (me + 1.0))
            od -= od.mean()
            return float(np.linalg.norm(od))
        c1, c12 = _chr_od(t1), _chr_od(t12)
        if c12 > 0.06 and c12 > 1.5 * c1:
            out.append({
                "fault": "other",
                "detail": "trough_reversed",
                "reason": f"D2 trough 12 (waste) appears dyed at 00_start (T12={c12:.3f} vs T1={c1:.3f}; trough rotated 180 deg?)",
            })

    # 2) Dirty / reused D3 plate already dyed at 00_start (Lab chroma p95: empty 2.2-5.8, dyed 8.5-17.5)
    d3_patch = _crop(D3_INTERIOR)
    if d3_patch.size:
        lab = cv2.cvtColor(d3_patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
        p95 = float(np.percentile(chroma, 95))
        if p95 > 8.5:
            out.append({
                "fault": "prefilled_wells",
                "detail": "dirty_plate_D3",
                "reason": f"D3 clear plate already shows dye chroma at 00_start (chroma_p95={p95:.2f} > 8.5; reused plate?)",
            })

    return out


def check_deck_setup(run, ref_patch=None):
    """Run all Layer 2 deck setup checks on `00_start` (and `01_water` if present).

    Returns a list of alarm dicts sorted by `alarm_s`.
    """
    events = []
    start_key, start_path = _start_photo(run)
    if start_path is None:
        return events

    t_start = step_checkpoint_time(run, "00_start")
    if t_start is None:
        t_start = 0.0 if not run.get("steps") else 10.0

    # 1) plates_swapped (D1 <-> D3)
    plate_res = check_plates_swapped(start_path, ref_patch=ref_patch)
    if plate_res["swapped"]:
        events.append({
            "fault": "plates_swapped",
            "detail": "D1 <-> D3",
            "alarm_s": t_start,
            "source": f"setup:{start_key}",
            "reason": (
                f"plates swapped log(D3/D1)={plate_res['score']:.2f} "
                f"(d1_tex={plate_res['d1_tex']:.4f}, d3_tex={plate_res['d3_tex']:.4f})"
            ),
        })

    # 1b) Reversed trough D2 or dirty/reused D3 plate at 00_start
    if not plate_res["swapped"]:
        for sf in check_start_surprise_faults(start_path, ref_patch=ref_patch):
            events.append({
                "fault": sf["fault"],
                "detail": sf["detail"],
                "alarm_s": t_start,
                "source": f"setup:{start_key}",
                "reason": sf["reason"],
            })

    # 2) Pre-run tip presence in target tip_column_used
    tip_col = infer_tip_column(run)
    if tip_col is not None and 1 <= tip_col <= 36:
        slot, col_num = _tip_column_to_slot_col(tip_col)
        box = inspect_tip_box(start_path, slot=slot, ref_patch=ref_patch)
        empty_set = set(box["empty"])
        missing_rows = [r for r in ROWS if f"{r}{col_num}" in empty_set]
        if len(missing_rows) == 8:
            events.append({
                "fault": "tip_miss",
                "detail": "",
                "alarm_s": t_start,
                "source": f"setup:{start_key}",
                "reason": f"target column {slot} col {col_num} is completely empty at 00_start",
            })
        elif 1 <= len(missing_rows) <= 7:
            events.append({
                "fault": "missing_tips",
                "detail": " ".join(missing_rows),
                "alarm_s": t_start,
                "source": f"setup:{start_key}",
                "reason": f"{len(missing_rows)} missing tips in {slot} col {col_num}: {' '.join(missing_rows)}",
            })

        # 3) Post-pickup tip-seat verification at 01_water:
        #    If a tip was present at 00_start AND is STILL sitting in the rack at 01_water
        #    (both classified occupied AND did not darken by >35% relative to 00_start),
        #    it failed to seat on the 8-channel pipette during pickUpTip.
        water_path = run.get("photos", {}).get("01_water")
        if water_path is not None and len(missing_rows) == 0:
            box_after = inspect_tip_box(water_path, slot=slot, ref_patch=ref_patch)
            empty_after = set(box_after["empty"])
            g0 = cv2.imread(start_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            g1 = cv2.imread(water_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            dx0, dy0 = estimate_camera_shift(g0.astype(np.uint8), ref_patch)
            dx1, dy1 = estimate_camera_shift(g1.astype(np.uint8), ref_patch)
            gain = float(np.median(g0[580:660, 680:740])) / (float(np.median(g1[580:660, 680:740])) + 1e-6)
            centers = slot_hole_centers(slot)
            left_in_rack = []
            for r in ROWS:
                h = f"{r}{col_num}"
                if h in empty_after:
                    continue
                x, y = centers[h]
                x0i, y0i = int(round(x + dx0)), int(round(y + dy0))
                x1i, y1i = int(round(x + dx1)), int(round(y + dy1))
                v0 = float(g0[y0i - 1:y0i + 2, x0i - 1:x0i + 2].mean())
                v1 = float(g1[y1i - 1:y1i + 2, x1i - 1:x1i + 2].mean()) * gain
                if v1 / (v0 + 1.0) > 0.65:
                    left_in_rack.append(r)
            if 1 <= len(left_in_rack) <= 7:
                t_water = step_checkpoint_time(run, "01_water") or 75.0
                events.append({
                    "fault": "missing_tips",
                    "detail": " ".join(left_in_rack),
                    "alarm_s": t_water,
                    "source": "setup:01_water",
                    "reason": f"tips still in rack after pickUpTip ({slot} col {col_num}): {' '.join(left_in_rack)}",
                })

    events.sort(key=lambda e: (e["alarm_s"] is None, e["alarm_s"] or 0.0))
    return events
