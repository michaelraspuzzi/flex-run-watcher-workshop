"""Layer 3: Dye-color-agnostic, glare-robust liquid vision (robot photos + optional iPhone video).

Core principle:
  Every liquid measurement is computed via `00_start`-referenced Beer-Lambert
  Chromatic Optical Density:
      OD(x, y)   = -log((I_t'(x, y) + 1) / (I_0(x, y) + 1))
      OD_c(x, y) = OD(x, y) - mean_channel(OD(x, y))
  with per-channel exposure normalization on the static silver deck, specular
  glare masking (max_c I > 225 or mean(OD) < -0.06), and per-run automatic
  calibration of the dye color vector `u_dye`.

  As a result, the exact same code handles pink, purple, blue, or arbitrary dye
  colors and rejects localized specular glare without hardcoded RGB thresholds.

Streaming / live-round compatible:
  Works incrementally with whatever checkpoint photos have arrived so far
  (`00_start`, `01_water`, `03_dilution`, `04_copy`, `05_end`), and automatically
  uses `video_iphone.mp4` when available while gracefully falling back to
  robot-camera-only features during live feeds.
"""
import os
import cv2
import numpy as np
from deck_setup import estimate_camera_shift
from telemetry import infer_columns, step_checkpoint_time

# --- Robot camera 1920x1080 static & deck ROIs (x0, y0, x1, y1) ---
ROBOT_SILVER_DECK = (680, 580, 740, 660)
ROBOT_D2_T1_DYE = (920, 605, 933, 655)
ROBOT_D2_T2_WATER = (935, 600, 948, 660)
ROBOT_D2_T3_WALL = (949, 600, 960, 660)
ROBOT_D2_EMPTY_REF = (962, 600, 998, 660)

# Bilinear 8x12 well-grid corners (A1, A12, H1, H12) in 1920x1080 robot photo
ROBOT_D1_CORNERS = {
    "A1": (797.5, 591.0),
    "A12": (885.5, 594.0),
    "H1": (797.5, 657.0),
    "H12": (885.5, 660.0),
}
ROBOT_D3_CORNERS = {
    "A1": (1045.5, 610.5),
    "A12": (1100.5, 612.5),
    "H1": (1045.5, 662.0),
    "H12": (1100.5, 664.0),
}

# --- iPhone 960x720 ROIs (calibrated to train_02_normal; registered per run via phaseCorrelate) ---
IPHONE_REG_ROI = (300, 300, 750, 600)
IPHONE_D3_EMPTY_REF = (785, 425, 835, 515)
IPHONE_D3_6COL_CORNERS = {
    "A1": (645.0, 434.0),
    "A6": (725.0, 434.0),
    "H1": (655.0, 502.0),
    "H6": (742.0, 502.0),
}
IPHONE_DYE_TIP_LIQ = (345, 295, 405, 355)
IPHONE_DYE_TIP_DRY = (345, 245, 405, 275)

ROWS = "ABCDEFGH"


def _shift_roi(roi, dx=0.0, dy=0.0, shape=None):
    x0, y0, x1, y1 = roi
    ix0, iy0 = int(round(x0 + dx)), int(round(y0 + dy))
    ix1, iy1 = int(round(x1 + dx)), int(round(y1 + dy))
    if shape is not None:
        h, w = shape[:2]
        ix0, ix1 = max(0, ix0), min(w, ix1)
        iy0, iy1 = max(0, iy0), min(h, iy1)
    return ix0, iy0, ix1, iy1


def _crop(img, roi, dx=0.0, dy=0.0):
    x0, y0, x1, y1 = _shift_roi(roi, dx, dy, img.shape)
    return img[y0:y1, x0:x1]


def exposure_normalize(img_t, img_0, deck_roi=ROBOT_SILVER_DECK, dx_t=0.0, dy_t=0.0, dx_0=0.0, dy_0=0.0):
    """Scale each BGR channel of `img_t` so the static silver deck matches `img_0`."""
    ref0 = _crop(img_0, deck_roi, dx_0, dy_0).astype(np.float32)
    reft = _crop(img_t, deck_roi, dx_t, dy_t).astype(np.float32)
    med0 = np.median(ref0.reshape(-1, 3), axis=0)
    medt = np.median(reft.reshape(-1, 3), axis=0)
    gain = med0 / np.maximum(medt, 1.0)
    return np.clip(img_t.astype(np.float32) * gain[None, None, :], 0.0, 255.0)


def compute_chromatic_od(img_t_norm, img_0, glare_hi=225.0):
    """Compute Beer-Lambert chromatic OD `(H, W, 3)` and valid (non-glare) mask `(H, W)`."""
    f0 = img_0.astype(np.float32)
    ft = img_t_norm.astype(np.float32)
    od = -np.log((ft + 1.0) / (f0 + 1.0))
    od_mean = od.mean(axis=2, keepdims=True)
    od_chr = od - od_mean
    # Mask both saturated highlights AND unsaturated additive glare (brighter than 00_start)
    valid = (
        (ft.max(axis=2) < glare_hi)
        & (f0.max(axis=2) < glare_hi)
        & (od_mean[..., 0] > -0.04)
    )
    return od_chr, od, valid


def calibrate_dye_axis(od_chr, valid, region_mask, fallback_img0=None, dx0=0.0, dy0=0.0):
    """Self-calibrate unit dye vector `u_dye` (3,) in chromatic-OD space from the active plate.

    Works identically for pink, purple, blue, or any dye hue.
    Falls back to D2 trough 1 vs empty troughs 5-9 in `00_start` if plate signal is weak.
    """
    m = valid & region_mask
    pts = od_chr[m]
    if len(pts) >= 20:
        norms = np.linalg.norm(pts, axis=1)
        thr = float(np.percentile(norms, 85))
        top = pts[norms >= max(thr, 0.025)]
        if len(top) >= 8:
            vec = np.median(top, axis=0)
            nrm = float(np.linalg.norm(vec))
            if nrm > 0.015:
                return vec / nrm

    if fallback_img0 is not None:
        t1 = _crop(fallback_img0, ROBOT_D2_T1_DYE, dx0, dy0).astype(np.float32)
        emp = _crop(fallback_img0, ROBOT_D2_EMPTY_REF, dx0, dy0).astype(np.float32)
        if t1.size and emp.size:
            m1 = np.median(t1.reshape(-1, 3), axis=0)
            me = np.median(emp.reshape(-1, 3), axis=0)
            od_t = -np.log((m1 + 1.0) / (me + 1.0))
            od_t = od_t - od_t.mean()
            nrm = float(np.linalg.norm(od_t))
            if nrm > 0.01:
                return od_t / nrm

    # Neutral fallback (only reached if both plate and trough have zero chromatic signal)
    u = np.array([-0.4, 0.8, -0.4], dtype=np.float32)
    return u / np.linalg.norm(u)


def _bilinear_grid(corners, n_rows, n_cols, max_cols_span):
    """Return `(n_rows, n_cols, 2)` well centers from A1, A_last, H1, H_last corners."""
    a1 = np.array(corners["A1"], dtype=np.float64)
    al = np.array(corners[f"A{max_cols_span}"], dtype=np.float64)
    h1 = np.array(corners["H1"], dtype=np.float64)
    hl = np.array(corners[f"H{max_cols_span}"], dtype=np.float64)
    grid = np.zeros((n_rows, n_cols, 2), dtype=np.float64)
    for r in range(n_rows):
        v = r / float(n_rows - 1)
        left = (1.0 - v) * a1 + v * h1
        right = (1.0 - v) * al + v * hl
        for c in range(n_cols):
            u = c / float(max_cols_span - 1)
            grid[r, c] = (1.0 - u) * left + u * right
    return grid


def sample_well_matrix(od_chr, valid, u_dye, corners, n_cols=6, max_cols_span=12, half_x=2, half_y=2, dx=0.0, dy=0.0):
    """Project `od_chr` onto `u_dye` and compute glare-masked median for each `(row, col)` well.

    If a well is >65% occluded by glare, it is imputed from its column's non-glare
    median so a specular glare blob on one well never mimics a prefilled/missing well.
    """
    proj = np.tensordot(od_chr, u_dye, axes=([2], [0]))
    grid = _bilinear_grid(corners, 8, n_cols, max_cols_span)
    h, w = proj.shape
    mat = np.full((8, n_cols), np.nan, dtype=np.float64)
    for r in range(8):
        for c in range(n_cols):
            cx = int(round(grid[r, c, 0] + dx))
            cy = int(round(grid[r, c, 1] + dy))
            x0, x1 = max(0, cx - half_x), min(w, cx + half_x + 1)
            y0, y1 = max(0, cy - half_y), min(h, cy + half_y + 1)
            sub_v = valid[y0:y1, x0:x1]
            sub_p = proj[y0:y1, x0:x1]
            if sub_p.size and (sub_v.mean() >= 0.35):
                mat[r, c] = float(np.median(sub_p[sub_v]))
    # Impute glare-occluded wells from their column's valid median (or 0.0 if entire column occluded)
    for c in range(n_cols):
        col = mat[:, c]
        ok = ~np.isnan(col)
        fill = float(np.median(col[ok])) if ok.any() else 0.0
        col[~ok] = fill
    return mat


def _region_mask_from_grid(shape, corners, n_cols, max_cols_span, pad=4, dx=0.0, dy=0.0):
    grid = _bilinear_grid(corners, 8, n_cols, max_cols_span)
    xs = grid[..., 0] + dx
    ys = grid[..., 1] + dy
    h, w = shape[:2]
    x0 = max(0, int(np.floor(xs.min())) - pad)
    x1 = min(w, int(np.ceil(xs.max())) + pad + 1)
    y0 = max(0, int(np.floor(ys.min())) - pad)
    y1 = min(h, int(np.ceil(ys.max())) + pad + 1)
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def summarize_plate_matrix(mat):
    """Compute dye-color- and concentration-invariant summary features from an `8 x N` OD matrix."""
    n_cols = mat.shape[1]
    k = min(6, n_cols)
    sub = mat[:, :k]
    col_med = np.median(sub, axis=0)  # (k,)
    c1 = float(col_med[0])
    c2 = float(col_med[1]) if k > 1 else c1
    c3 = float(col_med[2]) if k > 2 else c2
    c4 = float(col_med[3]) if k > 3 else c3
    c5 = float(col_med[4]) if k > 4 else c4
    c6 = float(col_med[5]) if k > 5 else c5

    eps = 1e-4
    mid_ratio = float((c3 + c4) / (max(c1 + c2, 0.01) + eps))
    c4_c2 = float(c4 / (max(c2, 0.005) + eps))
    c4_c1 = float(c4 / (max(c1, 0.005) + eps))
    tail_ratio = float(c6 / (max(c1, 0.005) + eps))

    # Row uniformity over active columns 1..4 (invariant to overall concentration)
    active = sub[:, :min(4, k)]
    row_means = np.median(active, axis=1)
    plate_med = float(np.median(row_means))
    row_ratios = row_means / max(plate_med, 0.01)
    min_row_ratio = float(row_ratios.min())

    # Rank-1 SVD bilinear residual over cols 1..4 for isolated prefilled_wells detection
    # M ≈ s0 * u0 * v0^T; isolated 1-2 well dilutions appear as strong negative relative residuals.
    if active.shape[1] >= 3 and plate_med > 0.02:
        U, S, Vt = np.linalg.svd(active, full_matrices=False)
        rank1 = S[0] * np.outer(U[:, 0], Vt[0, :])
        # Ensure positive sign orientation
        if rank1.mean() < 0:
            rank1 = -rank1
        # Relative residual where predicted signal is meaningful (> 0.015)
        denom = np.maximum(rank1, 0.015)
        rel_res = (active - rank1) / denom
        # Robust z-score using MAD across the 8x4 block
        med_r = float(np.median(rel_res))
        mad_r = float(np.median(np.abs(rel_res - med_r))) * 1.4826 + 0.04
        z_res = (rel_res - med_r) / mad_r
        # Ignore rows that are globally missing (row_ratio < 0.45) so missing_tips isn't confused
        well_outliers = []
        for r in range(8):
            if row_ratios[r] < 0.45:
                continue
            for c in range(active.shape[1]):
                if rank1[r, c] > 0.025 and rel_res[r, c] < -0.32 and z_res[r, c] < -3.2:
                    well_outliers.append((f"{ROWS[r]}{c + 1}", float(rel_res[r, c]), float(z_res[r, c])))
        min_well_res = float(rel_res.min())
        min_well_z = float(z_res.min())
    else:
        well_outliers = []
        min_well_res = 0.0
        min_well_z = 0.0

    return {
        "col_med": [float(x) for x in col_med],
        "c1": c1,
        "mid_ratio": mid_ratio,
        "c4_c2": c4_c2,
        "c4_c1": c4_c1,
        "tail_ratio": tail_ratio,
        "row_ratios": [float(x) for x in row_ratios],
        "min_row_ratio": min_row_ratio,
        "min_well_res": min_well_res,
        "min_well_z": min_well_z,
        "well_outliers": well_outliers,
    }


def measure_water_trough_drop(img_00, img_01, dx0=0.0, dy0=0.0, dx1=0.0, dy1=0.0):
    """Measure exposure-normalized D2 trough-2/3 water meniscus drop (`01_water` vs `00_start`).

    100% dye-color-agnostic: compares absolute grayscale change in trough 2 & 3
    against empty control troughs 5-9. Normal 11 mL water shows strong meniscus
    collapse (ratio ~4.7-9.7, mean ~13-25); low_water (3 mL) stays flat (~2.3, mean ~5.9).
    """
    img_01n = exposure_normalize(img_01, img_00, ROBOT_SILVER_DECK, dx1, dy1, dx0, dy0)
    g0 = cv2.cvtColor(img_00.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(img_01n.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Shift img_01 slightly if camera moved between frames
    if abs(dx1 - dx0) > 0.25 or abs(dy1 - dy0) > 0.25:
        M = np.float32([[1, 0, dx0 - dx1], [0, 1, dy0 - dy1]])
        g1 = cv2.warpAffine(g1, M, (g1.shape[1], g1.shape[0]))
    diff = np.abs(g1 - g0)
    t2 = float(_crop(diff, ROBOT_D2_T2_WATER, dx0, dy0).mean())
    t3 = float(_crop(diff, ROBOT_D2_T3_WALL, dx0, dy0).mean())
    emp = float(_crop(diff, ROBOT_D2_EMPTY_REF, dx0, dy0).mean())
    return {
        "t2_diff": t2,
        "t3_diff": t3,
        "t23_mean": 0.5 * (t2 + t3),
        "emp_diff": emp,
        "t2_ratio": t2 / max(emp, 1.0),
        "t23_ratio": (0.5 * (t2 + t3)) / max(emp, 1.0),
    }


def extract_robot_features(run, ref_patch=None, img_override=None):
    """Extract all available robot-camera liquid features incrementally from a run.

    `img_override`: optional dict `{checkpoint_name: BGR ndarray}` used by the
    synthetic purple-dye + glare stress-test harness without writing to disk.
    """
    photos = run.get("photos", {})
    n_cols = infer_columns(run)

    def _load(key):
        if img_override and key in img_override:
            return img_override[key]
        if key in photos and os.path.exists(photos[key]):
            return cv2.imread(photos[key])
        return None

    img_00 = _load("00_start")
    if img_00 is None:
        return {"available": []}

    g0 = cv2.cvtColor(img_00, cv2.COLOR_BGR2GRAY)
    dx0, dy0 = estimate_camera_shift(g0, ref_patch)

    out = {"available": ["00_start"], "n_cols": n_cols}

    # Trough 1 dye chromatic OD at 00_start (diagnostic, NOT sole trigger)
    t1 = _crop(img_00, ROBOT_D2_T1_DYE, dx0, dy0).astype(np.float32)
    emp = _crop(img_00, ROBOT_D2_EMPTY_REF, dx0, dy0).astype(np.float32)
    m1 = np.median(t1.reshape(-1, 3), axis=0)
    me = np.median(emp.reshape(-1, 3), axis=0)
    od_t1 = -np.log((m1 + 1.0) / (me + 1.0))
    od_t1_chr = od_t1 - od_t1.mean()
    out["trough1_chr_od"] = float(np.linalg.norm(od_t1_chr))
    out["trough1_tot_od"] = float(np.linalg.norm(od_t1))

    # 1) 01_water checkpoint (t ~ 75s): D2 trough-2/3 water meniscus drop + D1 unexpected dye guard
    img_01 = _load("01_water")
    if img_01 is not None:
        g1 = cv2.cvtColor(img_01, cv2.COLOR_BGR2GRAY)
        dx1, dy1 = estimate_camera_shift(g1, ref_patch)
        ref0_m = float(np.median(_crop(img_00, ROBOT_SILVER_DECK, dx0, dy0)))
        ref1_m = float(np.median(_crop(img_01, ROBOT_SILVER_DECK, dx1, dy1)))
        out["gain_01"] = ref0_m / max(ref1_m, 1.0)
        out["available"].append("01_water")
        out["t_water"] = step_checkpoint_time(run, "01_water") or 75.0
        out["water_drop"] = measure_water_trough_drop(img_00, img_01, dx0, dy0, dx1, dy1)
        # Surprise-failure guard: D1 chromatic OD p90 at 01_water (normal 0.014-0.019; dye > 0.042)
        img_01n = exposure_normalize(img_01, img_00, ROBOT_SILVER_DECK, dx1, dy1, dx0, dy0)
        od1_chr, _, v1 = compute_chromatic_od(img_01n, img_00)
        d1_m = _region_mask_from_grid(img_00.shape, ROBOT_D1_CORNERS, min(6, n_cols), 12, pad=2, dx=dx1, dy=dy1)
        pts1 = od1_chr[d1_m & v1]
        out["d1_water_chr_p90"] = float(np.percentile(np.linalg.norm(pts1, axis=1), 90)) if len(pts1) >= 20 else 0.0

    # 2) 03_dilution checkpoint (t ~ 185s): D1 deep-well Beer-Lambert OD
    img_03 = _load("03_dilution")
    if img_03 is not None:
        g3 = cv2.cvtColor(img_03, cv2.COLOR_BGR2GRAY)
        dx3, dy3 = estimate_camera_shift(g3, ref_patch)
        img_03n = exposure_normalize(img_03, img_00, ROBOT_SILVER_DECK, dx3, dy3, dx0, dy0)
        od_chr, _, valid = compute_chromatic_od(img_03n, img_00)
        d1_mask = _region_mask_from_grid(img_00.shape, ROBOT_D1_CORNERS, min(6, n_cols), 12, pad=3, dx=dx3, dy=dy3)
        u_d1 = calibrate_dye_axis(od_chr, valid, d1_mask, fallback_img0=img_00, dx0=dx0, dy0=dy0)
        d1_mat = sample_well_matrix(od_chr, valid, u_d1, ROBOT_D1_CORNERS, n_cols=n_cols, max_cols_span=12, half_x=3, half_y=3, dx=dx3, dy=dy3)
        out["available"].append("03_dilution")
        out["t_dilution"] = step_checkpoint_time(run, "03_dilution") or 185.0
        out["d1_u_dye"] = u_d1.tolist()
        out["d1_mat"] = d1_mat
        out["d1"] = summarize_plate_matrix(d1_mat)

    # 3) 04_copy / 05_end checkpoint (t ~ 286-320s): D3 clear copy plate Beer-Lambert OD
    for key in ("04_copy", "05_end"):
        img_k = _load(key)
        if img_k is None:
            continue
        gk = cv2.cvtColor(img_k, cv2.COLOR_BGR2GRAY)
        dxk, dyk = estimate_camera_shift(gk, ref_patch)
        img_kn = exposure_normalize(img_k, img_00, ROBOT_SILVER_DECK, dxk, dyk, dx0, dy0)
        od_chr, _, valid = compute_chromatic_od(img_kn, img_00)
        d3_mask = _region_mask_from_grid(img_00.shape, ROBOT_D3_CORNERS, min(6, n_cols), 12, pad=3, dx=dxk, dy=dyk)
        u_d3 = calibrate_dye_axis(od_chr, valid, d3_mask, fallback_img0=img_00, dx0=dx0, dy0=dy0)
        d3_mat = sample_well_matrix(od_chr, valid, u_d3, ROBOT_D3_CORNERS, n_cols=n_cols, max_cols_span=12, half_x=2, half_y=2, dx=dxk, dy=dyk)
        out["available"].append(key)
        out[f"t_{key}"] = step_checkpoint_time(run, key) or (287.0 if key == "04_copy" else 319.0)
        out[f"d3_{key}_u_dye"] = u_d3.tolist()
        out[f"d3_{key}_mat"] = d3_mat
        out[f"d3_{key}"] = summarize_plate_matrix(d3_mat)

    # Prefer 04_copy as earliest D3 readout (and keep 05_end if 04_copy missing)
    if "d3_04_copy" in out:
        out["d3"] = out["d3_04_copy"]
        out["d3_mat"] = out["d3_04_copy_mat"]
        out["t_d3"] = out["t_04_copy"]
    elif "d3_05_end" in out:
        out["d3"] = out["d3_05_end"]
        out["d3_mat"] = out["d3_05_end_mat"]
        out["t_d3"] = out["t_05_end"]

    return out


# --- Optional iPhone video acceleration (offline pack; skipped automatically in live mode) ---

def _read_video_frame_at_run_s(cap, run_s, video_starts_at_s):
    vid_s = run_s - float(video_starts_at_s)
    if vid_s < 0:
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, vid_s * 1000.0)
    ok, frame = cap.read()
    return frame if ok else None


def build_iphone_reference(ref_run):
    """Extract static-deck template (smaller inner patch) for wide-range shift registration."""
    vpath = ref_run.get("videos", {}).get("iphone")
    if not vpath or not os.path.exists(vpath):
        return None
    offset = ref_run.get("info", {}).get("iphone_video_starts_at_s", -2.0)
    cap = cv2.VideoCapture(vpath)
    frame = _read_video_frame_at_run_s(cap, 10.0, offset)
    cap.release()
    if frame is None:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Use a central static deck template (x=360..690, y=340..560) so matchTemplate can search +/-100px
    x0, y0, x1, y1 = IPHONE_REG_ROI
    pad_x, pad_y = 60, 40
    tmpl = gray[y0 + pad_y:y1 - pad_y, x0 + pad_x:x1 - pad_x]
    return {"tmpl": tmpl, "origin": (x0 + pad_x, y0 + pad_y)}


def _estimate_iphone_shift(frame, ref_info):
    """Estimate (dx, dy) iPhone tripod shift up to +/-120 px via normalized cross-correlation."""
    if ref_info is None:
        return 0.0, 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tmpl = ref_info["tmpl"]
    ox, oy = ref_info["origin"]
    th, tw = tmpl.shape
    h, w = gray.shape
    max_s = 120
    sx0, sy0 = max(0, ox - max_s), max(0, oy - max_s)
    sx1, sy1 = min(w, ox + tw + max_s), min(h, oy + th + max_s)
    search = gray[sy0:sy1, sx0:sx1]
    if search.shape[0] <= th or search.shape[1] <= tw:
        return 0.0, 0.0
    res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.35:
        return 0.0, 0.0
    dx = (sx0 + max_loc[0]) - ox
    dy = (sy0 + max_loc[1]) - oy
    return float(dx), float(dy)


def _tip_chromatic_od(frame, liq_roi, dry_roi, dx=0.0, dy=0.0):
    """Measure chromatic OD of hanging liquid column inside clear tips vs upper dry tips."""
    liq = _crop(frame, liq_roi, dx, dy).astype(np.float32)
    dry = _crop(frame, dry_roi, dx, dy).astype(np.float32)
    if liq.size == 0 or dry.size == 0:
        return 0.0
    # Compare the most chromatic 20% pixels of the liquid region against the dry tip median
    dry_med = np.median(dry.reshape(-1, 3), axis=0)
    od = -np.log((liq + 1.0) / (dry_med[None, None, :] + 1.0))
    od_chr = od - od.mean(axis=2, keepdims=True)
    valid = (liq.max(axis=2) < 235.0) & (od.mean(axis=2) > -0.05)
    pts = od_chr[valid]
    if len(pts) < 15:
        return 0.0
    norms = np.linalg.norm(pts, axis=1)
    top = norms[norms >= np.percentile(norms, 80)]
    return float(np.median(top)) if len(top) else 0.0


def extract_iphone_features(run, iphone_ref_patch=None):
    """Extract fast targeted features from `video_iphone.mp4` if available (<0.4s per run).

    Returns `{}` gracefully when no iPhone video is present (e.g. live round).
    """
    vpath = run.get("videos", {}).get("iphone")
    if not vpath or not os.path.exists(vpath):
        return {}
    offset = run.get("info", {}).get("iphone_video_starts_at_s")
    if offset is None:
        return {}

    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return {}

    try:
        t0_s = step_checkpoint_time(run, "00_start") or 10.0
        f0 = _read_video_frame_at_run_s(cap, t0_s, offset)
        if f0 is None:
            return {}
        dx, dy = _estimate_iphone_shift(f0, iphone_ref_patch)
        out = {"shift": (round(dx, 2), round(dy, 2))}

        steps = run.get("steps", [])
        n_cols = infer_columns(run)

        # 1) Dye 400 uL aspirate tip lift (t ~ 86s) -> early low_dye detector
        dye_asp = next(
            (s for s in steps
             if s.get("command") == "aspirate"
             and s.get("labware") == "Dye and water"
             and s.get("well") == "A1"
             and s.get("status") == "succeeded"),
            None,
        )
        if dye_asp is not None:
            t_lift = float(dye_asp["t_end_s"]) + 1.5
            fl = _read_video_frame_at_run_s(cap, t_lift, offset)
            if fl is not None:
                out["t_dye_lift"] = t_lift
                out["dye400_tip_od"] = _tip_chromatic_od(fl, IPHONE_DYE_TIP_LIQ, IPHONE_DYE_TIP_DRY, dx, dy)

        # 2) Serial dilution carry aspirates (200 uL from A1..A6) -> mid-run low_water curve
        carry_asps = [
            s for s in steps
            if s.get("command") == "aspirate"
            and s.get("labware") == "Dilution plate"
            and s.get("volume_ul") and abs(float(s["volume_ul"]) - 200.0) < 1.0
            and s.get("status") == "succeeded"
        ]
        tip_curve = {}
        for s in carry_asps[:6]:
            well = s.get("well", "")
            if not well.startswith("A"):
                continue
            col_i = int(well[1:]) - 1
            if not (0 <= col_i < 6):
                continue
            t_asp = float(s["t_end_s"]) + 0.8
            fa = _read_video_frame_at_run_s(cap, t_asp, offset)
            if fa is None:
                continue
            liq_roi = (72 + 17 * col_i, 335, 132 + 17 * col_i, 380)
            dry_roi = (72 + 17 * col_i, 275, 132 + 17 * col_i, 305)
            tip_curve[col_i + 1] = (_tip_chromatic_od(fa, liq_roi, dry_roi, dx, dy), t_asp)
        if tip_curve:
            out["tip_curve"] = {k: round(v[0], 4) for k, v in tip_curve.items()}
            c1_v = tip_curve.get(1, (0.0, 0.0))[0]
            if c1_v > 0.02:
                if 5 in tip_curve:
                    out["tip_c5_c1"] = tip_curve[5][0] / c1_v
                    out["t_tip_c5"] = tip_curve[5][1]
                if 6 in tip_curve:
                    out["tip_c6_c1"] = tip_curve[6][0] / c1_v
                    out["t_tip_c6"] = tip_curve[6][1]

        # 3) High-res iPhone D3 at 04_copy_done (t ~ 287s) -> clean rank-1 prefilled_wells + low_water confirm
        t_copy = step_checkpoint_time(run, "04_copy")
        if t_copy is not None:
            fc = _read_video_frame_at_run_s(cap, t_copy, offset)
            if fc is not None:
                fcn = exposure_normalize(fc, f0, IPHONE_D3_EMPTY_REF, dx, dy, dx, dy)
                od_chr, _, valid = compute_chromatic_od(fcn, f0, glare_hi=235.0)
                k = min(6, n_cols)
                mask = _region_mask_from_grid(f0.shape, IPHONE_D3_6COL_CORNERS, k, 6, pad=6, dx=dx, dy=dy)
                u_ip = calibrate_dye_axis(od_chr, valid, mask)
                mat_ip = sample_well_matrix(
                    od_chr, valid, u_ip, IPHONE_D3_6COL_CORNERS,
                    n_cols=k, max_cols_span=6, half_x=4, half_y=3, dx=dx, dy=dy,
                )
                out["t_iphone_d3"] = t_copy
                out["iphone_d3_mat"] = mat_ip
                out["iphone_d3"] = summarize_plate_matrix(mat_ip)
        return out
    finally:
        cap.release()
