"""Layer 1: Deterministic log, sensor, motion-log, and protocol-state checks.

Works on BOTH complete recorded runs and partial/streaming live runs (pass
`live=True` when the run is still in progress so incomplete-run checks don't
fire prematurely).

Verified against train_01..train_08:
  - 0 false alarms on normal runs (12-col train_01 and 6-col train_02..04)
  - Deterministically catches tip_miss on train_05
  - Whitelists normal Flex teardown noise (post-UPDATING ErrorCode.timeout and
    14x stop_requested, pre-RUNNING camera init warning, DROP_TIP malformed target,
    teardown blank tip_detected, and <=5 s HTTP sensor polling jitter).
"""
import os
import re
from datetime import datetime
from common import RUNS


ACTIVE_RUN_STATUSES = {
    "running",
    "paused",
    "blocked-by-open-door",
    "awaiting-recovery",
    "pause-requested",
}
NORMAL_RUN_STATUSES = {"", "idle", "running", "finishing", "succeeded"}
ABNORMAL_RUN_STATUSES = {
    "awaiting-recovery",
    "failed",
    "stopped",
    "stop-requested",
    "paused",
    "blocked-by-open-door",
    "pause-requested",
}
HARD_STATUS_BAR_STATES = {
    "ERROR_RECOVERY",
    "HARDWARE_ERROR",
    "SOFTWARE_ERROR",
    "PAUSED",
    "STOPPED",
}
TIP_MISSING_TOKENS = ("tipphysicallymissing", "3003", "notipattached", "tipnotdetected")
LOG_TS_RE = re.compile(r"^([A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\.\d+)")
STATUS_BAR_RE = re.compile(r"StatusBarState\.([A-Z_]+)")
ERR_SEV_RE = re.compile(r"ErrorSeverityField\(value=([^)]+)\)")
ERR_CODE_RE = re.compile(r"ErrorCodeField\(value=([^)]+)\)")


def _f(val, default=None):
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def infer_columns(run):
    """Infer dilution column count (6 or 12) without assuming 6."""
    cols = run.get("info", {}).get("columns")
    if cols:
        return int(cols)
    max_col = 0
    for s in run.get("steps", []):
        msg = s.get("message") or ""
        m = re.match(r"COLUMN\s+(\d+)\s+done", msg)
        if m:
            max_col = max(max_col, int(m.group(1)))
        if s.get("labware") == "Dilution plate" and s.get("well"):
            m2 = re.match(r"[A-H](\d+)", s["well"])
            if m2:
                max_col = max(max_col, int(m2.group(1)))
    return max_col or 6


def infer_tip_column(run):
    """Return 1-based tip column (1..36 across C1, B1, A1) from info.json or pickUpTip step."""
    col = run.get("info", {}).get("tip_column_used")
    if col:
        return int(col)
    rack_offset = {"Tips C1": 0, "Tips B1": 12, "Tips A1": 24}
    for s in run.get("steps", []):
        if s.get("command") == "pickUpTip" and s.get("well"):
            m = re.match(r"[A-H](\d+)", s["well"])
            if m:
                base = rack_offset.get(s.get("labware", ""), 0)
                return base + int(m.group(1))
    return None


def step_checkpoint_time(run, prefix):
    """Return t_end_s of a captureImage step whose message starts with `prefix`."""
    for s in run.get("steps", []):
        if s.get("command") == "captureImage" and (s.get("message") or "").startswith(prefix):
            return _f(s.get("t_end_s"), _f(s.get("t_start_s")))
    return None


def phase_at_time(run, t_s):
    """Return protocol stage at timestamp `t_s` for time-aware Respond decisions.

    Stages in order:
      pre_start -> post_pickup -> water_fill -> dye_transfer -> dilution -> copy -> complete
    """
    steps = run.get("steps", [])
    if not steps or t_s is None:
        return "pre_start"

    pick_t = None
    water_done_t = step_checkpoint_time(run, "01_water")
    dye_start_t = None
    dil_done_t = step_checkpoint_time(run, "03_dilution")
    copy_done_t = step_checkpoint_time(run, "04_copy")

    for s in steps:
        cmd = s.get("command")
        if cmd == "pickUpTip" and pick_t is None:
            pick_t = _f(s.get("t_start_s"))
        if cmd == "aspirate" and s.get("labware") == "Dye and water" and s.get("well") == "A1" and dye_start_t is None:
            dye_start_t = _f(s.get("t_start_s"))

    if pick_t is not None and t_s < pick_t:
        return "pre_start"
    if water_done_t is not None and t_s <= water_done_t + 1.0:
        if dye_start_t is None or t_s < dye_start_t:
            return "water_fill"
    if dye_start_t is not None and t_s < dye_start_t:
        return "water_fill"
    if dil_done_t is not None and t_s <= dil_done_t + 1.0:
        return "dilution"
    if copy_done_t is not None and t_s <= copy_done_t + 1.0:
        return "copy"
    return "complete"


def _run_dir(run):
    return os.path.join(RUNS, run["name"])


def _parse_log_ts(line):
    m = LOG_TS_RE.match(line)
    if not m:
        return None
    try:
        return datetime.strptime("2026 " + m.group(1), "%Y %b %d %H:%M:%S.%f")
    except ValueError:
        return None


def _check_failed_steps(run):
    events = []
    for s in run.get("steps", []):
        status = (s.get("status") or "").strip().lower()
        error = (s.get("error") or "").strip()
        if status not in ("failed", "error") and not error:
            continue
        alarm_s = _f(s.get("t_end_s"), _f(s.get("t_start_s"), 0.0))
        err_l = error.lower()
        if s.get("command") == "pickUpTip" and any(tok in err_l for tok in TIP_MISSING_TOKENS):
            events.append({
                "fault": "tip_miss",
                "detail": "",
                "alarm_s": alarm_s,
                "source": "log:steps",
                "reason": f"pickUpTip failed: {error}",
            })
        else:
            events.append({
                "fault": "other",
                "detail": f"step_failed:{s.get('command', '')}",
                "alarm_s": alarm_s,
                "source": "log:steps",
                "reason": f"{s.get('command')} failed: {error or status}",
            })
    return events


def _check_dry_test(run):
    events = []
    steps = run.get("steps", [])
    for s in steps:
        msg = (s.get("message") or "").lower()
        if s.get("command") == "waitForDuration" and "dry test" in msg:
            events.append({
                "fault": "other",
                "detail": "dry_test_enabled",
                "alarm_s": _f(s.get("t_start_s"), 0.0),
                "source": "log:steps",
                "reason": "dry_test=True skipped mixing",
            })
            return events
    dil_t = step_checkpoint_time(run, "03_dilution")
    if dil_t is not None:
        mix_steps = [
            s for s in steps
            if s.get("command") == "aspirate"
            and s.get("labware") == "Dilution plate"
            and _f(s.get("volume_ul"), 0.0) == 150.0
        ]
        if not mix_steps:
            events.append({
                "fault": "other",
                "detail": "dry_test_enabled",
                "alarm_s": dil_t,
                "source": "log:steps",
                "reason": "03_dilution reached with zero 150 uL mix aspirates",
            })
    return events


def _check_sensors(run, has_tip_miss, live=False):
    events = []
    sensors = run.get("sensors", [])
    steps = run.get("steps", [])
    if not sensors:
        return events

    run_complete_t = None
    for s in steps:
        if s.get("command") == "comment" and (s.get("message") or "").strip() == "RUN COMPLETE":
            run_complete_t = _f(s.get("t_end_s"), _f(s.get("t_start_s")))
            break

    # 1) Door opened mid-run while active
    for row in sensors:
        t = _f(row.get("t_s"), 0.0)
        st = (row.get("run_status") or "").strip().lower()
        door = (row.get("door") or "").strip().lower()
        if st in ACTIVE_RUN_STATUSES and (run_complete_t is None or t <= run_complete_t):
            if door not in ("closed", ""):
                events.append({
                    "fault": "other",
                    "detail": "door_opened",
                    "alarm_s": t,
                    "source": "log:sensors",
                    "reason": f"door={door} while run_status={st}",
                })
                break

    # 2) Abnormal run_status
    for row in sensors:
        t = _f(row.get("t_s"), 0.0)
        st = (row.get("run_status") or "").strip().lower()
        if st in ABNORMAL_RUN_STATUSES or (st and st not in NORMAL_RUN_STATUSES):
            if has_tip_miss and st in ("awaiting-recovery", "stop-requested", "stopped"):
                break
            events.append({
                "fault": "other",
                "detail": f"run_status:{st}",
                "alarm_s": t,
                "source": "log:sensors",
                "reason": f"abnormal run_status={st}",
            })
            break

    # 3) Tip-sensor state machine tied to pickUpTip / dropTip timestamps
    pickups = [s for s in steps if s.get("command") == "pickUpTip" and s.get("status") == "succeeded"]
    drops = [
        s for s in steps
        if s.get("command") in ("dropTip", "returnTip", "dropTipInPlace") and s.get("status") == "succeeded"
    ]
    run_end = max((_f(s.get("t_end_s"), 0.0) for s in steps), default=0.0)

    def _consec_runs(filtered_rows, target_val):
        """Return start timestamp of first run of >=2 consecutive polls spanning >=0.45s."""
        run_start = None
        count = 0
        for t, val in filtered_rows:
            if val == target_val:
                if run_start is None:
                    run_start = t
                count += 1
                if count >= 2 and (t - run_start) >= 0.45:
                    return run_start
            else:
                run_start = None
                count = 0
        return None

    if pickups:
        first_pick_s = _f(pickups[0].get("t_start_s"), 0.0)
        pre_rows = [
            (_f(r.get("t_s"), 0.0), (r.get("tip_detected") or "").strip())
            for r in sensors
            if _f(r.get("t_s"), 0.0) < first_pick_s - 0.5
            and (r.get("run_status") or "").strip().lower() == "running"
            and (r.get("tip_detected") or "").strip() != ""
        ]
        bad_t = _consec_runs(pre_rows, "True")
        if bad_t is not None:
            events.append({
                "fault": "other",
                "detail": "tip_preattached",
                "alarm_s": bad_t,
                "source": "log:sensors",
                "reason": "tip_detected True before pickUpTip",
            })

    for p in pickups:
        p_end = _f(p.get("t_end_s"), 0.0)
        matching_drops = [d for d in drops if _f(d.get("t_start_s"), 0.0) > p_end]
        d_start = _f(matching_drops[0].get("t_start_s"), run_end) if matching_drops else run_end
        window = [
            (_f(r.get("t_s"), 0.0), (r.get("tip_detected") or "").strip())
            for r in sensors
            if (p_end + 1.0) <= _f(r.get("t_s"), 0.0) <= (d_start - 1.0)
            and (r.get("run_status") or "").strip().lower() == "running"
            and (r.get("tip_detected") or "").strip() != ""
        ]
        if len(window) >= 2:
            if all(v == "False" for _, v in window):
                events.append({
                    "fault": "tip_miss",
                    "detail": "silent_tip_miss",
                    "alarm_s": window[0][0],
                    "source": "log:sensors",
                    "reason": "tip_detected stayed False after succeeded pickUpTip",
                })
            else:
                first_true_idx = next((i for i, (_, v) in enumerate(window) if v == "True"), None)
                if first_true_idx is not None:
                    drop_t = _consec_runs(window[first_true_idx:], "False")
                    if drop_t is not None:
                        events.append({
                            "fault": "other",
                            "detail": "tip_dropped_midrun",
                            "alarm_s": drop_t,
                            "source": "log:sensors",
                            "reason": "tip_detected dropped to False mid-run",
                        })

        if matching_drops:
            d_end = _f(matching_drops[0].get("t_end_s"), 0.0)
            after_drop = [
                (_f(r.get("t_s"), 0.0), (r.get("tip_detected") or "").strip())
                for r in sensors
                if _f(r.get("t_s"), 0.0) >= d_end + 1.5
                and (r.get("run_status") or "").strip().lower() == "running"
                and (r.get("tip_detected") or "").strip() != ""
            ]
            stuck_t = _consec_runs(after_drop, "True")
            if stuck_t is not None:
                events.append({
                    "fault": "other",
                    "detail": "tip_stuck_after_drop",
                    "alarm_s": stuck_t,
                    "source": "log:sensors",
                    "reason": "tip_detected stayed True after dropTip",
                })

    # 4) Sensor polling dropout (>15 s during active running)
    active_ts = [
        _f(r.get("t_s"), 0.0)
        for r in sensors
        if (r.get("run_status") or "").strip().lower() == "running"
    ]
    for a, b in zip(active_ts, active_ts[1:]):
        if (b - a) > 15.0:
            events.append({
                "fault": "other",
                "detail": "sensor_dropout",
                "alarm_s": a + 15.0,
                "source": "log:sensors",
                "reason": f"sensor polling gap of {b - a:.1f}s",
            })
            break
    if not live and active_ts and run_complete_t is not None and (run_complete_t - active_ts[-1]) > 15.0:
        events.append({
            "fault": "other",
            "detail": "sensor_dropout",
            "alarm_s": active_ts[-1] + 15.0,
            "source": "log:sensors",
            "reason": f"sensor stream ended {run_complete_t - active_ts[-1]:.1f}s before RUN COMPLETE",
        })

    return events


def _check_robot_moves(run, has_tip_miss):
    events = []
    log_path = run.get("moves_log_path") or os.path.join(_run_dir(run), "robot_moves.log")
    if not log_path or not os.path.exists(log_path):
        return events

    steps = run.get("steps", [])
    sync_t_s = None
    for s in steps:
        if s.get("command") == "comment" and (s.get("message") or "").startswith("SYNC:"):
            sync_t_s = _f(s.get("t_start_s"))
            break
    home0_t_s = _f(steps[0].get("t_start_s"), 0.0) if steps else 0.0

    with open(log_path, "r", errors="replace") as f:
        lines = f.readlines()

    t0_wall = None
    running_wall = None
    for line in lines:
        ts = _parse_log_ts(line)
        if ts is None:
            continue
        if "StatusBarState.RUNNING" in line and running_wall is None:
            running_wall = ts
        if "command.COMMENT:" in line and sync_t_s is not None and t0_wall is None:
            t0_wall = (ts, sync_t_s)
            break
    if t0_wall is None and running_wall is not None:
        t0_wall = (running_wall, home0_t_s)

    def _to_run_s(ts):
        if ts is None or t0_wall is None:
            return None
        return max(0.0, t0_wall[1] + (ts - t0_wall[0]).total_seconds())

    in_active = False
    in_drop_tip = False
    for line in lines:
        m_sb = STATUS_BAR_RE.search(line)
        if m_sb:
            state = m_sb.group(1)
            if state == "RUNNING":
                in_active = True
                continue
            if state in ("UPDATING", "RUN_COMPLETED"):
                in_active = False
                continue
            if in_active and state in HARD_STATUS_BAR_STATES:
                if has_tip_miss and state == "ERROR_RECOVERY":
                    continue
                t_s = _to_run_s(_parse_log_ts(line))
                events.append({
                    "fault": "other",
                    "detail": f"status_bar:{state.lower()}",
                    "alarm_s": t_s if t_s is not None else 0.0,
                    "source": "log:moves",
                    "reason": f"StatusBarState.{state} during active run",
                })
                break

        if not in_active:
            continue

        if "command.DROP_TIP" in line or "command.RETURN_TIP" in line:
            in_drop_tip = True
        elif "command." in line:
            in_drop_tip = False

        if in_drop_tip and "malformed target" in line:
            continue

        if "ErrorMessage(" in line or "ErrorCode." in line:
            t_s = _to_run_s(_parse_log_ts(line))
            sev = ERR_SEV_RE.search(line)
            code = ERR_CODE_RE.search(line)
            events.append({
                "fault": "other",
                "detail": f"firmware_error:{code.group(1) if code else 'unknown'}",
                "alarm_s": t_s if t_s is not None else 0.0,
                "source": "log:moves",
                "reason": (
                    f"firmware error during active run "
                    f"(sev={sev.group(1) if sev else '?'}, code={code.group(1) if code else '?'})"
                ),
            })
            break

        low = line.lower()
        if any(k in low for k in ("motor stall", "overcurrent", "collision", "traceback", "liquid_not_found")):
            t_s = _to_run_s(_parse_log_ts(line))
            events.append({
                "fault": "other",
                "detail": "hardware_fault",
                "alarm_s": t_s if t_s is not None else 0.0,
                "source": "log:moves",
                "reason": line.strip()[-120:],
            })
            break

    return events


def _check_protocol_conformance(run, has_prior_abort, live=False):
    events = []
    steps = run.get("steps", [])
    if not steps:
        return events

    prev_end = None
    for s in steps:
        t0 = _f(s.get("t_start_s"), 0.0)
        t1 = _f(s.get("t_end_s"), t0)
        dur = t1 - t0
        cmd = s.get("command") or ""
        limit = 45.0 if cmd == "home" else 60.0
        if dur > limit:
            events.append({
                "fault": "other",
                "detail": f"step_hang:{cmd}",
                "alarm_s": t0 + limit,
                "source": "log:steps",
                "reason": f"{cmd} took {dur:.1f}s (> {limit:.0f}s)",
            })
            break
        if prev_end is not None and (t0 - prev_end) > 30.0:
            events.append({
                "fault": "other",
                "detail": "step_gap",
                "alarm_s": prev_end + 30.0,
                "source": "log:steps",
                "reason": f"inter-step gap of {t0 - prev_end:.1f}s before {cmd}",
            })
            break
        prev_end = t1

    if has_prior_abort or live:
        return events

    run_end = max((_f(s.get("t_end_s"), 0.0) for s in steps), default=0.0)
    has_complete = any(
        s.get("command") == "comment" and (s.get("message") or "").strip() == "RUN COMPLETE"
        for s in steps
    )
    has_drop = any(
        s.get("command") in ("dropTip", "returnTip", "dropTipInPlace") and s.get("status") == "succeeded"
        for s in steps
    )
    info_status = (run.get("info", {}).get("run_status") or "").strip().lower()
    if info_status and info_status != "succeeded":
        events.append({
            "fault": "other",
            "detail": f"incomplete:{info_status}",
            "alarm_s": run_end,
            "source": "log:info",
            "reason": f"run_status={info_status}",
        })
    elif not has_complete or not has_drop:
        events.append({
            "fault": "other",
            "detail": "run_incomplete",
            "alarm_s": run_end,
            "source": "log:steps",
            "reason": "missing RUN COMPLETE or dropTip",
        })

    photos = run.get("photos", {})
    for prefix, photo_key in (
        ("00_start", "00_start"),
        ("01_water", "01_water"),
        ("03_dilution", "03_dilution"),
        ("05_end", "05_end"),
    ):
        t_cp = step_checkpoint_time(run, prefix)
        if t_cp is None and has_complete:
            events.append({
                "fault": "other",
                "detail": f"missing_checkpoint:{photo_key}",
                "alarm_s": run_end,
                "source": "log:steps",
                "reason": f"captureImage {prefix} missing from steps.csv",
            })
        elif t_cp is not None and photo_key not in photos:
            events.append({
                "fault": "other",
                "detail": f"missing_photo:{photo_key}",
                "alarm_s": t_cp,
                "source": "log:photos",
                "reason": f"{photo_key}.jpg missing despite captureImage step",
            })

    if has_complete:
        n_cols = infer_columns(run)
        dil_water_disp = {
            s.get("well")
            for s in steps
            if s.get("command") == "dispense"
            and s.get("labware") == "Dilution plate"
            and _f(s.get("volume_ul"), 0.0) == 200.0
        }
        expected_cols = {f"A{c}" for c in range(2, n_cols + 1)}
        missing_cols = sorted(expected_cols - dil_water_disp)
        if missing_cols:
            events.append({
                "fault": "other",
                "detail": f"missing_dispense:{' '.join(missing_cols)}",
                "alarm_s": step_checkpoint_time(run, "03_dilution") or run_end,
                "source": "log:steps",
                "reason": f"missing 200 uL dispense to {missing_cols}",
            })

    return events


def check_telemetry(run, live=False):
    """Run all Layer 1 deterministic telemetry checks.

    Returns a list of alarm dicts sorted by earliest `alarm_s` (empty list if clean).
    """
    if not run.get("steps") and not run.get("sensors"):
        return []

    events = []
    failed_events = _check_failed_steps(run)
    events.extend(failed_events)
    has_tip_miss = any(e["fault"] == "tip_miss" for e in failed_events)
    has_prior_abort = len(failed_events) > 0

    events.extend(_check_dry_test(run))
    events.extend(_check_sensors(run, has_tip_miss=has_tip_miss, live=live))
    events.extend(_check_robot_moves(run, has_tip_miss=has_tip_miss))
    events.extend(_check_protocol_conformance(run, has_prior_abort=has_prior_abort, live=live))

    events.sort(key=lambda e: (e["alarm_s"] is None, e["alarm_s"] or 0.0))
    return events
