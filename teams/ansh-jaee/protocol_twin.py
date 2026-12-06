"""Stateful Digital Twin (`ProtocolTwin`) for catching software/protocol bugs.

Replays `steps.csv` (and optionally `robot_moves.log` Z-heights) against an
in-memory physical model of the deck (tips, pipette liquid balance, well volumes,
dye concentrations, mix counts, carry chain, and copy order).

Revision-agnostic:
  Passes both protocol revisions in the pack (train_01 12-col single-col water
  trips with 3 mix reps, AND train_02..07 6-col batched 3-col water trips with
  2 mix reps) with zero false alarms, while deterministically catching:
    1. Tip lifecycle bugs (liquid command with no tips attached)
    2. Tip liquid conservation bugs (overflow >1000 uL, dispense > held volume)
    3. Wrong reagent source (swapped A1/A2, waste A12 aspirate, empty A3 on 6-col)
    4. Water-fill target/volume bugs (water into A1, wrong plate, wrong volume)
    5. Dye-load target/volume bugs (wrong col, wrong volume, wrong source)
    6. Serial dilution loop bugs (carry from A1 repeatedly, reversed carry,
       skipped column, wrong carry volume, missing waste draw, bad concentration)
    7. Missing mixing (`MIX_REPS = 0` or deleted `mix()` calls)
    8. Copy-step bugs (forward dark->light copy order, mismatched column mapping,
       wrong copy volume, `copy_step=False`)
    9. Air-pipetting (`high(src)` / `well.top(2)` during `ASPIRATE` in `robot_moves.log`)
"""
import os
import re
from common import RUNS
from telemetry import infer_columns, _parse_log_ts

WELL_COL_RE = re.compile(r"^A(\d+)$")
MOVE_Z_RE = re.compile(
    r"command\.(ASPIRATE|DISPENSE):.*z=([0-9.\-]+)\), labware=([A-Z]\d+) of ([^,]+) on slot"
)


def _f(val, default=0.0):
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _col_num(well):
    m = WELL_COL_RE.match((well or "").strip())
    return int(m.group(1)) if m else None


class ProtocolTwin:
    """Stateful step-by-step physical simulator for `serial_dilution.py`."""

    def __init__(self, n_cols=6):
        self.n_cols = int(n_cols)
        self.has_tips = False
        self.tip_vol = 0.0
        self.tip_dye = 0.0
        self.last_asp_labware = None
        self.last_asp_well = None
        self.last_asp_vol = 0.0

        # Per-well state: col (1..12) -> {vol, dye, mix_cycles, received_water, received_dye}
        self.d1 = {
            c: {"vol": 0.0, "dye": 0.0, "mix_cycles": 0, "got_water": False, "got_dye": False}
            for c in range(1, 13)
        }
        self.d3 = {c: {"vol": 0.0, "dye": 0.0} for c in range(1, 13)}

        self.dye_loaded = False
        self.carry_edges = []       # list of (src_col, dst_col, vol)
        self.waste_draws = []       # list of (src_col, vol)
        self.copy_order = []        # list of (d1_col, d3_col, vol)
        self.saw_run_complete = False
        self.events = []

    def _emit(self, detail, alarm_s, reason):
        self.events.append({
            "fault": "other",
            "detail": detail,
            "alarm_s": alarm_s,
            "source": "twin:steps",
            "reason": reason,
        })

    def step(self, s):
        """Advance twin state by one `steps.csv` row."""
        cmd = (s.get("command") or "").strip()
        status = (s.get("status") or "").strip().lower()
        lw = (s.get("labware") or "").strip()
        well = (s.get("well") or "").strip()
        vol = _f(s.get("volume_ul"), 0.0)
        msg = (s.get("message") or "").strip()
        t_start = _f(s.get("t_start_s"), 0.0)
        t_end = _f(s.get("t_end_s"), t_start)

        if status != "succeeded":
            return

        if cmd == "comment" and msg == "RUN COMPLETE":
            self.saw_run_complete = True
            return

        if cmd == "pickUpTip":
            self.has_tips = True
            self.tip_vol = 0.0
            self.tip_dye = 0.0
            return

        if cmd in ("dropTip", "returnTip", "dropTipInPlace"):
            self.has_tips = False
            self.tip_vol = 0.0
            self.tip_dye = 0.0
            return

        if cmd not in ("aspirate", "dispense", "blowout"):
            return

        # Invariant 1: Liquid command without tips
        if not self.has_tips:
            self._emit("aspirate_without_tips", t_start, f"{cmd} executed with no tips attached")
            return

        col = _col_num(well)

        if cmd == "blowout":
            # Clears residual air/extra volume from tips
            self.tip_vol = 0.0
            self.tip_dye = 0.0
            return

        if cmd == "aspirate":
            # Invariant 2: Tip capacity
            if self.tip_vol + vol > 1005.0:
                self._emit(
                    "tip_overflow", t_start,
                    f"aspirate {vol:.0f} uL into tip already holding {self.tip_vol:.0f} uL (>1000 uL)",
                )

            if lw == "Dye and water":
                if col == 12:
                    self._emit("aspirate_from_waste", t_start, "aspirated from waste trough A12")
                elif col == 3 and self.n_cols <= 7:
                    self._emit("aspirate_empty_trough", t_start, f"aspirated from empty water trough A3 on {self.n_cols}-col run")
                elif col == 1:
                    # Dye trough: concentration = 1.0
                    self.tip_vol += vol
                    self.tip_dye += vol
                elif col in (2, 3):
                    # Water trough: concentration = 0.0
                    self.tip_vol += vol
                else:
                    self._emit("wrong_trough_well", t_start, f"aspirated from unexpected trough well {well}")
            elif lw == "Dilution plate" and col is not None:
                w = self.d1[col]
                if w["vol"] < vol - 5.0:
                    self._emit(
                        "aspirate_empty_well", t_start,
                        f"aspirated {vol:.0f} uL from Dilution plate {well} holding only {w['vol']:.0f} uL",
                    )
                conc = w["dye"] / max(w["vol"], 1e-6)
                take = min(vol, w["vol"])
                w["vol"] -= take
                w["dye"] -= take * conc
                self.tip_vol += vol
                self.tip_dye += vol * conc
            else:
                self._emit("wrong_aspirate_labware", t_start, f"unexpected aspirate from {lw} {well}")
                self.tip_vol += vol

            self.last_asp_labware = lw
            self.last_asp_well = well
            self.last_asp_vol = vol
            return

        if cmd == "dispense":
            # Invariant 2b: Tip liquid conservation (underflow)
            if self.tip_vol < vol - 1.5:
                self._emit(
                    "tip_underflow", t_start,
                    f"dispense {vol:.0f} uL into {lw} {well} with only {self.tip_vol:.0f} uL in tips",
                )

            tip_conc = self.tip_dye / max(self.tip_vol, 1e-6)
            disp_dye = vol * tip_conc
            self.tip_vol = max(0.0, self.tip_vol - vol)
            self.tip_dye = max(0.0, self.tip_dye - disp_dye)

            # Case A: Dispensing into Dilution plate (D1)
            if lw == "Dilution plate" and col is not None:
                w = self.d1[col]
                # A1) In-place mix dispense (aspirate & dispense same well, typically 150 uL)
                if self.last_asp_labware == "Dilution plate" and self.last_asp_well == well:
                    w["vol"] += vol
                    w["dye"] += disp_dye
                    w["mix_cycles"] += 1
                    return

                # A2) Transfer from trough (water fill OR dye load)
                if self.last_asp_labware == "Dye and water":
                    src_col = _col_num(self.last_asp_well)
                    if src_col == 1:
                        # Dye dispensed from A1
                        if col != 1:
                            self._emit(
                                "swapped_water_source", t_start,
                                f"dye (A1) dispensed into Dilution plate {well} instead of A1",
                            )
                        elif abs(vol - 400.0) > 10.0:
                            self._emit(
                                "wrong_dye_volume", t_start,
                                f"dispensed {vol:.0f} uL dye into A1 (expected 400 uL)",
                            )
                        self.dye_loaded = True
                        w["got_dye"] = True
                    elif src_col in (2, 3):
                        # Water dispensed from A2/A3
                        if col == 1:
                            self._emit(
                                "wrong_water_target", t_start,
                                "water dispensed into Dilution plate A1 (expected dye A1 -> A1, water into A2..An)",
                            )
                        elif col > self.n_cols:
                            self._emit(
                                "wrong_water_target", t_start,
                                f"water dispensed into out-of-range column {well} on {self.n_cols}-col run",
                            )
                        elif abs(vol - 200.0) > 10.0:
                            self._emit(
                                "wrong_water_volume", t_start,
                                f"dispensed {vol:.0f} uL water into {well} (expected 200 uL)",
                            )
                        w["got_water"] = True
                    w["vol"] += vol
                    w["dye"] += disp_dye
                    return

                # A3) Cross-column serial dilution carry (D1 src -> D1 dst)
                if self.last_asp_labware == "Dilution plate":
                    src_col = _col_num(self.last_asp_well)
                    expected_idx = len(self.carry_edges) + 1
                    if src_col != expected_idx or col != expected_idx + 1:
                        self._emit(
                            "wrong_carry_chain", t_start,
                            f"serial carry A{src_col}->A{col} broke expected chain A{expected_idx}->A{expected_idx + 1}",
                        )
                    elif src_col is not None and self.d1[src_col]["mix_cycles"] < 2:
                        self._emit(
                            "missing_mix", t_start,
                            f"carried out of Dilution plate A{src_col} with only {self.d1[src_col]['mix_cycles']} mix cycles (expected >=2)",
                        )
                    if abs(vol - 200.0) > 10.0:
                        self._emit(
                            "wrong_carry_volume", t_start,
                            f"serial carry A{src_col}->A{col} used {vol:.0f} uL (expected 200 uL)",
                        )
                    self.carry_edges.append((src_col, col, vol))
                    w["vol"] += vol
                    w["dye"] += disp_dye
                    return

            # Case B: Dispensing into Copy plate (D3)
            elif lw == "Copy plate" and col is not None:
                if self.last_asp_labware != "Dilution plate":
                    self._emit(
                        "wrong_copy_source", t_start,
                        f"dispensed directly from {self.last_asp_labware} into Copy plate {well}",
                    )
                else:
                    src_col = _col_num(self.last_asp_well)
                    if src_col != col:
                        self._emit(
                            "wrong_copy_column", t_start,
                            f"copied Dilution plate A{src_col} into mismatched Copy plate A{col}",
                        )
                    if abs(vol - 100.0) > 10.0:
                        self._emit(
                            "wrong_copy_volume", t_start,
                            f"copied {vol:.0f} uL into Copy plate {well} (expected 100 uL)",
                        )
                    # Must copy lightest -> darkest (descending column number)
                    if self.copy_order and col >= self.copy_order[-1][1]:
                        self._emit(
                            "wrong_copy_order", t_start,
                            f"Copy plate filled in non-descending order (A{self.copy_order[-1][1]} -> A{col}; dark carries into light!)",
                        )
                    self.copy_order.append((src_col, col, vol))
                self.d3[col]["vol"] += vol
                self.d3[col]["dye"] += disp_dye
                return

            # Case C: Waste dispense into Dye and water / A12
            elif lw == "Dye and water" and col == 12:
                src_col = _col_num(self.last_asp_well) if self.last_asp_labware == "Dilution plate" else None
                if src_col is not None and self.d1[src_col]["mix_cycles"] < 2:
                    self._emit(
                        "missing_mix", t_start,
                        f"last column A{src_col} sent to waste with only {self.d1[src_col]['mix_cycles']} mix cycles",
                    )
                self.waste_draws.append((src_col, vol))
                return

            else:
                self._emit("wrong_dispense_target", t_start, f"unexpected dispense into {lw} {well}")

    def finalize(self, run_end_s, live=False):
        """End-of-run completeness & concentration checks (only when run is complete)."""
        if live or not self.saw_run_complete:
            return

        # 1) Verify every column A1..A{n} was mixed and hit theoretical 2^-(k-1) concentration
        if not self.dye_loaded:
            self._emit("missing_dye_load", run_end_s, "protocol completed without loading dye into A1")
            return

        expected_carries = self.n_cols - 1
        if len(self.carry_edges) != expected_carries:
            self._emit(
                "incomplete_dilution", run_end_s,
                f"expected {expected_carries} serial carries, observed {len(self.carry_edges)}",
            )

        for c in range(1, self.n_cols + 1):
            w = self.d1[c]
            if w["mix_cycles"] < 2:
                self._emit(
                    "missing_mix", run_end_s,
                    f"Dilution plate A{c} had only {w['mix_cycles']} mix cycles (expected >=2)",
                )
                break
            expected_conc = 0.5 ** (c - 1)
            actual_conc = w["dye"] / max(w["vol"], 1e-6)
            if abs(actual_conc - expected_conc) > 0.08:
                self._emit(
                    "bad_dilution_math", run_end_s,
                    f"Dilution plate A{c} simulated concentration {actual_conc:.3f} != expected {expected_conc:.3f}",
                )
                break

        # 2) Verify copy_step wasn't accidentally disabled (copy_step=False)
        if len(self.copy_order) == 0:
            self._emit("copy_step_skipped", run_end_s, "protocol completed with zero Copy plate transfers (copy_step=False)")
        elif len(self.copy_order) != self.n_cols:
            self._emit(
                "incomplete_copy", run_end_s,
                f"Copy plate received {len(self.copy_order)} columns (expected {self.n_cols})",
            )


def _check_aspirate_z_heights(run):
    """Detect air-pipetting bugs (`high(src)` / `well.top(2)` during ASPIRATE) in `robot_moves.log`."""
    log_path = run.get("moves_log_path") or os.path.join(RUNS, run["name"], "robot_moves.log")
    if not log_path or not os.path.exists(log_path):
        return []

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
            return 0.0
        return max(0.0, t0_wall[1] + (ts - t0_wall[0]).total_seconds())

    events = []
    for line in lines:
        m = MOVE_Z_RE.search(line)
        if not m:
            continue
        cmd, z_str, well, lw = m.group(1), m.group(2), m.group(3), m.group(4)
        z = float(z_str)
        # Normal ASPIRATE Z is 4.95 mm (Dilution plate) and 6.55 mm (Dye and water).
        # Using well.top(2) or high() jumps Z above 25-43 mm -> aspirating pure air!
        if cmd == "ASPIRATE" and z > 15.0:
            t_s = _to_run_s(_parse_log_ts(line))
            events.append({
                "fault": "other",
                "detail": "air_aspirate_z",
                "alarm_s": t_s,
                "source": "twin:moves_z",
                "reason": f"ASPIRATE at {lw} {well} had Z={z:.2f} mm (>15 mm; likely well.top()/dry_test bug)",
            })
            break
    return events


def check_protocol_twin(run, live=False):
    """Run stateful ProtocolTwin replay + Z-height check on `run`.

    Returns alarm events sorted by earliest `alarm_s` (empty list if protocol conforms).
    """
    steps = run.get("steps", [])
    if not steps:
        return []
    # Don't run twin math if a step failed (handled by telemetry.py as tip_miss / step_failed)
    if any((s.get("status") or "").strip().lower() in ("failed", "error") for s in steps):
        return []

    twin = ProtocolTwin(n_cols=infer_columns(run))
    for s in steps:
        twin.step(s)
    run_end = max((_f(s.get("t_end_s"), 0.0) for s in steps), default=0.0)
    twin.finalize(run_end, live=live)

    events = list(twin.events)
    events.extend(_check_aspirate_z_heights(run))
    events.sort(key=lambda e: (e["alarm_s"] is None, e["alarm_s"] or 0.0))
    return events
