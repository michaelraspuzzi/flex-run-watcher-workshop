# ansh-jaee

**Track:** Catch & Respond
**Team:** Ansh Godha, Jaee

## What we built

A 3-layer AEGIS/VERID-style digital-twin watcher (`numpy` + `opencv-python` only, ~0.37 s/run in live mode) designed to run incrementally during live runs and stay robust to glare and dye hue changes (e.g. purple instead of pink):

1. **Deterministic Telemetry & Stateful Protocol Twin (`telemetry.py`, `protocol_twin.py`)**
   - Monitors `steps.csv`, `sensors.csv`, and `robot_moves.log` (tip pickup failures, door open, abnormal `run_status`, `tip_detected` state machine, accidental `dry_test=True`, and hardware errors strictly between `RUNNING` and `UPDATING`, whitelisting normal Flex shutdown teardown noise).
   - Replays every step against an in-memory deck & pipette liquid model to catch protocol/software bugs on the exact offending step (wrong copy order, swapped dye/water source, missing mix, carry-chain bugs, tip underflow, air-aspirate Z-height > 15 mm).
2. **Pre-Run Deck Setup Validator (`deck_setup.py`)**
   - `plates_swapped`: glare-masked, exposure-invariant log-Laplacian 40th-percentile texture ratio (`log(D3/D1)`) at `00_start`.
   - `missing_tips` (with exact row detail `A–H`) & pre-pickup `tip_miss`: sub-pixel left-deck phase correlation + ring-minus-core local contrast + bimodal Otsu (with unimodal fallback) across slots `C1`, `B1`, and `A1` (`1,440/1,440` holes on `tips/train_labels.csv`), plus post-pickup `01_water` darkening verification.
   - Pre-run surprise guards for reversed trough D2 (`T12` dyed) and dirty/reused D3 plates (Lab chroma at `00_start`).
3. **Dye-Color-Agnostic, Glare-Robust Liquid Vision + Synthetic MLP (`vision_liquid.py`, `synth_classifier.py`)**
   - Uses `00_start`-referenced Beer-Lambert Chromatic Optical Density with static silver-deck exposure normalization, glare masking + column-median imputation, and per-run auto-calibration of the dye color axis — generalizing zero-shot from pink to purple/blue dye + heavy glare.
   - Early `low_water` detection at `01_water` (~75 s) via D2 trough-2/3 water meniscus drop, plus surprise-fault detection if D1 turns colored during the water step (`dye_in_water_step`).
   - Wide-range template registration (`±120 px`) for optional `video_iphone.mp4` lifted-tip and high-res D3 analysis.
   - Physics-based Beer-Lambert synthetic fault simulator (`serial_dilution.py` mass balance + purple/blue/glare re-rendering) training a pure-`numpy` 1-hidden-layer ReLU MLP.
4. **Transfer-Aware Respond Policy (`catch_respond.py`)**
   - Checks whether any liquid transfer (`aspirate`/`dispense`) completed before `alarm_s`:
     - Pre-transfer deck/setup faults (`plates_swapped`, `missing_tips` at `00_start`, reversed trough, dirty plate) → `pause` (nothing ruined yet).
     - Pre-transfer `tip_miss` → `retry` (next tip column).
     - Post-transfer liquid faults (including `low_water` caught at `01_water` after partial dispenses into D1) and software/protocol bugs → `call_human` (never `retry` buggy software or compromised plates).

## What worked / what didn't

- **Worked well:**
  - `8 / 8` exact on `train_01`–`train_08` (including 12-col `train_01` and photo-only `train_08`) in both offline full mode and robot-only live mode.
  - `5 / 5` exact on our synthetic purple-dye + 6-glare-hotspot + 0.8× exposure stress test.
  - `12 / 12` synthetic protocol/software bugs + `3 / 3` physical surprise failures caught in `test_protocol_twin.py`.
  - Switching iPhone registration from `phaseCorrelate` to wide-range `matchTemplate` caught a 51-pixel tripod shift on `test_A` and `test_C`.
- **What didn't / camera limits:**
  - `missing_tips` and `low_water` leave zero signal in `steps.csv`, `sensors.csv`, or `robot_moves.log` (the Flex is genuinely open-loop blind to both).
  - Clear water in frosted D1/D2 before dye is added is optically invisible; subtle clear-water `prefilled_wells` in D1 fall near or below the ~10% single-well optical noise floor on these cameras (an inline capacitive liquid-level or per-channel pressure sensor would be required to catch those reliably).

## How to run it

From the repo root (with the data pack unzipped into `runs/` and `tips/photos/`):

```bash
python3 teams/ansh-jaee/catch_respond.py
python3 teams/ansh-jaee/test_protocol_twin.py
```
