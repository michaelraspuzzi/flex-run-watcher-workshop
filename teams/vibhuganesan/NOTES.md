# Early Catch & Respond

**Track:** Catch & Respond
**Team:** Vibhu Ganesan (`vibhuganesan`)

## What we built

A passive watcher for early setup faults and protocol deviations, with explicit
unknown observations and stage-aware operator recommendations. It checks the
selected C1 tip column, D1/D3 plate arrangement, an explicitly selected protocol sequence,
event freshness/identity, duplicate or interrupted commands, and failed commands.
External measurement contracts support source sufficiency, individual tip/well
observations, destination capacity and delivered-volume checks. They are interfaces,
not integrated hardware sensors.

## What worked

- On the supplied development examples, catches the empty tip column, identifies
  missing rows B/D/G, and detects swapped plates. No physical-fault alarms on the
  four normal runs. These examples informed thresholds; this is not independent
  accuracy validation.
- With a one-second processing allowance, missing tips are flagged at 11.205 s,
  before aspiration at 21.863 s. Pickup already started at 10.214 s, so preventing
  pickup would require an earlier host hold.
- 51 regression tests cover image/replay behavior and synthetic execution/sensor
  faults. A JSONL smoke test verifies a wrong proposed pickup gets a pause
  recommendation before dispatch.
- Dye hue is not used for setup classification. Tests cover moderate exposure
  changes and a synthetic purple source; clipped frames produce unknown results.

## What did not work / limitations

- Post-submission feedback identifies **test_A and test_C as prefilled-well
  faults**. Both submitted predictions were `normal` with no alarm: two false
  negatives. The watcher has an external well-presence interface, but no validated
  camera prefill detector. Passing regression tests is not detection accuracy.
  See [evaluation-feedback.md](evaluation-feedback.md). Original predictions are
  preserved; revealed labels are not runtime inputs.
- The low-water training run is missed by the camera checks. The pack has no
  calibrated source-volume readings; low-water/low-dye detection needs those.
- Small clear-water prefills, subtle transfer failures, contamination and physical
  mixing quality are not established by these views. Attached-tip inspection has
  a per-channel template prototype, but no validated camera/pose calibration.
- Explicit profiles support the supplied six/twelve-column protocol. The recorded
  twelve-column variant matches an opt-in reconstructed candidate; that candidate
  is diagnostic only until its original protocol is confirmed.
- New lighting requires real validation; synthetic gain changes do not simulate
  all glare/shadows. Current coordinates assume the default robot camera.
- Recommendations do not pause or move the robot. The host owns execution,
  correction, re-verification and continuation. There is no automatic retry/skip.

## How to run

From the repository root, after downloading and extracting the workshop pack:

```bash
python -m pip install -r teams/vibhuganesan/requirements.txt
export FLEX_WATCHER_PACK=/path/to/pack
python teams/vibhuganesan/catch_respond.py
python -m unittest discover -s teams/vibhuganesan -v
```

PowerShell uses `$env:FLEX_WATCHER_PACK = 'C:\path\to\pack'` instead of `export`.
The data root contains `runs/` and `tips/grid_C1_zoom.json`. Standard unpacked
layouts are also discovered automatically. Results are written under this team's
ignored `results/` directory. Hand the CSV to the host separately; no recordings
or prediction outputs are included in this contribution.

Data-dependent tests are explicitly skipped without the pack. See README.md for
input contracts, [LIVE.md](LIVE.md) for host handoff and
[extensions.md](extensions.md) for the new profiles, height adapter and video study.
