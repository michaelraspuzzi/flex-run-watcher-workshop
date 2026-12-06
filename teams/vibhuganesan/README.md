# Early Catch & Respond watcher

The taxonomy detection checks and BEAKER-informed response recommendations are
now implemented. See [detection event contracts](detection-events.md) for supported
checks and scope, and [response policy](response-policy.md) for target-specific
corrections and verification requirements. The original taxonomy is a planning
inventory; runtime `detection_coverage` records actual implementation coverage.

Run from the repository root after installing dependencies and extracting the
workshop pack (recordings are not included in this repository):

```bash
python -m pip install -r teams/vibhuganesan/requirements.txt
export FLEX_WATCHER_PACK=/path/to/pack
python teams/vibhuganesan/catch_respond.py
python -m unittest discover -s teams/vibhuganesan -v
```

In PowerShell, set `$env:FLEX_WATCHER_PACK = 'C:\path\to\pack'` instead of
`export`. The configured directory must contain `runs/` and
`tips/grid_C1_zoom.json`. Standard repository-root or adjacent unpacked layouts
are discovered automatically when the variable is unset.

`results/early_runs.csv` contains workshop-format predictions for test A-D.
`results/evidence.json` contains observations, action recommendations, deck state,
timing and capability limits. Both are generated locally and ignored by git.
The pinned requirements reflect the tested Python 3.12 environment.

51 tests pass with the workshop pack. Data-dependent tests skip when it is absent.
The original workshop data is unchanged. For the live round, start with
[LIVE.md](LIVE.md); new profile, height and video capabilities are described in
[extensions.md](extensions.md).

## What is implemented

- Camera registration against a static deck region, correcting translations up to
  11 pixels. Larger pose changes, unreadable images, clipping and poor visibility
  return `not_observable`; they are not interpreted as empty slots or missing tips.
- D1/D3 placement checks using exposure-normalized texture. These identify the
  supplied plate appearances, not arbitrary labware catalog identities. The
  expected deck comes from the workshop protocol; other slot identities remain
  explicitly unverified.
- Selected-column C1 occupancy checks using local brightness ratios, with an
  uncertainty band. Full absence is `tip_miss`; partial absence is `missing_tips`
  with row details. This does not establish tip sterility or successful attachment.
- Explicit failed-command and open-door-during-run checks.
- Calibrated external source-volume, attached-tip, and unexpected-wet-well event
  interfaces. These measurements do not exist in the downloaded recordings.
- Stage-aware recommendations: pause for correction before liquid handling;
  call a human once a liquid-handling command has begun. No blind retry/skip.
- Host hold recommendations before pickup and aspiration. No robot API calls or
  automatic pause/resume execution are implemented.

## Dye and lighting

There are no pink/red thresholds or color-to-concentration assumptions. Rack and
plate checks use local contrast and texture. The checker does not diagnose low
water from plate color. A purple-source synthetic test checks that reservoir hue
does not change setup decisions; it is not a real purple-dye validation.

Moderate global exposure transformations are covered by regression tests. At 1.5x
gain, the supplied missing-tip image clips enough channels that the detector
abstains. Brighter illumination can also cause new shadows or specular reflections
that synthetic gain tests do not model. Validate with normal, missing-tip and
swapped-plate examples at the actual live lighting before relying on the checker.
Fix camera pose/exposure or recalibrate if checks become unobservable.

## Timing and interpretation

Each photo is available at the END of its capture command. Photo decisions are
released after the larger of actual measured compute time and `--delay` (default
1 second). Failed commands become known at their end, not their start. The replay
does not inspect future images or use labels/run outcomes for inference.

In these recordings, pickup follows the start photo too quickly for prevention.
The missing-tip alarm can precede aspiration while still arriving after pickup
begins. A host-controlled preflight hold must wait for analysis to prevent pickup.
For photo-only data, time zero is the supplied preflight observation, not a known
run timestamp. Timing review compares alarms to command starts; an actual pause
also has communication and actuation latency, which is not measured here.

`verified_ok` applies only to the named observation. CSV `normal` means no fault
was detected in observable checks; it does NOT certify volumes, empty wells,
concentration or attached tips. Unknown observations are not fault alarms, but
they can warrant a host review hold. The eight labeled runs are development
examples used to inspect thresholds, not an independent accuracy estimate.

## Measured liquid budget

For the supplied profile, conservative withdrawal is 8320 uL from water trough 2
and 3200 uL from dye for six columns. For twelve columns: 9920 uL water trough 2,
8320 uL water trough 3 and 3200 uL dye. Add calibrated inaccessible/dead volume.
Both initial and remaining budgets now sum withdrawals without crediting future
unmeasured blowout returns. This intentionally replaces the earlier nominal peak.

An initial measurement must include uncertainty, dead volume, provenance and a
calibration flag. If its upper bound is below the requirement, raise low_water
or low_dye. If its lower bound exceeds the requirement, certify this budget
check. An overlapping interval remains unknown. Later measurements are not
compared against the initial budget because liquid has already been consumed.

Small clear-water prefills are not reliably observable in the supplied views.
Use per-well liquid-presence/level sensing. The aggregate tip Boolean cannot
certify all eight tips; use a validated close-up or individual tip sensors.
For source sufficiency, use a calibrated level-to-volume or mass-to-volume
measurement with dead volume and uncertainty, not a nominal protocol loading value.

## Host event adapter

```powershell
python teams/vibhuganesan/catch_respond.py --events events.jsonl --name demonstration --tip-column 8
```

Use `--events -` for a host-provided JSONL stdin stream. This is an adapter, not
a direct robot connection. Send events in nondecreasing `t_s` order, on the same
run clock, with time equal to measurement/result availability. Relative image
paths are resolved from the process working directory. All inputs must come from
trusted acquisition software. No external sensor has been integrated or calibrated
by this implementation.

Examples of the event schema (values here are illustrative, NOT recorded data):

```jsonl
{"type":"source_measurement","t_s":0,"source":"water_2","sensor":"calibrated_balance","calibrated":true,"volume_ul":3000,"uncertainty_ul":50,"dead_volume_ul":500}
{"type":"photo","t_s":1,"checkpoint":"00_start","path":"start.jpg"}
{"type":"tick","t_s":2.1}
{"type":"attached_tips","t_s":10,"validated":true,"sensor":"validated_tip_inspector","present":{"A":true,"B":false,"C":true,"D":false,"E":true,"F":true,"G":false,"H":true}}
{"type":"well_presence","t_s":11,"validated":true,"sensor":"individual_well_probe","unexpected_wet_wells":["B2","D3"]}
{"type":"step_start","t_s":12,"command":"aspirate"}
{"type":"step_end","t_s":15,"command":"aspirate","status":"succeeded","error":""}
```

The host must send `tick` heartbeats (e.g. every 0.1 seconds), even when the robot
is paused, so pending photo results are emitted promptly. Other supported events
are `sensor` with `door` and `run_status`. Output JSONL includes `observation`,
`alarm`, and `gate_recommendation` messages. EOF drains pending results into a
`final_report` for replay/completion. Do not end an active live stream prematurely.
The host owns stopping, operator review, correction, re-verification, and release.
The adapter never automatically releases an aspiration hold.

## Relationship to the supplied paper

[Qiu et al., arXiv:2610.02668](https://arxiv.org/pdf/2610.02668) motivates explicit
protocol-versus-observed deck reporting and visibility checks. This implementation
does not reproduce its segmentation/classification models or their validation.
Our host hold recommendations and sensor interfaces are separate extensions.
