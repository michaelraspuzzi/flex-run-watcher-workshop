# Error taxonomy and detection plan

Planning document for the workshop's eight-channel serial-dilution protocol.
This document does not change the watcher or implement the proposed recovery policy.
The taxonomy is a scoped working inventory, not an exhaustive laboratory FMEA.

## Representation

Keep three things separate:

1. Observation: a dark rack hole, pale row, failed command, missing frame, or low
   measured source volume.
2. Fault hypothesis: missing tip, blocked channel, insufficient source, or unknown
   cause. One observation may support several hypotheses; several faults may coexist.
3. Consequence: affected source, tip, well, column or entire plate; whether liquid
   handling has begun; whether transferred volume or contamination status is uncertain.

`normal` is a negative control, not a failure family. `other` is the workshop's
output label for an observed fault whose cause is outside its named classes.
Unknown/unobservable is an evidence state, not a physical fault diagnosis.

For each check, record: fault ID; expected condition; observation; evidence source;
event and availability times; location/channel coverage; camera/sensor calibration;
supporting and contradicting evidence; first affected operation; and affected wells.
Use categorical evidence strength until probability calibration is available.

Proposed check states: `verified_ok`, `fault_detected`, `inconclusive`,
`not_observable`, and `not_checked`. Successful commands are evidence of software
execution, not independent measurements of successful physical transfers.

## Taxonomy and detection matrix

Coverage terms:

- **Implemented**: exists in our current prototype, with only the stated scope.
- **Pack candidate**: recordings/logs can support development; no validated detector yet.
- **New measurement**: requires additional acquisition, calibration or equipment.
- **Process/assay**: visual evidence cannot establish the property.

### Deck and protocol setup

| ID | Potential fault | Earliest useful detection | Check and evidence | Current coverage / gap |
|---|---|---|---|---|
| D01 | Plates swapped (`plates_swapped`) | Before pickup/motion toward plates | Compare observed D1/D3 appearances with independently specified deck layout | Implemented narrow texture check; one labeled photo-only example. Not a general labware classifier. |
| D02 | Missing, unexpected or wrong-type labware; wrong tip-rack type | Before first affected movement | Slot-level labware identity/presence, expected-empty regions, barcode/catalog match where available | Pack candidate for imagery; need labeled counterexamples and broader identity recognition. Barcode verifies label identity, not contents. |
| D03 | Rotated, shifted, tilted or unseated labware; lid/obstruction present | Before descent into that labware | Fiducials, plate orientation marks and pose/height checks; operator position check | Pack candidate for gross changes; new geometry/depth evidence may be needed for small offsets or transparent lids. |
| D04 | Wrong protocol, parameters, labware definition, tip column or coordinate offset | Before run | Compare loaded settings/definitions against an independently approved run specification; review position-check results | Pack candidate for metadata/log checks. Reconstructing expectations only from the same erroneous commands cannot detect intent errors. |

### Tips and pipette channels

| ID | Potential fault | Earliest useful detection | Check and evidence | Current coverage / gap |
|---|---|---|---|---|
| T01 | Selected rack column entirely empty (`tip_miss`) | Before pickup | Inspect all eight intended rack positions | Implemented for C1 default-camera geometry; labeled training example. Requires a preflight hold to prevent pickup. |
| T02 | Some intended tips absent (`missing_tips`) | Before pickup | Per-hole occupancy with uncertain rows retained | Implemented for C1; labeled rows B/D/G. Scope is occupancy, not attachment or cleanliness. |
| T03 | Incomplete pickup, poor seal, loose/bent/cracked tip, tip dropped later | After pickup/before aspiration; recheck after relevant motion | Unobstructed tip close-up, seating/alignment cues; validated individual attachment/seal measurements | New acquisition/validation. Existing adapter accepts external observations but no automatic video attachment detector exists. |
| T04 | Blocked channel, leak or retained liquid | During aspiration/dispense, before the next transfer | Validated pressure/flow signature, visible meniscus/drips, delivered-volume measurement | New measurement. A camera may reveal gross effects; subtle failures are not established by these views. |
| T05 | Previously used or contaminated tips; incorrect tip reuse | Before pickup/next incompatible transfer | Tip-use ledger and approved reuse rules; assay controls if contamination is suspected | Pack candidate for commanded-use history; sterility/chemical contamination is not visually verified. The workshop intentionally reuses one set within a run and returns it to the rack. |

### Sources and destination preparation

| ID | Potential fault | Earliest useful detection | Check and evidence | Current coverage / gap |
|---|---|---|---|---|
| L01 | Insufficient initial water/dye (`low_water`, `low_dye`) | Before first source aspiration | Calibrated usable volume minus uncertainty versus peak planned withdrawal plus dead-volume allowance | New measurement. Source-event adapter implemented; no recorded level/weight data. Low-water training example exists and current camera checks miss it. Low dye is described but has no labeled training run. |
| L02 | Source unexpectedly depleted during run | Before each subsequent aspiration | Re-measure source or reconcile a measured initial amount with confirmed transfers and uncertainty | New measurement and evolving ledger. Nominal commanded consumption alone does not verify remaining liquid. |
| L03 | Wrong reagent, wrong source trough or wrong starting concentration | Before first aspiration | Source identity/provenance mapped to approved protocol; dye-specific concentration standard if needed | Process/assay. Color can flag a discrepancy only against a known expected reagent, not prove identity. Purple dye may be valid. |
| L04 | Unexpectedly prefilled wells (`prefilled_wells`), residual liquid or dirty plate | Before first dispense into each well | Per-well presence/level scan, controlled starting-plate preparation; appropriate cleanliness controls | New measurement/process. Small clear-water prefills and invisible residues are not reliably observable in supplied images; no labeled prefill training run. |
| L05 | Insufficient destination capacity or overfill | Before dispensing | Per-well measured/known starting volume plus planned addition and capacity margin | New measurement if starting volume is unknown. Video can flag overt spill only after it begins. |
| L06 | Bubbles, foam, obstructed liquid access or inadequate immersion | Before/during aspiration | Close-up surface/tip view and validated liquid-level/pressure/flow evidence | Pack candidate for visible gross bubbles; new acquisition needed for reliable small-bubble or immersion checks. |

### Transfer and mixing execution

| ID | Potential fault | Earliest useful detection | Check and evidence | Current coverage / gap |
|---|---|---|---|---|
| E01 | Wrong source/destination well, omitted/repeated/out-of-order operation or wrong commanded volume | Before command if a proposed-command feed exists; otherwise when logged | Compare event sequence and well/volume parameters against approved protocol state | Pack candidate for logged deviations. Pre-command prevention needs host integration; a completed-command log is too late. |
| E02 | No/partial/excess physical transfer despite correct command | Immediately after aspiration/dispense, before propagation | Independent delivered-volume/flow/weight measurement; channel-specific pressure where supported and validated | New measurement. Pale wells or rows are later symptoms and do not uniquely identify the cause. |
| E03 | Inadequate mixing or incorrect dilution progression | After mixing, before transferring onward | Validated mixing procedure plus within-well uniformity or calibrated concentration readout | Pack candidate for gross patterns; new concentration/closer-view evidence for confirmation. Do not expect RGB brightness to halve with concentration. |
| E04 | Drips, splash, spill or cross-well carryover | During movement/dispense; before next affected operation | Video evidence of droplets/spill, liquid accounting and contamination controls | Pack candidate for gross spill; invisible carryover requires assay/process controls. |
| E05 | Copy from/to wrong column; wrong copy order or incomplete copy | Before each copy step; verify afterward | Approved mapping/order, command logs and registered plate observations | Pack candidate. Correct commands do not establish actual copied volume or exclude carryover. |

### Robot and execution state

| ID | Potential fault | Earliest useful detection | Check and evidence | Current coverage / gap |
|---|---|---|---|---|
| R01 | Command failure, stopped run or stalled progress | When failure is reported or a justified timeout expires | Command/run events; phase-specific duration envelopes | Explicit failed commands implemented. Stalls need timing baselines that distinguish legitimate holds and 6/12-column protocols. |
| R02 | Door open, unexpected intervention, collision or unexpected labware motion | Before motion where possible; otherwise upon event | Door/run status, physical observations and controller fault evidence | Running/open-door event check implemented. It does not establish controller interlock behavior or replace it. Motion/collision detection needs development. |
| R03 | Interrupted operation with ambiguous completion; duplicate command after resume | Immediately on disconnect/interruption, before resuming | Durable command IDs, acknowledgments and physical-state reconciliation | Pack candidate for explicit interruption evidence; host/controller integration needed for reliable restart reconciliation. |

### Monitoring and evidence failures

These affect trust in detection; they must not be mislabeled as lab faults.

| ID | Potential fault | Earliest useful detection | Check and evidence | Current coverage / gap |
|---|---|---|---|---|
| M01 | Camera moved, arm occlusion, blur, glare, saturation or darkness | Before using each frame | Registration and per-region quality/coverage checks; resample unobstructed frames | Registration and darkness/clipping checks implemented; blur/occlusion models need development. Brighter light is only a problem if it degrades evidence. |
| M02 | Missing/stale/duplicate frame, sensor dropout, clock offset or wrong run association | At ingestion | Run/frame IDs, timestamps, freshness limits and acquisition heartbeat | Event ordering check implemented; full freshness/identity validation is planned. Missing events must not silently become success. |
| M03 | New dye, labware, viewpoint or lighting beyond calibration; conflicting sensors | Before accepting a result | Domain/calibration checks, independent corroboration and explicit disagreement state | Partial camera safeguards implemented; broader validation needed. Repeated agreement under the same glare is not independent confirmation. |
| M04 | Alarm delivered too late or host hold not acknowledged | Before releasing protected action | Measure end-to-end delay, host acknowledgment and command state | Processing delay modeled in replay; actual transport, stopping and host acknowledgment are not integrated. |

The workshop pack defines six named physical faults and `other`; only tip_miss,
missing_tips, low_water and plates_swapped have labeled positive training examples.
All additional families above are proposed risks to evaluate, not claims that they
occur in the recordings. Multiple internal faults should remain recorded even
when the submission format requires one primary label.

## Detection plan by checkpoint

| Checkpoint | Checks | Evidence needed | Prevention boundary |
|---|---|---|---|
| Before run/pickup | M01–M03 camera/data readiness; D01–D04 deck and intended protocol; T01/T02 selected tips; L01/L03/L04 preparation | Start images, approved parameters, fresh source/well measurements or documented operator verification | Host must hold pickup until checks finish; the current recordings provide too little time between photo completion and pickup. |
| After pickup, before aspiration | T03 attached tips/seal; L01/L02 source sufficiency; L06 surface/immersion; M02/M04 freshness and hold | Unobstructed attachment evidence, calibrated source reading and host state | Prevent the first uncertain liquid transfer. Rack occupancy alone does not release this check. |
| Before each aspiration/dispense | E01 intended well/volume/order; L02 remaining source; L05 destination capacity; R03 unresolved interruption | Approved next step, volume ledger with uncertainty, current measurements | Hold if the next step could propagate an unresolved discrepancy. |
| After transfer/mixing, before onward transfer | E02/E03/E04 physical outcome, mixing and leakage; T04 channel condition | Independent transfer evidence, targeted video and calibrated liquid/assay measurements where needed | Localize affected wells before they become sources for later columns. |
| Before/after copy and at completion | E05 copy mapping/order; end-state reconciliation; unresolved evidence gaps | Command ledger, plate observations and independent QC | Detect propagation and flag affected results; do not describe final-photo detection as early prevention. |

After any operator intervention, repeat the affected checks using fresh evidence.
Unknown evidence and a confirmed fault may both require review, but must remain
different in the report and false-alarm metrics. Automatic physical recovery is
outside this planning document.

## Priority and implementation sequence

1. **Evidence reliability and current preflight coverage.** Add freshness/run-ID
   checks and region coverage, then test C1 occupancy and D1/D3 appearance under
   actual brighter illumination. Expand labware identity and pose checks only with
   suitable labels. These protect against trusting an unusable observation.
2. **Close the pre-aspiration gaps.** Acquire an unobstructed attached-tip view and
   calibrated source readings. Evaluate per-well prefill detection. These are the
   highest-value additions for preventing missing-tip and low-water consequences.
   If acquisition is unavailable, retain explicit unobservable status and operator
   verification requirements; do not manufacture camera-based certainty.
3. **Track the approved operation sequence and affected wells.** Build a command
   state model from independent protocol expectations, with event IDs and ambiguity
   after interrupted commands. Track expected volumes separately from measurements.
4. **Add targeted runtime outcome checks.** Collect labeled transfer, bubble, spill
   and mixing examples; add only detectors that show separation from normal runs.
   Use row/column patterns to propose causes, not uniquely diagnose them.
5. **Develop recovery policies after coverage is known.** Specify the required
   evidence, correction, scope of affected wells, recheck and host release condition
   for each fault and phase. This is the subsequent implementation task.

## Validation and acceptance

- Build a coverage ledger for every ID: labeled positives available, negative
  controls, detector implemented, independent measurement required, and validation
  status. Missing positive data is a limitation, not a passed test.
- Separate complete runs/sessions for tuning and evaluation; adjacent frames from
  the same run must not become nominally independent train/test examples.
- Include normal runs, all known faults, unseen faults and multiple simultaneous
  faults. Contrast similar symptoms with different causes where practical.
- Test approved purple dye and other dyes, actual bright illumination, reflections,
  camera shifts, occlusion and variable timing. Synthetic gain/hue tests supplement
  physical captures; they do not certify performance in a new lighting setup.
- Record fault recall by family, false alarms per normal run, localization accuracy,
  unobservable/not-checked rate, and fraction of required regions actually checked.
  Exclude no family from the coverage denominator merely because it is invisible.
- Measure lead time to the first affected action, not just seconds since run start.
  Successful prevention requires detection, communication, operator/host decision
  and stop/hold to complete before that action begins. Report those latencies
  separately; an early diagnostic timestamp alone is not proof of prevention.
- Test contradictory/stale evidence, delayed alarms, failed corrections and restart
  ambiguity before enabling any automatic continuation.
- Agree numeric deployment thresholds with the workshop host after baseline data
  collection. The four normal development runs are insufficient to establish a
  reliable false-alarm rate for live deployment.

## Sources and sensor limits

- [Workshop pack README](../../PACK_README.md) and
  [protocol](../../protocol/serial_dilution.py) define the
  named faults, deck, transfer sequence and available recordings. (Paths from this
  file's directory.)
- [Opentrons Flex pipette sensors](https://docs.opentrons.com/flex/system-description/pipettes/):
  the aggregate optical tip sensor does not individually monitor all channels;
  eight-channel pressure sensing covers channels 1 and 8 only. Inner-row failure
  detection requires additional coverage. Built-in sensor existence does not mean
  its readings are present in this pack or exposed as a suitable pressure trace.
- [Liquid presence detection](https://docs.opentrons.com/python-api/pipettes/loading/):
  probing adds time and is disabled by default. Its presence result must not be
  treated as a sufficient-volume measurement. Validate any proposed live integration
  against the host's protocol and available hardware/software.
- [Passive physical-state verification paper](https://arxiv.org/pdf/2610.02668):
  informs D01–D03 and M01/M03. Our planning extends beyond deck identity to tip,
  transfer and monitoring failures; the paper's performance does not validate those
  extensions or our implementation.
