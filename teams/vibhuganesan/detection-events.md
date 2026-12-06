# Detection event contracts

All events use the host run clock in seconds. See README for the JSONL adapter.
New detectors use only Python's standard library; image checks still use NumPy
and OpenCV. Detector logic is in `detection_plan.py`; response policy is in
`response_policy.py`.

## Supported execution profile

Exact sequence comparison currently supports the supplied six-column wet protocol,
copy enabled, two mix repetitions and the specified tip column. It independently
encodes that protocol's operations. It checks well, labware, volume and order,
including mixing's aspirate/dispense pairs and reverse-order copying.

The recorded twelve-column normal run uses 200-uL individual water transfers,
unlike the batched strategy in the supplied protocol. An approved versioned
reference for that run is absent. Exact sequence/remaining-budget checks therefore
abstain for twelve columns rather than inferring an expected plan from the observed
run. The original camera checks and initial budget interface remain available.

The initial columns/tip-column configuration must come from the host's approved
run specification. The offline pack provides only info.json for those parameters;
the replay cannot independently detect that these metadata themselves are wrong.

## Common integrity fields

Optional `run_id` must match the configured run. Optional `event_id` must be
unique. Optional `observed_at_s` must be finite, no later than `t_s`, and at most
five seconds older. Rejected evidence produces a review recommendation, not a
physical fault. Without these fields, their corresponding integrity properties
cannot be verified. `t_s` remains nondecreasing. A five-second freshness threshold
is a project default, not experimentally validated for every sensor.

## Command tracking

`step_start`, `proposed_step`, and `step_end` carry `command`, `command_id`,
`labware`, `well`, and `volume_ul` (null/empty for non-volume commands).
Use the workshop's labware labels: Tips C1/B1/A1, Dye and water, Dilution plate,
Copy plate. `step_end` also carries `status` and `error`.

`proposed_step` compares a command without advancing state or dispatching it.
The host must supply this before dispatch for preventive checks; step_start or
completed logs cannot retroactively prevent execution.

Command IDs detect duplicate starts and mismatched completions. New starts while
the prior command is unresolved mark execution uncertain. A `step_start` may
provide `timeout_s`; tick heartbeats detect and report its overrun once. No
arbitrary global timeout is inferred from the small training set. `run_end` with
`status: succeeded` checks for unresolved or missing operations. Offline replay
uses the logged RUN COMPLETE comment as the completion signal, not info.json's
recorded outcome.

`protocol_config` accepts `parameters` containing columns, tip_column, dry_test,
copy_step, and mix_reps. These are compared with configured expectations; no code
hash, calibration offset or actual labware identity is established by this check.

## External measurement contracts

These require actual validated acquisition. Synthetic test inputs demonstrate
software behavior only. The downloaded pack contains none of these measurements.

| Event | Required fields beyond type/t_s | Scope |
|---|---|---|
| `deck_observation` | validated=true, sensor, slots mapping | Each slot has visible, labware (catalog ID or explicit null), and optionally seated/orientation_ok/clearance_ok Booleans. Invisible and omitted fields stay unverified. |
| `source_reading` | calibrated=true, sensor, source, volume_ul, uncertainty_ul, dead_volume_ul | Fresh remaining-source check between commands. Source is water_2, water_3 or dye. Requires valid sequence position and no in-flight command. |
| `destination_measurement` | calibrated=true, sensor, target, well_volumes_ul, uncertainty_ul, capacity_ul, margin_ul | Target e.g. D1:A2 must match next dispense. well_volumes_ul maps every row A–H to a measured starting volume. Capacity and uncertainty apply per well. |
| `transfer_measurement` | calibrated=true, sensor, command_id, volume_ul_per_channel, uncertainty_ul, tolerance_ul, channels | Must match completed dispense. Channels explicitly identify which rows share the reported per-channel measurement. Never pass an average across unequal channels as per-channel evidence. |

The existing source_measurement (initial budget), attached_tips and well_presence
interfaces remain available. They do not replace the newer remaining-source or
independent delivered-volume checks.

`source_reading` conservatively sums future withdrawals from its source, without
crediting future unmeasured returns. Its requirement can therefore exceed the
initial-budget peak by the returned extras. Dead volume and uncertainty are
additional. Re-read after an intervening operation rather than carrying a stale
reading forward. There is no continuously measured liquid ledger without input.

Capacity and transfer checks use uncertainty intervals. A confidently exceeded
limit is a fault; overlapping the limit is inconclusive; meeting the limit verifies
only the supplied measurement's scope. Low delivered volume is not automatically
classified as low water: the physical cause could instead be leakage, blockage,
missing tips or another problem.

## Coverage and outputs

`evidence.json` now includes detection_coverage, execution_context,
review_recommendations, and response_plan on every alarm. Streaming emits
review_recommendation separately from alarm. Existing workshop CSV columns remain
unchanged.

Current coverage includes command sequence and metadata checks, command ambiguity,
freshness checks where metadata exists, narrow preflight vision, door/errors,
and validated external-measurement interfaces. It does not include a general
labware classifier, automatic video tip-attachment detector, physical bubble/
mixing/contamination/spill detector, absent-stream watchdog, general out-of-domain
classifier, physical stop acknowledgment, or autonomous recovery.

See the runtime detection_coverage field and error-taxonomy.md for each family's
scope. A missing capability stays explicit rather than receiving an inferred
success result. Six-column normal replays and synthetic failure tests validate
software paths; physical sensor integration and live response effectiveness remain
unvalidated.
