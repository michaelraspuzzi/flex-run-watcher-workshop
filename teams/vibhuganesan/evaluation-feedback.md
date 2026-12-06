# Post-submission feedback

The user reports that test_A and test_C contain prefilled wells. This information
arrived after the submission; it is evaluation evidence, not a detector input.

| Run | Submitted fault | Alarm | Reported fault | Outcome |
|---|---|---|---|---|
| test_A | normal | none | prefilled_wells | false negative |
| test_C | normal | none | prefilled_wells | false negative |

The affected plate, exact wells and prefill volumes have not yet been supplied.
Do not infer them from the run names. The original prediction CSV is retained;
changing its labels after feedback would not constitute successful detection.

## Why the watcher missed these faults

The implemented camera checks inspect tip-rack occupancy and plate arrangement.
Neither establishes whether starting wells are dry. The well_presence handler
can react to an independent validated measurement, but the pack supplied no such
measurements. Thus it emitted no prefilled_wells alarm. The workshop CSV's normal
category means no detected fault; it incorrectly classifies these two runs for
scoring even though the richer report records the coverage limit.

Review of both 00_start robot photographs did not establish reliable individual
wet-well evidence. This limited review does not prove the fault is invisible in
every frame or camera. A well-specific review of the phone view remains useful
once locations and volumes are known. Later liquid/color anomalies would be
downstream evidence, not proof that the starting cause was a prefill.

The 51 passing regression tests verify software behavior and selected development
examples. They are not a claim of 51 independently detected physical faults.

## Consequence for the live round

Treat missing starting-well evidence as an unresolved preflight requirement.
The existing pre-aspiration hold recommendation calls for destination preparation
verification; the host must actually enforce it. A passing tip/plate appearance
check must not release this hold or certify empty wells. This is an uncertainty
review, not a fabricated prefilled_wells alarm and not a recovered scoring point.

For an early diagnosis, obtain a validated per-well liquid-presence/level reading
covering all wells expected to start dry, or validate closer imaging at the actual
camera angle and lighting. Do not treat an aggregate tip sensor as that reading.
If prefills are confirmed before transfer, recommend a host-approved pause,
investigation or plate replacement, and fresh verification. After transfers have
started, call a human to assess affected wells and downstream propagation.

Any detector developed using A/C and their revealed labels must treat them as
development examples. Assess generalization on new, untouched runs with normal
controls, known prefill volumes, and the expected dye/lighting variations.
