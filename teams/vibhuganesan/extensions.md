# Protocol, sensor and video increment

## Protocol profiles

`supplied-batched-v1` independently encodes the supplied wet protocol: water in
batches of three with 20 uL extra per channel, source blowout, two mix repetitions,
reverse-order copy and return to the original tip column. It supports six and
twelve columns. Six defaults to this profile; twelve requires explicit selection.

`recorded-12col-candidate-v0` was reconstructed from the twelve-column development
recording: individual 200 uL water transfers, destination blowout and three mix
repetitions. All its core operations match that recording. This is a consistency
check, not independent validation. Candidate sequence/configuration/budget results
remain `not_observable` with a `candidate_result` diagnostic, never fault alarms.
The CLI refuses candidate mode on a live event stream.

```bash
python teams/vibhuganesan/catch_respond.py --run train_01_normal_12col --profile recorded-12col-candidate-v0 --allow-candidate-profile
```

## Liquid-height measurement adapter

The `liquid_height` event adds a calibrated height-to-volume conversion before the
existing remaining-source check. It requires t_s, observed_at_s, status=`ok`,
source, target, sensor, measurement_id, calibrated=true, labware, height_mm,
height_uncertainty_mm and the actually measured channels. The calibration object
requires id, validated=true, matching target/sensor/labware, strictly increasing
`points_mm_ul` pairs, volume_uncertainty_ul and dead_volume_ul.

Only the workshop `nest_12_reservoir_15ml` mapping is supported. Bounded linear
interpolation propagates height and calibration uncertainties. No extrapolation
is allowed. Failed/no-surface readings, out-of-range values, intervening liquid
handling and unresolved commands produce unknown results. Synthetic tests show
an early pause for a 3 mL reading and distinguish sufficient from uncertain volume.
These are software tests; no calibration curve or live sensor is supplied.

For acquisition, the host can evaluate Flex `measure_liquid_height()` with clean,
dry tips and its validated procedure. The method measures height relative to the
well bottom; a missing surface causes an error/hold. Presence alone does not prove
volume sufficiency. [Opentrons liquid control](https://docs.opentrons.com/python-api/building-block-commands/liquids/#measure-liquids)

Flex eight-channel pressure sensors cover channels 1 and 8, not all eight. A bulk
reservoir measurement does not establish attachment or transfer in every channel.
[Opentrons pipette sensors](https://docs.opentrons.com/flex/system-description/pipettes/#pressure-sensors)

## Video review and per-channel prototype

```bash
python teams/vibhuganesan/video_inspection.py --run-dir /path/to/pack/runs/train_07_low_water --camera iphone --out teams/vibhuganesan/results/video/low_water
```

Exports short windows around the first pickup, aspiration and dispense, frame
timestamps, quality metrics, contact sheets and per-channel results. `--camera
robot` respects split-video offsets and gaps. `--start`/`--end` select a custom
window; `--roi x y width height` restricts the review crop. Metadata offsets are
used, but flash synchronization has not been independently verified. Windows can
contain later operations and must not be counted as early alarms.

The template prototype requires `--calibration` and a matching `--lighting-id`.
Calibration fields: camera, frame_size, lighting_id, pose_search_box,
pose_template, validated, validation_id and channels A-H. Each channel supplies a
box relative to the located pose, visibility_validated, present_template and
absent_template. Template paths are relative to the calibration JSON. Pose-match
and channel-match thresholds/margins are configurable in code's documented defaults.
Overlapping, poor-quality or uncalibrated channel crops remain unobservable.
Repeated non-conflicting evidence is required by the consensus helper. There are
no bundled templates or validated automatic attachment claims.

A trusted host can send `tip_inspection` with observed_at_s, pickup_command_id,
sensor, validated=true, validation_id, clock_verified=true and a channels mapping
of A-H to present/absent/unobservable. It must refer to the latest completed pickup.
A visible missing channel can raise an alarm while other channels remain unknown;
all eight must be present to verify attachment. Visibility is not sterility/seal.

## Feasibility findings from this increment

Exported 99 phone frames across train_02_normal, train_06_missing_tips and
train_07_low_water, plus 22 robot-video frames around normal/low-water aspiration.
Visual review of normal and low-water windows found exposed tips during travel,
but tip occlusion at checkpoint boundaries and substantial arm occlusion in the
robot video. Example exposed-tip frames: normal at 30.040 s and low water at
33.183 s. Those are later than the first aspiration start, not preventive evidence.

No repeatable, calibrated meniscus or liquid-column measurement was established.
This is a qualitative feasibility review, not proof that no visual signal exists,
and not a sensitivity/specificity estimate. The low-water recording remains
undetected by camera checks. A calibrated source-level probe or gravimetric
measurement would resolve source sufficiency; actual delivered volume needs an
independent delivery measurement. Bubble, contamination and physical mixing
detectors remain unavailable. Actual bright-light/purple-dye validation is pending.
