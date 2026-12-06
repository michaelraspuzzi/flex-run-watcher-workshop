# Live-round handoff

Team: **vibhuganesan**. Entry point: **catch_respond.py**. Give the host this
entire team folder, including its Python modules, not just the entry point.
Dependencies remain NumPy and OpenCV; Python standard library handles event IO.

The [workshop memo, section 9](https://michaelraspuzzi.github.io/memos/flex-run-watcher-workshop.html)
specifies a host laptop publishing steps, sensor readings and photos over Wi-Fi.
The address is announced on the day. The memo does not define an endpoint or wire
schema. **A host feed-to-JSONL bridge must be connected and smoke-tested on site.**
No live robot connection or stop latency has been tested by this submission.

## Start the event consumer

```bash
export FLEX_WATCHER_PACK=/path/to/pack
python teams/vibhuganesan/catch_respond.py --events - --name vibhuganesan --columns 6 --tip-column 8 --profile supplied-batched-v1
```

Use the host's actual column count and selected tip column. In PowerShell use
`$env:FLEX_WATCHER_PACK = 'C:\path\to\pack'`. The pack supplies the static camera
reference and tip grid. Keep stdin open; the host adapter writes one JSON object
per line and reads stdout continuously. stdout emits observations, alarms,
review recommendations and gate recommendations. Alarm fields include `run`
(team name above), `alarm_s`, `fault`, `detail`, `action` and `response_plan`.

## Feed mapping

| Host update | JSONL input |
|---|---|
| Step starts | `step_start` with t_s, command_id, command, labware, well, volume_ul |
| Step finishes | `step_end` with the same identity, t_s, status, error |
| Proposed command, if host supports it | `proposed_step` before dispatch; no state advance |
| Start photo finishes | `photo`, t_s at capture completion, checkpoint=`00_start`, path to locally downloaded image |
| Sensor reading | `sensor`, t_s, run_status, door, tip_detected |
| No new update / host paused | `tick`, t_s, every 0.1 seconds to release pending image results |

Times use the host run clock, not laptop wall-clock time. Events arrive in time
order; optional run_id/event_id/observed_at_s enable integrity checks. Example:

```jsonl
{"type":"photo","t_s":10.2,"checkpoint":"00_start","path":"/path/to/downloaded/start.jpg"}
{"type":"tick","t_s":11.3}
```

The host downloads photos before sending their local path. This watcher does not
guess an HTTP endpoint, poll guessed robot APIs, or accept a raw RTSP stream.
Existing command metadata uses the pack's labels and eight-channel row-A wells.

## Before scoring starts

1. Verify a normal live start photo is readable and registered; inspect the
   selected tip column. Changed camera pose or clipped bright lighting can cause
   abstention. Synthetic purple/exposure tests are not live validation.
2. Confirm the host sees team name, alarm time and action on a synthetic proposed
   wrong pickup. Keep that test separate from the scored run.
3. Confirm the host handles review/hold recommendations separately from fault
   alarms. An unknown observation is not a diagnosed fault.
4. The host must hold before the affected command if it wants prevention. The
   watcher never sends robot commands or releases a hold automatically.

The video-window utility is **offline review only**, and its template detector
has no bundled validated calibration. Do not insert a new inspection motion or
protocol in the live round. Low water still needs a measured source level/volume;
the feed's aggregate tip Boolean cannot certify eight attached tips. Bubbles,
contamination and physical mixing remain unverified.

The separate scored hand-in is `vibhuganesan_runs.csv`, generated from the four
test recordings. It is not a prediction of the unseen live run.
