# Flex Run Watcher: attendee pack

An Opentrons Flex robot made the same plate over and over: a dye **serial dilution**.
Dark pink goes into column 1 of a deep-well plate (slot D1), then gets carried and diluted
column to column, then copied onto a clear plate (slot D3). 6 columns, about 5 minutes per run.
Some runs were broken on purpose. **The robot noticed almost none of them.** Your job is to build
the thing that does.

## What's on the deck

| Slot | What |
|---|---|
| A1, B1, C1 | Blue 1000 µL tip boxes. The robot takes tips from C1 |
| D1 | Deep-well plate (the dilution) |
| D2 | Trough: well 1 = dye, well 2 = water, well 12 = waste |
| D3 | Clear plate (the copy; easiest to see on camera) |

## Folders

```
runs/
  train_01 .. train_07   full runs WITH a label in info.json
  train_08               deck photos only: plates swapped, never started
  test_A .. test_D       full runs, NO label. Your watcher's job is to call these.
tips/
  photos/                train_* (zoomed and default) and test_* (default only) tip-box photos
  train_labels.csv       tip count and empty holes per box for the train photos
  grid_C1_zoom.json      pixel centre of every hole of the C1 box in the zoomed photos
                         (starter/common.py converts it to the default photos)
protocol/                serial_dilution.py, the exact protocol every run used
starter/                 one starter per track; each one runs as is
```

Each run folder holds:

| File | What it is |
|---|---|
| `steps.csv` | Every robot step, with start and end times, labware, well, volume, status and error |
| `sensors.csv` | Polled about twice a second: run status, tip sensor, door |
| `photos/` | The robot's own camera at checkpoints: 00_start, 01_water, 03_dilution, 04_copy, 05_end |
| `video_iphone.mp4` | Front view from an iPhone outside the door (15 fps) |
| `video_robot_N.mp4` | The robot's camera. Split into parts: it cuts out while a photo is taken |
| `robot_moves.log` | The robot's raw motion log (advanced) |
| `info.json` | The video offsets, the tip column used, and the label for train runs |

**Time:** every `t_s` is seconds after the run was started. Video time is different:
`info.json` gives `iphone_video_starts_at_s` (about −2 s, which means the phone started recording 2 s early). So
run time = video time + that number. Each run starts with **three light flashes**, so you can check the sync yourself.

## Faults that may appear in the test runs

`normal`, `tip_miss`, `missing_tips`, `low_water`, `low_dye`, `prefilled_wells`, `plates_swapped`, `other`

Some test faults have **no train example**. That's on purpose: in a real lab the next fault is often a new one.
Read the descriptions, think about what each would look like, and decide what your watcher should look for.

| Fault | What was done |
|---|---|
| tip_miss | the tip column was empty; the robot stops with an error |
| missing_tips | 3 of the 8 tips pulled by hand; the robot carries on with 5 |
| low_water | too little water in the trough |
| low_dye | too little dye in the trough |
| prefilled_wells | water put by hand into two wells before the start |
| plates_swapped | the two plates in each other's slots |

## The three tracks

| Track | Question | Start with | Hand in |
|---|---|---|---|
| **Count** (vision) | How many tips are in each box? | `starter/count_tips.py` | `<team>_tips.csv` |
| **Catch & Respond** (data + agent) | Did something go wrong, what, and when? Then: pause, retry, skip or call a human? | `starter/catch_respond.py` | `<team>_runs.csv`, plus the live round |
| **Make more data** (open track) | Can data you make train a tip counter that works on real photos? | `starter/make_fakes.py` | `<team>_tips.csv` |

### Hand-in formats

`<team>_runs.csv`: one row per test run.
```
run,fault,detail,alarm_s,action
test_A,normal,,,none
test_B,missing_tips,A E H,25.0,pause
```
`detail` is optional: which rows for missing_tips, which wells for prefilled_wells. Leave `alarm_s` blank if
your watcher never raised an alarm. `action` is one of none, pause, retry, skip, call_human.
Points per run (max 5): on a normal run, 5 for staying quiet and 0 for a false alarm.
On a faulty run, 2 for the right fault, +1 for the right detail, +1 for an alarm within 60 s of the fault,
and +1 for a sensible action (this one counts even if you named the fault wrong, as long as you raised an alarm).

`<team>_tips.csv`: one row per test photo and slot (A1, B1, C1).
```
photo,slot,tips,empty_holes
001,C1,72,A1 B1 C1 ...
```
Score = mean tip-count error per box (lower wins). Filling in `empty_holes` is optional but shown on the board.

## Setup

```bash
pip install numpy opencv-python
cd starter
python3 count_tips.py
```

Every starter checks itself on the train data first, then writes a hand-in file for the test data.

## Notes

- Tip box columns run left to right (1-12) and rows top to bottom (A-H) in the robot photos. Column 1 is on the left.
- The tip sensor reports one value for the whole 8-channel pipette, so it still says True with 5 of 8 tips.
- Prefilled wells may be too hard to see with these cameras. If you think so, say so in your talk; that is a finding.
