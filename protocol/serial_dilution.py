"""Workshop run: serial dilution of food dye, then copy to an assay plate.

Deck (matches the camera plan):
  A1 tip box 3          B1 tip box 2      A3 trash bin
  C1 tip box 1          D1 deep-well plate (dilution)
  D2 12-trough reservoir                  D3 clear flat plate (copy)

Reservoir troughs: 1 = dye (5 mL), 2 = water (11 mL), 3 = water (only used by 12-column runs), 12 = waste.
"Columns to dilute" = 6 (default, about 5 min) or 12 (full run, about 10 min).

One column of 8 tips does the whole run and is put back in its rack at the end.
The "Dry test" setting keeps every tip 2 mm ABOVE the wells, so nothing can touch
labware even if the labware definitions are wrong. Use it before the first wet run.
"""
from opentrons import protocol_api

metadata = {"protocolName": "Workshop: dye serial dilution", "author": "flex-workshop"}
requirements = {"robotType": "Flex", "apiLevel": "2.27"}

WATER_UL, DYE_UL, STEP_UL, COPY_UL = 200, 400, 200, 100
WATER_PER_TRIP = 3      # columns filled from one aspirate (3 x 200 uL + a little extra)
EXTRA_UL = 20           # extra water taken each trip so every dispense is full; blown back out
MIX_REPS = 2


def add_parameters(p):
    p.add_int(variable_name="columns", display_name="Columns to dilute", default=6,
              choices=[{"display_name": "6 (short, about 5 min)", "value": 6},
                       {"display_name": "12 (full, about 10 min)", "value": 12}],
              description="How many dilution steps. 6 is the workshop default.")
    p.add_int(variable_name="tip_column", display_name="Tip column to use", default=3,
              minimum=1, maximum=36,
              description="1-12 = box C1, 13-24 = box B1, 25-36 = box A1. Use the next unused column each run.")
    p.add_bool(variable_name="dry_test", display_name="Dry test (no touching)", default=True,
               description="Tips stay 2 mm above every well. Turn off for real liquid runs.")
    p.add_bool(variable_name="copy_step", display_name="Copy to clear plate", default=True,
               description="Copy 100 uL of each column into the clear plate (adds about 5 minutes).")
    p.add_bool(variable_name="photo_each_column", display_name="Photo after every column", default=False,
               description="Extra robot-camera stills during the dilution (each one parks the arm, about 15 s).")


def run(protocol: protocol_api.ProtocolContext):
    P = protocol.params
    racks = [protocol.load_labware("opentrons_flex_96_tiprack_1000ul", s, label=f"Tips {s}")
             for s in ("C1", "B1", "A1")]
    deep = protocol.load_labware("nest_96_wellplate_2ml_deep", "D1", label="Dilution plate")
    res = protocol.load_labware("nest_12_reservoir_15ml", "D2", label="Dye and water")
    flat = protocol.load_labware("corning_96_wellplate_360ul_flat", "D3", label="Copy plate")
    protocol.load_trash_bin("A3")
    pip = protocol.load_instrument("flex_8channel_1000", "left", tip_racks=racks)

    dye_src, water_src, waste = res["A1"], (res["A2"], res["A3"]), res["A12"]
    n = P.columns
    d_cols = [c[0] for c in deep.columns()][:n]   # A1, A2 ... (8-channel addresses row A)
    f_cols = [c[0] for c in flat.columns()][:n]

    # Where the tip goes. Dry test: 2 mm above the well, so nothing is ever touched.
    def low(well):
        return well.top(2) if P.dry_test else well.bottom(2)

    def high(well):
        return well.top(2) if P.dry_test else well.top(-2)

    def mix(well, reps=MIX_REPS, vol=150):
        if P.dry_test:
            protocol.delay(seconds=1, msg="(dry test: mix skipped)")
        else:
            pip.mix(reps, vol, low(well))

    def photo(name, home=True):
        protocol.capture_image(home_before=home, filename=name)

    # Time zero for both videos: three light flashes.
    for _ in range(3):
        protocol.set_rail_lights(False); protocol.delay(seconds=0.5)
        protocol.set_rail_lights(True); protocol.delay(seconds=0.5)
    protocol.comment("SYNC: lights flashed")
    photo("00_start", home=False)

    rack = racks[(P.tip_column - 1) // 12]
    tip_well = rack.columns()[(P.tip_column - 1) % 12][0]
    pip.pick_up_tip(tip_well)

    # 1) Water into columns 2..n, several columns per trip (trough 2 feeds 2-7, trough 3 feeds 8-12).
    targets = list(enumerate(d_cols[1:], start=2))
    for k in range(0, len(targets), WATER_PER_TRIP):
        trip = targets[k:k + WATER_PER_TRIP]
        src = water_src[0] if trip[0][0] <= 7 else water_src[1]
        pip.aspirate(WATER_UL * len(trip) + EXTRA_UL, low(src))
        for _, dest in trip:
            pip.dispense(WATER_UL, high(dest))
        pip.blow_out(high(src))   # the extra goes back into the trough
    photo("01_water_done")

    # 2) Dye into column 1.
    pip.aspirate(DYE_UL, low(dye_src))
    pip.dispense(DYE_UL, low(d_cols[0]))
    mix(d_cols[0])

    # 3) Carry 200 uL down the row, mixing each time.
    for i in range(n - 1):
        src, dest = d_cols[i], d_cols[i + 1]
        pip.aspirate(STEP_UL, low(src))
        pip.dispense(STEP_UL, low(dest))
        mix(dest)
        pip.blow_out(high(dest))
        protocol.comment(f"COLUMN {i + 2} done")
        if P.photo_each_column:
            photo(f"02_col{i + 2:02d}")
    pip.aspirate(STEP_UL, low(d_cols[-1]))   # keep all columns at the same volume
    pip.dispense(STEP_UL, high(waste))
    pip.blow_out(high(waste))
    photo("03_dilution_done")

    # 4) Copy 100 uL per column, lightest to darkest so the tips never carry dark into light.
    if P.copy_step:
        for i in reversed(range(n)):
            pip.aspirate(COPY_UL, low(d_cols[i]))
            pip.dispense(COPY_UL, low(f_cols[i]))
            pip.blow_out(high(f_cols[i]))
        photo("04_copy_done")

    pip.return_tip()
    photo("05_end")
    protocol.comment("RUN COMPLETE")
