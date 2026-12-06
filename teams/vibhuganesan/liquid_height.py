"""Convert trusted host height readings using a measured, bounded volume curve.

This is a measurement adapter, not an Opentrons connection. No nominal geometry,
empty-reading fallback or dye-color estimate is substituted for calibration.
"""
import bisect
import math

SOURCES = {"water_2": "D2:A2", "water_3": "D2:A3", "dye": "D2:A1"}
LABWARE = "nest_12_reservoir_15ml"


def nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Expected finite nonnegative measurement")
    return value


def to_source_reading(event):
    """Return (source_reading event or None, explanation). Bounds are conservative."""
    source = event.get("source")
    curve = event.get("calibration", {})
    if (event.get("status") != "ok" or event.get("calibrated") is not True
            or not event.get("sensor") or not event.get("measurement_id") or "observed_at_s" not in event):
        return None, "No successful calibrated liquid-height reading; an empty/no-surface error is not a volume measurement."
    if source not in SOURCES or event.get("target") != SOURCES[source]:
        return None, "Height reading source/target mismatch."
    if (not curve.get("id") or curve.get("validated") is not True or curve.get("target") != event["target"]
            or curve.get("labware") != LABWARE or event.get("labware") != LABWARE
            or curve.get("sensor") != event["sensor"]):
        return None, "Height-to-volume calibration must match target, labware and sensor."
    if not event.get("channels") or any(c not in ("A", "B", "C", "D", "E", "F", "G", "H") for c in event["channels"]):
        return None, "Reading must declare its measured channels; this never certifies all eight tips."
    try:
        h, hu = [nonnegative(event[k]) for k in ("height_mm", "height_uncertainty_mm")]
        vu, dead = [nonnegative(curve[k]) for k in ("volume_uncertainty_ul", "dead_volume_ul")]
        pairs = [(nonnegative(p[0]), nonnegative(p[1])) for p in curve["points_mm_ul"]]
        if len(pairs) < 2 or any(b[0] <= a[0] or b[1] <= a[1] for a, b in zip(pairs, pairs[1:])):
            raise ValueError("Calibration points must increase strictly in height and volume")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return None, f"Invalid or incomplete calibration/measurement: {exc}"
    if h-hu < pairs[0][0] or h+hu > pairs[-1][0]:
        return None, "Height uncertainty extends beyond calibration range; extrapolation disabled."
    heights = [p[0] for p in pairs]
    def volume(height):
        i = min(max(bisect.bisect_right(heights, height)-1, 0), len(pairs)-2)
        (x0,y0), (x1,y1) = pairs[i:i+2]
        return y0 + (height-x0)*(y1-y0)/(x1-x0)
    lower, upper = max(0, volume(h-hu)-vu), volume(h+hu)+vu
    return {**{k: event[k] for k in ("t_s", "observed_at_s", "source", "sensor")}, "type": "source_reading", "calibrated": True,
            "volume_ul": (lower+upper)/2, "uncertainty_ul": (upper-lower)/2,
            "dead_volume_ul": dead, "calibration_id": curve["id"], "measurement_id": event["measurement_id"],
            "height_evidence": {k: event[k] for k in ("height_mm", "height_uncertainty_mm", "target", "channels")}}, None
