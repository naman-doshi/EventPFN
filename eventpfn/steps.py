"""The time steps v9 worlds are built on. Everything is keyed by step name; v9 never branches on `step < 1`."""
from eventpfn import _helpers as _d
from eventpfn.manifest import load as _load

STEPS = {"1m": 1/1440, "5m": 5/1440, "15m": 15/1440, "30m": 30/1440, "1h": 1/24, "1d": 1.0}
_SUBHOURLY = ("1m", "5m", "15m", "30m")


def _check(step):
    if step not in STEPS:
        raise KeyError(f"unknown step {step!r}")


def _rows_per_day(step):
    return int(round(1 / STEPS[step]))


def periods(step):
    """(P1, P2, (ph1, ph2)): sub-daily rows per day, rows per week, phase periods in days (1, 7);
    daily 7 / 364 rows, (7, 365.25) days."""
    _check(step)
    if step == "1d":
        return _d.periods(1.0)
    rpd = _rows_per_day(step)
    return (rpd, 7 * rpd, (1.0, 7.0))


def stage_rows(step, stage, m=None):
    """(nmin, nmax) series length in rows, from the manifest m (default prior9.json): hourly and daily from
    params.stage_rows (v8's STAGE_N), sub-hourly from params.subhourly_rows (2,000 to 60,000) on every stage;
    "vlong" is hourly only, from the hourly long minimum up to long_hourly_max_rows."""
    _check(step)
    p = (m or _load())["params"]
    sr = p["stage_rows"]
    if stage == "vlong":
        if step != "1h":
            raise ValueError("vlong is an hourly stage")
        return (int(sr["hourly"]["long"][0]), int(p["long_hourly_max_rows"]))
    if stage not in sr["hourly"]:
        raise KeyError(f"unknown stage {stage!r}")
    if step in _SUBHOURLY:
        lo, hi = p["subhourly_rows"]
        return (int(lo), int(hi))
    lo, hi = sr["hourly" if step == "1h" else "daily"][stage]
    return (int(lo), int(hi))


def tiers(step):
    """(mid, far): rows per coarse token. Sub-hourly: rows per hour, rows per day; hourly 6, 24; daily 7, 28."""
    _check(step)
    if step == "1d":
        return (7, 28)
    if step == "1h":
        return (6, 24)
    rpd = _rows_per_day(step)
    return (rpd // 24, rpd)


def row_in_hour(minute, step):
    """Row index within its hour of an event stamped at `minute` (0-59) of the hour."""
    _check(step)
    if step == "1d":
        raise ValueError("a daily step has no rows within an hour")
    return 0 if step == "1h" else int(minute) // (1440 // _rows_per_day(step))
