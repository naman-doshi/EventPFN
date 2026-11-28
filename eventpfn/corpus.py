"""Minimal reader for the optional real-series pretraining corpus, precomputed base bank, and public holidays.

To train with the 45% real-series worlds (Section 4 / Appendix B), set:
  EVENTPFN_CORPUS=/path/to/corpus_v3.npz
  EVENTPFN_BANK=/path/to/bank_v3.npy
Without them, synthetic-only pretraining works out of the box with zero external data files.
"""
import datetime as _dt
import math
import os
from pathlib import Path

import numpy as np

try:
    import holidays as _hol
except ImportError:
    _hol = None

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "pretrain"
V3 = os.environ.get("EVENTPFN_CORPUS") or os.environ.get("EVENTPFN8_CORPUS") or str(DIR / "corpus_v3.npz")
BANK = os.environ.get("EVENTPFN_BANK") or os.environ.get("EVENTPFN9_BANK") or str(DIR / "bank_v3.npy")

STEPS = {"1m": 1 / 1440, "5m": 5 / 1440, "15m": 15 / 1440, "30m": 30 / 1440, "1h": 1 / 24, "1d": 1.0}
STEP_MIN = {k: int(round(v * 1440)) for k, v in STEPS.items()}
FORECASTERS = ("qlgbm", "ets", "theta", "snaive")
EPOCH = _dt.date(2019, 12, 30)
EPOCH_NS = np.datetime64("2019-12-30", "ns").astype(np.int64)
DAY_NS = 86_400 * 10**9

_CACHE = {}
_BANK_CACHE = {}

COUNTRY = {
    "traffic_hourly": "US", "electricity_hourly": "PT", "pedestrian_counts": "AU", "kdd_cup_2018": None,
    "oikolab_weather": "AU", "london_smart_meters": "GB", "weather": "AU", "kaggle_web_traffic": None,
    "nn5_daily": "GB", "saugeenday": "CA", "sunspot": None, "us_births": "US", "temperature_rain": "AU",
    "covid_deaths": None, "ch_wind_farms_hourly": "AU", "ch_wind_farms_daily": "AU", "ch_exchange_rate": None,
    "lo_bdg2_bear": "US", "lo_bdg2_fox": "US", "lo_bdg2_panther": "US", "lo_bdg2_rat": "US", "lo_bull": "US",
    "lo_cockatoo": "US", "lo_hog": "US", "lo_beijing_air_quality": "CN", "lo_china_air_quality": "CN",
    "lo_restaurant": "JP", "lo_favorita_transactions": "EC", "lo_favorita_sales": "EC", "lo_ideal": "GB",
    "lo_sceaux": "FR", "lo_smart": "US", "lo_spain": "ES", "lo_elf": "PA", "lo_subseasonal": "US", "ch_m5": "US",
    "ch_mexico_city_bikes": "MX", "ch_solar_1h": "US", "ch_ushcn_daily": "US", "ch_wiki_daily_100k": None,
    "ch_weatherbench_daily": None, "lo_pems03": "US", "lo_pems04": "US", "lo_pems07": "US", "lo_pems08": "US",
    "lo_pems_bay": "US", "lo_los_loop": "US", "lo_loop_seattle": "US", "lo_alibaba_cluster_trace_2018": None,
    "lo_azure_vm_traces_2017": None, "lo_borg_cluster_data_2011": None, "lo_kdd2022": "CN", "lo_q_traffic": "CN",
    "lo_residential_load_power": None, "lo_residential_pv_power": None, "lo_wind_farms_minutely": "AU",
    "lo_solar_power": "AU", "lo_wind_power": "AU", "ch_electricity_15min": "PT", "ch_solar_5min": "US",
    "lo_beijing_subway_30min": "CN", "lo_hzmetro": "CN", "lo_shmetro": "CN", "lo_sz_taxi": "CN",
    "native_london_smart_meters": "GB", "native_lo_ideal": "GB", "native_lo_sceaux": "FR", "native_lo_smart": "US",
    "cta_daily_system": "US", "cta_daily_l_stations": "US", "bart_hourly": "US",
    "opsd_load_15min": None, "opsd_load_30min": None, "opsd_load_1h": None,
    "histdata_rv_1m": None, "histdata_rv_5m": None, "histdata_rv_15m": None,
    "histdata_rv_30m": None, "histdata_rv_1h": None, "histdata_rv_1d": None,
}


def corpus_available(path=None):
    return os.path.exists(path or V3)


def values_mmap(path):
    npy = path[:-4] + ".values.npy"
    if not os.path.exists(npy):
        with np.load(path) as z:
            v = z["values"]
        tmp = f"{npy}.{os.getpid()}.tmp"
        try:
            with open(tmp, "wb") as f:
                np.save(f, v)
            os.replace(tmp, npy)
        except OSError:
            if os.path.exists(tmp):
                os.remove(tmp)
            return v
        del v
    return np.load(npy, mmap_mode="r")


def load(path=None):
    path = os.path.abspath(path or V3)
    if path not in _CACHE:
        with np.load(path) as z:
            c = {k: z[k] for k in z.files if k != "values"}
        c["values"] = values_mmap(path)
        if "step_min" not in c:
            c["step_min"] = c["step_h"].astype(np.int32) * 60
        by_step = {k: [] for k in STEPS}
        name_of = {m: k for k, m in STEP_MIN.items()}
        for d in range(len(c["names"])):
            idx = np.flatnonzero(c["dataset"] == d)
            if len(idx):
                sm = int(c["step_min"][idx[0]])
                if sm in name_of:
                    by_step[name_of[sm]].append((d, idx))
        c["by_step"] = by_step
        c["pw_step"] = {}
        for k, g in by_step.items():
            w = np.sqrt(np.array([len(i) for _, i in g], float))
            c["pw_step"][k] = w / w.sum() if len(w) else w
        _CACHE[path] = c
    return _CACHE[path]


def aux(i: int, name: str, path=None):
    c = load(path or V3)
    ser = c.get(f"{name}_series")
    if ser is None or not len(ser):
        return None
    q = int(np.searchsorted(ser, i))
    if q == len(ser) or ser[q] != i:
        return None
    o = c[f"{name}_off"]
    return c[f"{name}_values"][o[q]:o[q + 1]]


def sample(rng, step: str, nmin: int, nmax: int, path=None):
    if step not in STEPS:
        raise KeyError(f"unknown step {step!r}")
    c = load(path or V3)
    groups = c["by_step"][step]
    if not groups:
        raise ValueError(f"no corpus series at step {step}")
    d, idx = groups[rng.choice(len(groups), p=c["pw_step"][step])]
    i = int(idx[rng.integers(len(idx))])
    a, b = int(c["offsets"][i]), int(c["offsets"][i + 1])
    L = b - a
    n = int(math.exp(rng.uniform(math.log(nmin), math.log(nmax))))
    n = max(1, min(n, L))
    s = int(rng.integers(L - n + 1))
    dt = STEPS[step]
    st = int(c["start_ns"][i])
    if st != -1:
        t0 = (st - EPOCH_NS) / DAY_NS + s * dt
        if step == "1d":
            t0 = math.floor(t0)
    else:
        t0 = rng.uniform(0, 4 * 365.25)
        if step == "1d":
            t0 = math.floor(t0)
    out = dict(
        y=c["values"][a + s:a + s + n].astype(float),
        tday=t0 + np.arange(n) * dt,
        step=dt, step_name=step, series=i, row=s, n=n,
        dataset=str(c["names"][d]),
        kind=str(c["dataset_kind"][d]) if "dataset_kind" in c else "level",
        country=str(c["country"][i]) if "country" in c else "",
        key=str(c["key"][i]) if "key" in c else "",
        utc_offset_min=int(c["utc_offset_min"][i]) if "utc_offset_min" in c else 0,
    )
    for nm in ("opfc", "temp"):
        full = aux(i, nm, path or V3)
        out[nm] = None if full is None else full[s:s + n].astype(float)
    return out


def siblings(i: int, row: int, n: int, path=None):
    c = load(path or V3)
    st = int(c["start_ns"][i])
    if st == -1:
        return []
    d = c["dataset"][i]
    step_ns = int(c["step_min"][i]) * 60 * 10**9
    off = c["utc_offset_min"].astype(np.int64) * 60 * 10**9 if "utc_offset_min" in c else np.zeros(len(c["start_ns"]), np.int64)
    t0 = st - int(off[i]) + row * step_ns
    js = np.flatnonzero(c["dataset"] == d)
    js = js[js != i]
    has = c["start_ns"][js] != -1
    sj = c["start_ns"][js] - off[js]
    lj = np.diff(c["offsets"])[js]
    rj = (t0 - sj) // step_ns
    ok = has & ((t0 - sj) % step_ns == 0) & (rj >= 0) & (rj + n <= lj)
    return [(int(j), int(r)) for j, r in zip(js[ok], rj[ok])]


def forecast(i, a, b, which="qlgbm", path=None, corpus=None):
    """(b - a, 3) float64: 5 / 50 / 95% bank forecasts of `which` for rows a..b-1 of corpus series i."""
    k = FORECASTERS.index(which)
    p = str(path or os.environ.get("EVENTPFN_BANK") or os.environ.get("EVENTPFN9_BANK") or BANK)
    if p not in _BANK_CACHE:
        _BANK_CACHE[p] = np.load(p, mmap_mode="r")
    c = load(corpus or V3)
    o = int(c["offsets"][i])
    L = int(c["offsets"][i + 1]) - o
    if not 0 <= a <= b <= L:
        raise IndexError(f"rows {a}..{b} outside series {i} (length {L})")
    return np.asarray(_BANK_CACHE[p][o + a:o + b, 3 * k:3 * k + 3], float)


def supported(code):
    if not code or _hol is None:
        return False
    try:
        _hol.country_holidays(code, years=2000)
    except (NotImplementedError, KeyError, AttributeError):
        return False
    return True


def country_of(dataset, series_country=""):
    for c in (series_country, COUNTRY.get(str(dataset))):
        if c and supported(str(c)):
            return str(c)
    return None


def statements(country, tday, step):
    tday = np.asarray(tday, float)
    empty = {
        "name": np.zeros(0, object), "kind": np.zeros(0, np.int64),
        "a0": np.zeros(0, np.int64), "a1": np.zeros(0, np.int64),
        "date": np.zeros(0, np.int64), "names": [],
    }
    if not len(tday) or not supported(country):
        return empty
    d0, d1 = int(math.floor(tday[0])), int(math.floor(tday[-1]))
    y0, y1 = (EPOCH + _dt.timedelta(days=d0)).year, (EPOCH + _dt.timedelta(days=d1)).year
    cal = _hol.country_holidays(country, years=range(y0, y1 + 1))
    rows = []
    for date in sorted(cal):
        d = (date - EPOCH).days
        if d < d0 or d > d1:
            continue
        a0 = int(np.searchsorted(tday, d - 1e-9, "left"))
        a1 = int(np.searchsorted(tday, d + 1 - 1e-9, "left"))
        if a1 <= a0:
            continue
        for nm in cal.get_list(date):
            rows.append((d, str(nm), a0, a1))
    if not rows:
        return empty
    names = sorted({r[1] for r in rows})
    idx = {n: i for i, n in enumerate(names)}
    return {
        "name": np.array([r[1] for r in rows], object),
        "kind": np.array([idx[r[1]] for r in rows], np.int64),
        "a0": np.array([r[2] for r in rows], np.int64),
        "a1": np.array([r[3] for r in rows], np.int64),
        "date": np.array([r[0] for r in rows], np.int64),
        "names": names,
    }
