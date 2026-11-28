"""Real-series worlds (spec 3.8, Task 21): a window of a corpus-v3 series with real or synthetic observers, as a claims.

Public interface (Task 14's world.sample routes real worlds here; world.build calls build):

  sample(rng, m, stage="mix", step=None, rows=None, events=None, bank=None, variant=None) -> (lat, recipe)
  build(lat, recipe, upto=None) -> ClaimSet          derived sources added (derived.add, once, at the end)
  text_claims(S, src_of_stream, qty=0) -> Claims   a text statement table (text.py's form) as claim set claims
  watch_claims(W, src_of_stream, qty=0) -> Claims  watch declarations as claims
  CORPUS, BANK                                     paths (None: real_corpus.V3, base_bank's default / EVENTPFN9_BANK)

The keyword overrides of `sample` exist for tests and cell draws; left at None every choice comes from the manifest.

What a real world holds (lat, fixed at sampling): the window (y, tday, step, the corpus series and first row, the
dataset, its kind and the country used for holidays), the operator forecast and temperature windows where the
series has them, the other keys (other series of the same dataset on the same instants, real_corpus.siblings), the
bank forecasts of the bank bases it shows (base_bank.forecast, read once here), the event recipe (`events`, from
shares.real_events) and what it needs: the holiday table; the foresight issuer's path and its alerts; the injected
effects and their statements; or the D, E, F streams (made at build time from the observed series).

Recipe: the bases, in order. A world draws base 1's class (shares.base1_class; "absent" leaves it without bases) and
the number of bases (shares.base_count). Each base is one of:
  bank    a bank forecaster (qlgbm, ets, theta, snaive: one-step, issued at its row, its own 5-95% band), only in
          bank worlds (params.real_bank of real worlds overall, never where effects are injected: the probability in
          a world is real_bank / ((1 - injected share) (1 - absent share) P(base_count > reserved)), reserved = its
          slots taken before the bank, a foresight world's learner and the operator forecast); at most
          params.bank.base_count_cap (4) per world, chosen without replacement (19 Nov pre-flight).
  opfc    the dataset's operator day-ahead forecast where the series has one, always shown then (it fills one slot of
          the count), issued once a day at params.real.opfc_issue_hour for the next day (lead class BLOCK).
  learner a learner class of 3.4 fitted walk-forward on the window (learners.walk_forward; classes linear and
          piecewise learner and the smoothing family, shares.base1_class renormalised over them; the informed and
          oracle classes need a latent world and do not exist on real series): 1-3 lead classes (params.lead_classes,
          shares.lead_set), refit schedule and window (learners.draw_schedule), calendar (shares.base_info_calendar),
          stale lags (params.lag_stale), regime (shares.base_regime_learner, or base_regime_other for the smoothing
          family), late start and outages (params.bases), band (shares.band), and knowledge of each event kind.
A bank world shows min(count - other slots, 4) bank bases; the rest of the count is the operator forecast and
learners. In foresight worlds base 1 is a linear or piecewise learner with lead class 1 among its leads (the
walk-forward learner whose residual the news variant is built on).

Text (shares.real_events): none; holidays (holiday_calendars, the dataset's country, daily series and sub-daily
windows of at least params.holiday_min_window_days days only; each named holiday its own kind,
params.holiday_similarity between the contents of one country's holidays, announced U(release_announce_days) ahead, so
a holiday after the window's end is stated when announced by row N; the source declares it watches each calendar year
from that year's announcement; learners get a flag per known holiday by shares.know_AC, the bank never); foresight
alerts (text.py's archetype B machinery on a synthetic issuer's path: no effect is added); reports, chatter and
unrelated kinds (text.reactive on the observed series); injected effects (text.py's A and C kinds realised on the real
series as v8 injected them: location effects in units of the series' robust one-step scale, plus their scale effects
on the one-step change).

Foresight (shares.foresight_variant). The issuer is archetype B's, with B's laws for its shape, so real and
synthetic alerts look alike: its kinds are those text.draw_streams draws for a synthetic world with text (the other
archetypes' kinds dropped, redrawn until there is a B kind), with B's kind count, tiers, sub-regions, bridge, lead,
thresholds and noise; it states no direction (as B). Each kind watches the path or its negation (B's choice of one of
two drivers), so both sides are alerted. Every standardisation is causal: row r is standardised by the mean and sd of
the path's own values at rows up to r - lead (at least params.real.std_min_rows of them), so nothing past the
issuer's horizon reaches a statement. Level: the path is a forecast of the level built from rows before the issue,
the walk-forward ridge learner's at the issuer's longest lead (params.real.p_level_learner) or the same-phase mean at
that lead, so it is redundant by construction. Where the series has a real temperature, the path is a forecast of the
temperature with an error that grows with the lead (_temp_driver: unseen white-noise parts through an AR(1) whose
half-life is the issuer's longest lead, error variance c^2 (1 - phi^(2a)) at age a with c ~ U(v9_text.alert_err_sd),
less the parts the issuer sees). News: s = rho z + sqrt(1 - rho^2) xi, z base 1's walk-forward residual at the target
row (without the knowledge columns), standardised causally, rho ~ U(params.foresight_news_corr), xi a unit AR(1) with
the issuer's longest lead as its half-life; s is missing where z is. The issuer declares watching only rows where it
has a path; when a path covers fewer than params.real.foresight_min_signal_share of the rows it is redrawn
(params.real.foresight_redraws times at most): a learner's schedule (for news, base 1's), the same-phase mean's period
and count, and a temperature path gives way to the level variant without it. The effective correlation of what each
issuer acts on with the walk-forward learner's residual is in meta (rho_eff; 0 where a level world has no learner).
Base knowledge of the signal: shares.know_B per learner (same parts: the issuer's signal at the base's own issue age,
the same parts seen for temperature; fewer or older: the signal plus an independent N(0, 1), or a temperature forecast
from no parts), and none for a base whose lead is past the issuer's horizon.

Causality. build(lat, recipe, upto=t) keeps the N rows, sets the truth of rows from floor(t) on missing (the target's
and the other keys'), recomputes every learner, band, flag and reactive statement from that, and keeps the claims
issued at or before t; bank and operator forecasts, holidays, foresight paths and injected effects are fixed in lat
and filtered by issue time. Claims issued at or before t are then the same as in build(lat, recipe) (tested).
"""
import copy
import datetime as _dt
import math

import numpy as np

from eventpfn import corpus as BB
from eventpfn import corpus as HC
from eventpfn import bands as BD
from eventpfn import bases as BS
from eventpfn import derived as DV
from eventpfn import held as H
from eventpfn import learners as LR
from eventpfn import claims as LG
from eventpfn import panel as PN
from eventpfn import parts as P
from eventpfn import text as TX
from eventpfn.manifest import choice
from eventpfn.steps import STEPS, periods, stage_rows

RCP = BB  # self-contained real-series corpus reader
CORPUS = None  # corpus-v3 path; None = real_corpus.V3
BANK = None  # bank path; None = EVENTPFN9_BANK or base_bank.BANK
BANK_NAMES = BB.FORECASTERS  # ("qlgbm", "ets", "theta", "snaive")
LEARNER_CLASSES = ("linear_learner", "piecewise_learner", "smoothing_naive")
EVENT_ARCHS = {"foresight_alerts": ("B",), "reports_chatter_unrelated": ("D", "E", "F"), "injected": ("A", "C")}
BAND_Z = 2 * 1.6448536269514722  # a 5-95% band's width in sd
_I8 = np.int64


def _corpus():
    return CORPUS or RCP.V3


def _logu(g, lo, hi):
    return float(math.exp(g.uniform(math.log(lo), math.log(hi))))


def _choice_in(g, table, allowed):
    """A label of `table` restricted to `allowed` (weights renormalised; a zero weight is never drawn)."""
    labels = [k for k in table if k in allowed and table[k] > 0]
    if not labels:
        raise ValueError(f"no allowed label among {list(table)}")
    w = np.array([table[k] for k in labels], float)
    return labels[int(g.choice(len(labels), p=w / w.sum()))]


def _rscale(x):
    """1.4826 MAD of the finite values (v8's robust scale), 0 if none."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _ffill(y):
    return LR._ffill(np.asarray(y, float))


# ================================================================ sampling

def _count(g, m):
    lab = choice(g, m, "base_count")
    if "-" in lab:
        lo, hi = (int(v) for v in lab.split("-"))
        return int(g.integers(lo, hi + 1))
    return int(lab)


def _p_count_above(m, r):
    """P(base_count > r) under shares.base_count ("5-6" uniform over its range)."""
    tot = 0.0
    for lab, w in m["shares"]["base_count"].items():
        lo, hi = (int(v) for v in lab.split("-")) if "-" in lab else (int(lab), int(lab))
        tot += w * sum(v > r for v in range(lo, hi + 1)) / (hi - lo + 1)
    return tot


def _window(seed, m, step, stage, rows):
    gw = P.stream(seed, "real:window:len")
    if rows is not None:
        nmin, nmax = (int(rows), int(rows)) if np.ndim(rows) == 0 else (int(rows[0]), int(rows[1]))
    else:
        st = stage
        if stage == "mix":
            st = "long" if gw.random() < m["params"]["v8_series"]["stage_mix_long"] else "short"
            if step == "1h" and choice(P.stream(seed, "real:long"), m, "long_world") == "long":
                st = "vlong"
        nmin, nmax = stage_rows(step, st, m)
    return RCP.sample(P.stream(seed, "real:window"), step, nmin, nmax, path=_corpus())


def _causal_std(f, lead, nmin):
    """(f[r] - mean) / sd over the finite f[j], j <= r - lead (forecasts of rows already past when f[r] is issued);
    nan with fewer than nmin."""
    f = np.asarray(f, float)
    n = len(f)
    ok = np.isfinite(f)
    c1 = np.r_[0.0, np.cumsum(np.where(ok, f, 0.0))]
    c2 = np.r_[0.0, np.cumsum(np.where(ok, f * f, 0.0))]
    cn = np.r_[0, np.cumsum(ok)]
    u = np.clip(np.arange(n) - int(lead) + 1, 0, n)  # rows j < u
    k = cn[u]
    with np.errstate(all="ignore"):
        mu = c1[u] / k
        sd = np.sqrt(np.maximum(c2[u] / k - mu * mu, 0.0))
        z = (f - mu) / sd
    return np.where((k >= nmin) & (sd > 0) & np.isfinite(z), z, np.nan)


def _text_manifest(m, archs):
    m2 = copy.deepcopy(m)
    m2["shares"]["archetype_mean"] = {a: (v if a in archs else 0.0) for a, v in m["shares"]["archetype_mean"].items()}
    tot = sum(m2["shares"]["archetype_mean"].values())
    m2["shares"]["archetype_mean"] = {a: v / tot for a, v in m2["shares"]["archetype_mean"].items()}
    m2["shares"]["text_present"] = {k: (1.0 if k == "text" else 0.0) for k in m["shares"]["text_present"]}
    return m2


def _text_lat(lat, n, drivers=()):
    dt = STEPS[lat["step"]]
    return {"step": lat["step"], "tday": lat["tday"][0] + np.arange(n) * dt, "BURN": 0, "N": n, "sig": 1.0,
            "drivers": list(drivers), "comp": {}, "calendar_dates": []}


def _fake_driver(path):
    """A driver component whose held forecast at every age is `path` (held.driver_forecast: d, no unseen parts)."""
    n = len(path)
    return {"kind": "driver", "values": path, "d": path, "parts": np.zeros((0, n)), "pvar": np.zeros(0), "subs": [],
            "names": []}


def _alert_rows(k, step):
    return max(1, int(round(k["lead_hours"] * 60 / (STEPS[step] * 1440))))


def _holidays(seed, m, lat):
    """The holiday statement table (issued, a0, a1, kind, thread, content, names) of a holiday world, and its watch
    declarations (one per calendar year, issued when that year's first row is announced). A holiday after the
    window's end is stated when it was announced by row N."""
    T = m["params"]["v9_text"]
    N, dt = lat["N"], STEPS[lat["step"]]
    g = P.stream(seed, "real:holidays")
    ann = float(g.uniform(*T["release_announce_days"]))
    rows_ann = ann / dt
    ext = int(math.ceil(rows_ann)) + 1
    tday = np.r_[lat["tday"], lat["tday"][-1] + np.arange(1, ext + 1) * dt]  # the window's own stamps, extended
    tab = HC.statements(lat["country"], tday, lat["step"])
    keep = tab["a0"] - rows_ann <= N
    tab = {f: (v[keep] if isinstance(v, np.ndarray) else v) for f, v in tab.items()}
    names = sorted(set(tab["name"].tolist()))
    tab["kind"] = np.array([names.index(x) for x in tab["name"]], np.int64)
    sd_obs = float(g.uniform(*T["content_obs_sd"]))
    s = float(m["params"]["holiday_similarity"])
    u = g.normal(0, 1, LG.NCONTENT)
    u /= np.linalg.norm(u)
    K = len(names)
    V = g.normal(0, 1, (max(K, 1), LG.NCONTENT))
    V -= (V @ u)[:, None] * u[None]  # orthogonal to the country direction
    Q, _ = np.linalg.qr(V[:min(K, LG.NCONTENT - 1)].T) if K else (np.zeros((LG.NCONTENT, 0)), None)
    cen = np.zeros((K, LG.NCONTENT))
    for j in range(K):  # mutually orthogonal up to 15 names, so the cosine between two holidays is s exactly
        v = Q[:, j] if j < Q.shape[1] else V[j] / np.linalg.norm(V[j])
        cen[j] = math.sqrt(s) * u + math.sqrt(1 - s) * v
    n = len(tab["a0"])
    occ = np.zeros(n, _I8)
    for j in range(K):
        w = np.flatnonzero(tab["kind"] == j)
        occ[w] = np.arange(len(w))
    content = (cen[tab["kind"]] + g.normal(0, sd_obs, (n, LG.NCONTENT))).astype(np.float32) if n else \
        np.zeros((0, LG.NCONTENT), np.float32)
    days, inv = np.unique(np.floor(tday).astype(np.int64), return_inverse=True)
    year = np.array([_dt.date.fromordinal(HC.EPOCH.toordinal() + int(d)).year for d in days], np.int64)[inv.ravel()]
    edges = np.r_[0, np.flatnonzero(np.diff(year)) + 1, len(year)]
    wa0, wa1 = edges[:-1], edges[1:]
    wis = wa0 - rows_ann
    wk = wis <= N
    return {"issued": tab["a0"] - rows_ann, "a0": tab["a0"], "a1": tab["a1"], "kind": tab["kind"],
            "thread": tab["kind"] * 1_000_000 + occ, "content": content, "names": names, "name": tab["name"],
            "watch": {"issued": wis[wk].astype(float), "a0": wa0[wk].astype(_I8), "a1": wa1[wk].astype(_I8)}}


def _plat(lat, drivers=None):
    """The latent fields bases.make and bands.make read, for a real window (no burn-in, an additive identity
    observation, no latent x): step, tday, BURN 0, N, N0 (= N), P1, P2, family "regular", obs_params, and the
    foresight issuer's drivers when the world has them (comp, drivers, issuer). Informed and oracle classes, which
    need the latent, are never drawn on real series."""
    P1, P2, _ = periods(lat["step"])
    N = int(lat["N"])
    out = {"step": lat["step"], "tday": np.asarray(lat["tday"], float), "BURN": 0, "N": N, "N0": N, "P1": int(P1),
           "P2": int(P2), "family": "regular", "vol_m": None, "obs_params": {"kind": "add", "scale": 1.0},
           "comp": {}, "drivers": []}
    tl = (lat.get("text") or {}).get("lat")
    if tl is not None and "sig" in tl:  # the effects' scale (injected worlds): bases.known_effect's sig
        out["sig"] = tl["sig"]
    if drivers:
        out["comp"] = dict(drivers)
        law = {"mu": 0.0, "daily": [], "annual": []}
        out["drivers"] = [{"name": nm, "law": law} for nm in drivers]
    return out


def _signal_drivers(lat):
    """The news or temperature issuer's two drivers (the path and its negation, over the window's N rows), or None:
    the knowledge a base can have of the signal goes through them (bases' info["drivers"])."""
    fs = lat.get("foresight")
    if not fs or fs.get("sig_seed") is None:
        return None
    N = int(lat["N"])
    d = _signal_driver(np.asarray(fs["path"], float)[:N], fs["phi"], fs["sig_seed"], fs["sig_err"],
                       n_total=len(fs["path"]))
    return {"foresight": d, "foresight_low": _negate(d)}


def _base_world(m, plat, kinds):
    """bases' world dict for a real window, as bases.draw_recipe makes it."""
    W = BS._world(plat, kinds)
    Bp = m["params"]["bases"]
    W["scale_hl"] = float(Bp["scale_halflife_rows"])
    W["const"] = {k: Bp[k] for k in ("roll_short_rows", "first_fit_long_periods", "copy_input_wait_long_periods",
                                     "doy_min_days")}
    return W


def _with_lead_one(leads):
    """Lead classes with lead 1 among them (it replaces the first drawn when missing; the count is kept)."""
    if 1 in leads:
        return list(leads)
    fixed = [x for x in leads if x != "block"]
    rest = sorted(set([1] + fixed[1:]))
    return rest + (["block"] if "block" in leads else [])


def _learner_recipes(seed, m, W, n, cls1, need_one):
    """n recipes of the generator's own bases (bases._recipe for base 1, bases._further by shares.base_relation for
    the others), with classes the real series allows (no informed or oracle-naive: they need the latent). Returns
    the list (base 1 first)."""
    if n <= 0:
        return []
    lt = {k: v for k, v in m["shares"]["base1_class"].items() if k in LEARNER_CLASSES}
    allowed = {"linear_learner", "piecewise_learner"} if need_one else set(LEARNER_CLASSES)
    g = P.stream(seed, "real:learners")
    cl = cls1 if cls1 in allowed else _choice_in(g, lt, allowed)
    bseed = P.world_seed(g)
    r1 = BS._recipe(bseed, "b0", m, W, cls=cl)
    if need_one:
        r1["leads"] = _with_lead_one(r1["leads"])
    out = [r1]
    for j in range(1, n):
        name = f"b{j}"
        for attempt in range(100):
            sj = bseed if attempt == 0 else int(P.stream(bseed, f"real:{name}:retry{attempt}").integers(0, 2**62))
            rel = choice(P.stream(sj, f"base:{name}:rel"), m, "base_relation")
            r = BS._further(sj, name, m, r1, rel)
            if r["cls"] not in ("informed", "oracle_naive"):
                break
        else:
            raise NoRealClass(f"no real-series class for further base {name} in 100 draws (manifest base_relation "
                              "and base1_class leave only informed or oracle-naive classes)")
        out.append(r)
    return out


def _know(r, events):
    """What a learner entry knows, in the form world.labels reads: event kinds {id: label}, or {"foresight": the
    strongest know_B label of its driver knowledge}."""
    info = r.get("info") or {}
    if events == "foresight_alerts":
        labs = set((info.get("b_kinds") or {}).values())
        return {"foresight": "same_parts" if "same_parts" in labs else
                "fewer_or_older" if "fewer_or_older" in labs else "none"}
    return {int(k): v for k, v in (info.get("kinds") or {}).items()}


_BAND_LABEL = {"cond": "conditional", "trail": "trailing", "own": "own", "none": "none"}


class NoRealClass(RuntimeError):
    """A further base found no real-series class in 100 draws: sample draws the world again."""


def sample(rng, m, stage="mix", step=None, rows=None, events=None, bank=None, variant=None):
    """One real world: (lat, recipe). rng: a Generator (one draw gives the world seed) or an int seed. m: the
    manifest. stage: short / long / mix / vlong (as latent.sample). Overrides (tests and cells; None = drawn): step (a
    steps.STEPS name), rows ((nmin, nmax) or an int: the window length range, replacing the stage's), events (a
    shares.real_events label), bank (bool), variant (a shares.foresight_variant label). A world whose further base
    finds no real-series class (NoRealClass) is drawn again from a seed derived from the first."""
    seed = P.world_seed(rng)
    for attempt in range(50):
        sj = seed if attempt == 0 else int(P.stream(seed, f"real:resample{attempt}").integers(0, 2**62))
        try:
            return _sample(sj, m, stage, step, rows, events, bank, variant)
        except NoRealClass:
            continue
    raise NoRealClass("no real-series class in 50 world draws")


def _sample(seed, m, stage, step, rows, events, bank, variant):
    c = RCP.load(_corpus())
    if step is None:
        avail = {s for s in STEPS if c["by_step"].get(s)}
        step = _choice_in(P.stream(seed, "real:step"), m["shares"]["step"], avail)
    win = _window(seed, m, step, stage, rows)
    i, row, N = int(win["series"]), int(win["row"]), int(win["n"])
    has_time = int(c["start_ns"][i]) != -1
    country = HC.country_of(win["dataset"], win["country"]) if has_time else None
    dt = STEPS[step]
    lat = {"real": True, "seed": seed, "step": step, "N": N, "y": np.asarray(win["y"], float),
           "tday": np.asarray(win["tday"], float), "series": i, "row": row, "dataset": win["dataset"],
           "kind": win["kind"], "agg": "logmeanexp" if win["kind"] == "logvar" else "mean", "country": country,
           "has_time": has_time, "utc_offset_min": win["utc_offset_min"]}
    for nm in ("opfc", "temp"):
        v = win.get(nm)
        lat[nm] = None if v is None or not np.isfinite(v).any() else np.asarray(v, float)
    # ---- events
    p = m["params"]
    ok_hol = country is not None and (step == "1d" or N * dt >= p["holiday_min_window_days"])
    allowed = {"none", "foresight_alerts", "reports_chatter_unrelated", "injected"}
    allowed |= {"holidays"} if ok_hol else set()
    if events is None:
        events = _choice_in(P.stream(seed, "real:events"), m["shares"]["real_events"], allowed)
    elif events not in allowed:
        raise ValueError(f"events {events!r} not possible on this window (allowed: {sorted(allowed)})")
    lat["events"] = events
    # ---- other keys
    gk = P.stream(seed, "real:keys")
    sib = RCP.siblings(i, row, N, path=_corpus()) if has_time else []
    keys = []
    if sib and choice(gk, m, "panel") == "panel":
        K = min(len(sib), int(round(_logu(gk, *p["panel_keys"]))))
        for j in sorted(gk.choice(len(sib), K, replace=False).tolist()):
            sj, rj = sib[j]
            o = int(c["offsets"][sj])
            keys.append({"series": int(sj), "row": int(rj), "y": np.asarray(c["values"][o + rj:o + rj + N], float)})
    lat["keys"] = keys
    # ---- text first: a base's knowledge refers to the world's kinds (bases' world dict)
    gt = P.stream(seed, "real:text")
    kinds_w, drivers_w = _text(seed, m, lat, gt, events, variant)
    W = _base_world(m, _plat(lat, drivers_w), kinds_w)
    # ---- bases
    gb = P.stream(seed, "real:bases")
    cls1 = choice(gb, m, "base1_class")
    absent = cls1 == "absent"
    n_b = 0 if absent else _count(gb, m)
    # real_bank of real worlds overall: worlds with injected effects, worlds without bases and worlds whose count
    # leaves no slot past the reserved ones (a foresight world's learner, the operator forecast) have none
    reserved = int(events == "foresight_alerts") + int(lat["opfc"] is not None)
    p_bank = p["real_bank"] / max(1e-12, (1.0 - m["shares"]["real_events"].get("injected", 0.0))
                                  * (1.0 - m["shares"]["base1_class"].get("absent", 0.0)) * _p_count_above(m, reserved))
    bank_world = (not absent) and events != "injected" and gb.random() < min(1.0, p_bank)
    if bank is not None:
        if bank and events == "injected":
            raise ValueError("no bank base where effects are injected")
        bank_world = bool(bank) and not absent
    forced = events == "foresight_alerts" and n_b > 0
    has_opfc = lat["opfc"] is not None
    n_opfc = int(has_opfc and n_b - int(forced) > 0)
    n_bank = max(0, min(n_b - int(forced) - n_opfc, int(p["bank"]["base_count_cap"]))) if bank_world else 0
    recs = _learner_recipes(seed, m, W, n_b - n_bank - n_opfc, cls1, forced)
    if events == "holidays":  # on real data the effect of a holiday is unknown: "exact" knowledge is a flag
        for r in recs:
            if r.get("info", {}).get("kinds"):
                r["info"]["kinds"] = {k: ("flag" if v != "none" and r["cls"] in BS.LEARNERS else "none")
                                      for k, v in r["info"]["kinds"].items()}
    entries = []
    for r in recs:
        bk = BD.draw_kind(P.stream(seed, f"real:band:{r['name']}"), m, r["cls"])
        entries.append({"kind": "learner", "name": r["name"], "recipe": r, "cls": r["cls"], "leads": list(r["leads"]),
                        "bandkind": bk, "band": _BAND_LABEL[bk], "know": _know(r, events)})
    bases = entries[:1] if forced else []
    for k in gb.permutation(len(BANK_NAMES))[:n_bank].tolist():
        e = {"kind": "bank", "which": BANK_NAMES[k], "leads": [1]}
        BS._avail(P.stream(seed, f"real:avail:bank:{BANK_NAMES[k]}"), m, W, e)
        bases.append(e)
    if n_opfc:
        hr = float(p["real"]["opfc_issue_hour"])
        e = {"kind": "opfc", "name": "opfc", "cls": "opfc", "leads": ["block"], "block_hour": hr, "issue_hour": hr,
             "world": W, "info": {"calendar": True, "drivers": {}, "kinds": {}, "b_kinds": {}}}
        e["bandkind"] = BD.draw_kind(P.stream(seed, "real:band:opfc"), m, "opfc")
        e["band"] = _BAND_LABEL[e["bandkind"]]
        BS._avail(P.stream(seed, "real:avail:opfc"), m, W, e)
        bases.append(e)
    bases += entries[1:] if forced else entries
    lat["bank"] = {}
    for b in bases:
        if b["kind"] == "bank":
            lat["bank"][b["which"]] = BB.forecast(i, row, row + N, b["which"], path=BANK, corpus=_corpus())
    if events == "foresight_alerts":
        _foresight_finish(seed, m, lat, W, recs[0] if forced else None)
    recipe = {"bases": bases, "n_bases": n_b, "bank": bool(bank_world and n_bank > 0), "base1_class": cls1,
              "window": int(p["records"]["window_rows"]), "events": events, "world": W, "m": m,
              "pooled": _pooled(seed, m, lat, recs) if keys else None}
    return lat, recipe


def _pooled(seed, m, lat, recs):
    """The other keys' one learner across all keys, as a synthetic world's (world._pooled: base 1's schedule at its
    shortest fixed lead when base 1 is a learner, else a ridge on a drawn schedule at lead 1)."""
    from eventpfn import world as WD
    return WD._pooled(seed, m, _plat(lat), recs[:1])


def _text(seed, m, lat, gt, events, variant):
    """The world's text, drawn before the bases. Returns (kinds for bases' world dict, foresight drivers or None)."""
    N, step = lat["N"], lat["step"]
    if events == "holidays":
        lat["holidays"] = _holidays(seed, m, lat)
        return [{"id": int(j), "arch": "A"} for j in range(len(lat["holidays"]["names"]))], None
    if events == "reports_chatter_unrelated":
        tl = _text_lat(lat, N)
        lat["text"] = {"streams": TX.draw_streams(gt, _text_manifest(m, EVENT_ARCHS[events]), tl), "lat": tl,
                       "realised": None, "watch": None}
        return [], None
    if events == "injected":
        m2 = _text_manifest(m, EVENT_ARCHS[events])
        tl = _text_lat(lat, N)
        y = lat["y"]
        s_in = max(_rscale(np.diff(_ffill(y))) / math.sqrt(2), 1e-12)  # v8's real_world: the innovation scale
        tl["sig"] = s_in
        streams = TX.draw_streams(gt, m2, tl)
        res = TX.realise(None, tl, streams)
        e = res["effects"]
        prev = np.r_[np.nan, _ffill(y)[:-1]]
        lsc = np.asarray(e["LSC"][:N], float)
        scale = np.where(np.isfinite(y - prev), (np.exp(lsc) - 1.0) * (y - prev), 0.0)
        lat["y_add"] = np.asarray(e["latent"][:N], float) + scale
        # effects in the series' units (the observation is the identity): exact knowledge adds them (bases.shift_obs)
        # occ: exact bases know an effect as known at the issue (bases.known_effect), as world.build passes it
        lat["effects"] = {"latent": np.asarray(e["latent"][:N], float),
                          "by_kind": {int(j): np.asarray(v[:N], float) for j, v in e["by_kind"].items()},
                          "occ": e["occ"]}
        lat["text"] = {"streams": streams, "lat": tl, "realised": {"statements": res["statements"],
                                                                   "effects": {"occ": e["occ"]}}, "watch": None}
        return streams, None
    if events == "foresight_alerts":
        return _foresight_setup(seed, m, lat, gt, variant)
    return [], None


# ================================================================ foresight alerts

def _b_streams(seed, m, tl, gt):
    """Archetype B's kinds of a text world drawn exactly as a synthetic world draws its streams (text.draw_streams on
    the manifest's archetype shares, text present), the other archetypes' kinds dropped; redrawn (named streams) until
    there is at least one B kind. So a real issuer's kind count, regions, bridge, tiers and every other constant follow
    the synthetic law conditional on the world having B (Task 21 fix round 2: one rule for the issuer's shape)."""
    m2 = copy.deepcopy(m)
    m2["shares"]["text_present"] = {k: (1.0 if k == "text" else 0.0) for k in m["shares"]["text_present"]}
    for attempt in range(1000):
        streams = TX.draw_streams(gt if attempt == 0 else P.stream(seed, f"real:foresight:streams{attempt}"), m2, tl)
        out = []
        for st in streams:
            st["kinds"] = [k for k in st["kinds"] if k["arch"] == "B" and not k.get("calendar")]
            if st["kinds"]:
                out.append(st)
        if out:
            return out
    raise RuntimeError("no B kind in 1,000 draws")


def _ref_forecast(ref, y, tday, step):
    """The reference learner's forecasts over the window's rows (nan where none): bases.make on the real window."""
    N = len(y)
    out = np.full(N, np.nan)
    plat = _plat({"step": step, "tday": tday, "N": N})
    for lcl, iss, rows, v in BS.make(plat, ref, np.asarray(y, float), None):
        out[rows] = v
    return out


def _path_of(fs, y, temp, tday, step, nmin, _ref_out=None):
    """The issuer's path over the window's rows (nan where it has nothing), from its recipe in fs and the series.
    Causal by construction: row r uses rows up to r - lead for its level and its standardisation, and the news and
    temperature paths read the row's own future value only (what the issuer foresees)."""
    L = int(fs["lead"])
    src = fs["source"]
    if src == "temp":
        return _causal_std(temp, L, nmin)
    if src == "learner":
        f = _ref_forecast(fs["ref"], y, tday, step)
        if _ref_out is not None:
            _ref_out["f"] = f
        return _causal_std(f, L, nmin)
    if src == "phase_mean":
        f = LR.smooth(y, tday, step, "phase_mean", P.stream(fs["pm_seed"], "real:foresight:pm"), lead=L)
        return _causal_std(f, L, nmin)
    f = _ref_forecast(fs["ref"], y, tday, step)
    if _ref_out is not None:
        _ref_out["f"] = f
    z = _causal_std(np.asarray(y, float) - f, L, nmin)
    rho = fs["rho"]
    # the part of the signal the residual does not explain: unit variance, persistent over the issuer's lead, so the
    # signal's correlation with the residual at each row is rho and its runs last as alerts do
    xi = TX._ar1_rows(P.stream(fs["xi_seed"], "real:foresight:xi"), len(z), 1.0, fs["xi_hl_rows"])
    return np.where(np.isfinite(z), rho * z + math.sqrt(1 - rho * rho) * xi, np.nan)


def _signal_driver(z, phi, seed, scale=1.0, nparts=4, n_total=None):
    """A driver whose value is the standardised signal z (news or temperature) and whose held forecast at age a is z
    plus an error sum_{j<a} phi^j w_{t-j} over the unseen ones of nparts independent white-noise parts (total
    variance scale^2 (1 - phi^2)): an error that grows with the lead, scale^2 (1 - phi^(2a)) in variance, and shrinks
    with the parts its holder sees (an issuer, or a base with the issuer's knowledge, as archetype B's held driver
    forecasts). The noise is drawn over n_total rows (the padded issuer's) and cut to len(z)."""
    n = len(z)
    nt = n if n_total is None else int(n_total)
    v = scale * scale * (1 - phi * phi) / nparts
    w = P.stream(seed, "real:foresight:temp:w").normal(0, math.sqrt(v), (nparts, nt))[:, :n]
    return {"kind": "driver", "values": z, "d": z, "parts": -w, "pvar": np.full(nparts, v),
            "subs": [{"idx": list(range(nparts)), "ma": [1.0], "ar": [1.0, -phi]}],
            "names": [f"fs:p{j}" for j in range(nparts)]}


_temp_driver = _signal_driver  # the round-1 name


def _negate(c):
    o = dict(c)
    for f in ("values", "d", "parts"):
        o[f] = -np.asarray(c[f], float)
    return o


def _watch_finite(Wd, ok):
    """Watch declarations split to the rows where the issuer has a path (no declared silence without a signal)."""
    out = {f: [] for f in Wd}
    n = len(ok)
    for i in range(len(Wd["issued"])):
        a0, a1 = int(Wd["a0"][i]), int(Wd["a1"][i])
        r = np.arange(max(a0, 0), min(a1, n))
        r = r[ok[r]]
        if not len(r):
            continue
        brk = np.flatnonzero(np.diff(r) > 1)
        for s0, s1 in zip(np.r_[0, brk + 1], np.r_[brk + 1, len(r)]):
            for f in Wd:
                out[f].append(Wd[f][i])
            out["a0"][-1], out["a1"][-1] = int(r[s0]), int(r[s1 - 1]) + 1
    return {f: np.asarray(v, Wd[f].dtype) if len(v) else Wd[f][:0] for f, v in out.items()}


def _signs(streams):
    return {int(k["id"]): (-1.0 if int(k["driver"]) == 1 else 1.0) for k in TX.kinds(streams)}


def _alerts(lat, fs, streams, path, pad, redraw=None):
    """The issuer's statements, watch declarations (where it has a path) and realise's output, for a path over the
    window's N rows. fs["path"] is set to the driver's value over N + pad rows."""
    N = lat["N"]
    law = {"mu": 0.0, "daily": [], "annual": []}
    tl = _text_lat(lat, N + pad, [{"name": "foresight", "law": law}, {"name": "foresight_low", "law": law}])
    full = np.r_[np.asarray(path, float), np.full(pad, np.nan)]
    if fs.get("sig_seed") is not None:
        drv = _signal_driver(full, fs["phi"], fs["sig_seed"], fs["sig_err"])
    else:
        drv = _fake_driver(full)
    fs["path"] = drv["d"]
    # gate B fix (21 Nov, controller): a real foresight alert states the direction its kind implies for the target,
    # as an extractor reads one: up on the path (a forecast of the level, the news signal, or heat), down on the
    # negated path, none for cold on a temperature path (a cold front can mean either); text._alert_kind reads it
    drv = dict(drv, dir_sign=1.0)
    low = dict(_negate(drv), dir_sign=float("nan") if fs.get("source") == "temp" else -1.0)
    tl["comp"] = {"foresight": drv, "foresight_low": low}
    res = TX.realise(None, tl, streams, n_keep=N, redraw=redraw)
    St = res["statements"]  # as archetype B states them (no direction: a kind on the negated path is its own kind)
    return St, _watch_finite(res["watch"], np.isfinite(np.asarray(path, float))), res


def _foresight_setup(seed, m, lat, gt, variant):
    """The issuer's kinds, variant, source and lead, before the bases; for news and temperature, the two drivers
    (placeholders with the final part names), so bases draw their knowledge of them by B's law."""
    N, step = lat["N"], lat["step"]
    R = m["params"]["real"]
    nmin = int(R["std_min_rows"])
    variant = variant or choice(gt, m, "foresight_variant")
    pad = TX.pad_rows(m, step)
    law = {"mu": 0.0, "daily": [], "annual": []}
    infos = [{"name": "foresight", "law": law}, {"name": "foresight_low", "law": law}]
    tl = _text_lat(lat, N + pad, infos)
    for nm in ("foresight", "foresight_low"):  # names only: _b_streams' sees draws read them
        tl["comp"][nm] = _signal_driver(np.zeros(N + pad), 0.5, 0)
    streams = _b_streams(seed, m, tl, gt)
    Lmax = max([_alert_rows(k, step) for k in TX.kinds(streams)] or [1])
    fs = {"variant": variant, "lead": Lmax, "pad": pad}
    gf = P.stream(seed, "real:foresight")
    if variant == "level":
        temp_ok = lat["temp"] is not None and \
            np.isfinite(_causal_std(lat["temp"], Lmax, nmin)).mean() >= R["foresight_min_signal_share"]
        # a temperature too short or too sparse for the minimum coverage gives way to the variant without it
        fs["source"] = "temp" if temp_ok else ("learner" if gf.random() < R["p_level_learner"] else "phase_mean")
    else:
        fs.update(source="learner_residual", rho=float(gf.uniform(*m["params"]["foresight_news_corr"])),
                  xi_seed=int(gf.integers(0, 2**62)), xi_hl_rows=float(Lmax))
    if fs["source"] in ("temp", "learner_residual"):  # a forecast whose error grows over the issuer's horizon
        fs["phi"] = float(0.5 ** (1 / max(Lmax, 1)))
        fs["sig_err"] = float(gf.uniform(*m["params"]["v9_text"]["alert_err_sd"]))
        fs["sig_seed"] = int(gf.integers(0, 2**62))
    lat["foresight"] = fs
    lat["text"] = {"streams": streams, "lat": _text_lat(lat, N, infos), "realised": None, "watch": None}
    if fs.get("sig_seed") is None:  # level: a forecast built from past rows; bases get no knowledge of it
        return [], None
    d0 = _signal_driver(np.zeros(N), fs["phi"], fs["sig_seed"], fs["sig_err"], n_total=N + pad)
    return streams, {"foresight": d0, "foresight_low": _negate(d0)}


def _stripped(r, lead):
    """A learner recipe as the foresight reference: the same learner (class, schedule, seed, lags, calendar) at one
    lead, without knowledge, regime or availability."""
    ref = copy.deepcopy({k: v for k, v in r.items() if k not in ("parent",)})
    ref["leads"] = [lead]
    info = dict(ref.get("info") or {})
    info.update(drivers={}, b_kinds={}, kinds={k: "none" for k in (info.get("kinds") or {})})
    ref["info"] = info
    ref.update(regime="regular", regime_p={}, late_start=0, outages=[])
    return ref


_LEVEL_RHO_EFF = False  # True: also compute rho_eff walk-forward for level worlds (unused by training/labels)


def _foresight_finish(seed, m, lat, W, r1):
    """The path (from the reference learner, which is base 1 when the world has bases), its redraws for coverage,
    and the alerts."""
    N, step, y = lat["N"], lat["step"], lat["y"]
    R = m["params"]["real"]
    nmin = int(R["std_min_rows"])
    fs = lat["foresight"]
    streams = lat["text"]["streams"]
    Lmax = int(fs["lead"])
    lead = 1 if fs["source"] == "learner_residual" else Lmax
    ref_out = {}
    for attempt in range(int(R["foresight_redraws"]) + 1):
        gr = P.stream(seed, f"real:foresight:ref{attempt}")
        if fs["source"] in ("learner", "learner_residual"):
            if r1 is not None:  # base 1 itself; a redraw draws its schedule again
                if attempt:
                    BS._schedule(gr, m, W, r1, r1.get("learner") or "ridge")
                fs["ref"] = _stripped(r1, lead)
            else:
                fs["ref"] = _stripped(BS._recipe(P.world_seed(gr), "b0", m, W, cls="linear_learner"), lead)
        elif fs["source"] == "phase_mean":  # a redraw draws the period (P1 or P2) and the count of periods again
            fs["pm_seed"] = int(gr.integers(0, 2**62))
        ref_out.clear()
        path = _path_of(fs, y, lat["temp"], lat["tday"], step, nmin, _ref_out=ref_out)
        fs["redraws"] = attempt
        if np.isfinite(path).mean() >= R["foresight_min_signal_share"] or fs["source"] == "temp":
            break
    # base 1's late start and outages are not reset on a redraw: they hide base 1's claims, while the path is built
    # from the reference learner's forecasts at every row whatever base 1 shows
    fs["signal_share"] = float(np.isfinite(path).mean())
    St, watch, res = _alerts(lat, fs, streams, path, int(fs["pad"]))
    sign = _signs(streams)
    # the effective correlation of what each issuer acts on with the reference learner's residual (labels),
    # sign-adjusted (0 where a level world has no learner)
    fs["rho_eff"] = 0.0
    f_ref = None
    if fs["source"] == "learner_residual" or (fs["source"] == "learner" and lead == 1):
        f_ref = ref_out.get("f")
    elif _LEVEL_RHO_EFF and r1 is not None:
        f_ref = _ref_forecast(_stripped(r1, 1), y, lat["tday"], step)
    if f_ref is not None:
        e = y - f_ref
        rs = []
        for j, d in res["effects"]["issuer"].items():
            V = (np.asarray(d["forecast"], float) + np.asarray(d["region_noise"][0], float))[:N] * sign.get(int(j), 1.0)
            w = np.isfinite(V) & np.isfinite(e)
            if w.sum() > 10 and np.std(V[w]) > 0 and np.std(e[w]) > 0:
                rs.append(float(np.corrcoef(V[w], e[w])[0, 1]))
        fs["rho_eff"] = float(np.median(rs)) if rs else 0.0
    lat["text"].update(realised={"statements": St, "effects": {"occ": res["effects"]["occ"]}}, watch=watch,
                       issuer={int(j): {"sees": list(d["sees"]), "lead": int(d["lead"])}
                               for j, d in res["effects"]["issuer"].items()})


# ================================================================ redraw (gate A)

def _late_names(streams, S, t, rt, occ=None, ext=None):
    """The redraw dict of a realisation: the streams of statements issued after t, every B issuer's error and
    sub-region noise, and the streams of occurrences whose realisation nothing issued by t has seen: one that starts
    at or after row rt with no release or reversal stated by t (bases.known_effect gives an exact base the realised
    total once one is stated, or once the occurrence has shown), and, for a thread with no occurrence, one whose
    statements are all after t. An occurrence that started before rt has shown, so it keeps its draws even when all
    its statements come later. ext: the extracted table (text.reactive) the bases read, whose roles count too (an
    extraction error can state a release or a reversal the realised table does not)."""
    names = TX.statement_names(streams, S)
    late = np.asarray(S["issued"], float) > float(t)
    ends = [LG.ROLES.index(r) for r in ("releases", "reverses", "cancels")]
    seen = set()  # threads with a release, reversal or cancellation stated by t
    for T in (S, ext):
        if T is not None and len(T["issued"]):
            w = (np.asarray(T["issued"], float) <= float(t)) & np.isin(np.asarray(T["role"], _I8), ends)
            seen |= set(np.asarray(T["thread"], _I8)[w].tolist())
    rd = {nm: None for nm, lt in zip(names, late) if lt}
    start = {} if occ is None or not len(occ["kind"]) else dict(zip(np.asarray(occ["thread"]).tolist(),
                                                                       np.asarray(occ["start"]).tolist()))
    ks = {k["id"]: k for k in TX.kinds(streams)}
    for th in np.unique(np.asarray(S["thread"], _I8)).tolist():
        kid, i = divmod(int(th), 1_000_000)
        k = ks.get(kid)
        if k is None or k.get("calendar"):
            continue
        sel = np.asarray(S["thread"], _I8) == th
        if th in start:
            fresh = start[th] >= rt and th not in seen
        else:
            fresh = late[sel].all()
        if fresh:
            rd[f"text:k{kid}:o{i}"] = None
    for kid, k in ks.items():
        if k["arch"] == "B":
            rd[f"text:k{kid}:err"] = None
            for rg in range(int(k.get("regions", 1))):
                rd[f"text:k{kid}:r{rg}"] = None
    return late, rd


def _splice(S, S2, t):
    late1 = np.asarray(S["issued"], float) > float(t)
    late2 = np.asarray(S2["issued"], float) > float(t)
    out = {f: np.concatenate([np.asarray(S[f])[~late1], np.asarray(S2[f])[late2]]) for f in S}
    o = np.lexsort((out["stmt"], out["thread"], out["issued"]))
    return {f: v[o] for f, v in out.items()}


def redraw(rng, lat, recipe, t):
    """(lat, recipe) with what no claim issued by t has seen redrawn (gate A's redraw; world.redraw routes here):
    the series and the other keys from row floor(t) on (the real future plus normal noise at the one-step scale
    sigma_diff / sqrt(2), rounded on integer series, kept >= 0 on non-negative ones and > 0 on positive ones, with
    the gap pattern after t drawn afresh from the series' own gap rate and run length), the injected occurrences
    realised after t and every later statement's draws, the foresight issuer's error and sub-region noise and its
    later statements, the reactive and extraction draws of statements after t (spliced in build, recipe["redraw"]),
    and the bases' paths, regime times, outages and late starts after t (world._redraw_bases; bank and operator
    forecasts' outages and late starts after t). Every claim issued by t is unchanged.
    Not redrawn, and so still tied to the original future rather than the redrawn one: the bank's and the operator
    forecast's values (read from the bank and the corpus) and the foresight issuer's path (what it foresees is the
    original series' future). That keeps gate A's check sound (nothing issued by t changes) but such a world's later
    forecasts and alerts are about the original future, not the redrawn y."""
    from eventpfn import world as WD
    g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    salt = int(g.integers(1, 2 ** 31))
    N = int(lat["N"])
    rt = max(0, min(N, int(math.floor(float(t) + 1e-6))))
    lat2 = dict(lat)

    def future(v):
        """v with rows rt on redrawn: noise at the one-step scale, the series' value type and its gap pattern."""
        v = np.asarray(v, float)
        out = v.copy()
        if rt >= N:
            return out
        fin = np.isfinite(v)
        if not fin.any():
            return out
        f = _ffill(v)
        f = np.where(np.isfinite(f), f, v[fin][0])
        dv = np.diff(f)
        s = _rscale(dv) / math.sqrt(2)
        if not s > 1e-9:  # a robust scale of 0 (flat or forward-filled stretches): the plain sd of the changes
            s = float(np.std(dv)) / math.sqrt(2) if len(dv) else 0.0
        if not s > 1e-9:
            s = max(float(np.nanstd(v)), 1e-12)
        new = f[rt:] + g.normal(0, s, N - rt)
        vals = v[fin]
        if np.all(vals == np.round(vals)):  # counts and other integer series stay integer
            new = np.round(new)
        if vals.min() >= 0:  # non-negative series stay >= 0, positive ones above half their smallest value
            new = np.maximum(new, 0.0 if vals.min() == 0 else 0.5 * vals.min())
        # the gap pattern after t: a two-state chain with the window's gap share and mean gap-run length
        miss = ~fin
        p = float(miss.mean())
        if p > 0:
            runs = np.diff(np.flatnonzero(np.diff(np.r_[0, miss.astype(np.int8), 0])))[::2]
            Lr = max(float(np.mean(runs)), 1.0)
            leave = 1.0 / Lr
            enter = min(1.0, p * leave / max(1.0 - p, 1e-9))
            u = g.random(N - rt)
            state = bool(miss[rt - 1]) if rt > 0 else False
            gap = np.empty(N - rt, bool)
            for j in range(N - rt):
                state = (u[j] >= leave) if state else (u[j] < enter)
                gap[j] = state
            new = np.where(gap, np.nan, new)
        out[rt:] = new
        return out
    lat2["y"] = future(lat["y"])
    lat2["keys"] = [dict(k, y=future(k["y"])) for k in lat["keys"]]
    tx = lat.get("text")
    if tx is not None and tx["realised"] is not None:
        S, occ = tx["realised"]["statements"], tx["realised"]["effects"]["occ"]
        y0 = np.asarray(lat["y"] + lat["y_add"] if "y_add" in lat else lat["y"], float).copy()
        y0[rt:] = np.nan  # the extracted statements issued by t, as build makes them (only their roles are read)
        ext = TX.reactive(None, y0, tx["lat"], tx["streams"], upto=min(float(t), N), realised=tx["realised"])
        late, rd = _late_names(tx["streams"], S, t, rt, occ, ext)
        rd = {k: salt for k in rd}
        tx2 = dict(tx)
        if lat["events"] == "injected":
            tl = tx["lat"]
            new = TX.realise(None, tl, tx["streams"], redraw=rd)
            e1, e2 = lat["effects"], new["effects"]
            eff = {"latent": np.r_[e1["latent"][:rt], np.asarray(e2["latent"][:N], float)[rt:]],
                   "by_kind": {int(j): np.r_[e1["by_kind"].get(int(j), np.zeros(N))[:rt],
                                             np.asarray(v[:N], float)[rt:]] for j, v in e2["by_kind"].items()},
                   "occ": e2["occ"]}  # the new realisation's table: occurrences before floor(t) are drawn as before
            lsc = np.r_[np.zeros(rt), np.asarray(e2["LSC"][:N], float)[rt:]]
            y = lat2["y"]
            prev = np.r_[np.nan, _ffill(y)[:-1]]
            old = lat["y_add"]
            scale = np.where(np.isfinite(y - prev), (np.exp(lsc) - 1.0) * (y - prev), 0.0)
            lat2["y_add"] = np.r_[old[:rt], (eff["latent"] + scale)[rt:]]
            lat2["effects"] = eff
            S2 = _splice(S, new["statements"], t)
            occ2 = new["effects"]["occ"]
            pos = {th: j for j, th in enumerate(np.asarray(occ2["thread"]).tolist())} if len(occ2["kind"]) else {}
            S2["occ"] = np.array([pos.get(int(th), -1) if oc >= 0 else -1 for th, oc in zip(S2["thread"], S2["occ"])],
                                 _I8)
            tx2["realised"] = {"statements": S2, "effects": {"occ": occ2}}
        elif lat["events"] == "foresight_alerts":
            fs = dict(lat["foresight"])
            St2, W2, _ = _alerts(lat, fs, tx["streams"], np.asarray(lat["foresight"]["path"], float)[:N],
                                 int(fs["pad"]), redraw=rd)
            fs["path"] = lat["foresight"]["path"]
            lat2["foresight"] = fs
            W1 = tx["watch"]
            k1, k2 = np.asarray(W1["issued"]) <= float(t), np.asarray(W2["issued"]) > float(t)
            tx2["watch"] = {f: np.concatenate([np.asarray(W1[f])[k1], np.asarray(W2[f])[k2]]) for f in W1}
            tx2["realised"] = {"statements": _splice(S, St2, t), "effects": tx["realised"]["effects"]}
        lat2["text"] = tx2
    rec2 = dict(recipe, redraw={"t": float(t), "salt": salt})
    plat = {"BURN": 0, "tday": lat["tday"], "N": N, "N0": N, "step": lat["step"]}
    learners_ = [e for e in recipe["bases"] if e["kind"] == "learner"]
    new = iter(WD._redraw_bases([e["recipe"] for e in learners_], plat, t, salt, g)) if learners_ else iter(())
    ents = []
    for e in recipe["bases"]:
        if e["kind"] == "learner":
            e2 = dict(e, recipe=next(new))
        else:
            e2 = dict(e)
            if e2.get("late_start", 0) > rt:
                e2["late_start"] = int(g.integers(rt + 1, max(rt + 2, int(0.3 * N) + 1)))
            e2["outages"] = [((int(g.integers(rt + 1, max(rt + 2, N))) if s0 > rt else s0), L)
                             for s0, L in e2.get("outages", ())]
        ents.append(e2)
    # copies and weak bases keep pointing at base 1's (redrawn) recipe
    b1 = next((x["recipe"] for x in ents if x["kind"] == "learner"), None)
    for x in ents:
        if x["kind"] == "learner" and x["recipe"].get("parent") is not None and b1 is not None:
            x["recipe"]["parent"] = b1
    rec2["bases"] = ents
    return lat2, rec2


# ================================================================ claims

def _claims(src, rows, issued, loc, lclass, lo=None, hi=None):
    ok = np.isfinite(loc) & np.isfinite(issued)
    f = (lambda a: np.nan if a is None else np.asarray(a, float)[ok])
    r = rows[ok]
    return LG.Claims(int(ok.sum()), src=src, issued=issued[ok], a0=r, a1=r + 1, qty=0, loc=loc[ok], lo=f(lo),
                     hi=f(hi), lead=(r + 1) - issued[ok], lclass=lclass)


def _available(e, issued):
    """bases' availability rule: nothing issued before the late start or with floor(issued) in an outage run."""
    gi = np.floor(issued + 1e-6)
    bad = issued < e.get("late_start", 0)
    for s0, L in e.get("outages", ()):
        bad |= (gi >= s0) & (gi < s0 + L)
    return ~bad


def text_claims(S, src_of_stream, qty=0):
    """Claims of a statement table (text.py's FIELDS, with B_FLOAT's horizon where present). An open-ended alert
    (a1 = inf) is stored with a1 = its horizon (at least a0 + 1) and extra["open"] (controller ruling, 20 Nov).
    extra: k (the kind as labelled), open."""
    n = len(S["issued"])
    if not n:
        return LG.Claims(0)
    a0 = np.asarray(S["a0"], float)
    a1 = np.asarray(S["a1"], float)
    op = ~np.isfinite(a1)
    if op.any():
        hz = np.asarray(S.get("horizon", np.full(n, np.nan)), float)
        a1 = np.where(op, np.maximum(np.where(np.isfinite(hz), hz, a0 + 1), a0 + 1), a1)
    src = np.asarray([src_of_stream[int(s)] for s in S["stream"]], _I8)
    return LG.Claims(n, src=src, issued=np.asarray(S["issued"], float), a0=a0, a1=a1, qty=qty,
                     size=S["size"], direction=S["direction"], conf=S["conf"], surprise=S["surprise"],
                     content=np.asarray(S["content"], np.float32), thread=np.asarray(S["thread"], _I8),
                     role=np.asarray(S["role"], _I8),
                     extra={"k": np.asarray(S["kind"], _I8), "open": op})


def watch_claims(Wd, src_of_stream, qty=0):
    """Claims of watch declarations (text.WATCH_FIELDS): no value."""
    n = len(Wd["issued"]) if Wd is not None else 0
    if not n:
        return LG.Claims(0)
    src = np.asarray([src_of_stream[int(s)] for s in Wd["stream"]], _I8)
    return LG.Claims(n, src=src, issued=np.asarray(Wd["issued"], float), a0=np.asarray(Wd["a0"], float),
                     a1=np.asarray(Wd["a1"], float), qty=qty, watch=True,
                     extra={"k": np.asarray(Wd["kind"], _I8)})


def _holiday_claims(h, src):
    n = len(h["issued"])
    parts = []
    if n:
        parts.append(LG.Claims(n, src=src, issued=np.asarray(h["issued"], float), a0=h["a0"], a1=h["a1"], qty=0,
                               conf=1.0, content=h["content"], thread=h["thread"], role=LG.ROLES.index("schedules"),
                               extra={"k": np.asarray(h["kind"], _I8), "open": np.zeros(n, bool)}))
    w = h.get("watch")
    if w is not None and len(w["issued"]):
        parts.append(LG.Claims(len(w["issued"]), src=src, issued=w["issued"], a0=w["a0"], a1=w["a1"], qty=0,
                               watch=True))
    return LG.Claims.concat(parts) if parts else LG.Claims(0)


# ================================================================ build

def _holiday_statements(h):
    """The holiday table as a statement table bases.flag_columns reads (kind = holiday index)."""
    n = len(h["issued"])
    return {"issued": np.asarray(h["issued"], float), "a0": np.asarray(h["a0"], float),
            "a1": np.asarray(h["a1"], float), "kind": np.asarray(h["kind"], np.int64),
            "thread": np.asarray(h["thread"], np.int64), "role": np.full(n, LG.ROLES.index("schedules"), np.int64),
            "stmt": np.zeros(n, np.int64)}


# ================================================================ build

def _source_name(b, e):
    """The claim set source name of the b-th entry of recipe["bases"]."""
    return {"bank": f"bank:{e.get('which')}", "opfc": "opfc"}.get(e["kind"], f"base{b + 1}")


def build(lat, recipe, upto=None):
    """The world as a claim set (derived sources added). upto=t: all N rows kept, truth from row floor(t) on missing,
    everything recomputed from what is visible at t, claims issued at or before t (module doc, Causality)."""
    from eventpfn import world as WD
    N, step, tday = lat["N"], lat["step"], lat["tday"]
    m = recipe.get("m")
    t = math.inf if upto is None else float(upto)
    cut = N if upto is None else max(0, min(N, int(math.floor(t))))
    y = lat["y"] + lat["y_add"] if "y_add" in lat else lat["y"].copy()
    yv = np.asarray(y, float).copy()
    yv[cut:] = np.nan
    keys = [np.asarray(k["y"], float).copy() for k in lat["keys"]]
    for k in keys:
        k[cut:] = np.nan
    plat = _plat(lat, _signal_drivers(lat))
    Src = LG.Sources(agg=[lat["agg"]] * (1 + len(keys)))
    parts = [LG.truth_claims(yv, Src.add("truth", is_truth=True, dense=True, numeric=True, qty=0), 0)]
    st, watch = None, None
    tx = lat.get("text")
    if tx is not None:
        st = TX.reactive(None, yv, tx["lat"], tx["streams"], upto=min(t, N), realised=tx["realised"])
        if recipe.get("redraw") is not None:  # a redrawn world (redraw): later statements' draws salted
            st = WD._splice_reactive(st, yv, tx["lat"], tx["streams"], upto, tx["realised"], recipe["redraw"], t, N)
        watch = tx["watch"]
    # what the bases read: the extracted statements (or the holiday calendar) with the effects (injected; else none)
    Sb = _holiday_statements(lat["holidays"]) if lat["events"] == "holidays" else st
    if Sb is not None and upto is not None and len(Sb["issued"]):
        keep = np.asarray(Sb["issued"], float) <= t
        Sb = {k: np.asarray(v)[keep] for k, v in Sb.items()}
    other = {"effects": lat.get("effects") or {"latent": np.zeros(N), "by_kind": {}}} if Sb is not None else {}
    seed = int(lat["seed"])
    runs_of = {}
    b1 = next((b["recipe"] for b in recipe["bases"] if b["kind"] == "learner"), None)
    for b, e in enumerate(recipe["bases"]):
        src = Src.add(_source_name(b, e), dense=True, numeric=True, qty=0)
        rows = np.arange(N, dtype=_I8)
        if e["kind"] == "bank":
            B = lat["bank"][e["which"]]
            iss = rows.astype(float)  # one-step: issued at its row (lead 1)
            ok = _available(e, iss)
            parts.append(_claims(src, rows, iss, np.where(ok, B[:, 1], np.nan), 1, B[:, 0], B[:, 2]))
            continue
        if e["kind"] == "opfc":
            iss = BD.issue_clock(plat, e, "block")
            v = np.where(_available(e, iss) & (iss <= t + 1e-9), lat["opfc"], np.nan)
            ok = np.isfinite(v)
            run = (LG.BLOCK, iss[ok], rows[ok], v[ok])
            band = BD.make(e["bandkind"], plat, e, run, yv, None, upto, P.stream(seed, "real:band:opfc:0"), m)
            parts.append(_claims(src, rows[ok], iss[ok], v[ok], LG.BLOCK, None if band is None else band[ok, 0],
                                 None if band is None else band[ok, 1]))
            continue
        r = e["recipe"]
        o = dict(other)
        if r.get("relation") in ("copy", "weak"):
            o["base1"] = runs_of[b1["name"]]
        if e["bandkind"] == "cond" and BD.learner_fitted(r):
            runs, F = BD.make_base(plat, r, yv, Sb, upto=upto, other=o or None)
        else:
            runs, F = BS.make(plat, r, yv, Sb, upto=upto, other=o or None), {}
        runs_of[r["name"]] = runs
        for run in runs:
            lcl, iss, rr, v = run
            band = BD.make(e["bandkind"], plat, r, run, yv, F.get(int(lcl)), upto,
                           P.stream(seed, f"real:band:{r['name']}:{int(lcl)}"), m)
            lo = hi = None
            if band is not None:
                lo, hi = band[rr, 0], band[rr, 1]
            parts.append(_claims(src, rr, iss, v, int(lcl), lo, hi))
    if lat["events"] == "holidays":
        parts.append(_holiday_claims(lat["holidays"], Src.add("holidays", qty=0)))
    if tx is not None:
        sids = sorted({int(s["id"]) for s in tx["streams"]})
        src_of = {s: Src.add(f"text{s}", qty=0) for s in sids}
        if st is not None and len(st["issued"]):
            parts.append(text_claims(st, src_of))
        if watch is not None and len(watch["issued"]):
            parts.append(watch_claims(watch, src_of))
    if keys:  # as a synthetic world's: up to KEY_ROWS keys row by row with the pooled learner, all in the truth
        rec = dict(recipe["pooled"])
        fc = PN.pooled_base(np.vstack(keys + [yv]), tday, step, rec, P.stream(seed, "world:pooled"))
        L = int(rec["lead"])
        rows = np.arange(N, dtype=_I8)
        for q, j in enumerate(PN.key_rows(len(keys)), start=1):  # the first KEY_ROWS (a random subset)
            parts.append(LG.truth_claims(keys[j], Src.add(f"truth:{q}", is_truth=True, dense=True, numeric=True,
                                                            qty=q), q))
            parts.append(WD._fc_claims(Src.add(f"base:{q}", dense=True, numeric=True, qty=q), rows, rows + 1.0 - L,
                                       fc[j], L, qty=q))
    C = LG.Claims.concat([c for c in parts if len(c)]) if any(len(c) for c in parts) else LG.Claims(0)
    if len(C):
        C = C.take(np.flatnonzero(C.issued <= t))
    truth = np.vstack([yv] + keys)
    meta = {"real": True, "dataset": lat["dataset"], "series": lat["series"], "row": lat["row"],
            "events": lat["events"], "bank": recipe["bank"], "country": lat["country"], "n_keys": len(keys)}
    if lat.get("foresight") is not None:
        meta["foresight"] = {k: v for k, v in lat["foresight"].items()
                             if k in ("variant", "source", "rho", "rho_eff", "lead", "signal_share", "redraws")}
    L = DV.add(LG.ClaimSet(C, Src, tday, step, truth, meta))  # derived.add computes the outcomes at its end
    L.meta["err_corr"] = dict(WD.ERR_FLAG)  # memory computes the per-question noise target (world.err_corr_q)
    return L
