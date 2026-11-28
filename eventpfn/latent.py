"""The latent series in state-space form (spec 3.3): v8's series generator (eventpfn_direct.sample_world), recast so
each stochastic component is a filter with an explicit state driven by independent innovation parts (parts.py).

Components (v8's, kept): trend, changepoints, random walk, slow level, seasonality (daily / weekly / yearly Fourier
terms as fit the step, a weekend daily profile, a slowly varying amplitude), ARMA + seasonal-AR noise whose
innovation carries the tails, skew, stochastic volatility, seasonal heteroskedasticity and variance regimes, level
shifts and outliers; then an additive or multiplicative observation with rounding, stale runs and missing runs.
Every share and range comes from the manifest (params.v8_series, params.parts).

Randomness. One world seed; each component draws its parameters from its own stream ("comp:<name>"), each part its
path from its own stream (part name "<comp>/p<j>"), and the world, observation and irregularities from "world",
"obs" and "irreg". A component added later therefore leaves every existing one unchanged, and `redraw` re-runs named
parts with every other part unchanged.

Each stochastic component c has values = gain * lfilter(ma, ar, sum of its parts) with the filter state kept
(`zf`), except a seasonal amplitude walk, whose state s = lfilter([1], [1, -1], part) multiplies the profile. Events
(shocks, Task 6) enter through compose(effects=...). Drivers, the volatility and count families, and the 3.3 additions
are later tasks; `family` is "regular" here.
"""
import math
from functools import partial

import numpy as np
from scipy import special, stats
from scipy.signal import lfilter, lfiltic

from eventpfn import parts as P
from eventpfn.manifest import choice, step_class
from eventpfn.steps import STEPS, periods, stage_rows

try:
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=True, nogil=True)
except ImportError:  # pragma: no cover
    def _njit(f):
        return f


@_njit
def _spell_chain_nb(U, prev, p_on, p_off):
    n = len(U)
    S = np.empty(n)
    thr_on = 1.0 - p_off
    for t in range(n):
        prev = 1.0 if U[t] < (thr_on if prev != 0.0 else p_on) else 0.0
        S[t] = prev
    return S


def _peek_step_n0(rng, m, stage="mix", step=None):
    """Peek (step, N0) of latent.sample without building any components (same streams, no mutation)."""
    V = m["params"]["v8_series"]
    seed = P.world_seed(rng)
    gw = P.stream(seed, "world")
    if step is None:
        step = choice(gw, m, "step")
    if step not in STEPS:
        raise KeyError(f"unknown step {step!r}")
    st = stage if stage != "mix" else ("long" if gw.random() < V["stage_mix_long"] else "short")
    if stage == "mix" and step == "1h" and choice(P.stream(seed, "world:long"), m, "long_world") == "long":
        st = "vlong"
    N0 = int(E6.logu(gw, *stage_rows(step, st, m)))
    return step, N0

E6 = P.E6
SEAS_NAMES = {1.0: "seas_day", 7.0: "seas_week", 365.25: "seas_year"}


def _obs_add(c, b, v):
    return c + b * v


def _obs_mul(c, kap, v, soft=None):
    """exp(c + kap v); with soft = L, the exponent's departure from c is L tanh(kap v / L) (Task 22: linear for
    ordinary ranges, at most e^+-L about the level; the plain map spanned 1e-13 to 1e13 on wide latents)."""
    e = kap * np.asarray(v, float)
    if soft:
        e = float(soft) * np.tanh(e / float(soft))
    return np.exp(np.clip(c + e, -30, 30))


def _filt(ma, ar, e):
    """lfilter with its state: (values, final state)."""
    zi = np.zeros(max(len(ar), len(ma)) - 1)
    if len(zi) == 0:
        return lfilter(ma, ar, e), zi
    return lfilter(ma, ar, e, zi=zi)


def _det(values):
    """A deterministic component (no parts, no state)."""
    return {"values": values, "parts": np.zeros((0, len(values))), "names": [], "ar": None, "ma": None,
            "kind": "deterministic"}


def _stochastic(seed, name, n, span, plist, weights, scale, ar, ma, redraw, tday, het_period, gain=None,
                kind="linear"):
    names = [f"{name}/p{j}" for j in range(len(plist))]
    info = {}
    X = P.draw(seed, n, len(plist), weights, {"parts": plist, "names": names, "scale": scale, "tday": tday,
                                               "het_period": het_period, "salt": redraw, "span": span}, info=info)
    st, zf = _filt(ma, ar, X.sum(0))
    c = {"parts": X, "names": names, "ar": np.asarray(ar, float), "ma": np.asarray(ma, float), "zf": zf,
         "state": st, "kind": kind, "weights": info["weights"], "scale": scale, "params": plist,
         "part_sig": info["sig"]}
    c["gain"] = gain
    c["values"] = st if gain is None else gain * st
    return c


# ================================================================ Task 4: the 3.3 additions
# Drivers, the volatility and count families, the dynamic factor panel's common factor, the recurring-date calendar,
# seasonal interactions, gaps, and the sub-hourly structure (intraday volatility profile, bursts, opening and closing
# effects). Each draws from its own streams, so the v8 components of a world are unchanged by them, and every row
# depends only on draws for that row and earlier; constants are fixed by parameters and the drawn length only.

FAMILIES = {"regular": "regular", "volatility": "vol", "count_bounded": "count"}  # manifest label -> family
RESPONSES = ("linear", "hinge", "v_shape", "saturating", "step")


def _tod(t):
    return np.mod(t, 1.0)


def _weekday(t):
    return (np.floor(t) % 7 < 5).astype(float)  # v8's convention: days 5 and 6 of each week are the weekend


def _doy(t):
    return np.minimum(np.floor(np.mod(t, 365.25)), 364).astype(int)  # day 365.x of a 365.25-day year is 364


def _logu_m1(lo, hi):
    return (hi - lo) / math.log(hi / lo) if hi > lo else lo


def _psi2(ar, ma):
    """sum_j psi_j^2 of ma / ar (the stationary variance per unit innovation variance), from the transfer function on
    a frequency grid much longer than the filter's memory."""
    M = 1 << max(16, int(math.ceil(math.log2(64 * max(len(ar), len(ma))))))
    H = np.fft.rfft(ma, M) / np.fft.rfft(ar, M)
    w = np.full(len(H), 2.0)
    w[0] = 1.0
    if M % 2 == 0:
        w[-1] = 1.0
    return float(np.sum(w * np.abs(H) ** 2) / M)


def _lin(X, names, ar, ma, pvar, zi=None, gain=None, params=None):
    """A linear component from parts in their own units (k x n) with expected per-row variances pvar; zi is the
    filter's initial state (drawn from the component's stationary law where it has one)."""
    ar, ma, X = np.asarray(ar, float), np.asarray(ma, float), np.asarray(X, float)
    e = X.sum(0)
    nz = max(len(ar), len(ma)) - 1
    zi = np.zeros(nz) if zi is None else np.asarray(zi, float)
    st, zf = (lfilter(ma, ar, e, zi=zi) if nz else (lfilter(ma, ar, e), zi))
    pvar = np.asarray(pvar, float)
    tot = float(pvar.sum())
    return {"parts": X, "names": list(names), "ar": ar, "ma": ma, "zi": zi, "zf": zf, "state": st, "kind": "linear",
            "weights": pvar / tot if tot > 0 else pvar, "scale": math.sqrt(tot), "params": params, "part_sig": None,
            "pvar": pvar, "gain": gain, "values": st if gain is None else gain * st}


def _gauss_parts(seed, g, m, name, n, span, sd, redraw, tday, hp):
    """1-3 independent Gaussian parts (Dirichlet weights) of total per-row sd `sd`, named <name>/p<j>."""
    k = P.n_parts(g, m)
    w = P.dirichlet_weights(g, m, k)
    names = [f"{name}/p{j}" for j in range(k)]
    X = P.draw(seed, n, k, w, {"parts": [P.params(g, m, "gauss") for _ in range(k)], "names": names, "scale": sd,
                               "tday": tday, "het_period": hp, "salt": redraw, "span": span})
    return X, names, sd ** 2 * np.asarray(w, float) / float(np.sum(w))


def _unit_jumps(seed, pname, n, span, rate, redraw):
    """A unit-variance part of normal jumps at a rate per row (parts.jump_only)."""
    pj = P.jump_only({"rate": float(rate), "size": "normal", "size_logu": [1.0, 1.0]})
    return P.draw(seed, n, 1, [1.0], {"parts": [pj], "names": [pname], "scale": 1.0, "salt": redraw, "span": span})[0]


def _up_jumps(seed, pname, n, rate, size_logu, redraw):
    """Upward jumps (a Bernoulli rate per row, log-uniform sizes), centred so the part has mean zero: (part, var)."""
    sl = redraw.get(pname, 0)
    hit = P.stream(seed, pname + "#jmask", sl).random(n) < rate
    a = E6.logu(P.stream(seed, pname + "#jmag", sl), *size_logu, n)
    m1, m2 = _logu_m1(*size_logu), P._logu_m2(*size_logu)
    return np.where(hit, a, 0.0) - rate * m1, rate * m2 - (rate * m1) ** 2


def _ar1(seed, g, m, name, n, span, var, phi, redraw, tday, hp, extra=None, extra_share=0.0):
    """AR(1) with stationary variance `var`, started from its stationary law: Gaussian parts, plus an optional
    unit-variance extra part (row, name) that carries `extra_share` of the innovation variance."""
    se2 = var * (1 - phi ** 2)
    X, names, pv = _gauss_parts(seed, g, m, name, n, span, math.sqrt(se2 * (1 - extra_share)), redraw, tday, hp)
    if extra is not None:
        X = np.vstack([X, math.sqrt(se2 * extra_share) * extra[0][None]])
        names, pv = names + [extra[1]], np.r_[pv, se2 * extra_share]
    y0 = P.stream(seed, "init:" + name).normal(0, math.sqrt(var))
    c = _lin(X, names, [1, -phi], [1], pv, zi=[phi * y0])
    c["half_life"] = math.log(0.5) / math.log(phi) if 0 < phi < 1 else 0.0
    return c


def _shape(g, nh):
    """A daily Fourier shape with nh harmonics (1/j decay), sd 1 over the day."""
    coef = [(g.normal(0, 1) / j, g.uniform(0, 2 * np.pi)) for j in range(1, nh + 1)]
    f = lambda tau: sum(a * np.cos(2 * np.pi * j * tau + ph) for j, (a, ph) in enumerate(coef, 1))
    sd = max(float(f(np.arange(1440) / 1440).std()), 1e-9)
    return lambda tau: f(tau) / sd


def _session(g, V4):
    """Opening and closing times of the day's session (weekdays) and the widths of their effects, in days."""
    to = g.uniform(*V4["open_hour"]) / 24
    tc = (to + g.uniform(*V4["session_hours"]) / 24) % 1.0
    return {"open": float(to), "close": float(tc), "open_vol": float(g.uniform(*V4["open_vol"])),
            "close_vol": float(g.uniform(*V4["close_vol"])),
            "w_open": float(E6.logu(g, *V4["open_width_hours_logu"])) / 24,
            "w_close": float(E6.logu(g, *V4["open_width_hours_logu"])) / 24}


def _bumps(s, t, a_open, a_close, close_after):
    """Weekday effects that decay after the open and before (volatility) or after (level) the close."""
    tau = _tod(t)
    dc = np.mod(tau - s["close"], 1.0) if close_after else np.mod(s["close"] - tau, 1.0)
    return _weekday(t) * (a_open * np.exp(-np.mod(tau - s["open"], 1.0) / s["w_open"])
                          + a_close * np.exp(-dc / s["w_close"]))


def _intraday(seed, m, noise, tday):
    """Sub-hourly intraday volatility profile (two daily harmonics plus opening and closing peaks on weekdays), mean
    square 1 over a week, multiplied into the noise's parts and conditional scale (a deterministic multiplier, so the
    parts stay independent). Returns the session."""
    V4 = m["params"]["v9_series"]
    g = P.stream(seed, "comp:intraday")
    harm = [(g.normal(0, V4["intraday_harm_sd"]), g.uniform(0, 2 * np.pi)) for _ in range(2)]
    s = _session(g, V4)
    lv = lambda t: (sum(a * np.cos(2 * np.pi * j * _tod(t) + ph) for j, (a, ph) in enumerate(harm, 1))
                    + _bumps(s, t, s["open_vol"], s["close_vol"], False))
    norm = math.sqrt(float(np.mean(np.exp(2 * lv(np.arange(7 * 1440) / 1440)))))
    v = np.exp(lv(tday)) / norm
    noise["parts"] = noise["parts"] * v
    noise["part_sig"] = noise["part_sig"] * v
    noise["state"], noise["zf"] = _filt(noise["ma"], noise["ar"], noise["parts"].sum(0))
    noise["values"] = noise["state"]
    noise["vol_profile"] = v
    return s


def _burst(seed, m, n, C, redraw):
    """Volatility bursts (sub-hourly): white innovations whose sd jumps at Bernoulli arrivals and decays with a
    half-life of 2-60 rows (zero between bursts), normalised to unit variance in expectation, scale C * logu."""
    V4 = m["params"]["v9_series"]
    g = P.stream(seed, "comp:burst")
    H = float(E6.logu(g, *V4["burst_halflife_rows_logu"]))
    dl = 0.5 ** (1 / H)
    rate = float(E6.logu(g, *V4["burst_rate_logu"]))
    sc = C * float(E6.logu(g, *V4["burst_scale_logu"]))
    pn = "burst/p0"
    sl = redraw.get(pn, 0)
    hit = P.stream(seed, pn + "#jmask", sl).random(n) < rate
    a = E6.logu(P.stream(seed, pn + "#jmag", sl), *V4["burst_size_logu"], n)
    b = lfilter([1.0], [1.0, -dl], np.where(hit, a, 0.0))
    EI = rate * _logu_m1(*V4["burst_size_logu"])
    VI = rate * P._logu_m2(*V4["burst_size_logu"]) - EI ** 2
    Eb2 = VI / (1 - dl ** 2) + (EI / (1 - dl)) ** 2
    sd = sc * b / math.sqrt(Eb2)
    c = _lin((sd * P.stream(seed, pn + "#eps", sl).normal(0, 1, n))[None], [pn], [1], [1], [sc ** 2])
    c.update(burst_sd=sd, half_life=H, rate=rate)
    return c


def _seas_inter(seed, m, tday, amp_day):
    """Seasonal interactions (sub-daily): a daily shape that varies with the annual phase, and one on the weekend,
    each with sd a fraction (seas_inter_annual, seas_inter_weekday) of the daily profile's drawn sd amp_day."""
    V4 = m["params"]["v9_series"]
    g = P.stream(seed, "comp:seas_inter")
    if g.random() >= V4["p_seas_interaction"]:
        return None
    lo, hi = V4["seas_inter_harmonics"]
    q1, q2 = _shape(g, int(g.integers(lo, hi + 1))), _shape(g, int(g.integers(lo, hi + 1)))
    A1 = amp_day * g.uniform(*V4["seas_inter_annual"])
    A2 = amp_day * g.uniform(*V4["seas_inter_weekday"])
    ph = g.uniform(0, 2 * np.pi)
    tau = _tod(tday)
    c = _det(A1 * q1(tau) * np.cos(2 * np.pi * tday / 365.25 + ph) + A2 * q2(tau) * (1 - _weekday(tday)))
    c.update(annual_amp=A1, weekend_amp=A2)
    return c


def _calendar(seed, m, tday, dt, C, family, seas_profile):
    """A recurring-date calendar: K dates per year (day of year), each with a level effect and an effect on the daily
    profile (regular and count families) and a release burst size (volatility family). Returns (dates, release
    hour, level and profile values or None). Each date lists its occurrences as row runs [r0, r1) over BURN + N.
    Gate B (21 Nov): real holidays mostly push a series one way (demand and ridership fall: in 11 of 14 AEMO and
    MTA series at least 80% of the named holidays share a sign), where independent signs leave a date nothing to
    learn from the others. With probability v9_series.p_calendar_shared_sign, from its own stream
    "calendar:sign" (no other draw moves), every date's level takes one sign for the world (random): its size
    |N(0, s_cal)| varies about the shared mean s_cal sqrt(2 / pi); otherwise each date's sign is its own draw."""
    V4, pr = m["params"]["v9_series"], m["params"]
    g = P.stream(seed, "calendar")
    if g.random() >= V4["p_calendar"]:
        return [], None, None
    lo, hi = pr["calendar_dates_per_year"]
    K = int(g.integers(lo, hi + 1))
    doys = np.sort(g.choice(365, K, replace=False))
    s_cal = C * float(E6.logu(g, *V4["calendar_level_logu"]))
    rel_hour = float(g.uniform(*V4["vol_release_hour"]))
    gs = P.stream(seed, "calendar:sign")
    shared = bool(gs.random() < V4["p_calendar_shared_sign"])
    sign = 1.0 if gs.random() < 0.5 else -1.0
    dd = _doy(tday)
    vals = np.zeros(len(tday))
    dates = []
    for k, dy in enumerate(doys):
        lev = float(g.normal(0, s_cal))
        if shared:
            lev = sign * abs(lev)
        prof = float(g.uniform(*V4["calendar_profile"]))
        burst = float(E6.logu(g, *V4["vol_release_logu"]))
        mask = dd == dy
        idx = np.flatnonzero(mask)
        runs = []
        if len(idx):
            cut = np.flatnonzero(np.diff(idx) > 1) + 1
            runs = [(int(r[0]), int(r[-1]) + 1) for r in np.split(idx, cut)]
        if family != "vol":
            vals[mask] += lev
            if seas_profile is not None:
                vals[mask] += prof * seas_profile[mask]
        dates.append({"name": f"cal{k}", "doy": int(dy), "level": lev if family != "vol" else 0.0, "shared_sign": shared,
                      "profile": prof if (family != "vol" and seas_profile is not None) else 0.0,
                      "burst": burst if family == "vol" else 0.0, "rows": runs})
    return dates, rel_hour, (None if family == "vol" else vals)


def _release_bursts(seed, m, tday, dt, dates, rel_hour):
    """Volatility family: on each calendar date, log variance rises by the date's burst size at the release time and
    decays with a half-life of hours (deterministic: scheduled)."""
    V4 = m["params"]["v9_series"]
    g = P.stream(seed, "comp:vol_rel")
    hl = float(E6.logu(g, *V4["vol_release_halflife_hours_logu"])) / 24  # days
    v = np.zeros(len(tday))
    for dte in dates:
        for r0, _ in dte["rows"]:
            t_rel = math.floor(tday[r0] + 1e-9) + rel_hour / 24
            on = tday + dt > t_rel
            el = np.maximum(tday - t_rel, 0.0)
            live = on & (el < 40 * hl)
            v[live] += dte["burst"] * 0.5 ** (el[live] / hl)
    c = _det(v)
    c["half_life_days"] = hl
    return c


def _vol_family(seed, m, n, n0, tday, dt, subdaily, subhourly, redraw, hp):
    """The volatility family's components: log variance = three AR(1) components with half-lives of hours, days and
    weeks (the first with upward jumps), a daily (sub-daily steps) and weekly pattern with opening and closing
    peaks (sub-hourly), bursts (sub-hourly), and the measurement noise log(chi2_m / m), centred."""
    V, V4, pr = m["params"]["v8_series"], m["params"]["v9_series"], m["params"]
    if pr["vol_ar_components"] != 3:
        raise ValueError("the volatility family has three AR components (hours, days, weeks)")
    g = P.stream(seed, "comp:vol")
    sd = float(E6.logu(g, *V4["vol_sd_logu"]))
    sh = g.dirichlet(np.ones(3))
    hl_days = [float(E6.logu(g, *V4["vol_halflife_hours_logu"])) / 24, float(E6.logu(g, *V4["vol_halflife_days_logu"])),
               float(E6.logu(g, *V4["vol_halflife_weeks_logu"]))]
    js = float(g.uniform(*V4["vol_jump_share"]))
    jr = float(E6.logu(g, *V4["vol_jump_rate_logu"]))
    comp = {}
    J, jv = _up_jumps(seed, "vol_h/jump", n, jr, V4["vol_jump_size_logu"], redraw)
    for name, s2, hd in zip(("vol_h", "vol_d", "vol_w"), sh * sd ** 2, hl_days):
        phi = 0.5 ** (dt / hd)
        ex = (J / math.sqrt(jv), "vol_h/jump") if name == "vol_h" else None
        comp[name] = _ar1(seed, P.stream(seed, "comp:" + name), m, name, n, n0, float(s2), phi, redraw, tday, hp,
                          extra=ex, extra_share=js if ex else 0.0)
    gp = P.stream(seed, "comp:vol_pat")
    pat = np.zeros(n)
    if subdaily:
        lo, hi = V["seas_harmonics_short"]
        pat += float(E6.logu(gp, *V4["vol_daily_sd_logu"])) * _shape(gp, int(gp.integers(lo, hi + 1)))(_tod(tday))
    offs = gp.normal(0, 1, 7)
    offs = (offs - offs.mean()) / max(offs.std(), 1e-9)
    pat += float(E6.logu(gp, *V4["vol_weekly_sd_logu"])) * offs[(np.floor(tday) % 7).astype(int)]
    ses = None
    if subhourly:
        ses = _session(gp, V4)
        pat += _bumps(ses, tday, ses["open_vol"], ses["close_vol"], False)
    comp["vol_pat"] = _det(pat)
    if subhourly:
        gb = P.stream(seed, "comp:vol_burst")
        H = float(E6.logu(gb, *V4["vol_burst_halflife_rows_logu"]))
        Jb, vb = _up_jumps(seed, "vol_burst/p0", n, float(E6.logu(gb, *V4["vol_burst_rate_logu"])),
                           V4["vol_burst_size_logu"], redraw)
        comp["vol_burst"] = _lin(Jb[None], ["vol_burst/p0"], [1, -0.5 ** (1 / H)], [1], [vb])
        comp["vol_burst"]["half_life"] = H
    lo, hi = pr["vol_m_range"]
    mm = int(P.stream(seed, "comp:meas").integers(lo, hi + 1))
    chi = P.stream(seed, "meas/p0#eps", redraw.get("meas/p0", 0)).chisquare(mm, n)
    e = np.log(chi / mm) - (special.digamma(mm / 2) - math.log(mm / 2))
    comp["meas"] = _lin(e[None], ["meas/p0"], [1], [1], [float(special.polygamma(1, mm / 2))])
    comp["meas"]["m"] = mm
    own = {"var": sd ** 2, "filter": ([1.0, -0.5 ** (dt / hl_days[1])], [1.0])}
    return comp, mm, own, ses


def _panel(seed, m, n, n0, P2, own, redraw, tday, hp, news=None):
    """The dynamic factor panel's common factor (3.7), drawn with the target: a component loads0 * F(t - lag0) with
    F of unit stationary variance and its own jumps. kind "distinct" (F an AR(1) with its own half-life; the target
    lags by 1-3 rows in panel_target_lag of cases), "equal" (F has the own component's filter), "zero" (loads0 = 0).
    Task 12 fix round 1: own_share s is measured against the target's whole own part, everything but the factor,
    in one-step news, as drivers are scaled: loads0^2 * (F's innovation variance, 1 / psi2) = (1 - s) / s * news, with
    news the expected one-step news of every other non-driver component (_expected_news). Returns (component, info)
    or None."""
    V4, pr = m["params"]["v9_series"], m["params"]
    g = P.stream(seed, "panel")
    if choice(g, m, "panel") != "panel":
        return None
    kind = choice(g, m, "panel_kind")
    s = float(g.uniform(*pr["own_share"]))
    PK = pr["panel_key"]  # Task 22: near-identical panels (stations on one line), from streams of their own
    near = kind != "zero" and bool(P.stream(seed, "panel:near").random() < float(PK.get("near_identical_share", 0.0)))
    if near:
        s = float(P.stream(seed, "panel:near:own").uniform(*PK["near_own_share"]))
    lag0 = 0
    # 3.7: the target lags in panel_target_lag["lag"] (30%) of all panel worlds, and only distinct panels lag, so
    # within distinct the probability is that share over panel_kind["distinct"] (0.3 / 0.7)
    w_dist = m["shares"]["panel_kind"]["distinct"]
    p_lag = m["shares"]["panel_target_lag"]["lag"] / w_dist if w_dist > 0 else 0.0  # no distinct panels: no lag
    if p_lag > 1 + 1e-12:
        raise ValueError("shares.panel_target_lag['lag'] exceeds shares.panel_kind['distinct']")
    if kind == "distinct" and g.random() < p_lag:
        lo, hi = pr["panel_target_lag_rows"]
        lag0 = int(g.integers(lo, hi + 1))
    if near:  # stations on one line move on the same row (the lag draws above keep their stream positions)
        lag0 = 0
    if kind == "equal":
        ar, ma = (np.asarray(f, float) for f in own["filter"])
        hl = None
    else:
        hl = max(1.0, float(E6.logu(g, *V4["panel_factor_halflife_long_periods_logu"])) * P2)
        ar, ma = np.array([1.0, -0.5 ** (1 / hl)]), np.array([1.0])
    se2 = 1.0 / _psi2(ar, ma)  # innovation variance of a unit-variance factor
    js = float(g.uniform(*V4["panel_factor_jump_share"]))
    jr = float(E6.logu(g, *V4["panel_factor_jump_rate_logu"]))
    X, names, pv = _gauss_parts(seed, g, m, "factor", n, n0, math.sqrt(se2 * (1 - js)), redraw, tday, hp)
    X = np.vstack([X, math.sqrt(se2 * js) * _unit_jumps(seed, "factor/jump", n, n0, jr, redraw)[None]])
    names, pv = names + ["factor/jump"], np.r_[pv, se2 * js]
    loads0 = 0.0 if kind == "zero" else math.sqrt((1 - s) / s * news * _psi2(ar, ma))  # Task 12 fix round 1
    mal = np.r_[np.zeros(lag0), ma]
    if not (len(ar) == 2 and len(ma) == 1):  # an ARMA own filter (the noise's): started at zero, as the noise is
        zi_t, zi_f = None, None
    else:  # an AR(1): stationary start, with lag0 pre-sample innovations for the lagged copy
        gi = P.stream(seed, "init:factor")
        phi = -ar[1]
        f_pre = gi.normal(0, 1.0)  # F at row -lag0 - 1
        e_pre = gi.normal(0, math.sqrt(se2), lag0)  # innovations of rows -lag0 .. -1
        f_last = f_pre
        for e in e_pre:
            f_last = phi * f_last + e
        zi_t = lfiltic(mal, ar, [f_pre], e_pre[::-1]) if lag0 else np.array([phi * f_pre])
        zi_f = np.array([phi * f_last])
    c = _lin(X, names, ar, mal, pv, zi=zi_t, gain=np.full(n, loads0))
    F = _lin(X, names, ar, ma, pv, zi=zi_f)["values"]
    info = {"loads0": loads0, "lag0": lag0, "kind": kind, "own_share": s, "own_var": own["var"], "half_life": hl,
            "near": near,
            "ar": ar, "ma": ma, "factor": F, "news0": news, "zi_f": zi_f}  # news0, zi_f: Task 12 (the other keys)
    return c, info


def _key_seasonal(key, comp, n):
    """Task 22: a key of a panel that shares the target's calendar and seasonal profile (key["seas_gain"] set, by
    panel.sample) carries the target's seasonal and calendar components times that gain instead of its own. Made
    before the key's own news is measured, so the factor is scaled against what the key carries."""
    sg = key.get("seas_gain")
    if sg is None:
        return comp
    T = key["target"]
    for nm in [c for c in comp if c.startswith("seas") or c == "calendar"]:
        del comp[nm]
    for nm in [c for c in T["comp"] if c.startswith("seas") or c == "calendar"]:
        c = dict(T["comp"][nm])
        c["values"] = float(sg) * np.asarray(c["values"])[:n]
        if "gain" in c:
            g_ = np.asarray(c["gain"], float)
            c["gain"] = float(sg) * (g_[:n] if g_.ndim else g_)
        comp[nm] = c
    return comp


def _key_shared(key, comp, n, news):
    """Task 12: the parts another key of a panel world shares with the target (3.7). key["target"] is the target
    world: the key loads on its factor F, unlagged, with loads^2 / psi2 = (1 - s) / s * news (news the key's own
    non-driver one-step news, s = key["own_share"]), and carries each target driver i times key["drv_gain"][i].
    Returns (comp, panel info, drivers)."""
    T, s = key["target"], float(key["own_share"])
    tp, fc = T["panel"], T["comp"]["factor"]
    loads = math.sqrt((1 - s) / s * news * _psi2(tp["ar"], tp["ma"]))
    comp["factor"] = _lin(fc["parts"][:, :n], fc["names"], tp["ar"], tp["ma"], fc["pvar"][:], zi=tp["zi_f"],
                          gain=np.full(n, loads))
    drivers = []
    for info, a in zip(T["drivers"], key["drv_gain"]):
        c = dict(T["comp"][info["name"]])
        c["gain"], c["values"] = a * np.asarray(c["gain"])[:n], a * c["values"][:n]
        comp[info["name"]] = c
        drivers.append(dict(info, gain=a * info["gain"], key_gain=float(a)))
    pan = {"key": True, "loads": loads, "own_share": s, "news0": news, "kind": tp["kind"], "lag0": 0,
           "factor": tp["factor"][:n]}
    return comp, pan, drivers


def respond(resp, d):
    """A driver's response f(d): linear sign * (d - k), hinge max(sign * (d - k), 0), v_shape sign * |d - k|,
    saturating sign * tanh((d - k) / w), step sign * 1{d > k}."""
    k, s, kind = resp["k"], resp["sign"], resp["kind"]
    if kind == "linear":
        return s * (d - k)
    if kind == "hinge":
        return np.maximum(s * (d - k), 0.0)
    if kind == "v_shape":
        return s * np.abs(d - k)
    if kind == "saturating":
        return s * np.tanh((d - k) / resp["w"])
    if kind == "step":
        return s * (np.asarray(d) > k).astype(float)
    raise KeyError(f"unknown response {kind!r}")


def _sub_psi(c, j, h):
    for sub in c["subs"]:
        if j in sub["idx"]:
            imp = np.zeros(h)
            imp[0] = 1.0
            return lfilter(sub["ma"], sub["ar"], imp)
    raise IndexError(j)


def driver_contrib(c, j, h=1):
    """Part j's contribution to a driver component at each row through its innovations of the last h rows:
    gain_t * (f(d_t) - f(d_t - r_t)), r the part's response in d to those innovations (exact for a linear
    response, where it is gain_t * sign * r_t)."""
    r = lfilter(_sub_psi(c, j, h), [1.0], c["parts"][j])
    d = c["d"]
    return c["gain"] * (respond(c["resp"], d) - respond(c["resp"], d - r))


_MC_TERMS = 16  # innovations drawn from their own law before a Gaussian remainder (sub-processes with jumps)


def _driver_mc(G, laws, M):
    """M draws of a driver's stochastic part at a row and of each part's innovation at that row, from each
    sub-process's stationary law: an AR(1) with Gaussian parts exactly; with jumps, its last _MC_TERMS innovations
    from their own laws plus the Gaussian remainder of the stationary variance; spells from the two-state chain
    (stationary previous state, then one transition). Returns (D, [x_j])."""
    D, xs = np.zeros(M), []

    def draw(law):
        if law[0] == "gauss":
            return G.normal(0, math.sqrt(law[1]), M)
        return math.sqrt(law[1] / law[2]) * G.normal(0, 1, M) * (G.random(M) < law[2])

    for lw in laws:
        if lw["kind"] == "spell":
            pi, lam, amp = lw["pi"], lw["lam"], lw["amp"]
            Sp = (G.random(M) < pi).astype(float)
            St = np.where(Sp > 0, G.random(M) < 1 - lw["p_off"], G.random(M) < lw["p_on"]).astype(float)
            D += amp * (St - pi)
            xs.append(amp * (St - pi - lam * (Sp - pi)))
            continue
        phi, var, pl = lw["phi"], lw["var"], lw["parts"]
        cur = [draw(p) for p in pl]
        xs.extend(cur)
        D += sum(cur)
        se2 = sum(p[1] for p in pl)
        if all(p[0] == "gauss" for p in pl):
            D += G.normal(0, math.sqrt(max(var - se2, 0.0)), M)
            continue
        for k in range(1, _MC_TERMS + 1):
            D += phi ** k * sum(draw(p) for p in pl)
        D += G.normal(0, math.sqrt(var * phi ** (2 * (_MC_TERMS + 1))), M)
    return D, xs


def _driver(seed, m, i, n, n0, tday, tspan, dt, subdaily, redraw, hp):
    """Driver i before its strength is set: d = slow AR(1) (half-life log-uniform 6 hours - 30 days) [+ a fast AR(1)
    with half-life under 12 rows, or jumps in the slow part] [+ spells: a two-state Markov level, linear with
    martingale-difference innovations] [+ its own daily and annual cycle], stochastic variance 1. The component's
    values are gain * class_t * f(d) (gain set by sample). Returns (component, info); info["a"] is the expected
    one-step news per unit gain (Monte Carlo on the driver's own law over the scored span, _driver_mc)."""
    V4, pr = m["params"]["v9_series"], m["params"]
    name = f"drv{i}"
    g = P.stream(seed, "comp:" + name)
    hours = float(E6.logu(g, *pr["driver_halflife_hours"]))
    H = hours / (24 * dt)
    fast = choice(g, m, "driver_fast") == "fast"
    cyc = choice(g, m, "driver_cycle") == "cycle"
    spells = choice(g, m, "driver_spells") == "spells"
    by_class = choice(g, m, "driver_by_class") == "differs"
    kind = choice(g, m, "driver_response")
    fast_kind = ("jumps" if g.random() < V4["p_driver_fast_jumps"] else "ar") if fast else None
    f_fast = float(g.uniform(*V4["driver_fast_share"])) if fast else 0.0
    f_sp = float(g.uniform(*V4["driver_spell_share"])) if spells else 0.0
    v_f = f_fast if fast_kind == "ar" else 0.0
    cap = V4["driver_fast_spell_var_cap"]
    if v_f + f_sp > cap:
        v_f, f_sp = (cap * v_f / (v_f + f_sp), cap * f_sp / (v_f + f_sp))
    v_s = 1.0 - v_f - f_sp
    subs, Xs, names, pv = [], [], [], []

    laws = []  # each sub-process's law, for the Monte Carlo of its expected news

    def add(sub_name, c, law):
        k0 = sum(len(x) for x in Xs)
        subs.append({"name": sub_name, "ar": c["ar"], "ma": c["ma"], "zi": c["zi"], "zf": c["zf"],
                     "values": c["values"], "idx": list(range(k0, k0 + len(c["parts"]))),
                     "half_life": c.get("half_life")})
        laws.append(law)
        Xs.append(c["parts"])
        names.extend(c["names"])
        pv.extend(c["pvar"])

    def ar_law(c, var, jrate=None):
        pl = [("gauss", float(p)) for p in c["pvar"]]
        if jrate is not None:  # the last part is the unit-rate-normalised jump part
            pl[-1] = ("jump", pl[-1][1], jrate)
        return {"kind": "ar", "phi": float(-c["ar"][1]), "var": var, "parts": pl}

    ex, jr = None, None
    if fast_kind == "jumps":
        jr = float(E6.logu(g, *V4["driver_jump_rate_logu"]))
        ex = (_unit_jumps(seed, f"{name}/slow/jump", n, n0, jr, redraw), f"{name}/slow/jump")
    c = _ar1(seed, g, m, f"{name}/slow", n, n0, v_s, 0.5 ** (1 / H), redraw, tday, hp, extra=ex,
             extra_share=f_fast if ex else 0.0)
    add("slow", c, ar_law(c, v_s, jr))
    if fast_kind == "ar":
        Hf = float(E6.logu(g, V4["driver_fast_halflife_rows_min"], pr["driver_fast_halflife_rows_max"]))
        c = _ar1(seed, g, m, f"{name}/fast", n, n0, v_f, 0.5 ** (1 / Hf), redraw, tday, hp)
        add("fast", c, ar_law(c, v_f))
    mu = 0.0
    if spells:
        p_off = min(dt / float(E6.logu(g, *V4["driver_spell_on_days_logu"])), V4["driver_spell_switch_max"])
        p_on = min(dt / float(E6.logu(g, *V4["driver_spell_off_days_logu"])), V4["driver_spell_switch_max"])
        lam, pi = 1 - p_on - p_off, p_on / (p_on + p_off)
        amp = float(g.choice([-1.0, 1.0])) * math.sqrt(f_sp / (pi * (1 - pi)))
        pn = f"{name}/spell/p0"
        U = P.stream(seed, pn + "#u", redraw.get(pn, 0)).random(n)
        s0 = float(P.stream(seed, "init:" + pn).random() < pi)
        S = _spell_chain_nb(U, s0, p_on, p_off)
        Sm = np.r_[s0, S[:-1]]
        u = amp * (S - (pi + lam * (Sm - pi)))
        mu = amp * pi
        c = _lin(u[None], [pn], [1, -lam], [1], [f_sp * (1 - lam ** 2)], zi=[lam * amp * (s0 - pi)])
        add("spell", c, {"kind": "spell", "pi": pi, "lam": lam, "amp": amp, "p_on": p_on, "p_off": p_off})
    cy = {"daily": None, "annual": None}
    if cyc:
        if subdaily:
            cy["daily"] = (float(E6.logu(g, *V4["driver_cycle_daily_logu"])), float(g.uniform(0, 2 * np.pi)))
        cy["annual"] = (float(E6.logu(g, *V4["driver_cycle_annual_logu"])), float(g.uniform(0, 2 * np.pi)))

    def det(t):
        v = np.full(len(t), mu)
        if cy["daily"]:
            v += cy["daily"][0] * np.cos(2 * np.pi * t + cy["daily"][1])
        if cy["annual"]:
            v += cy["annual"][0] * np.cos(2 * np.pi * t / 365.25 + cy["annual"][1])
        return v

    cls = None
    if by_class:
        cls = "hour" if (subdaily and g.random() < V4["p_driver_class_hour"]) else "weekday"
    r_cls = float(E6.logu(g, *V4["driver_class_factor_logu"])) if by_class else 1.0

    def cfac(t):
        if cls is None:
            return np.ones(len(t))
        h0, h1 = V4["driver_class_hours"]
        hr = np.floor(_tod(t) * 24 + 1e-6)  # the row's hour, robust to float error on the step grid
        on = ((hr >= h0) & (hr < h1)) if cls == "hour" else _weekday(t) > 0
        return np.where(on, r_cls, 1.0)

    var_cyc = sum(c[0] ** 2 / 2 for c in (cy["daily"], cy["annual"]) if c is not None)
    sd_d = math.sqrt(1.0 + var_cyc)
    z = float(g.uniform(*V4["driver_threshold_z"]))
    resp = {"kind": kind, "sign": float(g.choice([-1.0, 1.0])), "k": mu if kind == "linear" else mu + z * sd_d,
            "w": sd_d * float(E6.logu(g, *V4["driver_saturation_width_logu"]))}
    X = np.vstack(Xs)
    pv = np.asarray(pv, float)
    d = det(tday) + sum(s["values"] for s in subs)
    # expected one-step news per unit gain, E_t[class_t^2 sum_j (f(d_t) - f(d_t - x_j,t))^2], by Monte Carlo on the
    # driver's own law (spells two-state, jumps as jumps) at rows drawn over the scored span, on its own stream
    G = P.stream(seed, "mc:" + name)
    M = int(V4["driver_mc_draws"])
    tt = tspan[G.integers(0, len(tspan), M)]
    D, xs = _driver_mc(G, laws, M)
    D = D + det(tt)
    c2 = cfac(tt) ** 2
    a = float(sum(np.mean(c2 * (respond(resp, D) - respond(resp, D - x)) ** 2) for x in xs))
    comp = {"kind": "driver", "parts": X, "names": names, "subs": subs, "det": det(tday), "d": d, "state": d,
            "resp": resp, "cls": cfac(tday), "base": respond(resp, d), "pvar": pv, "ar": None, "ma": None,
            "zf": {s["name"]: s["zf"] for s in subs}, "weights": pv / pv.sum(), "scale": None, "params": None,
            "part_sig": None}
    info = {"name": name, "half_life": H, "half_life_hours": hours, "response": kind, "fast": fast,
            "fast_kind": fast_kind, "cycle": cyc, "spells": spells, "by_class": cls, "class_factor": r_cls,
            "a": a,
            # Task 10: the deterministic part's law (mean, daily and annual (amplitude, phase) or None), so a text
            # issuer can take thresholds from the driver's unconditional distribution without using realised rows
            "law": {"mu": mu, "daily": cy["daily"], "annual": cy["annual"]}}
    return comp, info


def _expected_news(comp, B, egain):
    """Expected one-step news variance per row of every non-driver stochastic component (a constant of the
    parameters and of rows before the scored ones, so it does not change when the world is cut or extended)."""
    tot = 0.0
    for name, c in comp.items():
        if c["kind"] in ("deterministic", "driver") or len(c["parts"]) == 0:
            continue
        pv = c.get("pvar")
        if pv is None:
            pv = c["scale"] ** 2 * np.asarray(c["weights"], float)
        pv = float(np.sum(pv))
        if c["kind"] == "amplitude":
            tot += pv * float(np.mean(c["profile"][:B] ** 2))
            continue
        f0 = (c["ma"][0] / c["ar"][0]) ** 2
        if c.get("gain") is None:
            g2 = 1.0
        elif name in egain:
            g2 = egain[name]
        else:
            g2 = float(np.mean(np.asarray(c["gain"])[:B] ** 2))
        tot += f0 * g2 * pv
    return tot


def _obs_count_mean(sub, c, kap, zero, trials, v):
    """E[y | latent v] of a count observation: (1 - zero) * exp(eta), or trials * expit(eta) for the binomial."""
    eta = np.clip(c + kap * np.asarray(v, float), -20, 15)
    if sub == "bounded":
        return trials * special.expit(eta)
    return (1 - zero) * np.exp(eta)


class Components(dict):
    """A world's components by name. Asking for one the world lacks raises a KeyError that says so; in particular a
    volatility world has none of v8's components (no "noise", "trend", seasonal terms, shifts or outliers): its
    stochastic own components are vol_h, vol_d, vol_w (and vol_burst, meas)."""

    def __init__(self, comp=(), family="regular"):
        super().__init__(comp)
        self.family = family

    def __missing__(self, key):
        extra = " (volatility worlds have no v8 components, 'noise' included)" if self.family == "vol" else ""
        raise KeyError(f"no component {key!r} in this {self.family} world{extra}; it has {sorted(self)}")


def _obs_count(sub, c, kap, zero, trials, U, v):
    eta = np.clip(c + kap * v, -20, 15)
    u = U[1][:len(v)]
    if sub == "bounded":
        return stats.binom.ppf(u, trials, special.expit(eta))
    y = stats.poisson.ppf(u, np.exp(eta))
    if sub == "zero_inflated":
        y = np.where(U[0][:len(v)] < zero, 0.0, y)
    return y


def _snr(seed, m, noise, seas_span, sig, C, family):
    """Higher signal to noise (3.3): in p_high_snr of regular and count worlds with seasonality, the noise is scaled
    down so its innovation sd C is a log-uniform fraction (innovation_sd_min_frac_of_seasonal_range, 1%, to
    snr_frac_max) of the seasonal range (max - min over the drawn length of the sum of the seasonal profiles), when
    it is above that fraction already. Parts, conditional scale, values and sig are scaled together (so the outliers,
    sized by sig, shrink with it). A constant of the parameters and the drawn length. Returns (sig, C)."""
    V4, pr = m["params"]["v9_series"], m["params"]
    g = P.stream(seed, "comp:snr")
    on = g.random() < V4["p_high_snr"]
    r = float(E6.logu(g, pr["innovation_sd_min_frac_of_seasonal_range"], V4["snr_frac_max"]))
    R = float(np.ptp(seas_span)) if len(seas_span) else 0.0
    noise["snr"] = {"on": False, "frac": r, "range": R, "factor": 1.0}
    if family == "vol" or not on or R <= 0 or C <= r * R:
        return sig, C
    f = r * R / C
    for k in ("parts", "part_sig", "state", "values", "zf"):
        noise[k] = noise[k] * f
    noise["scale"] = noise["scale"] * f
    noise["snr"].update(on=True, factor=f)
    return sig * f, C * f


def _additions(seed, m, comp, family, step, n, n0, B, tday, tspan, P2, redraw, hp, C, K, session, key=None):
    """Task 4's components of one world, added to (or, for the volatility family, replacing) v8's: returns
    (comp, sig or None, extra keys of the world)."""
    V4, pr = m["params"]["v9_series"], m["params"]
    dt = STEPS[step]
    subdaily, subhourly = step_class(step) != "daily", step_class(step) == "subhourly"
    out = {"session": session}
    sig, egain = None, {}
    if family == "vol":
        comp, mm, own, out["session"] = _vol_family(seed, m, n, n0, tday, dt, subdaily, subhourly, redraw, hp)
        out["vol_m"] = mm
    else:
        nz = comp["noise"]
        own = {"var": C ** 2 * _psi2(nz["ar"], nz["ma"]), "filter": (nz["ar"], nz["ma"])}
        egain["outlier"] = (C / K) ** 2  # the outliers' gain is sig: E[sig^2] = (C / K)^2
        if subhourly:
            comp["burst"] = _burst(seed, m, n, C, redraw)
            gs = P.stream(seed, "comp:session")
            lv = [float(gs.choice([-1.0, 1.0])) * C * float(E6.logu(gs, *V4["session_level_logu"])) for _ in range(2)]
            comp["session"] = _det(_bumps(session, tday, lv[0], lv[1], True))
        if subdaily and "seas_day" in comp:
            si = _seas_inter(seed, m, tday, comp["seas_day"]["amp"])
            if si is not None:
                comp["seas_inter"] = si
    seas_prof = comp["seas_day"]["profile"] if (family != "vol" and subdaily and "seas_day" in comp) else None
    dates, rel_hour, cal = _calendar(seed, m, tday, dt, C if family != "vol" else 1.0, family, seas_prof)
    if cal is not None:
        comp["calendar"] = _det(cal)
    if family == "vol" and dates:
        comp["vol_rel"] = _release_bursts(seed, m, tday, dt, dates, rel_hour)
    if key is not None:
        comp = _key_seasonal(key, comp, n)
    O0 = _expected_news(comp, B, egain)  # Task 12 fix round 1: the factor is scaled against it
    if key is not None:  # Task 12: another key of a panel world (the target's factor and drivers, per-key gains)
        comp, out["panel"], drivers = _key_shared(key, comp, n, O0)
        S = float("nan")
    else:
        pan = _panel(seed, m, n, n0, P2, own, redraw, tday, hp, news=O0)
        out["panel"] = None
        if pan is not None:
            comp["factor"], out["panel"] = pan
    O = _expected_news(comp, B, egain)
    if key is None:
        g = P.stream(seed, "drivers")
        nd = int(choice(g, m, "drivers_n"))
        S = float(g.uniform(*pr["driver_strength"]))
        split = g.dirichlet(np.full(nd, float(V4["driver_split_alpha"]))) if nd > 1 else np.ones(nd)
        drivers = []
        for i in range(nd):
            c, info = _driver(seed, m, i, n, n0, tday, tspan[B:], dt, subdaily, redraw, hp)  # MC over the scored span
            share = float(split[i] * S)
            gain = math.sqrt(share * O / ((1 - S) * info["a"])) if (info["a"] > 1e-12 and S < 1) else 0.0
            c["gain"] = gain * c["cls"]
            c["values"] = c["gain"] * c["base"]
            info.update(gain=gain, share=share)
            comp[info["name"]] = c
            drivers.append(info)
    out.update(drivers=drivers, driver_share=S, calendar_dates=dates, calendar_release_hour=rel_hour, own=own,
               expected_news=O)
    if family == "vol":
        sig = np.full(n, math.sqrt(O))  # the family's one-step innovation sd, for sizing effects
    return comp, sig, out


def _family_obs(seed, m, family, n, out, xb):
    """The observation of the volatility (y = c + x, x in log-variance units, measurement noise in x) and count
    families (Poisson, zero-inflated Poisson or binomial on per-row uniforms, so effects move counts coherently).
    Counts: log intensity (logit of the probability) c + kap * (x - x0), x0 the latent's mean over the burn-in rows
    and kap a log-uniform factor over the larger of its sd there and the own component's sd (rows before the scored
    ones, so a cut or extended world keeps them)."""
    V4 = m["params"]["v9_series"]
    if family == "vol":
        c0 = float(P.stream(seed, "obs:vol").uniform(*V4["vol_level"]))
        ob = partial(_obs_add, c0, 1.0)
        return ob, ob, {"kind": "vol", "c": c0, "scale": 1.0, "m": out["vol_m"]}, "logmeanexp"
    g = P.stream(seed, "obs:count")
    sub = choice(g, m, "count_kind")
    x0 = float(np.mean(xb))
    kap = float(E6.logu(g, *V4["count_kap_logu"])) / max(float(np.std(xb)), math.sqrt(out["own"]["var"]), 1e-9)
    mean_count = float(E6.logu(g, *V4["count_mean_logu"]))
    p_mean = float(g.uniform(*V4["count_p_mean"]))
    trials = max(1, int(round(float(E6.logu(g, *V4["count_trials_logu"])))))
    zero = float(g.uniform(*V4["count_zero_share"]))
    if sub == "bounded":
        c0, zero = float(special.logit(p_mean)), 0.0
    else:
        c0, trials = math.log(mean_count), None
        zero = zero if sub == "zero_inflated" else 0.0
    U = np.vstack([P.stream(seed, "obs:count#zero").random(n),
                   np.clip(P.stream(seed, "obs:count#u").random(n), 1e-12, 1 - 1e-12)])
    return (partial(_obs_count, sub, c0 - kap * x0, kap, zero, trials, U),
            partial(_obs_count_mean, sub, c0 - kap * x0, kap, zero, trials),
            {"kind": "count", "sub": sub, "c": c0 - kap * x0, "kap": kap, "zero": zero, "trials": trials, "x0": x0},
            "mean")


def _gaps(seed, m, irreg, N0, dt, family):
    """Gaps of up to two weeks (missing runs, log-uniform from gap_min_days); no rounding on the count and
    volatility families."""
    V4, pr = m["params"]["v9_series"], m["params"]
    if family != "regular":
        irreg["round"] = None
    g = P.stream(seed, "irreg:gaps")
    irreg["gaps"] = []
    if g.random() < V4["p_gap"]:
        lo, hi = V4["gap_count"]
        for _ in range(int(g.integers(lo, hi + 1))):
            s0 = int(g.integers(0, N0))
            days = float(E6.logu(g, V4["gap_min_days"], pr["gap_max_days"]))
            irreg["gaps"].append((s0, int(min(max(1, round(days / dt)), max(1, N0 // 5)))))


def sample(rng, m, stage="mix", step=None, redraw=None, rows=None, key=None):
    """One latent world. rng: a Generator (one draw gives the world seed) or an int seed. m: the manifest.
    stage: short / long / mix (half each, v8's) / vlong (hourly). step: a steps.STEPS name; None draws it from
    shares.step. redraw: {part name: salt} re-runs those parts. rows: scored rows to build (default the drawn
    length N). The world's constants that v8 ties to its length (trend slope, changepoint times, seasonal
    normalisation, the times of counted level shifts and variance regimes) are fixed by the drawn length, and row t
    depends on nothing drawn for later rows, so a world with rows = r is the first BURN + r rows of the same world
    with more rows: cut at an issue time, or extended past N.

    Returns x (the latent series over BURN + N rows), BURN, N, step, tday, obs (latent -> observed), obs_params,
    agg ("mean" for an additive observation, "logmeanexp" for a multiplicative one), comp (name -> values, parts
    (k x (BURN + N)), names, ar, ma, zf, ...), sig (the noise's conditional scale, median about 1), family, seed, irreg
    (rounding, stale and missing runs, applied by compose), P1, P2.

    Task 4 adds: family ("regular", "vol", "count"); drivers (list of dicts: name in comp, half_life in rows,
    response, gain, fast, ...); driver_share; panel (None or {loads0, lag0, kind, factor, ...}); calendar_dates (each
    with name, doy, level, profile, burst and rows, its occurrences as runs [r0, r1) over BURN + N; Task 9 emits
    them as scheduled releases); calendar_release_hour; session; own; expected_news; irreg["gaps"]; obs_mean.

    obs and obs_mean. `obs` makes the truth: for a count world it samples the counts from the world's own per-row
    uniforms, so it must never be used to build anything an observer reports. A base, issuer or band that maps a
    latent forecast to the observed scale uses `obs_mean` (E[y | latent], deterministic; equal to obs for the
    regular and volatility families).

    Volatility worlds have no "noise" (nor any of v8's components); comp is a Components dict whose missing keys
    raise a KeyError that says so.

    Driver strength. driver_share is the drawn target for the drivers' share of one-step news, met in expectation
    (gains are set from expected news, never realised news, so rows stay causal). A world's realised share differs
    from it; labels that need a world's actual share (Task 14's information labels) must use the realised
    held.news on the world, not driver_share.

    key (Task 12): {"target": the target world, "own_share": s, "drv_gain": [a_i]} makes this world another key of
    the target's panel: the target's step, stage, family, drawn length and timestamps; its own structural components
    from its own seed; no factor or drivers of its own, but the target's factor (unlagged, scaled to own share s
    against this world's own one-step news) and drivers (times a_i). driver_share is then nan; panel is
    {key: True, loads, own_share, news0, kind, lag0: 0, factor}."""
    V = m["params"]["v8_series"]
    T = None if key is None else key["target"]  # Task 12
    if T is not None:
        step = T["step"]
    seed = P.world_seed(rng)
    redraw = dict(redraw or {})
    gw = P.stream(seed, "world")
    if step is None:
        step = choice(gw, m, "step")
    if step not in STEPS:
        raise KeyError(f"unknown step {step!r}")
    dt = STEPS[step]
    st = stage if stage != "mix" else ("long" if gw.random() < V["stage_mix_long"] else "short")
    if stage == "mix" and step == "1h" and choice(P.stream(seed, "world:long"), m, "long_world") == "long":
        st = "vlong"  # Task 4: longer series for 10% of hourly worlds (3.3)
    family = FAMILIES[choice(P.stream(seed, "family"), m, "series_family")]  # Task 4
    if T is not None:
        st, family = T["stage"], T["family"]  # Task 12
    N0 = int(E6.logu(gw, *stage_rows(step, st, m)))  # the drawn length: fixes the world's length-tied constants
    N0 = N0 if T is None else T["N0"]  # Task 12
    N = N0 if rows is None else int(rows)
    P1, P2, (ph1, _) = periods(step)
    BURN = int(V["burn_rows"])
    n, n0 = N + BURN, N0 + BURN
    t0 = gw.uniform(0, V["tday_start_years"] * 365.25)
    tgrid = math.floor(t0 / dt) * dt  # rows start on the step's grid (daily: day starts)
    tgrid = tgrid if T is None else float(T["tday"][0])  # Task 12: the target's timestamps
    tday = tgrid + np.arange(n) * dt
    tspan = tgrid + np.arange(n0) * dt
    subdaily = step_class(step) != "daily"
    comp = {}

    # ---- structure: trend, changepoints (over the drawn length, as v8)
    u = np.arange(n) / n0
    g = P.stream(seed, "comp:trend")
    comp["trend"] = _det(g.normal(0, E6.logu(g, *V["trend_sd_logu"])) * u)
    g = P.stream(seed, "comp:cp")
    if g.random() < V["p_cp"]:
        lo, hi = V["cp_count"]
        v = np.zeros(n)
        for cp in g.uniform(0, 1, int(g.integers(lo, hi + 1))):
            v += g.normal(0, E6.logu(g, *V["cp_sd_logu"])) * np.maximum(u - cp, 0)
        comp["cp"] = _det(v)

    def multi(g, kind):
        k = P.n_parts(g, m)
        return [P.params(g, m, kind) for _ in range(k)], P.dirichlet_weights(g, m, k)

    # ---- random walk and slow level (Gaussian parts)
    g = P.stream(seed, "comp:rw")
    if g.random() < V["p_rw"]:
        s = E6.logu(g, *V["rw_sd_logu"])
        pl, w = multi(g, "gauss")
        comp["rw"] = _stochastic(seed, "rw", n, n0, pl, w, s, [1, -1], [1], redraw, tday, ph1)
    g = P.stream(seed, "comp:slow")
    if g.random() < V["p_slow"]:
        phl = g.uniform(*V["slow_phi"])
        s = E6.logu(g, *V["slow_sd_logu"])
        pl, w = multi(g, "gauss")
        comp["slow"] = _stochastic(seed, "slow", n, n0, pl, w, s, [1, -phl], [1], redraw, tday, ph1)

    # ---- seasonality
    if subdaily:
        seas = list(zip(V["seas_periods_subdaily"], V["p_seas_subdaily"]))
    else:
        seas = list(zip(V["seas_periods_daily"], V["p_seas_daily"]))
    seas_span = np.zeros(n0)  # Task 4
    for per, p in seas:
        name = SEAS_NAMES.get(float(per), f"seas_{per:g}")
        g = P.stream(seed, "comp:" + name)
        if g.random() >= p:
            continue
        lo, hi = V["seas_harmonics_short"] if per < V["seas_long_period_min_days"] else V["seas_harmonics_long"]
        nh = int(g.integers(lo, hi + 1))
        coef = [(g.normal(0, 1) / j ** g.uniform(*V["seas_decay_pow"]), g.uniform(0, 2 * np.pi)) for j in range(1, nh + 1)]
        prof = lambda t: sum(a * np.cos(j * 2 * np.pi * t / per + ph) for j, (a, ph) in enumerate(coef, 1))
        V4w = m["params"]["v9_series"]
        gb = P.stream(seed, "comp:seas_week:block")
        block = float(per) == 7.0 and gb.random() < float(V4w.get("p_week_block", 0.0))
        if block:
            # Task 22: a weekday block (five near-equal weekdays, a weekend step down) with a small harmonic ripple;
            # real weekly patterns (transit, demand) are this shape, which random harmonics rarely make
            rip, base = float(V4w["week_block_ripple"]), prof
            sb = max(float(np.std(base(np.arange(7.0)))), 1e-9)
            prof = lambda t, base=base, sb=sb, rip=rip: (-((np.floor(t) % 7 >= 5).astype(float) - 2 / 7) / 0.4518
                                                         + rip * base(t) / sb)
        # v8 scales the profile to a drawn sd over the world's rows; that sd is a constant of the drawn length
        # (a partial yearly cycle on a short series keeps v8's size), so later rows never change earlier ones
        ps = prof(tspan)
        sdv, amp = max(ps.std(), 1e-9), float(E6.logu(g, *V["seas_amp_logu"]))
        if block:  # a weekday block is a strong weekly pattern: its amplitude times a boost (own stream)
            amp *= float(E6.logu(gb, *V4w["week_block_amp_logu"]))
        sv = prof(tday) / sdv * amp
        spn = ps / sdv * amp  # Task 4: the profile over the drawn length (the signal-to-noise floor's range)
        if subdaily and per == 1.0 and g.random() < V["p_weekend"]:
            wf = g.uniform(*V["weekend_factor"])
            sv = sv * np.where(np.floor(tday) % 7 >= 5, wf, 1.0)
            spn = spn * np.where(np.floor(tspan) % 7 >= 5, wf, 1.0)
        seas_span += spn
        if g.random() < V["p_seas_amp_walk"]:
            c = _stochastic(seed, name, n, n0, [P.params(g, m, "gauss")], [1.0], V["seas_amp_walk_sd"], [1, -1], [1],
                            redraw, tday, ph1, kind="amplitude")
            c["profile"] = sv
            c["values"] = sv * np.exp(c["state"])
            comp[name] = c
        else:
            comp[name] = _det(sv)
            comp[name]["profile"] = sv
        comp[name]["amp"] = amp  # Task 4: the drawn sd of the profile over the drawn length

    # ---- level shifts
    g = P.stream(seed, "comp:shift")
    if g.random() < V["p_shift"]:
        pj = P.jump_only({"count": list(V["shift_count"]), "size": "normal", "size_logu": list(V["shift_sd_logu"])})
        comp["shift"] = _stochastic(seed, "shift", n, n0, [pj], [1.0], P.v8_scale(pj, n0), [1, -1], [1], redraw, tday,
                                    ph1)

    # ---- ARMA + seasonal-AR noise
    g = P.stream(seed, "comp:noise")
    a = np.array([1.0])
    if g.random() < V["p_ar"]:
        p1 = g.uniform(*V["ar_p1"])
        p2 = g.uniform(*V["ar_p2"]) if g.random() < V["p_ar2"] else 0.0
        if np.any(np.abs(np.roots([1, -p1, -p2])) >= V["ar_root_max"]):
            p2 = 0.0
        a = np.array([1, -p1, -p2])
    V4n = m["params"]["v9_series"]
    gs = P.stream(seed, "comp:noise:smooth")  # Task 22: smooth noise (its own stream, so no other draw moves)
    f_smooth = 1.0
    if gs.random() < float(V4n.get("p_smooth_noise", 0.0)):
        rho = float(gs.uniform(*V4n["smooth_noise_root"]))  # AR(2) with a double root: smooth deviations
        a = np.array([1, -2 * rho, rho * rho])
        # Task 22 round 6: the double root's stationary variance per unit innovation, (1 + r^2) / (1 - r^2)^3, is
        # held at its value at smooth_noise_var_root (2.5 million at 0.995 against 3,000 at 0.97 put multiplicative
        # worlds' exponents, and their frame units, past 1e4); the one-row changes keep their smoothness
        r0 = float(V4n.get("smooth_noise_var_root", 1.0))
        if rho > r0:
            v = lambda r: (1 + r * r) / (1 - r * r) ** 3
            f_smooth = math.sqrt(v(r0) / v(rho))
    if g.random() < V["p_sar"]:
        sa = np.zeros(P1 + 1)
        sa[0], sa[P1] = 1, -g.uniform(*V["sar"])
        a = np.convolve(a, sa)
    b = np.array([1.0, g.uniform(*V["ma"])]) if g.random() < V["p_ma"] else np.array([1.0])
    pl, w = multi(g, "noise")
    C = P.component_scale(w, pl, n0) * f_smooth  # the scale K and the signal-to-noise floor read
    comp["noise"] = _stochastic(seed, "noise", n, n0, pl, w, C, a, b, redraw, tday, ph1)
    session = (_intraday(seed, m, comp["noise"], tday)  # Task 4: sub-hourly intraday volatility profile
               if step_class(step) == "subhourly" and family != "vol" else None)
    # the noise's conditional sd in v8's units (median about 1), divided by a constant of the parameters: with one
    # part, csd = C * sig_unit and v8's sig = sig_unit * vol_ratio, so K = C / vol_ratio
    K = C / math.sqrt(sum(wj * P.vol_ratio(p) ** 2 for wj, p in zip(w, pl)))
    sig = np.sqrt((comp["noise"]["part_sig"] ** 2).sum(0)) / K
    sig, C = _snr(seed, m, comp["noise"], seas_span, sig, C, family)  # Task 4: the signal-to-noise floor

    # ---- outliers (sized by the noise's conditional scale, as v8)
    g = P.stream(seed, "comp:outlier")
    if g.random() < V["p_outlier"]:
        pj = P.jump_only({"rate": float(E6.logu(g, *V["outlier_rate_logu"])), "size": "signed",
                          "size_logu": list(V["outlier_size_logu"])})
        comp["outlier"] = _stochastic(seed, "outlier", n, n0, [pj], [1.0], P.v8_scale(pj, n0), [1], [1], redraw,
                                      tday, ph1, gain=sig)

    # ---- Task 4: drivers, families, panel factor, calendar, seasonal interactions, sub-hourly structure
    comp, sig4, extra = _additions(seed, m, comp, family, step, n, n0, BURN, tday, tspan, P2, redraw, ph1, C, K,
                                   session, key=key)
    if sig4 is not None:
        sig, K = sig4, 1.0

    x = np.zeros(n)
    for c in comp.values():
        x += c["values"]

    # ---- observation
    g = P.stream(seed, "obs")
    if g.random() < V["p_mult"]:
        kap = float(E6.logu(g, *V["mult_kap_logu"]))
        pan_ = extra.get("panel")
        if pan_ is not None and pan_.get("near"):
            # Task 22 round 6: a near-identical panel's own share s is small because its factor is large (loads^2 is
            # (1 - s) / s times the own news), so the latent's variance is 1 / s times a lone world's; kap * sqrt(s)
            # gives the exponent a lone world's size (at s = 0.0002 the soft map saturated and frame units passed 1e9)
            kap *= math.sqrt(float(pan_["own_share"]))
        c0 = float(g.normal(0, V["mult_c_sd"]))
        obs, obs_params, agg = (partial(_obs_mul, c0, kap, soft=V.get("mult_soft_log")),
                                {"kind": "mul", "c": c0, "kap": kap, "soft": V.get("mult_soft_log")}, "logmeanexp")
    else:
        bsc = float(E6.logu(g, *V["add_scale_logu"]))
        c0 = float(g.normal(0, V["add_c_sd"]) * bsc)
        obs, obs_params, agg = partial(_obs_add, c0, bsc), {"kind": "add", "c": c0, "scale": bsc}, "mean"
    if key is not None and family == "regular":  # Task 22: a key shares the target's units (real panels do: MW
        # regions, log ridership), at a scale ratio r ~ log-uniform panel_key.scale_ratio_logu; independent
        # multiplicative maps spanned 1e-13 to 1e13 on one key. Its own stream, after the draws above.
        tp = key["target"]["obs_params"]
        r = float(E6.logu(P.stream(seed, "obs:key"), *m["params"]["panel_key"]["scale_ratio_logu"]))
        if tp["kind"] == "mul":
            c0, kap = float(tp["c"]) + math.log(r), float(tp["kap"])
            obs, obs_params, agg = (partial(_obs_mul, c0, kap, soft=tp.get("soft")),
                                    {"kind": "mul", "c": c0, "kap": kap, "soft": tp.get("soft")}, "logmeanexp")
        else:
            c0, bsc = float(tp["c"]) * r, float(tp["scale"]) * r
            obs, obs_params, agg = partial(_obs_add, c0, bsc), {"kind": "add", "c": c0, "scale": bsc}, "mean"
    if family != "regular":
        obs, obs_mean, obs_params, agg = _family_obs(seed, m, family, n, extra, x[:BURN])  # Task 4
    else:
        obs_mean = obs

    # ---- irregularities (drawn here, applied by compose)
    g = P.stream(seed, "irreg")
    irreg = {"round": None, "stale": [], "missing": []}
    if g.random() < V["p_round"]:
        irreg["round"] = float(E6.logu(g, *V["round_grid_logu"]))
    if g.random() < V["p_stale"]:
        lo, hi = V["stale_count"]
        L0, L1 = V["stale_len"]
        irreg["stale"] = [(int(s0), int(g.integers(L0, L1 + 1)))
                          for s0 in g.integers(1, N0, int(g.integers(lo, hi + 1)))]
    if g.random() < V["p_missing"]:
        lo, hi = V["missing_count"]
        L0, L1 = V["missing_len"]
        irreg["missing"] = [(int(s0), int(g.integers(L0, L1 + 1)))
                            for s0 in g.integers(0, N0, int(g.integers(lo, hi + 1)))]
    _gaps(seed, m, irreg, N0, dt, family)  # Task 4

    return {"x": x, "BURN": BURN, "N": N, "step": step, "tday": tday, "obs": obs, "obs_params": obs_params,
            "agg": agg, "comp": Components(comp, family), "sig": sig, "family": family, "obs_mean": obs_mean, "seed": seed, "irreg": irreg,
            "P1": P1, "P2": P2, "stage": st, "N0": N0, "noise_K": K, **extra}


def _rows_arg(a, B, N, name):
    a = np.asarray(a, float)
    if len(a) == N:
        a = np.r_[np.zeros(B), a]
    if len(a) != B + N:
        raise ValueError(f"{name} must cover N or BURN + N rows")
    return a


def compose(lat, effects=None, scale=None):
    """The observed series over the N scored rows: obs(x + effects), then rounding, stale runs and missing runs.
    effects: per-row additions in latent units, over the N scored rows or all BURN + N rows. The rounding grid is
    set from the burn-in rows (v8 used the whole series), so no scored row depends on a later one.
    scale (Task 9): per-row log scale (an event's LSC, over N or BURN + N rows). The noise component's innovations
    are multiplied by exp(scale) before its filter, as v8 does (eps * exp(LSC)); the filter state they start from is
    unchanged, so row t depends on scale up to t only. Worlds with no linear `noise` component (volatility) ignore it."""
    v = lat["x"]
    B, N = lat["BURN"], lat["N"]
    if effects is not None:
        v = v + _rows_arg(effects, B, N, "effects")
    c = lat["comp"].get("noise")
    if scale is not None and c is not None and c["kind"] == "linear":
        L = _rows_arg(scale, B, N, "scale")
        u = c["parts"].sum(0) * np.expm1(L)
        g = 1.0 if c["gain"] is None else c["gain"]
        v = v + g * lfilter(c["ma"], c["ar"], u)
    yall = lat["obs"](v)
    y = yall[B:].copy()
    ir = lat["irreg"]
    if ir["round"] is not None:
        dy = np.diff(yall[:B])
        gr = ir["round"] * 1.4826 * np.median(np.abs(dy - np.median(dy))) / math.sqrt(2) + 1e-12
        y = np.round(y / gr) * gr
    for s0, L in ir["stale"]:
        if s0 - 1 < N:
            y[s0:s0 + L] = y[s0 - 1]
    for s0, L in ir["missing"]:
        y[s0:s0 + L] = np.nan
    for s0, L in ir.get("gaps", ()):
        y[s0:s0 + L] = np.nan
    return y


def one_step_news(lat):
    """Shares of the latent target's one-step unpredictable variance, per part ("<comp>/p<j>"), over the scored rows:
    the mean square of each part's contribution to x at its row (gain * ma[0] / ar[0] * part; for a seasonal
    amplitude walk, profile * exp(state before the row) * part, its first-order effect). Sums to 1."""
    B = lat["BURN"]
    out = {}
    for c in lat["comp"].values():
        if c["kind"] == "deterministic":
            continue
        if c["kind"] == "driver":  # Task 4: gain_t * (f(d_t) - f(d_t - the part's innovation))
            for j, name in enumerate(c["names"]):
                out[name] = float(np.mean(driver_contrib(c, j, 1)[B:] ** 2))
            continue
        X = c["parts"][:, B:]
        if c["kind"] == "amplitude":
            prev = np.r_[0.0, c["state"][:-1]][B:]
            f = c["profile"][B:] * np.exp(prev)
        else:
            f = c["ma"][0] / c["ar"][0] * (1.0 if c["gain"] is None else c["gain"][B:])
        for name, row in zip(c["names"], X):
            out[name] = float(np.mean((f * row) ** 2))
    tot = sum(out.values())
    if tot <= 0:
        return {k: 0.0 for k in out}
    return {k: v / tot for k, v in out.items()}
