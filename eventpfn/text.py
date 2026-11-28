"""v9 text (spec 3.6): text streams, their kinds and statements, and the effects the kinds have on the series.

Task 9 builds archetype A (scheduled releases), archetype C (announced shocks, told as stories) and the calendar's
scheduled releases (3.3). Task 10 adds B (forecast-based alerts: thresholds on an issuer's held forecast of one
driver, see the section "archetype B"). Task 11 adds D, E, F (reports, chatter, unrelated), made from the
observed series by `reactive`, and the extraction errors on every statement (`extract`; see the section "archetypes
D, E, F"). `draw_streams` draws kinds of every archetype; `realise` acts on A, B, C and calendar kinds.

Randomness. Every draw belongs to a named stream of `parts.stream(seed, name)`: the world's text constants
("text:world"), each kind ("text:k<j>"), each kind's arrivals ("text:k<j>:arrivals"), each occurrence
("text:k<j>:o<i>") and each statement ("text:k<j>:o<i>:m<k>"); calendar kinds use "text:cal<k>". Occurrences are
generated in time order and every row and statement depends only on its own and earlier draws, so a world cut or
extended after t keeps every statement issued at or before t and every effect row up to t.

Clock (3.1). Times are counted in minutes from the first latent row; a statement's `issued` is in rows (minutes over
minutes per row), so a statement made at minute 37 of hour r is issued at r + 37/60. Statements, occurrences and
intervals are in scored-row coordinates (latent row - BURN; negative = in the burn-in). Effect arrays cover all
BURN + N latent rows.
"""
import math

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import norm, poisson

from eventpfn import _helpers as E6
from eventpfn import held as H
from eventpfn import parts as P
from eventpfn.manifest import choice
from eventpfn.steps import STEPS, periods

try:
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=True, nogil=True)
except ImportError:  # pragma: no cover
    def _njit(f):
        return f


@_njit
def _change_ratio_nb(y, hl):
    n = len(y)
    x = np.ones(n)
    a = 1.0 - 0.5 ** (1.0 / max(hl, 1e-9))
    s = np.nan
    for r in range(1, n):
        v = abs(y[r] - y[r - 1])
        if v == v:
            if s > 0.0:
                x[r] = v / s
            s = v if s != s else s + a * (v - s)
    return x


@_njit
def _chatter_counts_nb(lam0, U, rho, eta, cap):
    R = len(lam0)
    cnt = np.zeros(R, np.int64)
    e = 0.0
    for row in range(R):
        lam = lam0[row] + e
        u = U[row]
        n = 0
        pk = math.exp(-lam)
        cdf = pk
        while u > cdf and n < cap:
            n += 1
            pk *= lam / n
            cdf += pk
        e = rho * e + (1.0 - rho) * eta * n
        cnt[row] = n
    return cnt

ARCHS = ("A", "B", "C", "D", "E", "F")
# statement roles; B (Task 10) uses opens / extends / cancels
from eventpfn.claims import ROLES  # noqa: E402 (one shared role list, Task 23 fix round 1)
NCONTENT = 16
RELIABILITY = ("size", "direction", "conf", "surprise", "duration", "start")
LEARNERS = ("linear_learner", "piecewise_learner")
FIELDS = ("stream", "kind", "issued", "a0", "a1", "size", "direction", "conf", "surprise", "content", "thread", "role",
          "arch", "occ", "stmt")
B_FIELDS = ("tier", "region")  # Task 10: an alert's tier and sub-region (-1 on statements of other archetypes)
# Task 10 fix round 1: the last row an alert's issuer could forecast when it spoke, floor(issued) + lead (nan on other
# archetypes); an open-ended alert (a1 = inf) is known to run at least to here
B_FLOAT = ("horizon",)
from eventpfn.claims import ENDING_ROLES as _ENDING  # noqa: E402 (roles that end a thread, by name in claim set)
_NREF = 2001
_ZREF = norm.ppf((np.arange(_NREF) + 0.5) / _NREF)  # a fixed quantile grid: causal shape normalisation
_HREF = norm.ppf(0.5 + 0.5 * (np.arange(_NREF) + 0.5) / _NREF)  # |N(0, 1)| quantiles


def _logu(g, lo, hi, size=None):
    return E6.logu(g, lo, hi, size)


def _unit(g, d=NCONTENT):
    v = g.normal(0, 1, d)
    return v / np.linalg.norm(v)


# ================================================================ v6's intensity shapes, normalised causally

def _shape_params(g, ref, T):
    """v6's `shape` (linear, threshold, square, root, sigmoid; shares `p_shape`), with the threshold and the median
    taken from the intensity's law (`ref`, a quantile grid) instead of the realised draws, so occurrence n never
    depends on later ones."""
    u = g.random()
    t = int(np.searchsorted(np.cumsum(T["p_shape"]), u, side="right"))
    p = {"type": min(t, 4), "cap": float(T["shape_cap"])}
    if p["type"] == 1:
        p["th"] = float(np.quantile(ref, g.uniform(*T["shape_threshold_q"])))
    elif p["type"] == 4:
        p["k"], p["c"] = g.uniform(*T["shape_sigmoid_k"]), g.normal(0, T["shape_sigmoid_c_sd"])
    p["med"] = 1.0
    v = _shape_raw(p, ref)
    p["med"] = float(np.median(v[v > 0])) if (v > 0).any() else 1.0
    return p


def _shape_raw(p, x):
    x = np.asarray(x, float)
    t = p["type"]
    if t == 0:
        return x
    if t == 1:
        return np.maximum(x - p["th"], 0)
    if t == 2:
        return x ** 2
    if t == 3:
        return np.sqrt(x)
    with np.errstate(divide="ignore", over="ignore"):
        return 1 / (1 + np.exp(-p["k"] * (np.log(x) - p["c"])))


def shape(p, x):
    """The intensity response of a kind: median about 1 under the intensity's law, capped (v6: 5)."""
    return np.minimum(_shape_raw(p, x) / max(p["med"], 1e-9), p["cap"])


# ================================================================ streams and kinds

def _world(seed, m, lat):
    T = m["params"]["v9_text"]
    p = m["params"]
    g = P.stream(seed, "text:world")
    mean = dict(m["shares"]["archetype_mean"])
    if not lat.get("drivers"):
        mean["B"] = 0.0  # a world with no driver has no B kinds (3.6); the rest are renormalised
    keys = [a for a in ARCHS if mean.get(a, 0) > 0]
    tot = sum(mean[a] for a in keys)
    w = g.dirichlet([T["archetype_concentration"] * mean[a] / tot for a in keys])
    W = {"seed": seed, "shares": {a: 0.0 for a in ARCHS}}
    for a, x in zip(keys, w):
        W["shares"][a] = float(x)
    W["text"] = choice(g, m, "text_present") == "text"
    W["reversal"] = g.uniform(*p["reversal_share"])
    W["rel"] = {f: g.uniform(0, 1) for f in RELIABILITY}
    # gate B text fix (21 Nov): with probability p_reliability_direction_real (its own stream, so no other draw
    # moves) a world's direction reliability is the same uniform draw mapped onto reliability_direction_real, the
    # range real extraction agreement implies (Task 34 audit: 0.90-0.94, reliability 2a - 1); otherwise U(0, 1), so
    # unreliable sources stay. Probability 0 is the old draw.
    if P.stream(seed, "text:reliability").random() < float(T.get("p_reliability_direction_real", 0.0)):
        lo, hi = T["reliability_direction_real"]
        W["rel"]["direction"] = lo + (hi - lo) * W["rel"]["direction"]
    W["sd_within"] = g.uniform(*T["content_within_sd"])
    W["sd_obs"] = g.uniform(*T["content_obs_sd"])
    W["smooth"] = choice(g, m, "content_smooth") == "smooth"
    W["gamma"] = g.uniform(*T["content_smooth_gamma"])
    W["sector_on"] = bool(g.random() < T["p_sector_effect"])
    W["confirm_gain"] = g.uniform(*T["confirm_gain"])
    W["K"] = int(_logu(g, *T["kinds_logu"]))
    W["archs"] = [keys[i] for i in g.choice(len(keys), W["K"], p=w)]
    W["n_drivers"] = len(lat.get("drivers") or [])  # Task 10: B kinds pick one (no draw, so A and C are unchanged)
    W["propagate"] = bool(P.stream(seed, "text:propagate").random() < T["p_effect_propagates"])  # v8's 30%
    am = m["shares"]["archetype_mean"]
    can_boost = (float(am.get("A", 0.0)) + float(am.get("C", 0.0))) > 0.0
    p_boost = float(T.get("p_informative_text_boost", 0.0))
    W["info_boost"] = bool(can_boost and p_boost > 0 and P.stream(seed, "text:info_boost").random() < p_boost)
    if W["info_boost"]:
        W["text"] = True
        W["smooth"] = False
        W["propagate"] = False
        W["reversal"] = 0.0
        W["rel"] = {f: 1.0 for f in RELIABILITY}
    return W


def _profile(g, T):
    lo, hi = T["post_offsets_n"]
    offs = list(E6.POST[:int(g.integers(lo, hi + 1))])
    if g.random() < T["p_long_offsets"]:
        offs += sorted(g.choice(E6.LONG, int(g.integers(1, len(E6.LONG) + 1)), replace=False).tolist())
    offs = np.array(offs, int)
    prof = E6.kernel(g, offs)
    sprof = g.uniform(0, 1) ** offs
    return offs, prof, sprof


def _kind(seed, j, arch, m, W):
    T = m["params"]["v9_text"]
    p = m["params"]
    g = P.stream(seed, f"text:k{j}")
    k = {"id": j, "arch": arch, "centre": _unit(g), "smooth_dir": _unit(g)}
    k["link"] = choice(g, m, "link")
    lm = {"direct": 1.0, "whole_economy": g.uniform(*T["link_economy_mult"]),
          "one_sector": g.uniform(*T["link_sector_mult"]) * W["sector_on"], "none": 0.0}
    k["link_mult"] = float(lm[k["link"]])
    k["size_const"] = _logu(g, *T["size_const_logu"])
    k["mu"] = _logu(g, *T["effect_mu_logu"])
    k["sign"] = 1.0 if g.random() < T["p_kind_sign_positive"] else -1.0
    k["sg"] = g.uniform(*T["scale_effect"]) if g.random() < T["p_scale_effect"] else 0.0
    k["offs"], k["prof"], k["sprof"] = _profile(g, T)
    k["dur"] = int(k["offs"].max()) + 1
    if arch == "A":
        k["irregular"] = bool(g.random() < T["p_release_irregular"])
        k["period"] = g.uniform(*T["release_period_days"])
        k["phase"] = g.uniform(0, k["period"])
        k["hour"] = int(g.integers(T["release_hour"][0], T["release_hour"][1] + 1))
        grid = int(T["release_minute_grid"])
        k["minute"] = int(g.integers(0, 60 // grid)) * grid
        k["announce_days"] = g.uniform(*T["release_announce_days"])
        k["drift_sd"] = g.uniform(*T["release_drift_sd"])
        k["signed"] = bool(g.random() < p["release_sign_kinds"])
        k["shape"] = _shape_params(g, _HREF, T)
        k["xi_sd"] = T["a_xi_sd"]
        k["amp"] = _amp_params(g, T, k)
        # gate B text fix (21 Nov): a signed release with a published consensus states the expected direction at
        # its schedule (CPI and FOMC carry one, Task 33), on its own stream so no other draw moves
        pc = float(T.get("p_release_consensus", 0.0))
        k["consensus"] = bool(k["signed"] and pc > 0 and P.stream(seed, f"text:k{j}:consensus").random() < pc)
    elif arch == "C":
        k["gap_days"] = _logu(g, *T["shock_gap_days_logu"])
        k["announced"] = bool(g.random() >= p["shock_unannounced"])
        lo = g.random() < T["p_shock_xi_sd_low"]  # v6's law: U(0, 1) in 80% of kinds, else U(1, 1.5)
        k["xi_sd"] = g.uniform(*T["shock_xi_sd_low"]) if lo else g.uniform(*T["shock_xi_sd_high"])
        k["shape"] = _shape_params(g, np.exp(k["xi_sd"] * _ZREF), T)
        pf = 1.0
        if g.random() < T["p_fizzle"]:
            pf = _logu(g, *T["fizzle_pfire_rare_logu"]) if g.random() < T["p_fizzle_rare"] else g.uniform(*T["fizzle_pfire"])
        k["pfire0"] = pf
        k["fizz_frac"] = g.uniform(*T["fizzle_frac"])
        k["flip"] = g.uniform(*T["sign_flip"])
        k["habit"] = g.uniform(*T["habituation"])
    elif arch == "B":
        _alert_kind_keys(g, k, m, W)
    return k


AMP_FAMILIES = ("walk", "onset", "regimes", "trend", "seasonal", "breaks")  # v6's amplitude, in its order


def _amp_params(g, T, k):
    """v6's slow variation of a kind's magnitude across occurrences (eventpfn6.amplitude), with family shares
    `p_amp_family`, rebuilt so occurrence n uses only its own and earlier draws. Where v6 used the world's length D
    (trend, breaks) or occurrence count n (onset), a per-kind horizon H ~ logu(amp_horizon_days_logu) days, or
    H over the kind's mean gap in occurrences, takes its place."""
    f = int(min(np.searchsorted(np.cumsum(T["p_amp_family"]), g.random(), side="right"), 5))
    a = {"family": AMP_FAMILIES[f], "H": _logu(g, *T["amp_horizon_days_logu"])}
    gap = 0.5 * sum(T["release_gap_days"]) if k["irregular"] else k["period"]
    if f == 1:
        a["n0"] = int(g.integers(0, max(1, int(round(a["H"] / gap)))))
        a["pre"], a["peak"] = g.uniform(*T["amp_onset_pre"]), g.uniform(*T["amp_onset_peak"])
        a["lam"], a["floor"] = g.uniform(*T["amp_onset_decay"]), g.uniform(*T["amp_onset_floor"])
    elif f == 2:
        a["s0"], a["p"] = bool(g.random() < 0.5), 1 / g.uniform(*T["amp_regime_len"])
    elif f == 3:
        a["slope"] = g.uniform(*T["amp_trend_slope"]) * (-1 if g.random() < T["p_amp_trend_down"] else 1)
    elif f == 4:
        a["size"], a["phase"] = g.uniform(*T["amp_season"]), g.uniform(0, 2 * np.pi)
    elif f == 5:
        nb = int(g.integers(T["amp_breaks"][0], T["amp_breaks"][1] + 1))
        a["tb"] = np.sort(g.uniform(0, a["H"], nb))
        a["lev"] = np.array([(-1.0 if g.random() < T["p_amp_break_negative"] else 1.0) * g.uniform(*T["amp_break_level"])
                             for _ in range(nb)])
    return a


def _amp_next(a, st, i, t_days, inc, sw):
    """Magnitude of release i (st carries the walk's log level and the regime state). t_days: days from the first
    latent row; inc, sw: release i's own walk increment and switch uniform."""
    f = a["family"]
    if f == "walk":
        st["log"] = st.get("log", 0.0) + (inc if i else 0.0)
        return math.exp(st["log"])
    if f == "onset":
        return a["pre"] if i < a["n0"] else a["floor"] + (a["peak"] - a["floor"]) * math.exp(-(i - a["n0"]) / a["lam"])
    if f == "regimes":
        st["on"] = (not st.get("on", a["s0"])) if sw < a["p"] else st.get("on", a["s0"])
        return float(st["on"])
    if f == "trend":
        return max(1 + a["slope"] * (t_days / a["H"] - 0.5), 0.0)
    if f == "seasonal":
        return 1 + a["size"] * math.sin(2 * np.pi * t_days / 365.25 + a["phase"])
    hit = np.flatnonzero(a["tb"] <= t_days)
    return float(a["lev"][hit[-1]]) if len(hit) else 1.0


def _amp_law(a, k, T, t_days, z, u):
    """A draw of the kind's magnitude at a release t_days from the first latent row, from its amplitude law given the
    kind's constants only, never its realised path: the occurrence index i the release would have (from the kind's
    phase and period, or mean gap if irregular); the walk's log level N(0, i drift_sd^2) (the sum of i increments)
    from z ~ N(0, 1); the regime state from its switching chain after i + 1 trials (P(on) = 1/2 + (s0 - 1/2)
    (1 - 2p)^(i + 1)) from u ~ U(0, 1); onset, trend, seasonal and breaks as _amp_next (no draw)."""
    if k["irregular"]:
        i = max(0, int(round((t_days - math.floor(k["phase"])) / (0.5 * sum(T["release_gap_days"])))))
    else:
        i = max(0, int(round((t_days - k["phase"]) / k["period"])))
    f = a["family"]
    if f == "walk":
        return math.exp(math.sqrt(i) * k["drift_sd"] * z)
    if f == "regimes":
        return float(u < 0.5 + (float(a["s0"]) - 0.5) * (1 - 2 * a["p"]) ** (i + 1))
    return _amp_next(a, {}, i, t_days, 0.0, 1.0)


def _calendar_kind(seed, j, cd, m):
    T = m["params"]["v9_text"]
    g = P.stream(seed, f"text:{cd['name']}")
    return {"id": j, "arch": "A", "calendar": cd["name"], "doy": int(cd["doy"]), "centre": _unit(g),
            "announce_days": g.uniform(*T["release_announce_days"]), "link": "direct", "link_mult": 0.0}


def draw_streams(rng, m, lat):
    """The world's text streams. rng: a Generator (one draw gives the text seed) or an int seed. lat: the latent
    world (`drivers`, `calendar_dates`). Returns a list of stream dicts {"id", "arch", "kinds", "calendar", "world"};
    "world" is one dict shared by every stream (the text seed, archetype shares, reversal rate, reliabilities,
    content noise, smoothness). Kinds take archetypes from per-world Dirichlet shares; kinds of one archetype are
    split over 1 to n streams. The calendar's dates (3.3) form one more A stream. No-text worlds (10%) return [].
    Kind centres are centred per world from the kinds' constants (`_centre_kinds`; lat["step"] is needed), and every
    statement's content is a unit vector."""
    seed = P.world_seed(rng)
    W = _world(seed, m, lat)
    if not W["text"]:
        return []
    g = P.stream(seed, "text:streams")
    streams = []
    j = 0
    for a in ARCHS:
        n = W["archs"].count(a)
        if not n:
            continue
        ns = int(g.integers(1, n + 1))
        which = np.r_[np.arange(ns), g.integers(0, ns, n - ns)]
        sids = []
        for s in range(ns):
            streams.append({"id": len(streams), "arch": a, "kinds": [], "calendar": False, "world": W})
            sids.append(len(streams) - 1)
        for s in which:
            k = _kind(seed, j, a, m, W)
            k["stream"] = sids[s]
            streams[sids[s]]["kinds"].append(k)
            j += 1
    if lat.get("calendar_dates"):
        cs = {"id": len(streams), "arch": "A", "kinds": [], "calendar": True, "world": W}
        for cd in lat["calendar_dates"]:
            k = _calendar_kind(seed, j, cd, m)
            k["stream"] = cs["id"]
            cs["kinds"].append(k)
            j += 1
        streams.append(cs)
    if W.get("info_boost"):
        bs = _boost_stream(seed, len(streams), j, m, W, lat)
        streams.append(bs)
        j += len(bs["kinds"])
    for k in kinds(streams):  # gate B fix: the direction a B kind's alerts imply, its driver's response sign (no draw)
        drv = lat.get("drivers") or []
        if k["arch"] == "B" and k["driver"] < len(drv):  # a driver without a name or a response states none
            c = (lat.get("comp") or {}).get(drv[k["driver"]].get("name"), {}) or {}
            if c.get("resp") is not None:
                k["dir_sign"] = float(c["resp"]["sign"])
    W["m"] = m["params"]["v9_text"]
    W["p"] = {k: m["params"][k] for k in ("story_statements", "shock_lead_hours")}
    _reactive_setup(seed, m, W, streams, j)  # Task 11: D, E, F constants, extraction rates, the hidden A or C kind
    _family(seed, m, W, streams)  # gate C (21 Nov): kinds as variants of one family, before the centring
    _centre_kinds(W, streams, lat["step"])
    _templated(seed, m, streams)  # gate C (21 Nov): templated kinds, each from its own stream
    return streams


def _boost_stream(seed, sid, j, m, W, lat):
    """High-signal informative text stream (v10, p_informative_text_boost): one dedicated A, B or C kind with
    direct link, no fizzle/unannounced shocks, reliable stated fields, and an occurrence rate sized to N0 so both
    world.labels and gate B's non-oracle ridge reference clear the informative bar. Uses only constants of lat
    (step, P1, N0, drivers) and its own P.stream streams, so gate A stays bit-exact."""
    T, p = m["params"]["v9_text"], m["params"]
    gb = P.stream(seed, "text:info_boost:kind")
    dt = STEPS[lat["step"]]
    P1 = int(lat["P1"]) if "P1" in lat else int(periods(lat["step"])[0])
    N0 = int(lat.get("N0", lat["N"]))
    span_days = N0 * dt
    cand, wts = ["C"], [0.45]
    if span_days >= 60.0:
        cand.append("A")
        wts.append(0.55)
    wt = np.array(wts, float)
    arch = cand[int(gb.choice(len(cand), p=wt / wt.sum()))]
    k = _kind(seed, j, arch, m, W)
    k["stream"] = sid
    k["info_boost"] = True
    k["link"] = "direct"
    k["link_mult"] = 1.0
    k["mu"] = float(_logu(gb, *T.get("info_boost_mu_logu", [6.0, 14.0])))
    k["sign"] = 1.0 if gb.random() < 0.5 else -1.0
    k["offs"] = np.array([0], int)
    k["prof"] = np.array([1.0], float)
    k["sprof"] = np.array([1.0], float)
    k["dur"] = 1
    n_occ = float(gb.uniform(110.0, 165.0))
    gap_rows = float(max(3.5, min(N0 / n_occ, 70.0)))
    if arch == "C":
        k["gap_days"] = float(gap_rows * dt)
        k["announced"] = True
        k["xi_sd"] = float(gb.uniform(0.05, 0.15))
        k["shape"] = {"type": 0, "cap": float(T["shape_cap"]), "med": 1.0}
        k["pfire0"] = 1.0
        k["fizz_frac"] = 0.0
        k["flip"] = 0.0
        k["habit"] = 1.0
        k["boost_min_lead_rows"] = int(max(2, P1 + 1)) if gb.random() < 0.6 else 2
    elif arch == "A":
        k["irregular"] = False
        k["period"] = float(max(1.0, gap_rows * dt))
        k["phase"] = float(gb.uniform(0.0, k["period"]))
        k["announce_days"] = float(max(2.0 * P1 * dt, 2.0, gb.uniform(7.0, 30.0)))
        k["drift_sd"] = 0.0
        k["amp"] = {"family": "walk", "H": 365.0}
        k["signed"] = bool(gb.random() < 0.15)
        k["consensus"] = bool(k["signed"])
        k["shape"] = {"type": 3, "cap": float(T["shape_cap"]), "med": float(np.median(np.sqrt(_HREF)))}
    else:  # B
        k["effect"] = True
        k["regions"] = 1
        k["quantiles"] = [float(gb.uniform(0.85, 0.92))]
        k["merge_hours"] = 0.0
        k["see_share"] = 1.0
        k["err_sd"] = float(gb.uniform(0.0, 0.08))
        k["region_sd"] = 0.0
        max_h = float(p["alert_forecast_age_hours"][1])
        k["lead_hours"] = float(min(max_h, max(24.0, gb.uniform(24.0, max_h))))
        k["tier_dir"] = []
        k["tier_centre"] = _tier_centres(k, T)
    return {"id": sid, "arch": arch, "kinds": [k], "calendar": False, "world": W, "info_boost": True}


def _family(seed, m, W, streams):
    """Gate C (21 Nov, ruling): real kinds are often variants of one family (energy's LOR levels at raw cosine 0.67
    and 0.33, crypto's macro kinds at 0.5), where independent centres are near orthogonal. In a share
    params.text_kind_family_share of worlds every kind centre (the hidden kind's and calendar kinds' included)
    becomes normalise(sqrt(rho) f + sqrt(1 - rho) u_k), u_k its own drawn centre, rho ~ U(params.text_kind_family_rho),
    before _centre_kinds, whose shrunk centring then applies as to any world. f, the world's family vector, is a
    uniformly random unit direction (ruling 21 Nov: real content is turned by a fixed random rotation per dataset,
    so a real family offset has no preferred axis). Constants only, from its own stream "text:family", so no other
    draw moves. W["family"] records on, rho and f."""
    p = m["params"]
    g = P.stream(seed, "text:family")
    on = bool(g.random() < p["text_kind_family_share"])
    rho = float(g.uniform(*p["text_kind_family_rho"]))
    f = _unit(g)
    W["family"] = {"on": on, "rho": rho, "f": f}
    if not on:
        return
    for k in kinds(streams):
        if k.get("info_boost"):
            continue
        v = math.sqrt(rho) * f + math.sqrt(1 - rho) * np.asarray(k["centre"], float)
        k["centre"] = v / np.linalg.norm(v)


def _centre_kinds(W, streams, step):
    """Centre the world's kind centres as a real content frame is centred (embed_fields: the mean of the items it is
    fitted on, which pushes unrelated real statements to cosine median -0.18): subtract from every kind centre
    lam x mu and renormalise, B kinds' tier centres rebuilt from the result. mu is the mean of the raw centres
    weighted by each kind's nominal statements per row (`_nominal`, its constants only, never realised counts);
    lam = n_eff / (n_eff + K0), n_eff = (sum r)^2 / sum r^2 the effective number of kinds: the mean of a frame
    fitted on the kinds plus K0 kinds of mean zero, each as heavy as one of the effective kinds. So a kind alone
    keeps its centre, and two dominant kinds are not put at opposite poles unless K0 is 0.

    Gate C (21 Nov): centred real native streams keep a mean content offset of only 0.08-0.26, each centred on its
    own mean, where one world-wide mean and K0 = 4 always leave a stream more. So the rule has two settings, both from
    v9_text, drawn per world on its own stream "text:centre" (so no other draw moves): K0, uniform over
    content_centre_pseudo_choices, and the scope, "stream" (each stream's kinds about that stream's mean, as each
    real source has its own frame) with probability p_content_centre_stream, else "world" (every kind about the
    world's mean); choices [content_centre_pseudo_kinds] with p_content_centre_stream 0 is the fixed rule exactly. K0 is floored at 1e-6, so lam < 1 and a
    kind alone keeps its centre. Real content takes the rule's default: text_streams centres each dataset's bridged
    kinds (one source) with K0 = content_centre_pseudo_kinds, and native sources on their own mean (K0 = 0).
    W["centre_pseudo"] and W["centre_scope"] record them; W["content_mean"] is lam x mu (scope "world"), or
    {stream id: lam x mu}."""
    ks = kinds(streams)
    byid = {k["id"]: k for k in ks}
    T = W["m"]
    g = P.stream(W["seed"], "text:centre")
    k0 = max(float(g.choice(np.asarray(T["content_centre_pseudo_choices"], float))), 1e-6)
    by_stream = bool(g.random() < T["p_content_centre_stream"])
    W["centre_pseudo"], W["centre_scope"] = k0, ("stream" if by_stream else "world")
    r = np.array([_nominal(k, W, step, byid) for k in ks], float)
    C = np.array([k["centre"] for k in ks], float).reshape(-1, NCONTENT)
    grp = np.array([k["stream"] if by_stream else 0 for k in ks], np.int64)
    MU = np.zeros_like(C)
    means = {}
    for gid in np.unique(grp).tolist():
        sel = grp == gid
        rg = r[sel]
        mu = np.zeros(NCONTENT)
        if rg.sum() > 0:
            ne = rg.sum() ** 2 / (rg ** 2).sum()
            mu = ne / (ne + k0) * (rg @ C[sel]) / rg.sum()
        MU[sel] = mu
        means[gid] = mu
    W["content_mean"] = means if by_stream else means.get(0, np.zeros(NCONTENT))
    for k, c, mu in zip(ks, C, MU):
        v = c - mu  # |c| = 1 and |mu| < 1 (lam < 1), so v is never zero
        k["centre"] = v / np.linalg.norm(v)
        if "tier_dir" in k:
            k["tier_centre"] = _tier_centres(k, W["m"])


def _templated(seed, m, streams):
    """Gate C (21 Nov): real native streams that are templated (LOR, NWS and macro notices, within-kind content
    cosine 1.0 on every pair; AEMO on 29%). Each kind, of any archetype, is templated with probability
    params.text_templated_kind_share, from its own stream "text:k<j>:templated", so no other draw moves. A templated
    kind's statements state its centre as their content (a B kind's, its tier's centre), without within-kind or
    observation noise (_template)."""
    share = float(m["params"]["text_templated_kind_share"])
    for k in kinds(streams):
        k["templated"] = bool(P.stream(seed, f"text:k{k['id']}:templated").random() < share)


def _template(S, streams):
    """S with every statement of a templated kind (its stated kind: a spurious or mislabelled one included, so they
    look as the kind's real statements do) given the kind's centre as its content; a B kind's statement its tier's
    centre (ruling 21 Nov: real templated alerts differ by severity, a heat advisory and an excessive heat warning
    are two templates; a statement mislabelled into a B kind without a tier takes the first tier's, the kind's
    centre). Every draw is made as before, so the other fields and every other kind's statements are unchanged;
    with no templated kind S is returned."""
    tk = {k["id"]: k for k in kinds(streams or []) if k.get("templated")}
    if not tk or not len(S["kind"]):
        return S
    kk = np.asarray(S["kind"])
    on = np.isin(kk, list(tk))
    if not on.any():
        return S
    C = np.array(S["content"], float, copy=True)
    tier = np.asarray(S["tier"]) if "tier" in S else np.full(len(kk), -1)
    for j in np.unique(kk[on]).tolist():
        k, sel = tk[int(j)], kk == j
        tc = k.get("tier_centre")
        if tc is None:
            C[sel] = k["centre"]
        else:
            for i in np.flatnonzero(sel):
                C[i] = tc[min(max(int(tier[i]), 0), len(tc) - 1)]
    return dict(S, content=C)


def kinds(streams):
    """All kinds of all streams, in id order."""
    return sorted((k for s in streams for k in s["kinds"]), key=lambda k: k["id"])


def know(rng, m, streams, base_class):
    """A base's knowledge of each kind (3.6): {kind id: label}. A and C: know_AC (none / flag / exact), with flag
    for learner classes only (others get none); B: know_B. Other archetypes and calendar kinds: none."""
    out = {}
    for k in kinds(streams):
        if k.get("calendar") or k["arch"] not in "ABC":
            out[k["id"]] = "none"
        elif k["arch"] == "B":
            out[k["id"]] = choice(rng, m, "know_B")
        else:
            lab = choice(rng, m, "know_AC")
            out[k["id"]] = "none" if lab == "flag" and base_class not in LEARNERS else lab
    return out


# ================================================================ realisation

def statement_name(k, i, s):
    """The stream name of statement s of occurrence i of kind dict k (pass it in `realise(redraw=...)`)."""
    base = f"text:{k['calendar']}" if k.get("calendar") else f"text:k{k['id']}"
    return f"{base}:o{i}:m{s}"


def statement_names(streams, S, true=False):
    """The stream name of each statement of table S (pass names in realise(redraw=...) or reactive(redraw=...)).
    true=True names each by its `true_kind`: use it on a table with extraction errors, where a mislabelled
    statement's `kind` is not the kind that drew it. Spurious statements (true_kind -1) have no name: raises."""
    byid = {k["id"]: k for k in kinds(streams)}  # by id: a real world's kinds need not be numbered from 0 up
    kk = np.asarray(S["true_kind"] if true else S["kind"])
    if len(kk) and kk.min() < 0:
        raise ValueError("statements with kind < 0 (spurious, true_kind -1) have no stream name")
    return [statement_name(byid[int(j)], i, s) for j, i, s in zip(kk, S["occ_i"], S["stmt"])]


class _Out:
    def __init__(self):
        self.s = {f: [] for f in FIELDS + ("occ_i",) + B_FIELDS + B_FLOAT}
        self.w = {f: [] for f in WATCH_FIELDS}  # Task 10: watch declarations
        self.o = {}
        self.rows, self.loc, self.lsc, self.kloc = [], [], [], []
        self.no = 0

    def stmt(self, **f):
        for k in self.s:
            self.s[k].append(f.get(k, -1 if k in B_FIELDS else np.nan))

    def occ(self, **f):
        for k, v in f.items():
            self.o.setdefault(k, []).append(v)
        self.no += 1
        return self.no - 1


def _stated(gs, W, k, truth, z):
    """Stated fields of one statement, all drawn in a fixed order from the statement's stream. With probability the
    world's reliability for that field, a field is the truth plus its noise; otherwise it is a draw independent of
    the truth (size: the kind's intensity law plus the same noise; direction: a fair sign; conf: U(0, 1); surprise:
    N(0, 1); duration: uniform on 1 to duration_unreliable_max_frac x the true duration; start: the true start
    with a wider noise). So a size, direction, conf, surprise or duration of reliability 0 predicts nothing. Only
    size keeps the same law at every reliability; the other fields' laws change with it."""
    T, rel = W["m"], W["rel"]
    c = z + gs.normal(0, W["sd_obs"], NCONTENT)
    u = gs.random(6)
    e = gs.normal(0, 1, 6)
    alt_size = gs.normal(0, k["xi_sd"])
    alt_dir = 1.0 if gs.random() < 0.5 else -1.0
    alt_conf = gs.random()
    alt_dur = int(gs.integers(1, max(1, int(T["duration_unreliable_max_frac"] * k["dur"])) + 1))
    size = k["size_const"] * ((truth["logxi"] if u[0] < rel["size"] else alt_size) + T["size_noise_sd"] * e[0])
    d = truth["dir"]
    direction = (d if u[1] < rel["direction"] else alt_dir) if np.isfinite(d) else np.nan
    conf = float(np.clip(truth["conf"] + T["conf_noise_sd"] * e[2], 0, 1)) if u[2] < rel["conf"] else alt_conf
    s = truth["surprise"]
    surprise = (s + T["surprise_noise_sd"] * e[3] if u[3] < rel["surprise"] else e[3]) if np.isfinite(s) else np.nan
    dur = k["dur"]
    sdur = max(1, int(round(dur * math.exp(T["duration_noise_sd"] * e[4])))) if u[4] < rel["duration"] else alt_dur
    sd0 = T["start_noise_frac"] * dur if u[5] < rel["start"] else T["start_noise_unreliable_frac"] * (dur + 1)
    if k["arch"] == "A" or k.get("info_boost"):  # scheduled releases and boosted kinds state their timing cleanly
        sd0 = 0.0
    if k.get("info_boost"):
        sdur = dur
    a0 = truth["start"] + int(round(sd0 * e[5]))
    return dict(size=size, direction=direction, conf=conf, surprise=surprise, a0=a0, a1=a0 + sdur, content=c)


def _effect(out, k, start, total, mag, factor, end, T):
    """Add one occurrence's effect: location total * profile at the kind's offsets (clipped at loc_cap, v8's 35),
    scale sg * min(mag, lsc_mag_cap) * sprofile."""
    rows = start + k["offs"]
    ok = (rows >= 0) & (rows < end)
    if not ok.any() or (total == 0 and (k["sg"] == 0 or factor == 0)):
        return
    out.rows.append(rows[ok])
    out.loc.append(np.clip(total, -T["loc_cap"], T["loc_cap"]) * k["prof"][ok])
    out.lsc.append(k["sg"] * min(mag, T["lsc_mag_cap"]) * factor * k["sprof"][ok])
    out.kloc.append(np.full(ok.sum(), k["id"]))


def _smooth(k, W, z):
    if not W["smooth"]:
        return 1.0
    x = float(k["smooth_dir"] @ (z - k["centre"])) / max(W["sd_within"], 1e-9)
    return math.exp(W["gamma"] * float(np.clip(x, -3, 3)))


def _thread(k, i):
    return k["id"] * 1_000_000 + i


# ---------------------------------------------------------------- the row-level redraw (gate A)
#
# realise(redraw={AFTER: (salt, t)}) redraws every draw of A, B, C and calendar kinds that nothing issued at or before
# t (scored rows; a statement is issued by t when issued <= t) and no effect row before floor(t) has used, and keeps
# every other draw, so every statement and watch declaration issued by t, every effect row before BURN + floor(t) and
# every issuer noise row a statement issued by t has read come out bit-identical (no splice). A draw is redrawn from
# a salted stream: the statement's own (statement_name, salted), the occurrence's ("text:k<j>:o<i>", salted, when
# nothing about it is issued by t), or the occurrence's realisation stream ("text:k<j>:o<i>:real", salted: its draws
# realised after t when it was announced by t). A thread announced by t goes on after t from the state its earlier
# statements were made in. Per archetype:
#   A  an occurrence whose schedule is issued after t: every draw, its date conditional on the schedule being after t
#      (later dates of an irregular kind go on from it); one scheduled by t and released after t: its surprise (and
#      with it the magnitude and a signed kind's direction); the statements issued after t.
#   C  a story opened after t: its arrival is drawn again (the arrivals stream salted, kept where the story opens
#      after t: a Poisson process on that region, numbered from NEW_OCC) and every draw of it; a story opened by t
#      keeps its size, content and direction (stated by t), and when its shock row is floor(t) or later redraws fire
#      or fizzle and its length and reversal (conditional on what was said by t: at least the statements made, no
#      reversal among them unless one was stated, more only when a later statement can still come); its statements
#      after t are drawn again, the first of them conditional on coming after t.
#   B  the issuer's error and each sub-region's noise from the first row no update issued by t forecast (an AR(1)
#      going on from its state there: _ar1_rows' tail), the content of threads opened after t, statements after t.
#   calendar  statements issued after t.
# Not redrawn: kind and world constants (drawn once for the world and shown by statements before t). Archetypes D,
# E, F are made by reactive, which has its own row hooks (_rows_u, statement names).

AFTER = "text:after"
NEW_OCC = 500_000  # a redrawn C kind's stories opened after t are numbered from here (no clash with kept ones)


class _After:
    """realise's redraw[AFTER] = (salt, t) on a world with mpr minutes per row and BURN rows of burn-in."""

    def __init__(self, salt, t, mpr, BURN):
        self.salt, self.t, self.mpr, self.B = int(salt), float(t), int(mpr), int(BURN)
        self.rt = int(math.floor(self.t + 1e-6))  # the first effect row redrawn is BURN + rt (world.redraw's cut)
        c = int(math.floor((self.t + self.B) * self.mpr)) - 2
        while not self.late(c):
            c += 1
        while self.late(c - 1):
            c -= 1
        self.cmin = c  # the first minute (from latent row 0) issued after t

    def late(self, tmin):
        """Whether a statement made at minute tmin is issued after t (the issued time realise states)."""
        return tmin / self.mpr - self.B > self.t


def _salt(redraw, nm, tmin):
    """The salt of statement stream nm made at minute tmin: the row-level redraw's when it is issued after t, else
    the named redraw's (0: the world's own)."""
    aft = redraw.get(AFTER)
    if aft is not None and aft.late(tmin):
        return aft.salt
    return redraw.get(nm, 0)


def _release_kind(seed, k, W, out, clock, redraw):
    """Archetype A: releases at a fixed hour, monthly to quarterly or at irregular dates; each announced
    `announce_days` ahead (role schedules) and released with its surprise at the release minute (role releases)."""
    mpr, m0, end_min, BURN = clock
    T = W["m"]
    day0 = math.floor(m0 / 1440)
    day, i, st = None, 0, {}
    ann = int(round(k["announce_days"] * 1440))
    aft = redraw.get(AFTER)
    while True:
        name = f"text:k{k['id']}:o{i}"
        go = P.stream(seed, name, redraw.get(name, 0))
        prev = day
        if k["irregular"]:
            gap = go.uniform(*T["release_gap_days"])
            day = day0 + math.floor(k["phase"]) if prev is None else prev + int(round(gap))
        else:
            jit = int(go.integers(T["release_jitter_days"][0], T["release_jitter_days"][1] + 1))
            day = day0 + int(round(k["phase"] + i * k["period"])) + jit
        tmin = day * 1440 + k["hour"] * 60 + k["minute"] - m0  # release minute
        fresh = aft is not None and aft.late(tmin - ann)
        if fresh:  # scheduled after t: a new occurrence, its date conditional on that
            go = P.stream(seed, name, aft.salt)
            day = _release_day_after(go, k, T, aft, prev, i, day0, ann, m0)
            tmin = day * 1440 + k["hour"] * 60 + k["minute"] - m0
        if tmin - ann >= end_min:
            break
        inc, sw = go.normal(0, k["drift_sd"]), go.random()
        xi = _amp_next(k["amp"], st, i, tmin / 1440, inc, sw)
        logxi = math.log(max(abs(xi), T["a_xi_floor"]))
        s = go.normal(0, 1)
        z = k["centre"] + go.normal(0, W["sd_within"], NCONTENT)
        if aft is not None and not fresh and aft.late(tmin):  # scheduled by t, released after: its surprise anew
            s = P.stream(seed, name + ":real", aft.salt).normal(0, 1)
        start = tmin // mpr
        mag = float(shape(k["shape"], abs(s)))
        d = k["sign"] * (np.sign(s) if k["signed"] else 1.0) * (-1.0 if xi < 0 else 1.0)
        dpre = np.nan if k["signed"] else d  # a signed kind's direction is not known before its release
        if k.get("consensus"):  # the consensus (a fair sign, fixed at the schedule); the move takes its sign with
            # probability release_consensus_agree (CPI 0.88, Task 33), drawn anew with the surprise in the redraw
            gc = P.stream(seed, name + ":consensus", aft.salt if fresh else redraw.get(name, 0))
            dpre = 1.0 if gc.random() < 0.5 else -1.0
            if aft is not None and not fresh and aft.late(tmin):
                gc = P.stream(seed, name + ":consensus:real", aft.salt)
            d = dpre if gc.random() < float(T.get("release_consensus_agree", 1.0)) else -dpre
        sm = _smooth(k, W, z)
        total = k["mu"] * abs(xi) * mag * sm * k["link_mult"] * d
        o = out.occ(kind=k["id"], stream=k["stream"], arch=0, i=i, T=tmin / mpr - BURN, start=start - BURN,
                    xi=xi, mag=mag, surprise=s, fired=True, cancelled=False, sign=d, n_confirm=0,
                    n_repeat=0, hab=1.0, smooth=sm, link_mult=k["link_mult"], total=total, thread=_thread(k, i),
                    pfire0=1.0, content=z)
        _effect(out, k, start, total, mag, k["link_mult"], end_min // mpr, T)
        for sidx, (t, role, sur, dd) in enumerate([(tmin - ann, "schedules", np.nan, dpre),
                                                   (tmin, "releases", s, d)]):
            if t >= end_min:
                continue
            nm = statement_name(k, i, sidx)
            gs = P.stream(seed, nm, _salt(redraw, nm, t))
            f = _stated(gs, W, k, {"logxi": logxi, "dir": dd, "conf": 1.0, "surprise": sur, "start": start}, z)
            out.stmt(stream=k["stream"], kind=k["id"], issued=t / mpr - BURN, a0=f["a0"] - BURN, a1=f["a1"] - BURN,
                     size=f["size"], direction=f["direction"], conf=f["conf"], surprise=f["surprise"],
                     content=f["content"], thread=_thread(k, i), role=ROLES.index(role), arch=0, occ=o, stmt=sidx,
                     occ_i=i)
        i += 1


def _release_day_after(go, k, T, aft, prev, i, day0, ann, m0):
    """A's release day for occurrence i drawn from `go` conditional on its schedule being issued after t (the
    row-level redraw): a regular kind's jitter, or an irregular kind's gap after `prev`, uniform on the values that
    put the schedule after t (its law restricted there); an irregular kind's first day has no draw."""
    dmin = -((k["hour"] * 60 + k["minute"] - m0 - ann - aft.cmin) // 1440)  # the first day scheduled after t
    if k["irregular"]:
        g0, g1 = T["release_gap_days"]
        u = go.random()
        if prev is None:
            return day0 + math.floor(k["phase"])
        lo = min(max(g0, dmin - prev - 0.5), g1)
        return max(prev + int(round(lo + (g1 - lo) * u)), dmin)
    j0, j1 = T["release_jitter_days"]
    base = day0 + int(round(k["phase"] + i * k["period"]))
    return base + int(go.integers(min(max(j0, dmin - base), j1), j1 + 1))


def _shock_kind(seed, k, W, out, clock, redraw):
    """Archetype C: shocks unrelated to the series, Poisson in rows, each told as a story of 1-6 statements
    (opens, then repeats / confirms / pauses, and a final reverses in a share of stories drawn per world). Announced
    kinds open lead 1-720 hours ahead and speak until the shock; unannounced kinds open at the shock minute."""
    mpr, m0, end_min, BURN = clock
    T, p = W["m"], W["p"]
    aft = redraw.get(AFTER)
    ga = P.stream(seed, f"text:k{k['id']}:arrivals")
    arr = _arrivals(ga, k, p, mpr, end_min)
    if aft is not None:  # stories opened after t: a fresh arrival process on that region (numbered from NEW_OCC)
        arr = [a for a in arr if not aft.late(a[1] - a[2])]
        new = _arrivals(P.stream(seed, f"text:k{k['id']}:arrivals", aft.salt), k, p, mpr, end_min)
        arr += [(NEW_OCC + j, tm, ld) for j, (_, tm, ld) in enumerate(a for a in new if aft.late(a[1] - a[2]))]
    for i, tmin, lead in arr:
        name = f"text:k{k['id']}:o{i}"
        v = 0 if aft is not None and aft.late(tmin - lead) else None  # statements issued by t (None: no redraw)
        go = P.stream(seed, name, aft.salt if v == 0 else redraw.get(name, 0))
        logxi = go.normal(0, k["xi_sd"])
        z = k["centre"] + go.normal(0, W["sd_within"], NCONTENT)
        u_fire = go.random()
        flip = go.random() < k["flip"]
        rev = bool(go.random() < W["reversal"])
        lo, hi = p["story_statements"]
        ns = int(go.integers(lo, hi + 1))
        if rev and ns < 2:
            ns = 2
        start = tmin // mpr
        d = k["sign"] * (-1.0 if flip else 1.0)
        mag = float(shape(k["shape"], math.exp(logxi)))
        # the story: times and roles first (each from its statement's stream), then the stated fields
        stm, nconf, nrep = _story(seed, k, W, i, tmin, lead, ns, rev, mpr, redraw, v)
        if aft is not None and v is None:  # opened by t: what was said by t stays, the rest goes on from it
            v = sum(not aft.late(e[1]) for e in stm)
            if start - BURN >= aft.rt:  # the shock row is not seen by t: fire or fizzle, length and reversal anew
                gr = P.stream(seed, name + ":real", aft.salt)
                u_fire = gr.random()
                if not (rev and v == ns):  # a reversal stated by t ends the story
                    rev, ns = _story_length(gr, W, p, v, rev, ns,
                                            (not k["announced"]) or tmin - 1 >= aft.cmin)
            stm, nconf, nrep = _story(seed, k, W, i, tmin, lead, ns, rev, mpr, redraw, v)
        pfire = 1 - (1 - k["pfire0"]) * (1 - W["confirm_gain"]) ** nconf
        fired = bool(u_fire < pfire)
        hab = k["habit"] ** nrep
        sm = _smooth(k, W, z)
        factor = (1.0 if fired else k["fizz_frac"]) * (0.0 if rev else 1.0) * k["link_mult"]
        total = k["mu"] * mag * hab * sm * d * factor
        o = out.occ(kind=k["id"], stream=k["stream"], arch=2, i=i, T=tmin / mpr - BURN, start=start - BURN,
                    xi=math.exp(logxi), mag=mag, surprise=np.nan, fired=fired, cancelled=rev, sign=d,
                    n_confirm=nconf, n_repeat=nrep, hab=hab, smooth=sm, link_mult=k["link_mult"], total=total,
                    thread=_thread(k, i), pfire0=k["pfire0"], content=z)
        _effect(out, k, start, total, mag, factor, end_min // mpr, T)
        for s, t, role, gs, ct in stm:
            if t >= end_min:
                break
            f = _stated(gs, W, k, {"logxi": logxi, "dir": d, "conf": ct, "surprise": np.nan, "start": start}, z)
            out.stmt(stream=k["stream"], kind=k["id"], issued=t / mpr - BURN, a0=f["a0"] - BURN, a1=f["a1"] - BURN,
                     size=f["size"], direction=f["direction"], conf=f["conf"], surprise=np.nan, content=f["content"],
                     thread=_thread(k, i), role=ROLES.index(role), arch=2, occ=o, stmt=s, occ_i=i)


def _arrivals(ga, k, p, mpr, end_min):
    """A C kind's shocks from its arrivals stream: [(i, shock minute, lead in minutes)], Poisson in rows, those whose
    story opens before the end."""
    lead_max = int(round(p["shock_lead_hours"][1] * 60)) if k["announced"] else 0
    min_lead = int(k.get("boost_min_lead_rows", 0)) * mpr if k.get("info_boost") else 0
    lead_max = max(lead_max, min_lead)
    t_rows, i, out = 0.0, -1, []
    gap_rows = k["gap_days"] * 1440 / mpr  # the same law in days at every step
    while True:
        i += 1
        t_rows += ga.exponential(gap_rows)
        lead_h = _logu(ga, *p["shock_lead_hours"])
        tmin = int(round(t_rows * mpr))
        if tmin - lead_max >= end_min:
            break
        lead = max(int(round(lead_h * 60)), min_lead) if k["announced"] else 0
        if tmin - lead >= end_min:
            continue
        out.append((i, tmin, lead))
    return out


def _story(seed, k, W, i, tmin, lead, ns, rev, mpr, redraw, v=None):
    """A C story's times and roles, each statement's from its own stream: ([(s, minute, role, stream, true conf)],
    confirms, repeats before the shock). v (the row-level redraw): statements s >= v are drawn from salted streams,
    statement v's time conditional on its being issued after t."""
    T = W["m"]
    aft = redraw.get(AFTER) if v is not None else None
    p_rep, p_conf = T["p_role_repeat"], T["p_role_confirm"]
    t, nconf, nrep, stm = tmin - lead, 0, 0, []
    for s in range(ns):
        nm = statement_name(k, i, s)
        gs = P.stream(seed, nm, aft.salt if aft is not None and s >= v else redraw.get(nm, 0))
        ur, ut = gs.random(), gs.random()
        if s:
            if aft is not None and s == v:
                t = _time_after(k, T, t, tmin, mpr, ut, aft.cmin)
            elif k["announced"]:
                t = t + int(math.floor(ut * (tmin - t))) if tmin - t >= 1 else t
            else:
                t = t + 1 + int(math.floor(-math.log1p(-ut) * k["dur"] * mpr * T["unannounced_gap_dur_frac"]))
        role = "opens" if s == 0 else ("reverses" if rev and s == ns - 1 else
                                       ("repeats" if ur < p_rep else "confirms" if ur < p_rep + p_conf else "pauses"))
        if t < tmin and role == "confirms":
            nconf += 1
        if t < tmin and role == "repeats":
            nrep += 1
        pf = 1 - (1 - k["pfire0"]) * (1 - W["confirm_gain"]) ** nconf
        stm.append((s, t, role, gs, 0.0 if role == "reverses" else pf))
    return stm, nconf, nrep


def _time_after(k, T, t, tmin, mpr, ut, cmin):
    """The minute of a C story's next statement after one at minute t (issued by the cut), conditional on its being
    at cmin or later (the first minute after the cut), from the same uniform: an announced kind's uniform minute in
    [t, tmin) restricted to [cmin, tmin); an unannounced kind's exponential gap, memoryless past the cut."""
    need = cmin - t
    if k["announced"]:
        if tmin - t - need < 1:
            raise ValueError("no minute after the cut before the shock: the story cannot go on")
        return t + need + int(math.floor(ut * (tmin - t - need)))
    x = int(math.floor(-math.log1p(-ut) * k["dur"] * mpr * T["unannounced_gap_dur_frac"]))
    return t + 1 + x if need <= 1 else cmin + x


def _story_length(gr, W, p, v, rev, ns, more):
    """A C story's reversal and statement count drawn again (realisation stream gr) given that v statements were
    issued by the cut, none of them a reversal: at least v statements, a reversal only after the v-th, and more than
    v only when a statement can still come after the cut (`more`). Rejection on the prior; the drawn (rev, ns) is
    kept if 1,000 tries find none (it always qualifies)."""
    lo, hi = p["story_statements"]
    for _ in range(1000):
        rv = bool(gr.random() < W["reversal"])
        n2 = int(gr.integers(lo, hi + 1))
        if rv and n2 < 2:
            n2 = 2
        if n2 < v or (rv and n2 == v) or (n2 > v and not more):
            continue
        return rv, n2
    return rev, ns


def _calendar(seed, k, W, out, clock, redraw, lat):
    """The calendar's dates as scheduled releases (3.3): one statement per occurrence of the date, issued
    `announce_days` before its first row, about the rows of that date. Its effect is already in the latent series.
    Occurrences are found on the world's row grid extended past its end, so a cut world keeps them."""
    mpr, m0, end_min, BURN = clock
    dt = STEPS[lat["step"]]
    ann = int(round(k["announce_days"] * 1440))
    n_ext = int(math.ceil(end_min / mpr + (ann + 2 * 1440) / mpr)) + 1
    tday = lat["tday"][0] + np.arange(n_ext) * dt
    hit = np.floor(np.mod(tday, 365.25)).astype(int) == k["doy"]
    edge = np.diff(np.r_[0, hit.astype(np.int8), 0])
    r0s, r1s = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
    for i, (r0, r1) in enumerate(zip(r0s, r1s)):
        t = int(r0) * mpr - ann
        if t >= end_min:
            break
        nm = statement_name(k, i, 0)
        gs = P.stream(seed, nm, _salt(redraw, nm, t))
        z = k["centre"] + gs.normal(0, W["sd_within"], NCONTENT)
        c = z + gs.normal(0, W["sd_obs"], NCONTENT)
        out.stmt(stream=k["stream"], kind=k["id"], issued=t / mpr - BURN, a0=int(r0) - BURN, a1=int(r1) - BURN,
                 size=np.nan, direction=np.nan, conf=1.0, surprise=np.nan, content=c, thread=_thread(k, i),
                 role=ROLES.index("schedules"), arch=0, occ=-1, stmt=0, occ_i=i)


# ================================================================ archetype B: forecast-based alerts (Task 10)
#
# An issuer holds a forecast of one driver's value d (held.driver_forecast: what was predictable at its issue plus
# the later innovations of the parts it sees) and updates it once an hour (once a row on hourly and daily steps).
# At each update it holds, for every row of the next `lead` rows, the forecast of that row as it stood then: the
# forecast for row t made with rows up to k known has age t - k. On sub-hourly steps the age is rounded up to a whole
# number of hours, so the forecast of row t uses rows up to t - age <= k only: a held forecast in held's sense (at
# most an hour staler than the update), though not necessarily one made at one of the issuer's own update times.
# Tiers and sub-regions per kind follow a truncated geometric law on their ranges (Task 10b: most kinds have one
# sub-region, as a real issuer states one alert per event for its area). Each sub-region adds its own local noise
# and the issuer its own error to that path; both are persistent processes over the rows forecast, fixed per target
# row (an update and a later one share the error of row t).
# Per sub-region and tier, a thread opens on the first run of rows whose forecast exceeds the tier's threshold (a
# quantile of the driver's unconditional law, its stochastic part taken Gaussian, so spells and jumps are
# approximated). Dips of up to the bridge (1-8 hours since Task 10b, per world) do not end a run. A run whose end
# is within the bridge of the forecast horizon is open-ended: stated with a1 = inf (and `horizon`, the last row
# forecast). The thread is restated (extends) only when the run's start moves or its end comes inside the horizon
# or moves there; horizon creep alone is no statement. A started run that the forecast now ends at this row, or a
# run that vanishes before it starts, is cancelled (cancels); in half the kinds a live alert is restated once a day
# (repeats). Tiers nest: a higher tier's run is looked for only inside the lower tier's current interval, and is
# cancelled when the lower one's thread ends or changes.
#
# In force. Statement j of a thread governs rows from floor(issued_j) up to floor(issued_{j+1}) of the next one: a
# statement issued at s was made with rows up to floor(s) - 1 known, so it can speak for row floor(s) and later. A
# row is in force when it is in the governing statement's interval and that statement is not of an ending role, and
# covered (in force or announced and not yet started) from floor(issued) to the interval's end. This is what the
# behavioural effect uses, so an alert's effect on row t depends only on forecasts made with rows up to t - 1.
#
# World end. The path of an update near the end of the world runs past its last row; those rows count as below the
# threshold. So B statements are exact only on a padded latent: build it `pad_rows(m, step)` rows longer than the N
# rows wanted and call realise(..., n_keep=N), which keeps statements and watch declarations issued at or before N
# and trims the effects to BURN + N rows (Task 14's world.sample and build do this).

WATCH_FIELDS = ("stream", "kind", "issued", "a0", "a1")


def pad_rows(m, step):
    """Rows to add to a latent world past the N rows wanted so B statements issued up to N are exact: the longest
    forecast lead (params.alert_forecast_age_hours) in rows of the step, rounded up."""
    return int(math.ceil(m["params"]["alert_forecast_age_hours"][1] * 60 / (STEPS[step] * 1440)))


def _trunc_geom(g, lohi, q):
    """A whole number in [lo, hi] with P(r) proportional to (1 - q)^(r - lo), by inversion of one uniform: q = 0 is
    the uniform law, larger q puts more weight on lo (Task 10b: alert tiers and sub-regions)."""
    lo, hi = int(lohi[0]), int(lohi[1])
    w = (1.0 - q) ** np.arange(hi - lo + 1)
    return lo + int(min(np.searchsorted(np.cumsum(w) / w.sum(), g.random(), side="right"), hi - lo))


def _alert_kind_keys(g, k, m, W):
    """B kind constants, drawn from the kind's stream after the common keys."""
    T, p = m["params"]["v9_text"], m["params"]
    k["driver"] = int(g.integers(0, max(W.get("n_drivers", 0), 1)))
    k["lead_hours"] = float(_logu(g, *p["alert_forecast_age_hours"]))
    nt = _trunc_geom(g, p["alert_tiers"], T["alert_tiers_geom_p"])
    k["quantiles"] = sorted(float(q) for q in g.uniform(*p["alert_threshold_quantile"], nt))
    k["regions"] = _trunc_geom(g, p["alert_subregions"], T["alert_subregions_geom_p"])
    k["reissue"] = bool(g.random() < p["alert_reissue_daily"])
    k["merge_hours"] = float(_logu(P.stream(W["seed"], "text:alert_bridge"), *T["alert_merge_hours_logu"]))  # per world
    k["effect"] = choice(g, m, "alert_effect") == "extra_effect"
    k["issue_min"] = int(g.integers(0, 1440))
    k["see_share"] = float(g.uniform(*T["alert_sees_share"]))
    k["err_sd"] = float(g.uniform(*T["alert_err_sd"]))
    k["err_hl_hours"] = float(_logu(g, *T["alert_noise_halflife_hours_logu"]))
    k["region_sd"] = float(g.uniform(*T["alert_region_sd"]))
    k["region_hl_hours"] = float(_logu(g, *T["alert_noise_halflife_hours_logu"]))
    k["tier_dir"] = [_unit(g) for _ in range(1, nt)]  # each higher tier's shift direction (kept for _centre_kinds)
    k["tier_centre"] = _tier_centres(k, T)
    k["size_alt_sd"] = float(T["alert_size_alt_sd"])


def _tier_centres(k, T):
    """A B kind's content centre per tier: the kind's centre, then the centre shifted by alert_tier_content_shift
    along each higher tier's direction, renormalised."""
    out = [k["centre"]]
    for u in k["tier_dir"]:
        v = k["centre"] + T["alert_tier_content_shift"] * u
        out.append(v / np.linalg.norm(v))
    return out


def _ar1_rows(g, n, sd, hl_rows, tail=None):
    """A stationary AR(1) over n rows with sd `sd` and half-life `hl_rows`; its start state is drawn first, so a
    longer world extends it. tail = (generator, r0): the innovations of rows >= r0 (and the start state when r0 is 0)
    from that generator instead, so rows before r0 are bit-identical and row r0 on goes on from row r0 - 1's state."""
    phi = 0.5 ** (1 / max(hl_rows, 1e-9))
    x0 = sd * g.normal()
    w = g.normal(0, 1, n)
    if tail is not None:
        g2, r0 = tail[0], max(0, int(tail[1]))
        x0b = sd * g2.normal()
        if r0 < n:
            w[r0:] = g2.normal(0, 1, n)[r0:]
            if r0 == 0:
                x0 = x0b
    return lfilter([sd * math.sqrt(1 - phi * phi)], [1.0, -phi], w, zi=[phi * x0])[0]


def _issuer_noise(seed, name, n, sd, hl_rows, redraw, r0):
    """A B issuer's noise path `name` (its error, or one sub-region's noise). redraw[name] = (salt, row): rows from
    latent row `row` on drawn again (an AR(1) going on from its state there); = salt: the whole path drawn again;
    with the row-level redraw (AFTER) and no entry of its own, (its salt, r0)."""
    v = redraw.get(name, 0)
    if not v and redraw.get(AFTER) is not None:
        v = (redraw[AFTER].salt, r0)
    if isinstance(v, tuple):
        return _ar1_rows(P.stream(seed, name), n, sd, hl_rows, tail=(P.stream(seed, name, int(v[0])), int(v[1])))
    return _ar1_rows(P.stream(seed, name, v), n, sd, hl_rows)


def driver_thresholds(seed, k, lat, T):
    """Thresholds at the kind's quantiles of its driver's unconditional law: the deterministic part (mean, daily and
    annual cycles) at a uniform row of a year on the world's step grid, plus the stochastic part (variance 1, taken
    Gaussian), by Monte Carlo on the kind's own stream. Uses no realised row."""
    info = lat["drivers"][k["driver"]]
    if "law" not in info:
        raise KeyError("the driver has no 'law' (latent.sample from Task 10 on records it)")
    law = info["law"]
    g = P.stream(seed, f"text:k{k['id']}:law")
    M = int(T["alert_law_draws"])
    dt = STEPS[lat["step"]]
    t = lat["tday"][0] + g.integers(0, max(1, int(round(365.25 / dt))), M) * dt
    v = law["mu"] + g.normal(0, 1, M)
    if law["daily"]:
        v = v + law["daily"][0] * np.cos(2 * np.pi * t + law["daily"][1])
    if law["annual"]:
        v = v + law["annual"][0] * np.cos(2 * np.pi * t / 365.25 + law["annual"][1])
    return np.quantile(v, k["quantiles"])


def _first_run(E, lo, hi, gap, within=None):
    """(start, end) columns of the first run of True in E[lo:hi], gaps of up to `gap` columns merged, or None. With
    `within`, the run that goes on from column 0 (= lo): its first True is at most `within` columns after it, and
    the run starts at 0."""
    if hi <= lo:
        return None
    nz = np.flatnonzero(E[lo:hi])
    if not len(nz) or (within is not None and (lo != 0 or nz[0] > within)):
        return None
    brk = np.flatnonzero(np.diff(nz) > gap + 1)
    last = nz[brk[0]] if len(brk) else nz[-1]
    return lo + (0 if within is not None else int(nz[0])), lo + int(last) + 1


def _first_runs(E, gap):
    """_first_run(E[i], 0, L, gap) for every row i at once: (start, end) arrays, start -1 where a row has none."""
    m, L = E.shape
    has = E.any(1)
    fs = np.where(has, E.argmax(1), -1)
    cs = np.concatenate([np.zeros((m, 1), np.int64), np.cumsum(E, 1)], 1)
    c = np.arange(L)
    more = cs[:, np.minimum(c + gap + 2, L)] - cs[:, c + 1] > 0  # another True within gap + 1 columns
    end = (E & ~more & (c[None, :] >= fs[:, None])).argmax(1) + 1
    return fs, np.where(has, end, -1)


def _alert_step(st, run, now, L, can_open, cap, lo, hi, parent, reissue, emit, opener, gap):
    """One update of one (sub-region, tier) thread.

    st: None or [a0, a1, thread, parent thread, e] in rows: the stated interval (a1 = inf when open-ended) and e, the
    end of the run as last forecast (one past its last row above the threshold). run(lo, hi, within=None):
    _first_run on the path's exceedances (column h = row now + h, L columns). can_open: whether the run may be
    open-ended (a higher tier only under an open-ended lower one); cap: the lower tier's stated end (inf for the
    first tier); lo, hi: the columns the tier may use (the lower tier's interval); parent: the lower tier's thread
    (-1 for the first tier or when it has none); gap: the bridge, rows below the threshold that do not end a run.

    A run whose end is within the bridge of the horizon is open-ended. A started run goes on while the forecast
    shows it again within the bridge of its end e; while the horizon is too short to tell, nothing is said. Once
    the forecast shows the dip longer than the bridge, a run still stated to go on is cancelled at this row; a run
    whose stated end has passed simply ends. Returns the new state."""
    def end(r):
        return math.inf if can_open and r[1] + gap >= L else now + r[1]

    if st is not None and (st[4] + gap < now or st[3] != parent):
        if st[1] > now:  # the lower tier's thread ended or changed, or the dip outlasted the bridge, with rows left
            emit(st, "cancels", st[0], st[1] if st[0] >= now else min(st[4], now))
        st = None
    if st is not None:
        if st[0] < now:  # started
            within = st[4] + gap - now
            r = run(lo, hi, within=within)
            if r is None:
                if within < L:  # the forecast shows the dip outlasting the bridge: the run ended at e
                    if st[1] > now:
                        emit(st, "cancels", st[0], min(st[4], now))
                    st = None
            else:
                st[4] = now + r[1]
                if end(r) != st[1]:  # the end comes inside the horizon, or moves (open-ended creep is no change)
                    st[1] = end(r)
                    emit(st, "extends", st[0], st[1])
                elif reissue:
                    emit(st, "repeats", st[0], st[1])
        else:
            r = run(lo, hi)
            if r is not None and now + r[0] <= st[1] + gap and now + r[1] + gap >= st[0]:  # the same run, moved
                st[4] = now + r[1]
                if (now + r[0], end(r)) != (st[0], st[1]):
                    st[0], st[1] = now + r[0], end(r)
                    emit(st, "extends", st[0], st[1])
                elif reissue:
                    emit(st, "repeats", st[0], st[1])
            else:
                emit(st, "cancels", st[0], st[1])
                st = None
    if st is not None and st[1] > cap:  # the lower tier's run now ends earlier: this one ends with it
        if st[0] >= cap:
            emit(st, "cancels", st[0], st[1])
            st = None
        else:
            st[1] = st[4] = cap
            emit(st, "extends", st[0], st[1])
    if st is None:
        r = run(lo, hi)
        if r is not None:
            st = [now + r[0], end(r), opener(), parent, now + r[1]]
            emit(st, "opens", st[0], st[1])
    return st


def force_spans(issued, a0, a1, role, thread):
    """Per statement (any coordinates, rows): (cover0, force0, end). The statement governs rows from floor(issued)
    to floor(issued) of its thread's next statement; it is in force on [force0, end) = its interval within that, and
    covers [cover0, end) (announced rows before the start included). Ending roles are in force nowhere."""
    issued, a0, a1 = (np.asarray(x, float) for x in (issued, a0, a1))
    role, thread = np.asarray(role), np.asarray(thread)
    g = np.floor(issued)
    nxt = np.full(len(g), np.inf)
    o = np.lexsort((issued, thread))
    same = thread[o][1:] == thread[o][:-1]
    nxt[o[:-1][same]] = g[o][1:][same]
    end = np.minimum(a1, nxt)
    end = np.where(np.isin(role, _ENDING), -np.inf, end)
    return g, np.maximum(a0, g), end


def _alert_kind(seed, k, W, out, clock, redraw, lat):
    """Archetype B (see the section's notes): one issuer's alerts on one driver, per sub-region and tier."""
    mpr, m0, end_min, BURN = clock
    T = W["m"]
    n = end_min // mpr
    info = lat["drivers"][k["driver"]]
    c = lat["comp"][info["name"]]
    names = list(c["names"])
    u = P.stream(seed, f"text:k{k['id']}:sees").random(len(names))
    sees = [nm for nm, x in zip(names, u) if x < k["see_share"]]
    theta = driver_thresholds(seed, k, lat, T)
    rh = max(1, int(round(60 / mpr)))  # rows per update: an hour on sub-hourly steps, else one row
    cad = max(60, mpr)  # minutes between updates
    L = max(1, int(round(k["lead_hours"] * 60 / mpr)))
    G = int(round(k["merge_hours"] * 60 / mpr))  # the bridge: dips of up to G rows below the threshold do not end a run
    D = (G + 1) // max(1, cad // mpr) + 3  # updates over which a run's thread can still change after its last sight
    off = k["issue_min"] % cad
    t0 = (off - m0) % cad
    if t0 < mpr:  # the first update is made once row 0 is complete
        t0 += cad * int(math.ceil((mpr - t0) / cad))
    smin = np.arange(t0, end_min, cad, dtype=np.int64)
    aft = redraw.get(AFTER)
    r0 = None
    if aft is not None:  # the first latent row no update issued by t forecast (its path covers now .. now + L - 1)
        vis = smin[smin / mpr - BURN <= aft.t]
        r0 = int(vis.max()) // mpr + L if len(vis) else 0
    eps = _issuer_noise(seed, f"text:k{k['id']}:err", n, k["err_sd"], k["err_hl_hours"] * 60 / mpr, redraw, r0)
    iss_d = lat.setdefault("issuer", {})[k["id"]] = {
        "driver": info["name"], "sees": sees, "lead": L, "update_rows": rh, "thresholds": theta, "bridge": G,
        "forecast": H.driver_forecast(c, sees, L, own_error=eps), "error": eps, "region_noise": []}
    if not len(smin):
        return
    now = smin // mpr  # the first row not known at the update
    # the path: column h is row now + h, with age h + 1 (rows up to now - 1 known), rounded up to whole hours on
    # sub-hourly steps (rows up to now + h - age known: a held forecast at most an hour staler than the update)
    age = rh * np.ceil(np.arange(1, L + 1) / rh).astype(np.int64)
    RW = now[:, None] + np.arange(L)[None, :]
    valid = RW < n
    RWc = np.minimum(RW, n - 1)
    Pm = np.empty(RW.shape)
    for a in np.unique(age):
        cols = np.flatnonzero(age == a)
        Pm[:, cols] = H.driver_forecast(c, sees, int(a))[RWc[:, cols]]
    day = (smin + m0) // 1440
    new_day = np.r_[True, day[1:] != day[:-1]]
    # watch declarations: from each period's first update over the period's rows (a day, or a short period on
    # daily steps)
    per = int(periods(lat["step"])[0]) * mpr  # the short period in minutes: a day, or 7 rows on daily steps
    pid = (smin + m0) // per
    for i in np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]]):
        out.w["stream"].append(k["stream"])
        out.w["kind"].append(k["id"])
        out.w["issued"].append(smin[i] / mpr - BURN)
        out.w["a0"].append(int(now[i]) - BURN)
        out.w["a1"].append(int(now[i]) + per // mpr - BURN)
    threads = []  # per thread: key (update, region, tier) and its statements (update, role, a0, a1, margin)
    nt, R = len(theta), k["regions"]
    for r in range(R):
        eta = _issuer_noise(seed, f"text:k{k['id']}:r{r}", n, k["region_sd"], k["region_hl_hours"] * 60 / mpr,
                            redraw, r0)
        iss_d["region_noise"].append(eta)
        V = Pm + (eps + eta)[RWc]
        Es = [valid & (V > th) for th in theta]
        fs0, end0 = _first_runs(Es[0], G)
        any0 = fs0 >= 0
        # a thread can change only at an update whose path shows a run, or within the bridge after the last one
        cs = np.cumsum(np.r_[0, any0.astype(np.int64)])
        idx = np.arange(len(any0))
        active = np.flatnonzero(cs[idx + 1] - cs[np.maximum(idx + 1 - D, 0)] > 0)
        fs0, end0 = fs0.tolist(), end0.tolist()
        sts = [None] * nt
        for i in active.tolist():
            nw = int(now[i])
            parent, lo, hi, can_open, cap = -1, 0, L, True, math.inf
            for tr in range(nt):
                if tr == 0:  # the first tier always looks at the whole path: its first runs are precomputed
                    def run(lo, hi, within=None, i=i):
                        f = fs0[i]
                        if hi <= lo or f < 0 or (within is not None and f > within):
                            return None
                        return (0 if within is not None else f), end0[i]
                else:
                    def run(lo, hi, within=None, E=Es[tr][i]):
                        return _first_run(E, lo, hi, G, within)
                def emit(st, role, a0, a1, i=i, tr=tr, nw=nw):
                    mg = np.nan
                    if role != "cancels":
                        cols = np.arange(max(a0, nw) - nw, int(min(a1 - nw, L)))
                        mg = float((V[i, cols] - theta[tr]).max()) if len(cols) else np.nan
                    threads[st[2]]["stmts"].append((i, role, a0, a1, mg))

                def opener(i=i, tr=tr):
                    threads.append({"key": (i, r, tr), "region": r, "tier": tr, "stmts": []})
                    return len(threads) - 1
                sts[tr] = _alert_step(sts[tr], run, nw, L, can_open, cap, lo, hi, parent,
                                      k["reissue"] and bool(new_day[i]), emit, opener, G)
                if sts[tr] is None:
                    parent, lo, hi = -1, 0, 0
                else:
                    # a higher tier is open-ended only when this one is, and never stated past this one's end
                    can_open, cap = sts[tr][1] == math.inf, sts[tr][1]
                    parent = sts[tr][2]
                    lo = max(0, sts[tr][0] - nw)
                    hi = max(lo, int(min(L, sts[tr][1] - nw)))
    # threads in the order they opened (update, region, tier): the same order in a cut or extended world
    order = sorted(range(len(threads)), key=lambda j: threads[j]["key"])
    rel = W["rel"]["size"]
    # gate B fix (21 Nov): an alert states the direction it implies for the target, as a real extractor reads one
    # (a heat warning means demand goes up): the sign of the driver's response above its threshold, with the
    # world's direction reliability (else a fair sign); none on cancels, nor where the kind has no such sign
    # (real-series foresight paths: real.py's kinds on the negated path are kinds of their own)
    sgn = float(k.get("dir_sign", c.get("dir_sign", np.nan)))  # a real foresight path states its own (real.py)
    top = {"issued": [], "a0": [], "a1": [], "role": [], "thread": []}
    col = {f: [] for f in ("issued", "a0", "a1", "size", "content", "thread", "role", "stmt", "occ_i", "tier",
                           "region", "horizon", "direction")}
    for o, j in enumerate(order):
        th = threads[j]
        name = f"text:k{k['id']}:o{o}"
        sz = _salt(redraw, name, int(smin[th["stmts"][0][0]]))  # a thread opened after t: its content anew
        z = k["tier_centre"][th["tier"]] + P.stream(seed, name, sz).normal(0, W["sd_within"], NCONTENT)
        for sidx, (i, role, a0, a1, mg) in enumerate(th["stmts"]):
            nm = statement_name(k, o, sidx)
            gs = P.stream(seed, nm, _salt(redraw, nm, int(smin[i])))
            cv = z + gs.normal(0, W["sd_obs"], NCONTENT)
            us, e, alt = gs.random(), gs.normal(), abs(gs.normal(0, k["size_alt_sd"]))
            size = k["size_const"] * ((mg if us < rel else alt) + T["size_noise_sd"] * e) if np.isfinite(mg) else np.nan
            ud, ua = gs.random(), gs.random()  # drawn after the earlier fields, which keep their values
            dr = (sgn if ud < W["rel"]["direction"] else (1.0 if ua < 0.5 else -1.0)) \
                if role != "cancels" and np.isfinite(sgn) else np.nan
            iss = smin[i] / mpr
            for f, v in zip(col, (iss - BURN, a0 - BURN, a1 - BURN, size, cv, _thread(k, o), ROLES.index(role), sidx, o,
                                  th["tier"], th["region"], int(now[i]) + L - BURN, dr)):
                col[f].append(v)
            if th["tier"] == nt - 1:
                for f, v in zip(top, (iss, a0, a1, ROLES.index(role), o)):
                    top[f].append(v)
    ns = len(col["issued"])
    for f, v in dict(col, stream=[k["stream"]] * ns, kind=[k["id"]] * ns,
                     conf=[np.nan] * ns, surprise=[np.nan] * ns, arch=[1] * ns, occ=[-1] * ns).items():
        out.s[f].extend(v)
    # behavioural effect (alert_effect "extra_effect"): on the rows where the top tier is in force, in proportion to
    # the share of sub-regions under it
    if k["effect"] and top["issued"] and k["link_mult"] != 0:
        _, f0, f1 = force_spans(top["issued"], top["a0"], top["a1"], top["role"], top["thread"])
        f1 = np.minimum(f1, n)
        ok = f1 > f0
        if ok.any():
            cnt = np.zeros(n + 1)
            np.add.at(cnt, f0[ok].astype(np.int64), 1.0)
            np.add.at(cnt, f1[ok].astype(np.int64), -1.0)
            frac = np.cumsum(cnt)[:n] / R
            rows = np.flatnonzero(frac > 0)
            out.rows.append(rows)
            out.loc.append(k["mu"] * k["sign"] * k["link_mult"] * frac[rows])
            out.lsc.append(k["sg"] * k["link_mult"] * frac[rows])
            out.kloc.append(np.full(len(rows), k["id"]))


_OCC_INT = ("kind", "stream", "arch", "i", "start", "n_confirm", "n_repeat", "thread")
_OCC_BOOL = ("fired", "cancelled")


def realise(rng, lat, streams, redraw=None, n_keep=None):
    """Realise the streams on a latent world. rng: an int seed or a Generator (one draw), or None for the text seed
    of `draw_streams`. redraw: {stream name: salt} (see `statement_name`; a B issuer's noise "text:k<j>:err" and
    "text:k<j>:r<region>" also take (salt, latent row): that path from the row on), and {AFTER: (salt, t)}: the
    row-level redraw of every draw nothing issued by t has used (see "the row-level redraw" above). Returns
      effects: LOC, LSC, SKW, JMP, DFR, CAP (per latent row, BURN + N, innovation-scale units as
               eventpfn_direct.event_layer returns them); latent (sig * LOC, through the noise's AR filter when
               `propagate`: pass it as latent.compose(lat, effects=latent, scale=LSC)); by_kind {kind id: that
               kind's share of latent}; propagate (bool); and occ, one entry per occurrence with what decided it.
      statements: a struct of arrays sorted by issue time (FIELDS plus occ_i, and B_FIELDS: an alert's tier and
               sub-region, -1 for other archetypes). `occ` points into this realisation's effects["occ"] and is NOT
               stable when the world is cut or extended (it counts earlier kinds' occurrences); `thread` (kind id x
               1e6 + occurrence index) is stable and is the join key.
      watch: B issuers' watch declarations (WATCH_FIELDS), each over the rows of one day (one short period on daily
             steps) from its first update in it.
    B kinds also record their issuer in lat["issuer"][kind id] (driver, sees, lead, update_rows, thresholds, bridge,
    forecast = held.driver_forecast at the lead, error and region_noise, the noise added to its path), the same dicts
    as effects["issuer"].

    n_keep (Task 10 fix round 1): B statements need the rows their issuer forecasts, up to 72 hours past the issue.
    Pass a latent padded by pad_rows(m, step) rows past the N rows wanted and n_keep = N: statements and watch
    declarations issued at or before N are kept, effects and issuer arrays are trimmed to BURN + N rows, and the
    occurrence table keeps the occurrences that start before N or that a kept statement points to (`occ` pointers
    renumbered). Without padding, B statements issued in the last 72 hours can differ from a longer world's."""
    BURN, N = lat["BURN"], lat["N"]
    n = BURN + N
    out = _Out()
    redraw = dict(redraw or {})
    if streams:
        W = streams[0]["world"]
        seed = W["seed"] if rng is None else P.world_seed(rng)
        mpr = int(round(STEPS[lat["step"]] * 1440))
        clock = (mpr, int(round(lat["tday"][0] * 1440)), n * mpr, BURN)
        if redraw.get(AFTER) is not None and not isinstance(redraw[AFTER], _After):
            redraw[AFTER] = _After(*redraw[AFTER], mpr, BURN)
        for k in kinds(streams):
            if k.get("calendar"):
                _calendar(seed, k, W, out, clock, redraw, lat)
            elif k["arch"] == "A":
                _release_kind(seed, k, W, out, clock, redraw)
            elif k["arch"] == "C":
                _shock_kind(seed, k, W, out, clock, redraw)
            elif k["arch"] == "B":
                _alert_kind(seed, k, W, out, clock, redraw, lat)  # Task 10
    LOC, LSC = np.zeros(n), np.zeros(n)
    by_kind = {}
    if out.rows:
        rows, loc, lsc, kl = map(np.concatenate, (out.rows, out.loc, out.lsc, out.kloc))
        LOC = np.bincount(rows, loc, n)
        cap = streams[0]["world"]["m"]["lsc_cap"]
        LSC = np.clip(np.bincount(rows, lsc, n), -cap, cap)
        for j in np.unique(kl):
            by_kind[int(j)] = _latent(lat, streams, np.bincount(rows[kl == j], loc[kl == j], n))
    for k in kinds(streams or []):
        if k["arch"] in "ABC" and not k.get("calendar"):
            by_kind.setdefault(k["id"], np.zeros(n))
    occ = {}
    for f, v in out.o.items():
        dt = int if f in _OCC_INT else bool if f in _OCC_BOOL else float
        occ[f] = np.array(v, dt) if f != "content" else np.array(v, np.float32).reshape(-1, NCONTENT)
    if not out.no:
        occ = {f: np.zeros(0, int if f in _OCC_INT else bool if f in _OCC_BOOL else float)
               for f in _OCC_INT + _OCC_BOOL + ("T", "xi", "mag", "surprise", "sign", "hab", "smooth", "link_mult",
                                                "total", "pfire0")}
        occ["content"] = np.zeros((0, NCONTENT), np.float32)
    effects = {"LOC": LOC, "LSC": LSC, "SKW": np.zeros(n), "JMP": np.zeros(n), "DFR": np.full(n, np.nan),
               "CAP": np.full(n, np.inf), "latent": _latent(lat, streams, LOC), "by_kind": by_kind, "occ": occ,
               "propagate": bool(streams and streams[0]["world"]["propagate"] and _ar(lat) is not None),
               "issuer": {j: v for j, v in lat.get("issuer", {}).items()
                          if any(k["id"] == j and k["arch"] == "B" for k in kinds(streams or []))}}
    watch = {f: np.array(v, np.int64 if f in ("stream", "kind") else float) for f, v in out.w.items()}
    o = np.lexsort((watch["kind"], watch["issued"]))
    res = {"effects": effects, "statements": _template(_statements(out.s), streams),
           "watch": {f: v[o] for f, v in watch.items()}}
    return res if n_keep is None else _keep(res, BURN, n_keep)


def _keep(res, BURN, n_keep):
    """realise's output on a padded latent, cut to what a world of n_keep scored rows shows (see realise)."""
    nb = BURN + int(n_keep)
    S = res["statements"]
    ks = S["issued"] <= n_keep
    S = {f: v[ks] for f, v in S.items()}
    Wd = res["watch"]
    Wd = {f: v[Wd["issued"] <= n_keep] for f, v in Wd.items()}
    e = dict(res["effects"])
    for f in ("LOC", "LSC", "SKW", "JMP", "DFR", "CAP", "latent"):
        e[f] = e[f][:nb]
    e["by_kind"] = {j: v[:nb] for j, v in e["by_kind"].items()}
    oc = e["occ"]
    if len(oc["kind"]):
        ref = S["occ"][S["occ"] >= 0]
        keep = oc["start"] < n_keep
        keep[ref] = True
        new = np.cumsum(keep) - 1
        e["occ"] = {f: v[keep] for f, v in oc.items()}
        S["occ"] = np.where(S["occ"] >= 0, new[np.maximum(S["occ"], 0)], -1)
    for d in e["issuer"].values():
        for f in ("forecast", "error"):
            d[f] = d[f][:nb]
        d["region_noise"] = [v[:nb] for v in d["region_noise"]]
    return {"effects": e, "statements": S, "watch": Wd}


def _ar(lat):
    """The noise component's AR polynomial, or None (no linear noise, or a pure MA / white noise)."""
    c = lat["comp"].get("noise") if "comp" in lat else None
    if c is None or c["kind"] != "linear" or len(c["ar"]) < 2:
        return None
    return c["ar"]


def _latent(lat, streams, loc):
    """Location effects in latent units: sig * LOC, passed through the noise's AR filter (1 / ar, v8's
    propagation, eventpfn_direct.sample_world) in worlds where W["propagate"] (p_effect_propagates, v8's 30%)."""
    e = loc * lat["sig"]
    a = _ar(lat)
    if streams and streams[0]["world"]["propagate"] and a is not None:
        e = lfilter([1.0], a, e)
    return e


_S_INT = ("stream", "kind", "thread", "role", "arch", "occ", "stmt", "occ_i") + B_FIELDS


def _unit_rows(X):
    """Statement contents at unit length, as real ones are (embed_fields.project), in float32."""
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.where(n > 0, n, 1)).astype(np.float32)


def _statements(s):
    n = len(s["issued"])
    S = {}
    for f, v in s.items():
        if f == "content":
            S[f] = _unit_rows(np.array(v, float).reshape(n, NCONTENT))
        elif f in _S_INT:
            S[f] = np.array(v, np.int64)
        else:
            S[f] = np.array(v, float)
    order = np.lexsort((S["stmt"], S["thread"], S["issued"]))
    return {f: v[order] for f, v in S.items()}


# ================================================================ archetypes D, E, F and extraction errors (Task 11)
#
# D, E and F react to the observed series y (scored rows), so they are made after the series is composed:
# reactive(rng, y, lat, streams, realised=realise(...)). The clock is 3.1's: row r's value is known at the end of row
# r, time r + 1. So a statement issued at s uses y up to row floor(s) - 1 only, and a statement issued at or before t
# is unchanged when y from row t on changes.
#
# D (reports). A kind reports either large moves or the shocks of one C kind. A move at row r is |y[r] - y[r-1]|
# above the kind's quantile (U(report_quantile)) of the absolute moves over the window of rows before r (a number of
# short periods, U(report_window_periods), at least report_min_rows); each is reported with the kind's probability,
# issued at the end of row r plus a delay (exponential, mean log-uniform in report_delay_hours_logu), about [r, r+1).
# A shock kind reports each shock of its C kind that has shown (not cancelled, nonzero effect) after the end of the
# first row on which its location effect is nonzero (a delayed-peak kernel shows later than the shock row), about
# that row. Stated size: the move over the threshold, or the largest effect on the rows complete at the issue time
# (log scale; never the effect's later rows); direction its sign; both with the world's reliabilities.
#
# E (reactive chatter). Self-exciting arrivals in rows: the rate in row r is base x the hour-of-day profile
# (averaged over the row, so it is 1 on daily steps) x max(0, 1 + gain (x_{r-1} - 1)) plus the excitation of earlier
# arrivals (branching ratio U(chatter_branching), decay log-uniform in hours), where x_{r-1} is row r-1's absolute
# change over an EWMA of earlier ones (capped). The world's chatter touches about f ~ U(chatter_touched_min,
# chatter_max_touched_frac) of rows, f split over its E kinds by a Dirichlet. Each row draws its count from one
# uniform of a per-row stream (`text:k<j>:rows`), each arrival its minute and fields from its own stream. In
# `chatter_hidden_stream` (20%) of worlds with E kinds, one A or C kind (`hidden`) speaks through one E stream; it is
# drawn in draw_streams and realised by `realise` like any other A or C kind. For the 3.9 labels such an E stream is
# not redundant: it carries an A or C kind (`k["hidden"]` is True), labelled as that kind would be.
#
# F (unrelated). Poisson arrivals at random minutes (mean gap log-uniform in hours, at least one row), random fields;
# independent of y.
#
# Extraction errors (3.6, kept from v8), on every statement A to F, with rates drawn per world: missing (dropped),
# mislabelled (another kind of the world, its content redrawn about that kind's centre), misdated (issued 1-3 rows
# later, never earlier) and spurious (v8's, uniform in time: a Poisson count per row at err["spurious"] x the world's
# nominal statements per row, which comes from the kinds' constants; each of a kind chosen by nominal rate, with a
# fresh thread of its own, in the form of a real thread's first statement of that kind; see `_spurious`). A real
# statement's errors come from a hash of (world seed, thread, stmt), so they depend on that statement alone; nothing
# is issued earlier than the statement it comes from. Statements carry ERR_FIELDS: `err` (bits ERR_MISLABEL, ERR_MISDATE,
# ERR_SPURIOUS, ERR_WRONG_REGION), `true_kind` (-1 on spurious ones), `true_issued` (nan on spurious ones) and
# `true_region` (-1 on spurious ones and on statements without a region) and `true_thread` (-1 on spurious ones).
# Wrong region (Task 34's audit: real extractors name the wrong region or sub-region in 0.18-0.25 of AEMO and NWS
# statements): at a rate drawn per world from U(0, extraction_wrong_region_max), from its own stream
# "text:react:region" so no other draw moves, a statement of a kind with more than one region (archetype B) states
# another of its kind's regions, uniform over the others, from the same per-statement hash. It is attached where a
# real observer would attach it (ruling, 21 Nov): it leaves its own sub-region's thread and joins the thread of the
# same kind and tier in the stated region that was last active by its issue (statements as extracted, in issue
# order, so causal) and not ended there; with none, it opens a fresh thread of that region (an id above every real
# and spurious thread, from its true thread and statement). Its content and stated fields stay as its issuer made
# them; the 3.9 labels read the true fields.

REACTIVE = ("D", "E", "F")
ERR_FIELDS = ("err", "true_kind", "true_issued", "true_region", "true_thread")
ERR_MISLABEL, ERR_MISDATE, ERR_SPURIOUS, ERR_WRONG_REGION = 1, 2, 4, 8


def _reactive_setup(seed, m, W, streams, j):
    """World and kind constants for D, E, F and the extraction errors (draw_streams calls it last). Adds the hidden
    A or C kind (id j, after every other kind, so no other kind's id moves) to one E stream in chatter_hidden_stream
    of the worlds with E kinds. Draws come from "text:react", "text:react:e" and each kind's "text:k<j>:react"."""
    T, p = m["params"]["v9_text"], m["params"]
    g = P.stream(seed, "text:react")
    em, dm = p["extraction_error_max"], p["extraction_misdate_max"]
    # Task 22: missing and mislabel have their own ranges (Task 34's audit: missing 0.23-0.32, AEMO mislabel 0.27)
    mx = {"missing": p.get("extraction_missing_max", em), "mislabel": p.get("extraction_mislabel_max", em),
          "spurious": em}
    err = {f: float(g.uniform(0, mx[f])) for f in ("missing", "mislabel", "spurious")}
    err["misdate"] = float(g.uniform(0, dm))
    # its own stream, so every draw of "text:react" stays where it was (Task 34's audit: wrong region 0.18-0.25)
    err["wrong_region"] = float(P.stream(seed, "text:react:region").uniform(0, p["extraction_wrong_region_max"]))
    if W.get("info_boost"):
        err["missing"] = min(err["missing"], 0.12)
        err["mislabel"] = min(err["mislabel"], 0.12)
        err["spurious"] = min(err["spurious"], 0.08)
        err["misdate"] = min(err["misdate"], 0.08)
    touched = float(g.uniform(min(T["chatter_touched_min"], p["chatter_max_touched_frac"]), p["chatter_max_touched_frac"]))
    u_hid, u_arch, u_which = g.random(3)
    W["react"] = {"err": err, "touched": touched, "hidden": None}
    es = [s for s in streams if s["arch"] == "E"]
    if es and u_hid < p["chatter_hidden_stream"]:
        arch = "C" if u_arch < T["p_hidden_shock"] else "A"
        s = es[int(u_which * len(es))]
        k = _kind(seed, j, arch, m, W)
        k["stream"], k["hidden"] = s["id"], True
        s["kinds"].append(k)
        W["react"]["hidden"] = j
    ks = kinds(streams)
    ek = [k for k in ks if k["arch"] == "E"]
    w = P.stream(seed, "text:react:e").dirichlet(np.ones(max(len(ek), 1)))
    cs = [k["id"] for k in ks if k["arch"] == "C"]
    for k in ks:
        if k["arch"] not in REACTIVE:
            continue
        gk = P.stream(seed, f"text:k{k['id']}:react")
        r = {}
        if k["arch"] == "D":
            u_tr, u_c = gk.random(2)
            r["follow"] = cs[int(u_c * len(cs))] if cs and u_tr < T["p_report_shock"] else -1
            r["q"] = float(gk.uniform(*T["report_quantile"]))
            r["window_periods"] = float(gk.uniform(*T["report_window_periods"]))
            r["prob"] = float(gk.uniform(*T["report_prob"]))
            r["delay_hours"] = float(_logu(gk, *T["report_delay_hours_logu"]))
        elif k["arch"] == "E":
            r["rate"] = -math.log1p(-touched) * float(w[ek.index(k)])  # mean arrivals per row
            r["eta"] = float(gk.uniform(*T["chatter_branching"]))
            r["decay_hours"] = float(_logu(gk, *T["chatter_decay_hours_logu"]))
            r["gain"] = float(gk.uniform(*T["chatter_change_gain"]))
            r["hour_amp"] = float(gk.uniform(*T["chatter_hour_amp"]))
            r["hour_peak"] = float(gk.uniform(0, 24))
            r["scale_hl_rows"] = float(_logu(gk, *T["chatter_scale_halflife_rows_logu"]))
        else:
            r["gap_hours"] = float(_logu(gk, *T["unrelated_gap_hours_logu"]))
            r["span_hours"] = float(_logu(gk, *T["unrelated_span_hours_logu"]))
        k["react"] = r


def _rows_u(seed, name, n, c, redraw):
    """n x c uniforms, one row of c per series row, from stream `name`; row r depends on nothing drawn for later
    rows (a world with fewer rows gets the first rows). redraw[name] = salt redraws every row; (salt, r0) redraws
    rows r0 and later only."""
    v = redraw.get(name, 0)
    salt, r0 = (v, 0) if not isinstance(v, tuple) else v
    U = P.stream(seed, name).random((n, c))
    if salt:
        U[r0:] = P.stream(seed, name, salt).random((n, c))[r0:]
    return U


def _fields(gs, W, k, logsize, sign):
    """A reactive statement's content and stated size and direction, drawn in a fixed order from its stream: the
    truth plus noise with the world's reliability, else a draw independent of the truth."""
    T, rel = W["m"], W["rel"]
    z = k["centre"] + gs.normal(0, W["sd_within"], NCONTENT)
    c = z + gs.normal(0, W["sd_obs"], NCONTENT)
    u_s, u_d, e, alt, coin = gs.random(), gs.random(), gs.normal(), gs.normal(0, T["reactive_size_alt_sd"]), gs.random()
    size = k["size_const"] * ((logsize if u_s < rel["size"] else alt) + T["size_noise_sd"] * e)
    d = (sign if u_d < rel["direction"] else (1.0 if coin < 0.5 else -1.0)) if np.isfinite(sign) and sign else np.nan
    return c, size, d


def _rstmt(out, k, iss, a0, a1, c, size, d, i, s, role, conf=np.nan):
    sd = out.s
    sd["stream"].append(k["stream"])
    sd["kind"].append(k["id"])
    sd["issued"].append(iss)
    sd["a0"].append(a0)
    sd["a1"].append(a1)
    sd["size"].append(size)
    sd["direction"].append(d)
    sd["conf"].append(conf)
    sd["surprise"].append(np.nan)
    sd["content"].append(c)
    sd["thread"].append(_thread(k, i))
    sd["role"].append(ROLES.index(role))
    sd["arch"].append(ARCHS.index(k["arch"]))
    sd["occ"].append(-1)
    sd["stmt"].append(s)
    sd["occ_i"].append(i)
    for bf in B_FIELDS:
        sd[bf].append(-1)
    for bf in B_FLOAT:
        sd[bf].append(np.nan)


def _report_kind(seed, k, W, out, ck, y, occ, redraw, fk=None):
    """Archetype D (see the section's notes). ck = (minutes per row, minute of scored row 0, end, step); fk: the
    followed C kind's dict (shock reports)."""
    mpr, _, end, step = ck
    r = k["react"]
    delay = r["delay_hours"] * 60
    if r["follow"] >= 0:  # the shocks of one C kind, once they have shown
        nz = np.flatnonzero(fk["prof"] != 0)
        sel = np.flatnonzero((occ["kind"] == r["follow"]) & ~occ["cancelled"] & (occ["total"] != 0))
        cap = W["m"]["loc_cap"]
        for o in (sel if len(nz) else ()):
            i, start = int(occ["i"][o]), int(occ["start"][o])
            nm = statement_name(k, i, 0)
            gs = P.stream(seed, nm, redraw.get(nm, 0))
            if gs.random() >= r["prob"]:
                continue
            rows = start + fk["offs"]
            eff = float(np.clip(occ["total"][o], -cap, cap)) * fk["prof"]  # the location effect on those rows
            first = int(rows[nz[0]])  # the first row the shock shows on
            tmin = (first + 1) * mpr + int(math.floor(gs.exponential(delay)))
            if tmin > end * mpr:
                continue
            v = eff[rows + 1 <= tmin / mpr]  # what has shown by the issue time: rows complete by then
            big = float(v[np.argmax(np.abs(v))])
            c, size, d = _fields(gs, W, k, math.log(abs(big)), math.copysign(1.0, big))
            _rstmt(out, k, tmin / mpr, first, first + 1, c, size, d, i, 0, "opens")
        return
    n = len(y)
    if n < 2:
        return
    mv = np.r_[np.nan, np.diff(y)]
    am = np.abs(mv)
    win = max(int(W["m"]["report_min_rows"]), int(round(r["window_periods"] * periods(step)[0])))
    from eventpfn import derived as DV
    thr = DV._rolling_quantiles(am, np.arange(n, dtype=np.int64), win, (r["q"],), int(W["m"]["report_min_rows"]))[:, 0]
    U = _rows_u(seed, f"text:k{k['id']}:rows", n, 1, redraw)
    with np.errstate(invalid="ignore"):
        hit = np.flatnonzero((am > thr) & (thr > 0) & (U[:, 0] < r["prob"]))
    for row in hit.tolist():
        nm = statement_name(k, row, 0)
        gs = P.stream(seed, nm, redraw.get(nm, 0))
        tmin = (row + 1) * mpr + int(math.floor(gs.exponential(delay)))  # at the end of the move's row, or later
        if tmin > end * mpr:
            continue
        c, size, d = _fields(gs, W, k, math.log(am[row] / thr[row]), float(np.sign(mv[row])))
        _rstmt(out, k, tmin / mpr, row, row + 1, c, size, d, row, 0, "opens")


def _change_ratio(y, hl):
    """x[r] = |y[r] - y[r-1]| over an EWMA (half-life hl rows) of the absolute changes before row r; 1 where either is
    unknown. x[r] is known at the end of row r."""
    return _change_ratio_nb(np.asarray(y, float), float(hl))


def _chatter_kind(seed, k, W, out, ck, y, redraw):
    """Archetype E (see the section's notes)."""
    mpr, m_s0, end, _ = ck
    r, T = k["react"], W["m"]
    R = int(math.floor(end)) + 1  # rows whose arrivals can be issued by `end`; row r uses y up to r - 1
    xm = np.r_[1.0, _change_ratio(y, r["scale_hl_rows"])][:R]
    xm = np.r_[xm, np.ones(R - len(xm))]
    mult = np.maximum(0.0, 1 + r["gain"] * (np.minimum(xm, T["chatter_change_cap"]) - 1))
    dt = mpr / 1440
    t0 = (m_s0 + np.arange(R) * mpr) / 1440 - r["hour_peak"] / 24
    hod = 1 + r["hour_amp"] * (np.sin(2 * np.pi * (t0 + dt)) - np.sin(2 * np.pi * t0)) / (2 * np.pi * dt)
    lam0 = np.ascontiguousarray(r["rate"] * (1 - r["eta"]) * hod * mult, float)
    rho = math.exp(-mpr / (r["decay_hours"] * 60))
    U = np.ascontiguousarray(_rows_u(seed, f"text:k{k['id']}:rows", R, 1, redraw)[:, 0], float)
    cap, eta = int(T["chatter_max_per_row"]), float(r["eta"])
    cnt = _chatter_counts_nb(lam0, U, rho, eta, cap)
    dy = np.r_[np.nan, np.diff(y)]
    for row in np.flatnonzero(cnt).tolist():
        n = int(cnt[row])
        sgn = float(np.sign(dy[row - 1])) if 1 <= row <= len(y) else np.nan
        mins = []
        for s in range(n):
            nm = statement_name(k, row, s)
            gs = P.stream(seed, nm, redraw.get(nm, 0))
            mins.append((int(gs.random() * mpr), s, gs))
        for rank, (mi, s, gs) in enumerate(sorted(mins, key=lambda v: (v[0], v[1]))):
            iss = row + mi / mpr
            if iss > end:
                continue
            c, size, d = _fields(gs, W, k, math.log(max(xm[row], 1e-3)), sgn)
            _rstmt(out, k, iss, row - 1, row, c, size, d, row, s, "opens" if rank == 0 else "repeats")


def _unrelated_kind(seed, k, W, out, ck, redraw):
    """Archetype F (see the section's notes): nothing it says depends on the series."""
    mpr, _, end, _ = ck
    r = k["react"]
    ga = P.stream(seed, f"text:k{k['id']}:arrivals", redraw.get(f"text:k{k['id']}:arrivals", 0))
    span = r["span_hours"] * 60 / mpr
    gap = max(r["gap_hours"] * 60, mpr)  # minutes: at most one arrival a row on average, at any step
    t, i = 0.0, 0
    while True:
        t += ga.exponential(gap)
        if math.floor(t) > end * mpr:  # by its issue minute (issued floor(t) / mpr), not the arrival: an arrival in
            break  # the minute after a cut is issued by it, so a cut world must make it as the whole one does
        nm = statement_name(k, i, 0)
        gs = P.stream(seed, nm, redraw.get(nm, 0))
        iss = math.floor(t) / mpr
        c = k["centre"] + gs.normal(0, W["sd_within"], NCONTENT) + gs.normal(0, W["sd_obs"], NCONTENT)
        off, ln, sz = gs.normal(), gs.normal(0, W["m"]["unrelated_length_sd"]), gs.normal()
        coin, conf = gs.random(), gs.random()
        a0 = math.floor(iss) + int(round(off * span))
        _rstmt(out, k, iss, a0, a0 + max(1, int(round(span * math.exp(ln)))), c, k["size_const"] * sz,
               1.0 if coin < 0.5 else -1.0, i, 0, "opens", conf=conf)
        i += 1


def _cat(a, b):
    """Two statement tables in one, sorted as realise sorts them; ERR_FIELDS default to clean."""
    def full(S):
        n = len(S["issued"])
        S = dict(S)
        S.setdefault("err", np.zeros(n, np.int64))
        S.setdefault("true_kind", S["kind"].copy())
        S.setdefault("true_issued", S["issued"].copy())
        if "region" in S:
            S.setdefault("true_region", S["region"].copy())
        S.setdefault("true_thread", S["thread"].copy())
        return S
    a, b = full(a), full(b)
    S = {f: np.concatenate([a[f], b[f]]) for f in a}
    o = np.lexsort((S["stmt"], S["thread"], S["issued"]))
    return {f: v[o] for f, v in S.items()}


_M1, _M2, _M3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)


def _mix(x):
    x = x + _M1
    x = (x ^ (x >> _S30)) * _M2
    x = (x ^ (x >> _S27)) * _M3
    return x ^ (x >> _S31)


def _hash_u(seed, salt, a, b, cols):
    """len(a) x cols uniforms, row i a function of (seed, salt, a[i], b[i]) only (splitmix64)."""
    with np.errstate(over="ignore"):
        h0 = _mix(np.uint64(int(seed) % 2 ** 64) ^ _mix(np.uint64(int(salt) % 2 ** 64)))
        h = _mix(_mix(np.asarray(a, np.int64).view(np.uint64) ^ h0) ^ np.asarray(b, np.int64).view(np.uint64))
        U = np.empty((len(h), cols))
        for j in range(cols):
            U[:, j] = (_mix(h ^ np.uint64(j + 1)) >> _S11).astype(float) * 2.0 ** -53
    return U


def _nominal(k, W, step, byid):
    """A kind's nominal statements per row, from its constants only (never from realised counts): A two per release;
    calendar one per year; C the mean story length per shock; B spurious_b_per_update per update for each sub-region
    and tier, weighted by the tier's exceedance share; D its report probability times the share of rows over its
    quantile, or its C kind's shock rate; E its mean rate; F one per mean gap."""
    T, p = W["m"], W["p"]
    dt = STEPS[step]
    mpr = dt * 1440
    if k.get("calendar"):
        return dt / 365.25
    a = k["arch"]
    if a == "A":
        return 2 * dt / (0.5 * sum(T["release_gap_days"]) if k["irregular"] else k["period"])
    if a == "C":
        return 0.5 * sum(p["story_statements"]) * dt / k["gap_days"]
    if a == "B":
        return T["spurious_b_per_update"] * k["regions"] * sum(1 - q for q in k["quantiles"]) * mpr / max(60, mpr)
    r = k["react"]
    if a == "D":
        return r["prob"] * (dt / byid[r["follow"]]["gap_days"] if r["follow"] >= 0 else 1 - r["q"])
    if a == "E":
        return r["rate"]
    return mpr / max(r["gap_hours"] * 60, mpr)


def _spurious_one(gs, k, W, step, iss, burn):
    """The fields of one spurious statement of kind k issued at iss, from the statement's stream gs. A spurious
    statement is alone in a fresh thread, so it takes the form of the first statement of a real thread of k's
    archetype, every field drawn by the same code and law as that statement's: A and calendar `schedules`, every
    other archetype `opens` (stmt 0). What the real statement takes from the world (A's drifting magnitude, B's
    margin, a report's move, chatter's change) is drawn from that quantity's law instead: A's magnitude from the
    kind's amplitude law at the scheduled release (`_amp_law`, never the realised drift; burn: the latent rows
    before scored row 0, so the release's time is the real one's); C's log intensity N(0, xi_sd); B's margin as an
    unreliable one; a report's move over its quantile as a Gaussian move's; chatter's change ratio as a Gaussian
    change's."""
    T, p = W["m"], W["p"]
    mpr = int(round(STEPS[step] * 1440))
    fl = math.floor(iss)
    imin = int(round(iss * mpr))
    a = "cal" if k.get("calendar") else k["arch"]
    f = dict(size=np.nan, direction=np.nan, conf=np.nan, surprise=np.nan, tier=-1, region=-1, horizon=np.nan, stmt=0)
    role = "opens"
    if a == "cal":  # as _calendar: announce_days ahead of the date's rows, conf 1, nothing else stated
        role = "schedules"
        a0 = (imin + int(round(k["announce_days"] * 1440))) // mpr
        a1 = a0 + max(1, int(round(1440 / mpr)))
        z = k["centre"] + gs.normal(0, W["sd_within"], NCONTENT)
        f["content"], f["conf"] = z + gs.normal(0, W["sd_obs"], NCONTENT), 1.0
    elif a in ("A", "C"):  # as _release_kind's schedules statement, or _shock_kind's opening
        if a == "A":  # the magnitude a release at the scheduled minute would have, from the kind's amplitude law
            role, lead_min, conf = "schedules", int(round(k["announce_days"] * 1440)), 1.0
            xi = _amp_law(k["amp"], k, T, ((iss + burn) * mpr + lead_min) / 1440, gs.normal(), gs.random())
            logxi = math.log(max(abs(xi), T["a_xi_floor"]))
            d = np.nan if k["signed"] else k["sign"] * (-1.0 if xi < 0 else 1.0)
            if k.get("consensus"):  # as a consensus release's schedule: a fair sign (only such kinds draw it)
                d = 1.0 if gs.random() < 0.5 else -1.0
        else:
            lead_min = int(round(_logu(gs, *p["shock_lead_hours"]) * 60)) if k["announced"] else 0
            d, conf = k["sign"] * (-1.0 if gs.random() < k["flip"] else 1.0), k["pfire0"]
            logxi = gs.normal(0, k["xi_sd"])
        z = k["centre"] + gs.normal(0, W["sd_within"], NCONTENT)
        st = _stated(gs, W, k, {"logxi": logxi, "dir": d, "conf": conf, "surprise": np.nan,
                                "start": (imin + lead_min) // mpr}, z)
        a0, a1 = st["a0"], st["a1"]
        f.update(size=st["size"], direction=st["direction"], conf=st["conf"], content=st["content"])
    elif a == "B":  # as _alert_kind's opening, at its tier and sub-region
        u = gs.random(2)
        w = np.array([1 - q for q in k["quantiles"]])
        f["tier"] = int(np.searchsorted(np.cumsum(w) / w.sum(), u[0], side="right").clip(0, len(w) - 1))
        f["region"] = int(min(u[1] * k["regions"], k["regions"] - 1))
        L = max(1, int(round(k["lead_hours"] * 60 / mpr)))
        G = int(round(k["merge_hours"] * 60 / mpr))
        a0 = fl + int(gs.random() * L)
        # the run lasts an exponential number of the issuer's updates (an hour, or a row on daily steps); as in
        # _alert_step it is open-ended when its end is within the bridge of the horizon, else it ends inside it
        run = gs.exponential(T["spurious_b_run_updates"] * max(60, mpr) / mpr)
        a1 = math.inf if a0 + run + G >= fl + L else a0 + 1 + int(run)
        f["horizon"] = fl + L
        z = k["tier_centre"][f["tier"]] + gs.normal(0, W["sd_within"], NCONTENT)
        cv = z + gs.normal(0, W["sd_obs"], NCONTENT)
        e, alt = gs.normal(), abs(gs.normal(0, k["size_alt_sd"]))  # the margin drawn as an unreliable one
        f["size"], f["content"] = k["size_const"] * (alt + T["size_noise_sd"] * e), cv
        ud, ua = gs.random(), gs.random()  # the direction as _alert_kind states it (gate B fix)
        sg = float(k.get("dir_sign", np.nan))
        if np.isfinite(sg):
            f["direction"] = sg if ud < W["rel"]["direction"] else (1.0 if ua < 0.5 else -1.0)
    elif a == "D":  # as _report_kind: about its row, issued after it by the reports' delay law
        a0, a1 = fl, fl + 1
        f["issued"] = (fl + 1) + math.floor(gs.exponential(k["react"]["delay_hours"] * 60)) / mpr
        q = k["react"]["q"]  # a Gaussian move beyond its q quantile, over that quantile
        logsize = math.log(norm.ppf(0.5 + 0.5 * gs.uniform(q, 1)) / norm.ppf(0.5 + 0.5 * q))
        f["content"], f["size"], f["direction"] = _fields(gs, W, k, logsize, 1.0 if gs.random() < 0.5 else -1.0)
    elif a == "E":  # as _chatter_kind: about the row before its own
        a0, a1 = fl - 1, fl
        x = abs(gs.normal()) * math.sqrt(math.pi / 2)  # a Gaussian change over its mean absolute change
        sgn = 1.0 if gs.random() < 0.5 else -1.0
        f["content"], f["size"], f["direction"] = _fields(gs, W, k, math.log(max(x, 1e-3)), sgn)
    else:  # F, as _unrelated_kind
        c = k["centre"] + gs.normal(0, W["sd_within"], NCONTENT) + gs.normal(0, W["sd_obs"], NCONTENT)
        off, ln, sz = gs.normal(), gs.normal(0, T["unrelated_length_sd"]), gs.normal()
        coin, conf = gs.random(), gs.random()
        span = k["react"]["span_hours"] * 60 / mpr
        a0 = fl + int(round(off * span))
        a1 = a0 + max(1, int(round(span * math.exp(ln))))
        f.update(content=c, size=k["size_const"] * sz, direction=1.0 if coin < 0.5 else -1.0, conf=conf)
    f.update(role=ROLES.index(role), a0=a0, a1=a1)
    return f


def _spurious(W, streams, step, end, salt, burn):
    """Spurious statements (v8's, placed uniformly in time, made causal): in each scored row up to `end`, a Poisson
    count at the world-constant rate err["spurious"] x the world's nominal statements per row (`_nominal`), from one
    uniform per row of stream "text:spurious:rows"; each picks its kind in proportion to the kinds' nominal rates and
    draws its minute and fields from "text:spurious:o<row>:m<s>" (a spurious report is about the row and issued after
    it by the reports' delay law, as a real one is). Their threads are fresh: (largest kind id + 1) x 1e6
    + row x spurious_max_per_row + s, above every real thread."""
    T, seed = W["m"], W["seed"]
    ks = kinds(streams)
    byid = {k["id"]: k for k in ks}
    rates = np.array([_nominal(k, W, step, byid) for k in ks])
    lam = W["react"]["err"]["spurious"] * rates.sum()
    out = _Out()
    if lam <= 0:
        return out
    mpr = int(round(STEPS[step] * 1440))
    cap = int(T["spurious_max_per_row"])
    R = int(math.floor(end)) + 1
    U = _rows_u(seed, "text:spurious:rows", R, 1, {"text:spurious:rows": salt})[:, 0]
    cdf = poisson.cdf(np.arange(cap), lam)
    cnt = np.searchsorted(cdf, U, side="left")
    cw = np.cumsum(rates) / rates.sum()
    base = (max(byid) + 1) * 1_000_000
    for row in np.flatnonzero(cnt).tolist():
        for s in range(cnt[row]):
            gs = P.stream(seed, f"text:spurious:o{row}:m{s}", salt)
            iss = row + int(gs.random() * mpr) / mpr
            k = ks[min(int(np.searchsorted(cw, gs.random(), side="right")), len(ks) - 1)]
            f = _spurious_one(gs, k, W, step, iss, burn)
            iss = f.pop("issued", iss)  # a spurious report is issued after the row it is about
            if iss > end:
                continue
            out.stmt(stream=k["stream"], kind=k["id"], issued=iss, thread=base + row * cap + s,
                     arch=ARCHS.index(k["arch"]), occ=-1, occ_i=-1, **f)
    return out


def _reattach(S, ks):
    """Wrong-region statements (err & ERR_WRONG_REGION) on the thread a real observer would put them on (see the
    section's notes): in issue order over the extracted statements of region-bearing kinds, each joins the thread of
    (true kind, stated region, tier) last active by then, unless that thread's latest statement ended it; else a
    fresh thread (largest kind id + 2) x 1e6 + true thread x 1e6 + stmt. Only earlier statements decide, so a cut
    world attaches every statement it keeps alike."""
    w = (S["err"] & ERR_WRONG_REGION) > 0
    if not w.any():
        return S
    multi = [k["id"] for k in ks if int(k.get("regions", 1)) > 1]
    cand = np.flatnonzero((S["true_region"] >= 0) & np.isin(S["true_kind"], multi))
    cand = cand[np.lexsort((S["stmt"][cand], S["true_thread"][cand], S["issued"][cand]))]
    base = (max(k["id"] for k in ks) + 2) * 1_000_000
    th = S["thread"].copy()
    ending = set(int(r) for r in _ENDING)
    last = {}  # (kind, region, tier) -> (thread, ended)
    for i in cand.tolist():
        key = (int(S["true_kind"][i]), int(S["region"][i]), int(S["tier"][i]))
        if w[i]:
            cur = last.get(key)
            th[i] = cur[0] if cur is not None and not cur[1] else base + int(S["true_thread"][i]) * 1_000_000 + int(S["stmt"][i])
        last[key] = (int(th[i]), int(S["role"][i]) in ending)
    S = dict(S)
    S["thread"] = th
    return S


def extract(S, streams, lat, end=None, redraw=None):
    """Extraction errors (see the section's notes) on a statement table S (any archetypes, clean): returns the table
    as extracted, with ERR_FIELDS, sorted by (issued, thread, stmt). Rates are W["react"]["err"]; end (rows, default
    lat["N"]) drops what misdating moves past it and bounds the spurious statements, which are the world's (made over
    scored rows 0 to end whatever S holds). redraw["text:extract"] = salt redraws every error."""
    S = _cat(S, {f: v[:0] for f, v in S.items()})
    if not streams:
        return S
    W = streams[0]["world"]
    E, T = W["react"]["err"], W["m"]
    end = lat["N"] if end is None else end
    seed, salt = W["seed"], dict(redraw or {}).get("text:extract", 0)
    ks = kinds(streams)
    kid = np.array([k["id"] for k in ks])
    centre = np.array([k["centre"] for k in ks])
    U = _hash_u(seed, salt, S["thread"], S["stmt"], 8)
    # wrong region: another of its kind's regions (columns 4 and 5 of the statement's hash; its true kind's regions)
    wr = float(E.get("wrong_region", 0.0))
    if wr > 0 and "region" in S:
        nreg = np.array([int(k.get("regions", 1)) for k in ks])[np.searchsorted(kid, S["kind"])] if len(S["kind"]) else \
            np.zeros(0, int)
        rr = np.flatnonzero((U[:, 4] < wr) & (S["region"] >= 0) & (nreg > 1))
        if len(rr):
            r, n_ = S["region"][rr], nreg[rr]
            j = np.minimum((U[rr, 5] * (n_ - 1)).astype(np.int64), n_ - 2)
            S["region"][rr] = j + (j >= r)  # uniform over the other regions
            S["err"][rr] |= ERR_WRONG_REGION
    # mislabel: another kind of the world, content about its centre
    ml = np.flatnonzero((U[:, 1] < E["mislabel"]) & (len(ks) > 1))
    if len(ml):
        V = _hash_u(seed, salt + 5_555_555, S["thread"][ml], S["stmt"][ml], 1 + 2 * NCONTENT)
        pos = np.searchsorted(kid, S["kind"][ml])
        j = np.minimum((V[:, 0] * (len(ks) - 1)).astype(int), len(ks) - 2)
        j = j + (j >= pos)  # uniform over the other kinds
        z = norm.ppf(V[:, 1:1 + NCONTENT]) * W["sd_within"] + norm.ppf(V[:, 1 + NCONTENT:]) * W["sd_obs"]
        S["kind"][ml] = kid[j]
        S["content"][ml] = _unit_rows(centre[j] + z)
        S["err"][ml] |= ERR_MISLABEL
    # misdate: 1-3 rows later, never earlier
    md = np.flatnonzero(U[:, 2] < E["misdate"])
    if len(md):
        lo, hi = T["misdate_rows"]
        S["issued"][md] = S["issued"][md] + lo + np.minimum((U[md, 3] * (hi - lo + 1)).astype(int), hi - lo)
        S["err"][md] |= ERR_MISDATE
    keep = (U[:, 0] >= E["missing"]) & (S["issued"] <= end)
    S = {f: v[keep] for f, v in S.items()}
    if wr > 0 and "region" in S:
        S = _reattach(S, ks)
    sp = _statements(_spurious(W, streams, lat["step"], end, salt, lat["BURN"]).s)
    n = len(sp["issued"])
    sp.update(err=np.full(n, ERR_SPURIOUS, np.int64), true_kind=np.full(n, -1, np.int64), true_issued=np.full(n, np.nan))
    if "region" in sp:
        sp["true_region"] = np.full(n, -1, np.int64)
    sp["true_thread"] = np.full(n, -1, np.int64)
    return _template(_cat(S, sp), streams)  # a templated kind's statements, mislabelled and spurious ones included


def reactive(rng, y, lat, streams, upto=None, *, realised, redraw=None, errors=True):
    """Statements of archetypes D, E and F on the observed series y (scored rows, nan where missing), with the
    extraction errors applied to them and to `realised`'s statements (errors=False: clean). rng: an int seed or a
    Generator (one draw), or None for the text seed of draw_streams. lat: the latent world (step, tday, BURN).
    realised (keyword, required): realise's output on the same streams, or None for D, E and F alone; its statements
    (A, B, C, calendar) are joined in and get the extraction errors too, and its occurrences give D its shocks (with
    None, realise is run here on the same seed when a D kind reports shocks). upto: statements issued at or before
    upto, made from y rows before upto only; the result equals the full result cut at upto. Without it, everything
    issued by the end of y's last row. Returns a statement table as realise's (FIELDS, occ_i, B_FIELDS, B_FLOAT) plus
    ERR_FIELDS, sorted by (issued, thread, stmt). D, E and F statements have occ -1; their thread is kind id x 1e6 +
    occ_i, occ_i the row they are about (D moves, E rows), the shock's occurrence index (D shocks) or the arrival
    index (F)."""
    y = np.asarray(y, float)
    end = len(y) if upto is None else min(float(upto), len(y))
    y = y[:int(math.floor(end))]
    redraw = dict(redraw or {})
    out = _Out()
    if streams:
        W = streams[0]["world"]
        seed = W["seed"] if rng is None else P.world_seed(rng)
        mpr = int(round(STEPS[lat["step"]] * 1440))
        ck = (mpr, int(round(lat["tday"][0] * 1440)) + lat.get("BURN", 0) * mpr, end, lat["step"])
        byid = {k["id"]: k for k in kinds(streams)}
        occ = None
        for k in kinds(streams):
            if k["arch"] == "D":
                fk = byid.get(k["react"]["follow"])
                if fk is not None and occ is None:
                    occ = (realised if realised is not None else realise(seed, lat, streams))["effects"]["occ"]
                _report_kind(seed, k, W, out, ck, y, occ, redraw, fk)
            elif k["arch"] == "E":
                _chatter_kind(seed, k, W, out, ck, y, redraw)
            elif k["arch"] == "F":
                _unrelated_kind(seed, k, W, out, ck, redraw)
    S = _cat(_statements(out.s), {f: v[:0] for f, v in _statements(_Out().s).items()})
    if realised is not None:
        R = realised["statements"]
        S = _cat(S, {f: v[R["issued"] <= end] for f, v in R.items()})
    if errors and streams:
        S = extract(S, streams, lat, end=end, redraw=redraw)
    return _template(S, streams)
