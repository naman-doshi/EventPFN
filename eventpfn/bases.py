"""v9 base forecasts (spec 3.4): base classes, regimes, lead classes, outages, event flags and further bases.

A base is a forecaster class, an information set, a refit schedule and a regime. `draw_recipe` draws base 1 of a
world; `draw_more` draws the further bases by their relation to base 1; `make` turns a recipe into the forecasts the
base publishes, one run per lead class; `news_held` gives the share of the target's unpredictable variance in the
driver parts a base sees.

Classes (manifest shares.base1_class):
  linear_learner     ridge on lags, calendar, driver forecasts, exact effects and event flags (learners.walk_forward)
  piecewise_learner  random partitions of hour, weekday and the first driver forecast, linear in lags
  informed           the world's conditional mean as of its issue (held.forecast), plus the driver parts it sees, plus
                     bias and its own error, mapped by lat["obs_mean"] (never lat["obs"], the truth sampler)
  smoothing_naive    seasonal naive, same-phase mean or exponential smoothing (learners.smooth)
  oracle_naive       v8's mix: w * the informed conditional mean + (1 - w) * a naive lag + AR noise; near-oracle in
                     p_oracle of these
  absent
Further bases also use the relation-only forms "history" (smoothing, autoregressive or analogue forecaster on lags
only), "copy" and "weak" (built from base 1's own forecasts), and the better measurement of volatility worlds.

The clock (3.1). A forecast of row t at fixed lead a is issued at t + 1 - a and uses rows up to t - a. A block issue
(lead class "block", claims.BLOCK) is made once a day at the base's issue hour for every row of the next day: a row
of day D is issued at D - 1 + hour / 24 (held.block_age gives its age). Every fit uses rows before its refit time and
is used only for rows issued at or after it. Every random path (own errors, regime walks, noise, a second
measurement) is drawn per latent row from the base's own named stream (parts.stream(seed, "base:<name>:..."));
constants tied to length use the drawn length N0. So a world cut or extended after t keeps every forecast issued at
or before t, and `make(..., upto=u)` equals the full result cut at issue time u.

Scales. Regime tails, copy noise and weak noise are in units of the base's own trailing error (an EWMA of its squared
errors on rows complete at the issue, half-life `scale_halflife_rows`; before any error is known, of half the squared
row-to-row change of y), as v8 sized them by the base's own error. The informed base's bias and own error, and the
oracle mix's noise, are in latent units of the world's one-step innovation (robust sd over the burn-in rows of x less
its conditional mean one row ahead).

Event knowledge (3.6), per (base, kind): A and C kinds from know_AC, flag for learners only. A "flag" column for a
forecast issued at time i about row t is 1 where a statement of that kind issued at or before i, and still its
thread's latest statement at i (not superseded, not an ending role), states an interval that covers t. Statements
count as extracted, errors included (3.4): a mislabelled one under its stated kind. An "exact" base adds the effect of
its kinds as known at the forecast's issue (known_effect: an occurrence's realised effect once its row has shown;
before that, nothing until a statement of its thread, then the effect expected from what was stated; the expected
volatility on rows after the issue): in latent units before obs_mean for the informed and oracle classes, as a
covariate column for learners, and by the observation's local map for the smoothing family. B kinds (know_B) set the driver parts a base sees: same_parts as
the kind's issuer, fewer_or_older (fewer of those parts, or the same parts in a forecast 1 to P1 rows older), or none.
A driver with no B kind gets the same law against all of its parts (a forecast of the driver itself: same_parts sees
every part, fewer_or_older a subset or an older forecast). info["drivers"] is the one source: b_kinds is derived from
it (b_kinds_of), so a base whose drivers are cleared or redrawn has labels that say so.

History bases (relation "history") stand for a zero-shot forecaster on lags only and have no injected regime: the
autoregressive one is refit every day on its whole history, the exponential smoothing picks alpha, gamma and period
at each issue by its past one-step error, the analogue matches recent windows.
"""
import copy
import math

import numpy as np
from scipy import special
from scipy.signal import lfilter

from eventpfn import held as H
from eventpfn import learners as LR
from eventpfn import parts as P
from eventpfn import text as TX
from eventpfn.claims import BLOCK, ENDING_ROLES, ROLES
from eventpfn.manifest import choice
from eventpfn.steps import STEPS, periods

CLASSES = ("linear_learner", "piecewise_learner", "informed", "smoothing_naive", "oracle_naive")
LEARNERS = ("linear_learner", "piecewise_learner")
RELATIONS = ("copy", "info", "history", "class", "weak")
HISTORY = ("smoothing", "ar", "analogue")
SMOOTHERS = ("snaive", "phase_mean", "ets")
LEAD_LABELS = ("1row", "quarter_short_period", "short_period", "two_short_periods", "long_period", "block")
_TOL = 1e-6


def _logu(g, lo, hi):
    return float(np.exp(g.uniform(math.log(lo), math.log(hi))))


def lead_rows(label, P1, P2):
    """A lead_set label in rows of the step (or "block")."""
    return {"1row": 1, "quarter_short_period": max(1, int(round(P1 / 4))), "short_period": int(P1),
            "two_short_periods": 2 * int(P1), "long_period": int(P2), "block": "block"}[label]


def lclass(lc):
    """The claim set's lead class of a run: the fixed lead in rows, or claims.BLOCK (0) for a block issue."""
    return BLOCK if lc == "block" else int(lc)


# ================================================================ the world as recipes see it

def _kinds(kinds):
    """(kind dicts, text seed or None) from text.draw_streams output or text.kinds(streams)."""
    ks = list(kinds or [])
    if ks and "kinds" in ks[0]:
        return TX.kinds(ks), ks[0]["world"]["seed"]
    return ks, None


def _issuer_sees(wseed, k, lat):
    """The parts of its driver a B kind's issuer sees (as text._alert_kind draws them)."""
    iss = lat.get("issuer", {}).get(k["id"])
    if iss is not None:
        return list(iss["sees"])
    if wseed is None:
        raise ValueError("B kinds need the text streams (draw_streams output) or lat['issuer'] after realise")
    names = list(lat["comp"][lat["drivers"][k["driver"]]["name"]]["names"])
    u = P.stream(wseed, f"text:k{k['id']}:sees").random(len(names))
    return [nm for nm, x in zip(names, u) if x < k["see_share"]]


def _world(lat, kinds):
    ks, wseed = _kinds(kinds)
    tw = kinds[0]["world"] if (kinds and "kinds" in kinds[0]) else None
    drivers = {d["name"]: list(lat["comp"][d["name"]]["names"]) for d in lat.get("drivers", [])}
    issuer = {}
    for k in ks:
        if k["arch"] == "B" and not k.get("calendar"):
            name = lat["drivers"][k["driver"]]["name"]
            issuer.setdefault(name, []).append((k["id"], _issuer_sees(wseed, k, lat)))
    return {"step": lat["step"], "P1": int(lat["P1"]), "P2": int(lat["P2"]), "N0": int(lat["N0"]),
            "BURN": int(lat["BURN"]), "family": lat["family"], "vol_m": lat.get("vol_m"), "drivers": drivers,
            "issuer": issuer,
            "ac": [k["id"] for k in ks if k["arch"] in ("A", "C") and not k.get("calendar")],
            "b": [k["id"] for k in ks if k["arch"] == "B" and not k.get("calendar")],
            "boost_ac": [k["id"] for k in ks if k.get("info_boost") and k["arch"] in ("A", "C")],
            "boost_b_drv": [lat["drivers"][k["driver"]]["name"] for k in ks
                            if k.get("info_boost") and k["arch"] == "B" and k["driver"] < len(lat.get("drivers", []))],
            "kinds": {k["id"]: k for k in ks if k["arch"] in ("A", "C") and not k.get("calendar")},
            "text": None if tw is None else {  # the text world's constants exact knowledge reads (text._world)
                "smooth": bool(tw["smooth"]), "gamma": float(tw.get("gamma", 0.0)), "reversal": float(tw["reversal"]),
                "rel": {f: float(v) for f, v in tw["rel"].items()},
                "size_noise_sd": float(tw["m"]["size_noise_sd"]) if "m" in tw else None}}


# ================================================================ recipes

def _draw_labels(g, m, exclude=()):
    lo, hi = m["params"]["lead_classes"]
    table = {k: v for k, v in m["shares"]["lead_set"].items() if k not in exclude and v > 0}
    labels = list(table)
    w = np.array([table[k] for k in labels], float)
    n = min(int(g.integers(lo, hi + 1)), len(labels))
    pick = g.choice(len(labels), size=n, replace=False, p=w / w.sum())
    return [labels[i] for i in sorted(pick)]


def _leads(g, m, W, cls):
    sub = W["step"] != "1d"
    if cls == "informed":
        if choice(g, m, "informed_issue") == "one_row":
            labels = ["1row"]
        elif sub:
            labels = ["block"]  # a block issued once a day for the whole next day
        else:
            labels = _draw_labels(g, m, exclude=("block",))  # daily: the leads of lead_set (pre-flight row 40)
    else:
        labels = _draw_labels(g, m)
    leads = []
    for lab in labels:
        v = lead_rows(lab, W["P1"], W["P2"])
        if v not in leads:
            leads.append(v)
    fixed = sorted(v for v in leads if v != "block")
    leads = fixed + (["block"] if "block" in leads else [])
    mpr = int(round(STEPS[W["step"]] * 1440))
    grid = min(mpr, 60)
    lo, hi = m["params"]["bases"]["block_issue_hour"]
    k0, k1 = int(math.ceil(lo * 60 / grid)), int(math.floor(hi * 60 / grid))
    minute = grid * int(g.integers(k0, max(k0, k1) + 1)) % 1440
    return leads, minute / 60.0


def _driver_entry(g, m, W, lab, ref):
    """(sees, extra age) for one know_B label against a reference set of parts, or None."""
    Bp = m["params"]["bases"]
    if lab == "none":
        return None
    if lab == "same_parts":
        return (list(ref), 0)
    if g.random() < Bp["p_driver_fewer"]:  # fewer of the parts
        keep = [p for p in ref if g.random() < Bp["p_fewer_keep"]]
        if ref and len(keep) == len(ref):
            keep.pop(int(g.integers(len(keep))))
        return (keep, 0)
    lo, hi = Bp["driver_older_frac_short_period"]
    return (list(ref), max(1, int(round(g.uniform(lo, hi) * W["P1"]))))  # an older forecast of the same parts


def _info(g, m, W, cls):
    learner = cls in LEARNERS
    info = {"calendar": choice(g, m, "base_info_calendar") == "calendar"}
    kinds = {}
    for k in W["ac"]:
        lab = choice(g, m, "know_AC")
        kinds[k] = "none" if (lab == "flag" and not learner) else lab
    bk = {k: choice(g, m, "know_B") for k in W["b"]}
    drivers = {}
    for name, pnames in W["drivers"].items():
        labs = [(bk[kid], sees) for kid, sees in W["issuer"].get(name, [])]
        if not labs:  # no issuer on this driver: the reference is the driver's own forecast, every part
            labs = [(choice(g, m, "know_B"), list(pnames))]
        ent = [e for e in (_driver_entry(g, m, W, lab, ref) for lab, ref in labs) if e is not None]
        if ent:
            seen = set().union(*[set(s) for s, _ in ent])
            drivers[name] = ([p for p in pnames if p in seen], int(min(a for _, a in ent)))
    for kid in W.get("boost_ac", ()):
        if kid in kinds:
            kinds[kid] = "none"
    for dname in W.get("boost_b_drv", ()):
        drivers.pop(dname, None)
    info.update(drivers=drivers, kinds=kinds)
    if cls == "smoothing_naive":  # history only: no calendar or driver inputs (event knowledge as drawn)
        info.update(calendar=False, drivers={})
    info["b_kinds"] = b_kinds_of(W, info["drivers"])
    return info


def b_label(issuer, sees, age):
    """What a base holds of a B issuer's parts, by know_B's labels: same_parts when it sees every part the issuer
    sees in a forecast as recent as its own; fewer_or_older when it sees some of them, or all in an older forecast;
    none when it has no forecast of the driver or none of the issuer's parts (a non-empty set)."""
    if sees is None:
        return "none"
    iss, s = set(issuer), set(sees)
    if iss <= s:
        return "same_parts" if age == 0 else "fewer_or_older"
    return "fewer_or_older" if iss & s else "none"


def b_kinds_of(W, drivers):
    """{B kind id: label} derived from a base's driver forecasts (info["drivers"], the one source)."""
    out = {}
    for name, lst in W["issuer"].items():
        sees, age = drivers.get(name, (None, 0))
        for kid, iss in lst:
            out[kid] = b_label(iss, sees, age)
    return {k: out.get(k, "none") for k in W["b"]}


def _lags_only(W):
    return {"calendar": False, "drivers": {}, "kinds": {k: "none" for k in W["ac"]}, "b_kinds": b_kinds_of(W, {})}


def _schedule(g, m, W, r, learner_kind):
    Bp = m["params"]["bases"]
    s = LR.draw_schedule(g, W["step"], m)
    r.update(refit_rows=s["refit_rows"], window=s["window"], learner=learner_kind)
    r["min_count"] = int(round(_logu(g, *Bp["pw_flag_min_rows_logu"]))) if learner_kind == "piecewise" else 0
    r["lag_extra"] = 0
    if g.random() < m["params"]["lag_stale"]:
        hi = max(1, int(round(W["P1"] * m["params"]["lag_stale_max_frac_short_period"])))
        r["lag_extra"] = int(g.integers(1, hi + 1))


def _regime(g, m, W, r, learner):
    Bp = m["params"]["bases"]
    reg = choice(g, m, "base_regime_learner" if learner else "base_regime_other")
    rp = {}
    if reg == "frozen":
        rp["stop"] = int(g.uniform(*Bp["frozen_row"]) * W["N0"])
    elif reg == "drift":
        rp["k"] = _logu(g, *Bp["drift_scale_logu"])
    elif reg == "collapse":
        rp.update(cp=int(g.uniform(*Bp["collapse_row"]) * W["N0"]), mode=int(g.integers(3)),
                  f=float(g.uniform(*Bp["collapse_factor"])), phi=float(g.uniform(*Bp["collapse_phi"])),
                  sign=float(g.choice([-1.0, 1.0])), bias=_logu(g, *Bp["collapse_bias_logu"]))
    r["regime"], r["regime_p"] = reg, rp


def _avail(g, m, W, r):
    """Late start and outages (runs of issue rows with no forecast), drawn independently of the series' gaps."""
    Bp = m["params"]["bases"]
    r["late_start"] = 0
    if choice(g, m, "base_late_start") == "late":
        r["late_start"] = int(g.uniform(*Bp["late_start_frac"]) * W["N0"])
    out = []
    if g.random() < Bp["p_outage"]:
        lo, hi = Bp["outage_count"]
        hpr = 24.0 * STEPS[W["step"]]
        for _ in range(int(g.integers(lo, hi + 1))):
            s0 = int(g.integers(0, W["N0"]))
            out.append((s0, max(1, int(round(_logu(g, *Bp["outage_hours_logu"]) / hpr)))))
    r["outages"] = out


def _class_params(g, m, r):
    Bp = m["params"]["bases"]
    cls = r["cls"]
    if cls == "informed":
        r["informed"] = {"bias": float(g.normal()) * float(g.uniform(*Bp["informed_bias_sd"])),
                         "sd": float(g.uniform(*Bp["informed_err_sd"])), "phi": float(g.uniform(*Bp["informed_err_phi"])),
                         "issue_share": float(g.uniform(*Bp["informed_issue_share"]))}
    elif cls == "oracle_naive":
        orc = bool(g.random() < Bp["p_oracle"])
        if orc:
            w, phi, eta = float(g.uniform(*Bp["oracle_w"])), 0.0, _logu(g, *Bp["oracle_eta_logu"])
        else:
            w, phi, eta = float(g.uniform(*Bp["mix_w"])), float(g.uniform(*Bp["mix_phi"])), _logu(g, *Bp["mix_eta_logu"])
        r["oracle"] = {"oracle": orc, "w": w, "phi": phi, "eta": eta,
                       "one_row": bool(g.random() < Bp["p_naive_one_row"])}
    elif cls == "smoothing_naive":
        r["smoother"] = SMOOTHERS[int(g.integers(len(SMOOTHERS)))]


def _recipe(seed, name, m, W, cls=None):
    g = P.stream(seed, f"base:{name}")
    if cls is None:
        cls = choice(g, m, "base1_class")
    r = {"name": name, "seed": int(seed), "cls": cls, "relation": None, "world": W}
    if cls == "absent":
        return r
    r["leads"], r["block_hour"] = _leads(P.stream(seed, f"base:{name}:leads"), m, W, cls)
    r["info"] = _info(P.stream(seed, f"base:{name}:info"), m, W, cls)
    learner = cls in LEARNERS
    if learner:
        _schedule(P.stream(seed, f"base:{name}:sched"), m, W, r, "ridge" if cls == "linear_learner" else "piecewise")
    _regime(P.stream(seed, f"base:{name}:regime"), m, W, r, learner)
    _avail(P.stream(seed, f"base:{name}:avail"), m, W, r)
    _class_params(P.stream(seed, f"base:{name}:cls"), m, r)
    return r


def draw_recipe(rng, m, lat, kinds):
    """Base 1 of a world. rng: an int seed or a Generator (one draw gives the bases' seed). lat: latent.sample().
    kinds: the world's text streams (text.draw_streams) or text.kinds(streams); B issuers' parts come from the
    streams' seed, or from lat["issuer"] after text.realise.

    Returns a dict: name ("b0"), seed, cls, relation (None), world (what draw_more needs), and unless cls is "absent":
      leads       1-3 lead classes from lead_set: fixed leads in rows (1, round(P1 / 4), P1, 2 P1, P2), then "block";
                  informed bases: [1] in informed_issue's one_row half, else ["block"] on sub-daily steps and 1-3
                  fixed leads of lead_set on daily ones
      block_hour  the daily issue hour of a block (hours; whole rows on sub-hourly steps, whole hours otherwise)
      info        calendar (bool); drivers {name: (sees, issue_age)}, sees the driver's part names, issue_age the rows
                  by which the driver forecast is older than the base's own issue (0 = issued with it); kinds
                  {A or C kind id: "none" | "flag" | "exact"}; b_kinds {B kind id: know_B label}
      refit_rows, window, learner ("ridge" | "piecewise"), min_count, lag_extra   (learners)
      regime, regime_p ({stop} frozen, {k} drift, {cp, mode, f, phi, sign, bias} collapse)
      late_start (issue row before which nothing is issued), outages [(issue row, rows)]
      informed {bias, sd, phi, issue_share} | oracle {oracle, w, phi, eta, one_row} | smoother (class parameters)"""
    seed = P.world_seed(rng)
    W = _world(lat, kinds)
    Bp = m["params"]["bases"]
    W["scale_hl"] = float(Bp["scale_halflife_rows"])
    W["const"] = {k: Bp[k] for k in ("roll_short_rows", "first_fit_long_periods", "copy_input_wait_long_periods",
                                     "doy_min_days")}
    W["loc_cap"] = float(m["params"]["v9_text"]["loc_cap"])
    return _recipe(seed, "b0", m, W)


def _avail_regime(seed, name, m, W, r, learner):
    _regime(P.stream(seed, f"base:{name}:regime"), m, W, r, learner)
    _avail(P.stream(seed, f"base:{name}:avail"), m, W, r)


def _further(seed, name, m, r1, rel):
    W = r1["world"]
    Bp = m["params"]["bases"]
    g = P.stream(seed, f"base:{name}:relation")
    base = {"name": name, "seed": int(seed), "relation": rel, "world": W}
    if rel == "copy":
        r = dict(base, cls=r1["cls"], leads=list(r1["leads"]), block_hour=r1["block_hour"], parent=r1,
                 info=copy.deepcopy(r1["info"]))
        if g.random() < m["params"]["base_copy_exact_frac"]:
            r["copy"] = {"exact": True}
            return r
        if r1["cls"] in LEARNERS and g.random() < Bp["p_copy_input"]:  # same class with base 1's forecast as input
            for k in ("refit_rows", "window", "learner", "min_count", "lag_extra"):
                r[k] = r1[k]
            r["copy"] = {"exact": False, "mode": "input"}
            r["regime"], r["regime_p"] = "regular", {}
        else:  # the same forecasts with small noise
            r["copy"] = {"exact": False, "mode": "noise", "sd": float(g.uniform(*Bp["copy_noise"]))}
            r["regime"], r["regime_p"] = "inherited", {}
        _avail(P.stream(seed, f"base:{name}:avail"), m, W, r)
        return r
    if rel == "weak":
        pm = float(Bp.get("p_weak_moderate", 0.0))
        if pm > 0 and P.stream(seed, f"base:{name}:weak_mode").random() < pm:
            fac = float(g.uniform(*Bp["weak_moderate_factor"]))
        else:
            fac = float(g.uniform(*Bp["weak_noise_factor"]))
        r = dict(base, cls=r1["cls"], leads=list(r1["leads"]), block_hour=r1["block_hour"], parent=r1,
                 info=copy.deepcopy(r1["info"]), regime="inherited", regime_p={},
                 weak={"factor": fac, "phi": float(g.uniform(*Bp["weak_err_phi"]))})
        _avail(P.stream(seed, f"base:{name}:avail"), m, W, r)
        return r
    if rel == "history":
        excl = {"linear_learner": "ar", "smoothing_naive": "smoothing"}.get(r1["cls"])
        opts = [h for h in HISTORY if h != excl]
        kind = opts[int(g.integers(len(opts)))]
        r = dict(base, cls="history", leads=list(r1["leads"]), block_hour=r1["block_hour"], info=_lags_only(W),
                 history=kind)
        if kind == "ar":  # a zero-shot stand-in uses its whole context: refit every day, expanding window
            rpd = max(1, int(round(1 / STEPS[W["step"]])))
            r.update(refit_rows=max(1, rpd // int(Bp["history_refits_per_day"])), window=None, learner="ridge",
                     min_count=0, lag_extra=0)
        elif kind == "smoothing":
            r["smoother"] = "ets"  # exponential smoothing, alpha, gamma and period chosen by past one-step error
            r["ets_grid"] = _ets_grid(m, W)
        else:
            r["analogue"] = {"k": int(g.integers(Bp["analogue_k"][0], Bp["analogue_k"][1] + 1)),
                             "periods": int(g.integers(Bp["analogue_periods"][0], Bp["analogue_periods"][1] + 1)),
                             "window": int(Bp["analogue_window_rows"])}
        r["regime"], r["regime_p"] = "none", {}  # 3.4's regimes are for base classes; a history base has none
        _avail(P.stream(seed, f"base:{name}:avail"), m, W, r)
        return r
    if rel == "class":
        others = {k: v for k, v in m["shares"]["base1_class"].items() if k not in ("absent", r1["cls"])}
        labs = list(others)
        w = np.array([others[k] for k in labs], float)
        if w.sum() <= 0:  # a manifest that gives base 1 one class: the others evenly
            w = np.ones(len(labs))
        cls = labs[int(g.choice(len(labs), p=w / w.sum()))]
        r = _recipe(seed, name, m, W, cls=cls)
        info = copy.deepcopy(r1["info"])
        if cls not in LEARNERS:
            info["kinds"] = {k: ("none" if v == "flag" else v) for k, v in info["kinds"].items()}
        if cls == "smoothing_naive":
            info.update(calendar=False, drivers={})
        info["b_kinds"] = b_kinds_of(W, info["drivers"])
        r.update(relation="class", info=info, leads=list(r1["leads"]), block_hour=r1["block_hour"])
        return r
    if rel == "info":
        r = _recipe(seed, name, m, W, cls=r1["cls"])
        r["relation"] = "info"
        drv = {}
        for dname, pnames in W["drivers"].items():  # other parts of each driver than base 1 sees
            old = set(r1["info"]["drivers"].get(dname, ([None], 0))[0])
            for _ in range(20):
                sees = [p for p in pnames if g.random() < Bp["p_info_part"]]
                if set(sees) != old:
                    break
            drv[dname] = (sees, 0)
        for dname in W.get("boost_b_drv", ()):
            drv.pop(dname, None)
        if r1["cls"] != "smoothing_naive":
            r["info"] = dict(r["info"], drivers=drv)
        r["info"]["b_kinds"] = b_kinds_of(W, r["info"]["drivers"])
        new_lead = (g.random() < Bp["p_info_lead"]) or not W["drivers"] or r1["cls"] == "smoothing_naive"
        if not new_lead:
            r["leads"], r["block_hour"] = list(r1["leads"]), r1["block_hour"]
        return r
    raise ValueError(f"unknown relation {rel!r}")


def _better(seed, name, m, r1):
    """A lags-only ridge fitted on a second measurement of the same latent variance, m2 = mult x the target's m, at
    lead classes drawn like any base's. Its edge is the latest level measured better, which matters at short leads."""
    W = r1["world"]
    g = P.stream(seed, f"base:{name}:measure")
    mult = float(g.uniform(*m["params"]["vol_better_m_multiple"]))
    leads, hour = _leads(P.stream(seed, f"base:{name}:leads"), m, W, "linear_learner")
    r = {"name": name, "seed": int(seed), "cls": "linear_learner", "relation": "info", "world": W,
         "leads": leads, "block_hour": hour, "info": _lags_only(W),
         "measure": {"mult": mult, "m2": max(int(W["vol_m"]) + 1, int(round(mult * W["vol_m"])))}}
    _schedule(P.stream(seed, f"base:{name}:sched"), m, W, r, "ridge")
    r["lag_extra"] = 0
    _avail_regime(seed, name, m, W, r, True)
    return r


def draw_more(rng, m, recipe1):
    """The further bases of a world with base 1 `recipe1` (none when base 1 is absent): base_count gives the world's
    number of bases (5-6 split evenly), each further base's relation is drawn from base_relation. In volatility
    worlds that drew at least one, with probability vol_better_measure one of them is replaced by the better
    measurement (relation "info"), so the count is unchanged (pre-flight row 19). Each further base is a recipe as
    draw_recipe's, named "b1".., with `relation` and, for copy and weak, `parent` (base 1's recipe):
      copy     {"exact": True} identical values; or "input" (a learner of base 1's class and schedule with base 1's
               forecast as an extra input) or "noise" (base 1's forecasts plus noise of sd U(copy_noise) times base
               1's trailing error)
      info     base 1's class, other driver parts, another horizon in p_info_lead (always when there is no driver)
      history  cls "history", history in smoothing / ar / analogue (not base 1's own kind), lags only
      class    another class (base1_class without absent and base 1's), base 1's information and leads
      weak     base 1's forecasts plus AR noise of U(weak_noise_factor) times base 1's trailing error
    The better measurement has cls "linear_learner", lags only, and measure {"mult", "m2"}."""
    if recipe1["cls"] == "absent":
        return []
    seed = P.world_seed(rng)
    g = P.stream(seed, "base:more")
    lab = choice(g, m, "base_count")
    if "-" in lab:
        lo, hi = (int(x) for x in lab.split("-"))
        n = int(g.integers(lo, hi + 1))
    else:
        n = int(lab)
    out = []
    for j in range(n - 1):
        name = f"b{j + 1}"
        rel = choice(P.stream(seed, f"base:{name}:rel"), m, "base_relation")
        out.append(_further(seed, name, m, recipe1, rel))
    W = recipe1["world"]
    if out and W["family"] == "vol" and g.random() < m["params"]["vol_better_measure"]:
        j = int(g.integers(len(out)))
        out[j] = _better(seed, out[j]["name"], m, recipe1)
    return out


def first_fit(recipe):
    """The first refit row of a learner: its late start, else min(refit_rows, first_fit_long_periods x P2), so a
    learner refit every 90 days still fits once it has two long periods of rows; later refits follow every
    refit_rows rows."""
    if recipe.get("late_start", 0) > 0:
        return int(recipe["late_start"])
    W = recipe["world"]
    return int(min(recipe["refit_rows"], int(W["const"]["first_fit_long_periods"]) * W["P2"]))


def panel_recipe(recipe, lead):
    """The schedule a learner recipe gives panel.keys / panel.pooled_base at a fixed lead (rows)."""
    if recipe.get("learner") is None:
        raise ValueError("only a learner recipe has a refit schedule")
    return {"refit_rows": recipe["refit_rows"], "kind": recipe["learner"], "window": recipe["window"],
            "lead": int(lead), "start": first_fit(recipe), "stop": recipe["regime_p"].get("stop"),
            "min_count": recipe["min_count"], "calendar": recipe["info"]["calendar"],
            "rng": P.stream(recipe["seed"], f"base:{recipe['name']}:pw")}


# ================================================================ making forecasts

class _Ctx:
    def __init__(self, lat, y, statements, upto, other):
        self.lat = lat
        self.B, self.N = int(lat["BURN"]), int(lat["N"])
        self.step = lat["step"]
        self.dt = STEPS[self.step]
        self.mpr = int(round(self.dt * 1440))
        self.tday = np.asarray(lat["tday"], float)[self.B:]
        y = np.asarray(y, float)
        if len(y) != self.N:
            raise ValueError(f"y must cover the world's {self.N} scored rows")
        self.upto = None if upto is None else float(upto)
        self.cut = self.N if upto is None else max(0, min(self.N, int(math.floor(self.upto + _TOL))))
        self.y = y.copy()
        self.y[self.cut:] = np.nan  # rows complete after `upto` are never used
        S = statements
        if S is not None and self.upto is not None and len(S["issued"]):
            keep = np.asarray(S["issued"], float) <= self.upto
            S = {k: (np.asarray(v)[keep] if hasattr(v, "__len__") and len(v) == len(keep) else v) for k, v in S.items()}
        self.S = S
        other = dict(other or {})
        self.effects = other.get("effects")
        self.base1 = other.get("base1")
        if S is not None and len(S["issued"]) and self.effects is None:
            raise ValueError("statements come with their effects: pass other={'effects': text.realise(...)['effects']}")
        self._ulat = None
        self.cache = {}
        self.fits, self.top = None, None

    def E(self, kinds=None):
        """Realised text effects in latent units over BURN + N rows: of `kinds` (by_kind), or all (latent)."""
        n = self.B + self.N
        if self.effects is None:
            if kinds:
                raise ValueError("exact knowledge needs other={'effects': text.realise(...)['effects']}")
            return np.zeros(n)
        if kinds is None:
            return _rows(self.effects["latent"], self.B, self.N)
        out = np.zeros(n)
        for k in kinds:
            if k in self.effects["by_kind"]:
                out += _rows(self.effects["by_kind"][k], self.B, self.N)
        return out

    def ulat(self):
        if self._ulat is None:
            self._ulat = unit_latent(self.lat)
        return self._ulat


def unit_latent(lat):
    """The world's one-step innovation scale in latent units (the unit of the informed base's bias and own error and
    of the oracle mix's noise): robust sd over the burn-in rows of x less its conditional mean one row ahead. A
    constant of the burn-in, so a cut or extended world has the same."""
    B = int(lat["BURN"])
    x = np.asarray(lat["x"], float)
    f = H.forecast(lat["comp"], [], 1, None)
    e = (x - f)[1:B]
    mad = 1.4826 * float(np.median(np.abs(e - np.median(e))))
    return max(mad, 1e-6 * max(1.0, float(np.std(x[:B]))), 1e-12)


def _rows(a, B, N):
    a = np.asarray(a, float)
    if len(a) == N:
        return np.r_[np.zeros(B), a]
    if len(a) < B + N:
        raise ValueError("effects must cover N or BURN + N rows")
    return a[:B + N]


def block_amax(step, hour):
    """The largest issue age of a block issued at `hour`, a constant of the step and hour."""
    dt = STEPS[step]
    rpd = int(round(1 / dt))
    tday = np.arange(3 * rpd + 2) * dt
    return int(H.block_age(tday, step, hour).max())


def _clock(C, r, lc):
    """(age over scored rows (int or int array), age over BURN + N rows, issued over scored rows)."""
    t = np.arange(C.N, dtype=float)
    if lc != "block":
        a = int(lc)
        return a, a, t + 1 - a
    tdall = np.asarray(C.lat["tday"], float)
    af = H.block_age(tdall, C.step, r["block_hour"])
    a = af[C.B:]
    day = np.floor(C.tday + _TOL * C.dt)
    imin = np.round((day - 1 + r["block_hour"] / 24 - tdall[C.B]) * 1440)
    issued = imin / C.mpr
    if np.all(a == a[0]):
        return int(a[0]), int(a[0]), issued
    return a, af, issued


def _ffill_first(y):
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    idx = np.where(ok, np.arange(len(y)), -1)
    np.maximum.accumulate(idx, out=idx)
    yb = np.where(idx >= 0, y[np.maximum(idx, 0)], np.nan)
    f0 = int(np.argmax(ok)) if ok.any() else len(y)
    if f0 < len(y):
        yb[:f0] = y[f0]
    return yb, f0


def _features(C, series, age, extra, flags, calendar, lag_extra):
    """learners.features at a fixed age, or, for a block (per-row ages), the same layout with the lags measured
    from each row's last complete row: ages a, a + 1, a + 2 and the seasonal lags P1 ceil(a / P1), P2 ceil(a / P2)."""
    if isinstance(age, int):
        return LR.features(series, C.tday, C.step, extra=extra, min_age=age + lag_extra, calendar=calendar, flags=flags)
    F = LR.features(series, C.tday, C.step, extra=extra, min_age=1, calendar=calendar, flags=flags)
    lay = dict(F.layout)
    P1, P2 = int(C.lat["P1"]), int(C.lat["P2"])
    if tuple(lay["lag_rows"]) != (1, 2, 3, P1, P2):
        raise ValueError("block features need the sub-daily lag layout (1, 2, 3, P1, P2)")
    A = np.asarray(age, np.int64) + int(lag_extra)
    yb, f0 = _ffill_first(series)
    t = np.arange(C.N)
    known = t - A >= f0
    X = np.asarray(F, float).copy()
    for j, L in enumerate((A, A + 1, A + 2, P1 * np.ceil(A / P1).astype(np.int64), P2 * np.ceil(A / P2).astype(np.int64))):
        v = yb[np.maximum(t - L, 0)]
        v[~known] = np.nan
        X[:, lay["lags"].start + j] = v
    lay["lag_rows"] = ("block",) * 5
    lay["min_age"] = "block"
    return LR.Features(X, lay)


def _flags(C, kinds, issued):
    return flag_columns(C.S, kinds, issued, C.N)


def flag_columns(S, kinds, issued, N, rows=None):
    """Event flags (N, len(kinds)): entry t is 1 where a statement of the kind issued at or before issued[t] (the
    forecast's issue time), still its thread's latest statement then and not an ending role, states an interval
    [a0, a1) covering rows[t] (default t). Statements count as extracted, errors included (3.4): a mislabelled one
    under its stated kind, as a real observer would see it (`true_kind` is for the 3.9 labels only). issued and rows
    must not decrease with t."""
    issued = np.asarray(issued, float)
    rr = np.arange(N) if rows is None else np.asarray(rows, np.int64)
    out = np.zeros((N, len(kinds)))
    if not kinds or S is None or not len(S["issued"]):
        return out
    if np.any(np.diff(issued) < 0) or np.any(np.diff(rr) < 0):
        raise ValueError("issue times and rows must not decrease with t")
    iss = np.asarray(S["issued"], float)
    kk = np.asarray(S["kind"], np.int64)
    a0, a1 = np.asarray(S["a0"], float), np.asarray(S["a1"], float)
    thread, role = np.asarray(S["thread"], np.int64), np.asarray(S["role"], np.int64)
    stmt = np.asarray(S["stmt"], np.int64) if "stmt" in S else np.zeros(len(iss), np.int64)
    nxt = np.full(len(iss), np.inf)
    o = np.lexsort((stmt, iss, thread))
    same = thread[o][1:] == thread[o][:-1]
    nxt[o[:-1][same]] = iss[o][1:][same]
    live = ~np.isin(role, ENDING_ROLES) & np.isfinite(a0) & ~np.isnan(a1)
    for j, k in enumerate(kinds):
        sel = np.flatnonzero(live & (kk == k))
        if not len(sel):
            continue
        lo = np.searchsorted(issued, iss[sel] - 1e-9, side="left")
        nx = nxt[sel]
        fin_nx = np.isfinite(nx)
        hi = np.full(len(sel), N, np.int64)
        if fin_nx.any():
            hi[fin_nx] = np.searchsorted(issued, nx[fin_nx] - 1e-9, side="left")
        c0 = np.searchsorted(rr, np.ceil(a0[sel] - _TOL), side="left")
        a1s = a1[sel]
        fin_a1 = np.isfinite(a1s)
        c1 = np.full(len(sel), N, np.int64)
        if fin_a1.any():
            c1[fin_a1] = np.searchsorted(rr, np.ceil(a1s[fin_a1] - _TOL), side="left")
        r0 = np.maximum(lo, c0)
        r1 = np.minimum(hi, c1)
        ok = r1 > r0
        if ok.any():
            diff = np.zeros(N + 1, np.int64)
            np.add.at(diff, r0[ok], 1)
            np.add.at(diff, r1[ok], -1)
            out[:, j] = (np.cumsum(diff[:-1]) > 0).astype(float)
    return out


def shift_obs(lat, f, E):
    """A forecast f in observed units moved by a latent effect E, through the observation's local map (additive,
    volatility, multiplicative, count, bounded count)."""
    op = lat["obs_params"]
    k = op["kind"]
    if k == "add":
        return f + op["scale"] * E
    if k == "vol":
        return f + E
    if k == "mul":
        L = op.get("soft")
        if not L:
            return f * np.exp(op["kap"] * E)
        with np.errstate(divide="ignore", invalid="ignore"):  # the soft map (latent._obs_mul): exact local move
            u = np.clip((np.log(f) - op["c"]) / L, -1 + 1e-12, 1 - 1e-12)
            return np.exp(op["c"] + L * np.tanh(np.arctanh(u) + op["kap"] * E / L))
    if k == "count":
        if op["sub"] == "bounded":
            T = op["trials"]
            p = np.clip(f / T, 1e-9, 1 - 1e-9)
            return T * special.expit(special.logit(p) + op["kap"] * E)
        return f * np.exp(np.clip(op["kap"] * E, -20, 15))
    raise KeyError(k)


_shift_obs = shift_obs  # the name bands.py used before the public one


def driver_known(c, sees, age):
    """held.driver_forecast(c, sees, age) in a causal form: the deterministic part, each sub-process's response to
    its seen parts (with its initial state), and its unseen parts' response from the rows complete at the issue
    (_free_const / _free). held subtracts the unseen recent innovations from the driver's value, which equals this up
    to rounding but rounds with rows after the issue; when the forecast is near 0 (a driver whose half-life is short
    against the age, nothing seen) the result is rounding alone, which a learner's standardised column then reads
    (gate A at the freeze gate, 21 Nov: panel_drivers seed 3608693962589546975, b3 at lead 364). Here row t depends on
    nothing after t - age. age: an int or an int array over the driver's rows.

    A driver component that is not a latent driver (no "det": real-series worlds' foresight and signal drivers,
    real._fake_driver and real._signal_driver) has no sub-process build of its value; its held forecast is defined as
    held.driver_forecast's (the path itself, or the signal plus its unseen error parts' recent sum: the issuer's
    foresight, by real.py's design), and is returned as that."""
    if "det" not in c:
        return H.driver_forecast(c, sees, age)
    X = np.asarray(c["parts"], float)
    n = X.shape[1]
    names = list(c["names"])
    seen = set(sees)
    out = np.asarray(c["det"], float).copy()
    per_row = not isinstance(age, (int, np.integer))
    A = np.asarray(age, np.int64) if per_row else int(age)
    t = np.arange(n)
    for sub in c["subs"]:
        idx = np.asarray(sub["idx"], int)
        ar, ma = np.asarray(sub["ar"], float), np.asarray(sub["ma"], float)
        on = np.array([names[i] in seen for i in idx], bool)
        s_in = X[idx[on]].sum(0) if on.any() else np.zeros(n)
        u_in = X[idx[~on]].sum(0) if (~on).any() else None
        zi = np.asarray(sub.get("zi", np.zeros(max(len(ar), len(ma)) - 1)), float)
        out += lfilter(ma, ar, s_in, zi=zi)[0] if len(zi) else lfilter(ma, ar, s_in)
        if u_in is not None:
            out += _free(ar, u_in, t - A, A, ma) if per_row else _free_const(ar, u_in, A, ma)
    return out


def _filt_known(c, seen, age, n):
    """A linear filter's (ma / ar, initial state zi) response to the parts in `seen` (every row) plus the unseen
    parts' response from the rows complete at the issue: held's forecast before the gain, in a causal form."""
    X = np.asarray(c["parts"], float)
    ar, ma = np.asarray(c["ar"], float), np.asarray(c["ma"], float)
    nz = max(len(ar), len(ma)) - 1
    zi = np.zeros(nz) if c.get("zi") is None else np.asarray(c["zi"], float)
    s_in = X[seen].sum(0) if seen.any() else np.zeros(n)
    out = lfilter(ma, ar, s_in, zi=zi)[0] if nz else lfilter(ma, ar, s_in)
    if (~seen).any():
        u = X[~seen].sum(0)
        if isinstance(age, (int, np.integer)):
            out = out + _free_const(ar, u, int(age), ma)
        else:
            A = np.asarray(age, np.int64)
            out = out + _free(ar, u, np.arange(n) - A, A, ma)
    return out


def held_known(c, sees, age):
    """held.forecast(c, sees, age, None) for one component, in a causal form: row t reads nothing after t - age, not
    even in rounding (held subtracts the unseen recent innovations from the realised value). Linear: gain x
    _filt_known; amplitude walk: profile x exp(_filt_known + V / 2); driver: gain x E[f(driver_known + U)], U the
    unseen recent innovations at their expected variance (held._driver_mean's V, a constant of the parameters);
    deterministic: its values."""
    kind = c["kind"]
    n = len(c["values"])
    seen = H._masks([c], sees)[0]
    if kind == "deterministic" or (len(seen) and np.all(seen)):
        return np.asarray(c["values"], float).copy()
    A = age if isinstance(age, (int, np.integer)) else np.asarray(age, np.int64)
    if kind == "linear":
        g = 1.0 if c.get("gain") is None else np.asarray(c["gain"], float)
        return g * _filt_known(c, seen, A, n)
    if kind == "amplitude":
        w = np.asarray(c["weights"], float)
        v = float(c["scale"]) ** 2 * float(w[~seen].sum())
        V = v * np.minimum(A, np.arange(n) + 1)
        return np.asarray(c["profile"], float) * np.exp(_filt_known(c, seen, A, n) + 0.5 * V)
    if kind == "driver":
        if "det" not in c:  # not a latent driver (real-series worlds): its own held definition, as driver_known
            return H.forecast(c, sees, age, None)
        V = H._driver_mean(c, seen, A, n)[1]
        return np.asarray(c["gain"], float) * H.expect(c["resp"], driver_known(c, sees, A), np.sqrt(V))
    raise KeyError(f"no held forecast for a component of kind {kind!r}")


def _driver_cols(C, r, af):
    cols = []
    for name in r["world"]["drivers"]:
        if name in r["info"]["drivers"]:
            sees, extra = r["info"]["drivers"][name]
            d = driver_known(C.lat["comp"][name], sees, af + extra if isinstance(af, int) else af + int(extra))
            cols.append(d[C.B:])
    return cols


def _lag_rows(v, A):
    """v at row t - A_t (A an int or an int array over the rows), nan before the first row."""
    t = np.arange(len(v))
    i = t - A
    return np.where(i >= 0, np.asarray(v, float)[np.maximum(i, 0)], np.nan)


def _roll_means(y, A, ks):
    """Means of the forward-filled y over the k rows up to t - A_t, per k (nan until k rows are known)."""
    yb, f0 = _ffill_first(y)
    yb[:f0] = np.nan
    N = len(y)
    ok = np.isfinite(yb)
    cs = np.r_[0.0, np.cumsum(np.where(ok, yb, 0.0))]
    cn = np.r_[0, np.cumsum(ok)]
    e = np.arange(N) - A + 1  # one past the last row used
    out = []
    for k in ks:
        b = e - k
        good = (b >= 0) & (e <= N)
        eb, bb = np.clip(e, 0, N), np.clip(b, 0, N)
        n = cn[eb] - cn[bb]
        out.append(np.where(good & (n == k), (cs[eb] - cs[bb]) / np.maximum(n, 1), np.nan))
    return out


def _learner(C, r, lc, age, af, issued, series=None, extra_in=None):
    """A walk-forward learner on the change from the base's last value. ref_t, the lag at the base's own age
    A = lead + lag_extra, is subtracted from the target and the lags, so a refit learner follows the level as a
    deployed tree on changes does. Each input about row t comes with its value at the reference row: a driver
    forecast and base 1's forecast as issued for row t - A, an exact effect as realised there, and a flag for row
    t - A as known at this forecast's issue. Two lag aggregates join the lags: the means of the roll_short_rows (4)
    and the P1 rows up to the reference row, relative to it. v8's day-of-year terms are used only by fits whose
    training window spans doy_min_days (a year): on a shorter span they are a trend, which a ridge extrapolates."""
    series = C.y if series is None else series
    info = r["info"]
    A = (age if isinstance(age, int) else np.asarray(age, np.int64)) + int(r.get("lag_extra", 0))
    ex, flag_idx = [], []
    drv = _driver_cols(C, r, af)
    ex.extend(drv)
    if r["learner"] == "piecewise" and not drv:
        ex.append(np.zeros(C.N))  # the partition's third input: nothing to cut on
    ex.extend(_lag_rows(d, A) for d in drv)
    exact = [k for k, v in info["kinds"].items() if v == "exact"]
    if exact:
        E = C.E(exact)
        Ek = known_effect(C, r, exact, issued, age)  # the effect at row t as known at its issue
        t = np.arange(C.N)
        # the effect at the reference row B + t - A: a burn-in row where there is one, nan before the first latent
        # row, as _lag_rows does. A can pass the burn-in (a real world has none; 600 rows are short of a 5-minute
        # week, P2 = 2,016); such a row already has nan lags (t < A), so it is never a training row and gets a nan
        # forecast: the nan changes no forecast, where the wrapped negative index read the end of E or raised
        i = C.B + t - A
        ex.append(np.where(i >= 0, Ek[C.B + t] - E[np.maximum(i, 0)], np.nan))
    if extra_in is not None:
        ex.extend([extra_in, _lag_rows(extra_in, A)])
    roll = len(ex)
    K = r["world"]["const"]
    ex.extend(_roll_means(series, A, (int(K["roll_short_rows"]), int(C.lat["P1"]))))
    fl = [k for k, v in info["kinds"].items() if v == "flag"]
    if fl:
        rows = np.arange(C.N) - A
        cols = np.hstack([_flags(C, fl, issued), flag_columns(C.S, fl, issued, C.N, rows=rows)])
        flag_idx = list(range(len(ex), len(ex) + cols.shape[1]))
        ex.extend(cols.T)
    extra = np.column_stack(ex) if ex else None
    F = _features(C, series, age, extra, flag_idx, info["calendar"], r.get("lag_extra", 0))
    lead = age if isinstance(age, int) else block_amax(C.step, r["block_hour"])
    rp = r.get("regime_p", {})
    start = first_fit(r)
    if extra_in is not None:  # base 1's forecast as an input: first fit once it has a long period of them
        ok = np.flatnonzero(np.isfinite(extra_in))
        wait = max(int(K["copy_input_wait_long_periods"]) * int(C.lat["P2"]), 2 * int(LR._cfg()["min_train_rows"]))
        start = max(start, (int(ok[0]) if len(ok) else C.N) + wait)
    lag = F.layout["lags"]
    X = np.asarray(F, float).copy()
    ref = X[:, lag.start].copy()
    X[:, lag] -= ref[:, None]
    X[:, F.layout["first_extra"] + roll:F.layout["first_extra"] + roll + 2] -= ref[:, None]
    z = series - ref
    cal = F.layout["cal"]
    doy = slice(cal.start + 5, cal.start + 7) if cal.stop - cal.start == 8 else None

    want = C.fits is not None and r is C.top  # the hook: this recipe's own fits, never base 1's inside a copy

    def run(Xm, sink=None, mask_cols=None):
        return LR.walk_forward(LR.Features(Xm, F.layout), z, r["refit_rows"], r["window"], r["learner"],
                               P.stream(r["seed"], f"base:{r['name']}:pw"), min_count=r["min_count"], lead=lead,
                               start=start, stop=rp.get("stop"), fits=sink, mask_cols=mask_cols)[0]

    def record(fl):
        if want:
            C.fits[lclass(lc)] = {"lead": int(lead), "fits": fl, "issued": np.asarray(issued, float).copy()}

    if doy is None or r["learner"] == "piecewise":
        # _Piecewise does not use calendar columns (doy), so X and X0 give identical fits
        f0s = [] if want else None
        fc = run(X, f0s)
        record(f0s)
        return ref + fc
    # the fit in force at each row, and whether its training window spans a year
    rs = np.asarray(LR._schedule(C.N, int(r["refit_rows"]), lead, start, rp.get("stop")), np.int64)
    ok = np.isfinite(series)
    f0 = int(np.argmax(ok)) if ok.any() else C.N
    Y = int(round(float(K["doy_min_days"]) / C.dt))
    lo = np.zeros(len(rs), np.int64) if r["window"] is None else np.maximum(rs - int(r["window"]), 0)
    long_fit = rs - np.maximum(lo, f0) >= Y
    if not long_fit.any():
        X0 = X.copy()
        X0[:, doy] = 0.0
        f0s = [] if want else None
        fc = run(X0, f0s)
        record(f0s)
        return ref + fc
    if long_fit.all():
        f0s = [] if want else None
        fc = run(X, f0s)
        record(f0s)
        return ref + fc
    # Single-pass ridge when the first long_fit refit actually fits (not skipped for < min_train_rows)
    w_ok = np.isfinite(z) & np.isfinite(X).all(1)
    cw_ok = np.r_[0, np.cumsum(w_ok)]
    first_long = int(np.argmax(long_fit))
    nmin_lr = int(LR._cfg()["min_train_rows"])
    if cw_ok[rs[first_long]] - cw_ok[lo[first_long]] >= nmin_lr:
        f0s = [] if want else None
        doy_cols = list(range(doy.start, doy.stop))
        fc = run(X, f0s, mask_cols=(doy_cols, ~long_fit))
        record(f0s)
        return ref + fc
    X0 = X.copy()
    X0[:, doy] = 0.0
    f0s = [] if want else None
    fc = run(X0, f0s)
    f1s = [] if want else None
    k = np.searchsorted(rs + lead - 1, np.arange(C.N), side="right") - 1  # the fit serving each row
    use = (k >= 0) & long_fit[np.maximum(k, 0)]
    fc = np.where(use, run(X, f1s), fc)
    if want:  # each fit as used: with the day-of-year terms where its window spans a year
        longr = set(int(x) for x in rs[long_fit])
        by_r = {int(d["r"]): d for d in f1s}
        f0s = [by_r.get(int(d["r"]), d) if int(d["r"]) in longr else d for d in f0s]
    record(f0s)
    return ref + fc


def _path(r, what, n, lc=None):
    """The base's own N(0, 1) path `what` (per latent row; err_day per issue day). Task 14 (gate A's redraw): a
    recipe with redraw_from = {"salt", "row", "day"} takes the entries from latent row `row` (err_day: day index
    `day`) on from a salted stream, the earlier ones unchanged."""
    nm = f"base:{r['name']}:{what}" + ("" if lc is None else f":{lc}")
    z = P.stream(r["seed"], nm).normal(0, 1, n)
    rd = r.get("redraw_from")
    if rd:
        p0 = max(0, int(rd["day"] if what == "err_day" else rd["row"]))
        if p0 < n:
            z[p0:] = P.stream(r["seed"], nm, int(rd["salt"])).normal(0, 1, n)[p0:]
    return z


def _ar(z, phi):
    return lfilter([math.sqrt(1 - phi ** 2)], [1, -phi], z)


def _xhat(C, r, af):
    """The informed conditional mean of x over BURN + N rows: every component as of the issue, plus the parts of
    each driver the base sees (in a forecast `issue_age` rows older)."""
    key = ("xhat", r["name"], str(af if isinstance(af, int) else hash(np.asarray(af).tobytes())))
    if key in C.cache:
        return C.cache[key]
    drivers = r["info"]["drivers"]
    out = np.zeros(C.B + C.N)
    for name, c in C.lat["comp"].items():
        if c["kind"] == "driver" and name in drivers:
            sees, extra = drivers[name]
            out += held_known(c, sees, af + int(extra))
        else:
            out += held_known(c, [], af)
    C.cache[key] = out
    return out


def _issued_of(C, r, lc):
    return _clock(C, r, lc)[2]


_ROLE = {nm: i for i, nm in enumerate(ROLES)}
_LOC_CAP = None


def _loc_cap(W):
    global _LOC_CAP
    if "loc_cap" in W:
        return float(W["loc_cap"])
    if _LOC_CAP is None:
        from eventpfn import manifest
        _LOC_CAP = float(manifest.load()["params"]["v9_text"]["loc_cap"])
    return _LOC_CAP


_GH20 = np.polynomial.hermite_e.hermegauss(20)  # nodes and weights for E[f(Z)], Z standard normal


def _mean_f(f, mu, var):
    """E[f(L)], L ~ N(mu, var), by 20-node Gauss-Hermite."""
    z, w = _GH20
    return float(np.sum(w * f(mu + math.sqrt(max(var, 0.0)) * z)) / math.sqrt(2 * math.pi))


def _mean_sm(gamma):
    """E[exp(gamma clip(Z, -3, 3))], Z standard normal, in closed form (text._smooth's content multiplier)."""
    F = special.ndtr
    return float(math.exp(gamma * gamma / 2) * (F(3 - gamma) - F(-3 - gamma))
                 + math.exp(3 * gamma) * F(-3.0) + math.exp(-3 * gamma) * F(-3.0))


def _text_consts(W):
    tx = W.get("text") or {}
    rel = tx.get("rel") or {}
    sn = tx.get("size_noise_sd")
    if sn is None:
        from eventpfn import manifest
        sn = float(manifest.load()["params"]["v9_text"]["size_noise_sd"])
    return {"rel_size": rel.get("size", 1.0), "rel_dir": rel.get("direction", 1.0), "rel_conf": rel.get("conf", 1.0),
            "smooth": bool(tx.get("smooth", False)), "gamma": float(tx.get("gamma", 0.0)),
            "reversal": float(tx.get("reversal", 0.0)), "size_noise_sd": float(sn)}


def _expected_totals(k, arch, S, idx, T, pfire0, tc=None):
    """An occurrence's location total expected after each of its statements (idx, in issue order) from what was
    stated by then, and whether it is resolved there (a release or a reversal stated: the realised total is
    known). Each stated field is the truth (with noise) with the world's reliability for it, else an independent
    draw, so E[g(truth) | stated] = rel x E[g | stated, reliable] + (1 - rel) x E[g] (text._stated):
      intensity L = log xi: reliable, L | stated ~ N(w s, w sn^2), s = size / size_const, w = tau^2 / (tau^2 + sn^2),
        tau = the kind's xi_sd, sn = size_noise_sd; else L ~ N(0, tau^2); the shape is averaged over it (Jensen);
      direction: rel x stated + (1 - rel) x the kind's mean sign; confidence (C): rel x stated + (1 - rel) x pfire0;
      content smoothing: its mean under the content law, E[exp(gamma clip(Z, -3, 3))], in smooth worlds.
    A (arch 0): mu x E[xi] x the mean of the surprise shape x E[sm] x link x direction (0 for a signed kind, whose
    sign comes with the surprise). C (arch 2): mu x E[shape(xi)] x habit^(repeats stated before the shock) x E[sm] x
    link x direction x (p + (1 - p) fizz_frac) x (1 - the world's reversal share)."""
    tc = tc or _text_consts({})
    m = len(idx)
    out = np.zeros(m)
    res = np.zeros(m, bool)
    size = dirn = conf = np.nan
    nrep, released = 0, False
    tau = float(k.get("xi_sd", 1.0))
    sn = tc["size_noise_sd"]
    w = tau ** 2 / (tau ** 2 + sn ** 2) if tau > 0 else 0.0
    esm = _mean_sm(tc["gamma"]) if tc["smooth"] else 1.0

    def e_int(g):  # E[g(log xi) | stated size], by the reliability mixture
        prior = _mean_f(g, 0.0, tau ** 2)
        if not np.isfinite(size) or not k.get("size_const"):
            return prior
        sv = size / k["size_const"]
        return tc["rel_size"] * _mean_f(g, w * sv, w * sn ** 2) + (1 - tc["rel_size"]) * prior

    for j, i in enumerate(idx):
        role = int(S["role"][i])
        if np.isfinite(S["size"][i]):
            size = float(S["size"][i])
        if np.isfinite(S["direction"][i]):
            dirn = float(np.sign(S["direction"][i]))
        if "conf" in S and np.isfinite(S["conf"][i]):
            conf = float(S["conf"][i])
        if role == _ROLE["repeats"] and float(S["issued"][i]) < T:
            nrep += 1
        if arch == 0:
            released = released or role == _ROLE["releases"]
            if released:
                res[j] = True
                continue
            emag = float(np.mean(TX.shape(k["shape"], TX._HREF)))
            if k.get("signed"):
                d = 0.0
            else:
                d = tc["rel_dir"] * dirn + (1 - tc["rel_dir"]) * k["sign"] if np.isfinite(dirn) else k["sign"]
            out[j] = k["mu"] * e_int(np.exp) * emag * esm * k["link_mult"] * d
        else:
            if role == _ROLE["reverses"]:
                res[j] = True  # a reversal cancels the realisation: the realised total (0) is known
                continue
            p = tc["rel_conf"] * conf + (1 - tc["rel_conf"]) * pfire0 if np.isfinite(conf) else pfire0
            dm = k["sign"] * (1 - 2 * k.get("flip", 0.0))
            d = tc["rel_dir"] * dirn + (1 - tc["rel_dir"]) * dm if np.isfinite(dirn) else dm
            mag = e_int(lambda L: TX.shape(k["shape"], np.exp(L)))
            out[j] = (k["mu"] * mag * k.get("habit", 1.0) ** nrep * esm * d * k["link_mult"]
                      * (p + (1 - p) * k.get("fizz_frac", 0.0)) * (1 - tc["reversal"]))
    return out, res


def expected_sig(lat, c, t, cache=None):
    """The noise's conditional scale (lat["sig"]) expected at latent rows t from what is known at latent rows c
    (c < t): sqrt(sum over the noise's parts of E[part_sig^2]) / noise_K, each part's log scale split into its
    deterministic terms (the heteroscedastic cycle, the sub-hourly intraday profile), known at every row, and a
    stochastic rest r: with stochastic volatility (log AR(1), phi, amp) the rest at t is N(mu + phi^h (r_c - mu),
    amp^2 (1 - phi^2h)), h = t - c, mu its stationary mean, a constant of the recipe: log(scale sqrt(w (1 - q)))
    - amp^2 - log I0(2 a_het) / 2 (parts.draw, parts._vol); without, r_c. A part with variance regimes keeps r_c (its
    level holds the current regime, which persists: no break is expected, and mu would undo it). A constant sig (volatility worlds) is returned as it is. cache: a dict kept across calls on
    the same lat (bases' make context)."""
    c, t = np.asarray(c, np.int64), np.asarray(t, np.int64)
    sig = np.asarray(lat.get("sig", 1.0), float)
    if sig.ndim == 0:
        return np.full(np.broadcast(c, t).shape, float(sig))
    comp = lat.get("comp", {})
    nz = comp["noise"] if "noise" in comp else None
    if nz is None or nz.get("part_sig") is None or np.ndim(nz["part_sig"]) != 2 or "noise_K" not in lat:
        return sig[np.maximum(c, 0)]
    cache = {} if cache is None else cache
    if "r" not in cache:
        ps = np.asarray(nz["part_sig"], float)
        n = ps.shape[1]
        tday = np.asarray(lat["tday"], float)[:n]
        hp = periods(lat["step"])[2][0]
        vp = np.asarray(nz.get("vol_profile", np.ones(n)), float)
        det = np.zeros_like(ps)
        for j, p in enumerate(nz["params"]):
            if p.get("het") is not None:
                a, ph = p["het"]
                det[j] += a * np.sin(2 * np.pi * tday / hp + ph)
        det += np.log(np.maximum(vp, 1e-300))[None, :]
        with np.errstate(divide="ignore"):
            rr = np.log(np.maximum(ps, 1e-300)) - det
        w = np.asarray(nz["weights"], float)
        sc = float(nz["scale"])
        mu = np.full(len(nz["params"]), np.nan)
        for j, p in enumerate(nz["params"]):
            if p.get("sv") is not None and p.get("regimes") is None:
                q = float(p.get("jump_share", 0.0)) if p.get("jump") is not None else 0.0
                mu[j] = math.log(sc * math.sqrt(w[j] * (1 - q))) - p["sv"][1] ** 2
                if p.get("het") is not None:
                    mu[j] -= 0.5 * math.log(special.i0(2 * p["het"][0]))
        cache.update(det=det, r=rr, mu=mu, params=nz["params"])
    det, rr, mus = cache["det"], cache["r"], cache["mu"]
    cc = np.maximum(c, 0)
    h = np.maximum(t - c, 0)
    tot = 0.0
    for j, p in enumerate(cache["params"]):
        if p.get("sv") is not None and np.isfinite(mus[j]):
            phi, amp = p["sv"]
            ph = phi ** h
            mu = mus[j] + ph * (rr[j, cc] - mus[j])
            var = amp ** 2 * (1 - ph ** 2)
            tot = tot + np.exp(2 * (mu + det[j, t]) + 2 * var)
        else:
            tot = tot + np.exp(2 * (rr[j, cc] + det[j, t]))
    return np.sqrt(tot) / float(lat["noise_K"])


def _free(ar, x, last, horizon, ma=(1.0,)):
    """sum over r <= last_t of psi_{t - r} x_r, psi the impulse response of ma / ar, for target t = last_t +
    horizon_t (per-row arrays; last_t < 0 gives 0): the filter's state after row last_t run on with no input. Each
    value depends on x up to last_t only."""
    n = len(x)
    out = np.zeros(len(last))
    ma = np.asarray(ma, float)
    nz = max(len(ar), len(ma)) - 1
    o = np.argsort(last, kind="stable")
    ls = last[o]
    zi, pos = np.zeros(nz), 0
    starts = np.r_[0, np.flatnonzero(np.diff(ls)) + 1]
    for a, b in zip(starts, np.r_[starts[1:], len(ls)]):
        c = int(ls[a])
        if c < 0:
            continue
        if c + 1 > pos:
            _, zi = lfilter(ma, ar, x[pos:c + 1], zi=zi)
            pos = c + 1
        grp = o[a:b]
        H = int(np.max(horizon[grp]))
        fr = lfilter(ma, ar, np.zeros(H), zi=zi)[0]
        out[grp] = fr[horizon[grp] - 1]
    return out


def _free_const(ar, x, a, ma=(1.0,)):
    """_free at a constant horizon a for every row: lfilter(b_a, ar, x) read at t - a, b_a the numerator whose impulse
    response is psi shifted by a (psi_{j + a}, psi that of ma / ar); each value depends on x up to t - a only."""
    out = np.zeros(len(x))
    if a >= len(x):  # every row's last complete row is before the first: nothing shown (a 1-minute week, P2 = 10,080)
        return out
    ma = np.asarray(ma, float)
    if len(ma) > 1 or ma[0] != 1.0:  # a general numerator: b_j = sum_i ar_i psi_{j + a - i} for j < L
        p, q = len(ar) - 1, len(ma) - 1
        L = max(p, q + 1 - a, 1)
        imp = np.zeros(a + L + 1)
        imp[0] = 1.0
        psi = lfilter(ma, ar, imp)
        b = np.array([sum(ar[i] * psi[j + a - i] for i in range(min(j, p) + 1)) for j in range(L)])
        out[a:] = lfilter(b, ar, x)[:len(x) - a]
        return out
    p = len(ar) - 1
    imp = np.zeros(a + p + 1)
    imp[0] = 1.0
    psi = lfilter([1.0], ar, imp)
    b = np.array([sum(ar[i] * psi[j + a - i] for i in range(j + 1)) for j in range(p)]) if p else np.zeros(1)
    y = lfilter(b, ar, x) if p else np.zeros(len(x))
    out[a:] = y[:len(x) - a]
    return out


def known_effect(C, r, kinds, issued, age):
    """The text effects of `kinds` as known at each forecast's issue (latent units over BURN + N rows; scored row t
    holds the effect at row t as known when its forecast is issued, at issued[t], age[t] rows after the last row
    complete then). Exact knowledge is exact about what is known at the issue time s (ruling, 21 Nov, after gate
    A's redraw check), per occurrence:
      - its row has shown (start <= t - age, the last complete row): the realised effect;
      - otherwise, nothing if no statement of its thread was issued by s (announced later, or unannounced and not
        yet spoken of); else the effect expected from what its statements said by s (stated size, direction,
        confidence and repeats, _expected_totals) on the kind's kernel, or the realised one once a release or a
        reversal was stated.
    An occurrence's start (its kernel's place) is the true one: once a story opens its start is fixed, not a later
    draw, and an exact observer knows its own event's timing (a deliberate choice; stated starts carry noise). Rows
    after the last complete one are scaled by the volatility expected there from what is known then (expected_sig),
    never the realised stochastic volatility of a row not yet seen.
    Computed so that the value at t depends on nothing an unshown occurrence realised: the shown rows' effect through
    the noise's AR filter (propagating worlds) from the filter state at the last complete row (_free), plus each
    occurrence's rows after it. Without effects["occ"], an effect counts only on rows complete at the issue."""
    n = C.B + C.N
    E = C.E(kinds)
    if not kinds:
        return E
    issued = np.asarray(issued, float)
    t = np.arange(C.N)
    A = np.broadcast_to(np.asarray(age, np.int64), (C.N,))
    c = t - A  # the last row complete at each issue (scored rows)
    occ = (C.effects or {}).get("occ")
    out = E.copy()
    if occ is None:
        out[C.B + t] = np.where(t + 1 <= issued + _TOL, E[C.B + t], 0.0)
        return out
    W = r["world"]
    kd = W.get("kinds", {})
    cap = _loc_cap(W)
    tc = _text_consts(W)
    sig = np.broadcast_to(np.asarray(C.lat.get("sig", 1.0), float), (n,))
    ar = TX._ar(C.lat) if C.effects.get("propagate") else None
    sel = np.flatnonzero(np.isin(np.asarray(occ["kind"], np.int64), [int(k) for k in kinds]))
    missing = {int(occ["kind"][j]) for j in sel} - set(kd)
    if missing:
        raise ValueError(f"kinds {sorted(missing)} have exact knowledge but no kind constants in the recipe's world")
    # the shown rows: x = sig * the kinds' location effects (every occurrence's rows, as text._effect adds them)
    rows_all, loc_all = [], []
    for j in sel:
        k = kd[int(occ["kind"][j])]
        a = int(occ["start"][j]) + C.B + np.asarray(k["offs"], np.int64)
        ok = (a >= 0) & (a < n)
        rows_all.append(a[ok])
        loc_all.append(float(np.clip(occ["total"][j], -cap, cap)) * np.asarray(k["prof"], float)[ok])
    x = np.zeros(n)
    if rows_all:
        x = np.bincount(np.concatenate(rows_all), np.concatenate(loc_all), n) * sig
    known = np.zeros(C.N)
    amax = int(A.max())
    if ar is not None:
        if np.all(A == A[0]):
            known = _free_const(ar, x, int(A[0]))[C.B + t]
        else:
            known = _free(ar, x, C.B + c, A)
        imp = np.zeros(amax + 1)
        imp[0] = 1.0
        psi = lfilter([1.0], ar, imp)
    else:
        psi = np.ones(1)
    S = C.S
    by_thread = {}
    if S is not None and len(S["issued"]):
        th = np.asarray(S["thread"], np.int64)
        o = np.lexsort((np.asarray(S["stmt"], np.int64) if "stmt" in S else np.zeros(len(th), np.int64),
                        np.asarray(S["issued"], float)))
        for i in o:
            by_thread.setdefault(int(th[i]), []).append(int(i))
    for j in sel:  # each occurrence's rows after the last complete row at each issue
        k = kd[int(occ["kind"][j])]
        start = int(occ["start"][j])
        offs = np.asarray(k["offs"], np.int64)
        lo, hi = max(start, 0), min(start + int(offs.max()) + amax, C.N)
        if hi <= lo:
            continue
        tt = np.arange(lo, hi)
        ct = c[tt]
        w = np.zeros(len(tt))
        for off, pr in zip(offs, np.asarray(k["prof"], float)):
            rr = start + off
            lag = tt - rr
            on = (rr > ct) & (lag >= 0) & (lag < len(psi)) & (C.B + rr >= 0)
            if on.any():
                w[on] += psi[lag[on]] * expected_sig(C.lat, C.B + ct[on], C.B + rr, C.cache.setdefault("sig_hat", {})) * pr  # rr > c: not yet known
        if not w.any():
            continue
        total = float(np.clip(occ["total"][j], -cap, cap))
        shown = start <= ct
        val = np.where(shown, total, 0.0)
        idx = by_thread.get(int(occ["thread"][j]), [])
        if idx:
            exp, res = _expected_totals(k, int(occ["arch"][j]), S, idx, float(occ["T"][j]),
                                        float(occ["pfire0"][j]) if "pfire0" in occ else 1.0, tc)
            exp = np.where(res, total, np.clip(exp, -cap, cap))
            si = np.asarray(S["issued"], float)[idx]
            pos = np.searchsorted(si, issued[tt] + _TOL, side="right") - 1
            val = np.where(shown, total, np.where(pos >= 0, exp[np.maximum(pos, 0)], 0.0))
        known[tt] += val * w
    out[C.B + t] = known
    return out


def _exact(r):
    return [k for k, v in r["info"]["kinds"].items() if v == "exact"]


def _informed(C, r, lc, age, af):
    p = r["informed"]
    n = C.B + C.N
    u = C.ulat()
    if lc == "block":
        tdall = np.asarray(C.lat["tday"], float)
        day = np.floor(tdall + _TOL * C.dt).astype(np.int64)
        d0 = int(day[0])
        z = _path(r, "err_day", int(day[-1]) - d0 + 1, lc)[day - d0]
        w = _path(r, "err", n, lc)
        s = p["issue_share"]
        e = math.sqrt(s) * z + math.sqrt(1 - s) * w  # one level per issue (it resets at the next) plus row noise
    else:
        e = _ar(_path(r, "err", n, lc), p["phi"])
    xl = _xhat(C, r, af) + u * (p["bias"] + p["sd"] * e) + known_effect(C, r, _exact(r), _issued_of(C, r, lc), age)
    return np.asarray(C.lat["obs_mean"](xl), float)[C.B:]


def _lagged(v, k):
    """v[t - k_t] over the rows (k an int or an int array), v[0] where that is before the first row."""
    t = np.arange(len(v))
    return v[np.maximum(t - k, 0)]


def _oracle(C, r, lc, age, af):
    p = r["oracle"]
    n = C.B + C.N
    u = C.ulat()
    mlat = _xhat(C, r, af) + known_effect(C, r, _exact(r), _issued_of(C, r, lc), age)
    xe = np.asarray(C.lat["x"], float) + (C.E() if C.effects is not None else 0.0)
    L = 1 if p["one_row"] else int(C.lat["P1"])
    a = np.asarray(af)
    k = L * np.ceil(a / L).astype(np.int64)
    naive = _lagged(xe, k if k.ndim else int(k))
    eta = _ar(_path(r, "eta", n, lc), p["phi"]) * p["eta"] * u
    bx = p["w"] * mlat + (1 - p["w"]) * naive + eta
    return np.asarray(C.lat["obs_mean"](bx), float)[C.B:]


def _smooth(C, r, age, series=None):
    series = C.y if series is None else series
    lead = age if isinstance(age, int) else int(np.max(age))
    return LR.smooth(series, C.tday, C.step, r["smoother"], P.stream(r["seed"], f"base:{r['name']}:smooth"), lead=lead)


def _ets_grid(m, W):
    """The history ETS's candidates: n log-spaced alphas and gammas over learners' ets_alpha and ets_gamma ranges,
    each with the period P1 and P2."""
    L, n = m["params"]["learners"], int(m["params"]["bases"]["history_ets_grid"])
    al = np.exp(np.linspace(math.log(L["ets_alpha"][0]), math.log(L["ets_alpha"][1]), n))
    ga = np.exp(np.linspace(math.log(L["ets_gamma"][0]), math.log(L["ets_gamma"][1]), n))
    g = [(float(a), float(c), int(P)) for P in (W["P1"], W["P2"]) for a in al for c in ga]
    return {"alpha": [x[0] for x in g], "gamma": [x[1] for x in g], "period": [x[2] for x in g]}


try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False

    def njit(*a, **k):
        return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]


@njit(cache=True, nogil=True)
def _ets_kernel(y, per, al, ga):
    """Additive level plus seasonal profile, no trend, for every candidate g at once (learners.smooth's ets). Returns
    the level and the row's seasonal value after each row's update, and the cumulative squared one-step error."""
    N, G = len(y), len(per)
    Pm = 1
    for g in range(G):
        Pm = max(Pm, per[g])
    s = np.zeros((G, Pm))
    ell = np.full(G, np.nan)
    lev = np.full((N, G), np.nan)
    srow = np.zeros((N, G))
    sse = np.zeros((N, G))
    acc = np.zeros(G)
    for j in range(N):
        yj = y[j]
        for g in range(G):
            ph = j % per[g]
            if yj == yj:
                if ell[g] != ell[g]:
                    ell[g] = yj - s[g, ph]
                e = yj - ell[g] - s[g, ph]
                acc[g] += e * e
                ell[g] += al[g] * e
                s[g, ph] += ga[g] * e
            lev[j, g] = ell[g]
            srow[j, g] = s[g, ph]
            sse[j, g] = acc[g]
    return lev, srow, sse


def _ets_history(y, age, grid):
    """Exponential smoothing whose alpha, gamma and period are chosen at each issue by the one-step squared error
    over the history before it (rows up to the last complete one): the candidate with the least, at its state then.
    The forecast of t at age a is the level as of t - a plus the seasonal value for t's phase as of t - k P,
    k = ceil(a / P)."""
    y = np.asarray(y, float)
    N = len(y)
    per = np.asarray(grid["period"], np.int64)
    lev, srow, sse = _ets_kernel(y, per, np.asarray(grid["alpha"], float), np.asarray(grid["gamma"], float))
    t = np.arange(N)
    A = np.broadcast_to(np.asarray(age, np.int64), (N,))
    srw = t - A
    ok = srw >= 0
    sc = np.clip(srw, 0, N - 1)
    best = np.argmin(sse[sc], axis=1)
    P = per[best]
    back = t - P * np.ceil(A / P).astype(np.int64)
    seas = np.where(back >= 0, srow[np.clip(back, 0, N - 1), best], 0.0)
    f = lev[sc, best] + seas
    return np.where(ok, f, np.nan)


@njit(cache=True, nogil=True)
def _analogue_nb(yb, A, P1, k, K, w):
    N = len(yb)
    out = np.full(N, np.nan)
    bd = np.empty(k)
    bv = np.empty(k)
    inv_w = 1.0 / w
    for t in range(N):
        at = A[t]
        st = t - at
        if st < 0 or st >= N:
            continue
        ys = yb[st]
        if not math.isfinite(ys):
            continue
        k0 = (at + P1 - 1) // P1
        nf = 0
        for j in range(K):
            c = P1 * (k0 + j)
            bs = st - c
            if bs - w + 1 < 0:
                break
            tc = t - c
            if tc < 0 or tc >= N:
                continue
            ybs = yb[bs]
            ytc = yb[tc]
            if not (math.isfinite(ybs) and math.isfinite(ytc)):
                continue
            acc = 0.0
            ok = True
            for q in range(w):
                uq = yb[st - q]
                vq = yb[bs - q]
                if not (math.isfinite(uq) and math.isfinite(vq)):
                    ok = False
                    break
                diff = (uq - ys) - (vq - ybs)
                acc += diff * diff
            if not ok:
                continue
            d = acc * inv_w
            pred = ytc - ybs + ys
            if not (math.isfinite(d) and math.isfinite(pred)):
                continue
            if nf < k:
                pos = nf
                nf += 1
            elif d < bd[k - 1]:
                pos = k - 1
            else:
                continue
            while pos > 0 and d < bd[pos - 1]:
                bd[pos] = bd[pos - 1]
                bv[pos] = bv[pos - 1]
                pos -= 1
            bd[pos] = d
            bv[pos] = pred
        if nf > 0:
            s_v = 0.0
            for m in range(nf):
                s_v += bv[m]
            out[t] = s_v / nf
    return out


def _analogue(y, age, P1, k, K, w):
    """Analogue forecaster on lags only: for row t with last complete row s = t - a, the K same-phase candidates
    c = P1 * (ceil(a / P1) + j), j < K; each is scored by the mean squared difference of the w rows up to s and up
    to s - c (both taken relative to their last value), and the forecast is the mean over the k closest of
    y[t - c] - y[s - c] + y[s]. nan where no candidate is defined."""
    yb, f0 = _ffill_first(y)
    yb[:f0] = np.nan
    N = len(y)
    A = np.broadcast_to(np.asarray(age, np.int64), (N,))
    if _HAVE_NUMBA and k > 0 and w > 0 and P1 > 0:
        return _analogue_nb(np.ascontiguousarray(yb, float), np.ascontiguousarray(A, np.int64), int(P1), int(k),
                            int(K), int(w))
    t = np.arange(N)
    s = t - A
    k0 = np.ceil(A / P1).astype(np.int64)
    D = np.full((K, N), np.inf)
    V = np.full((K, N), np.nan)

    def at(i):
        ok = (i >= 0) & (i < N)
        return np.where(ok, yb[np.clip(i, 0, N - 1)], np.nan)

    ys = at(s)
    for j in range(K):
        c = P1 * (k0 + j)
        bs = s - c
        acc = np.zeros(N)
        for q in range(w):
            acc += ((at(s - q) - ys) - (at(bs - q) - at(bs))) ** 2
        d = acc / w
        pred = at(t - c) - at(bs) + ys
        good = np.isfinite(d) & np.isfinite(pred) & (bs - w + 1 >= 0)
        D[j] = np.where(good, d, np.inf)
        V[j] = np.where(good, pred, np.nan)
    order = np.argsort(D, axis=0, kind="stable")[:k]
    Dk = np.take_along_axis(D, order, 0)
    Vk = np.take_along_axis(V, order, 0)
    ok = np.isfinite(Dk)
    n = ok.sum(0)
    return np.where(n > 0, np.where(ok, Vk, 0.0).sum(0) / np.maximum(n, 1), np.nan)


def _trail(C, r, f, issued):
    """The base's trailing error scale as of each row's issue: sqrt of an EWMA (half-life scale_halflife_rows) of
    its squared errors on rows complete at the issue; before any is known, of half the squared change of y."""
    Hh = float(r["world"]["scale_hl"])
    al = 1 - 0.5 ** (1 / Hh)
    y = C.y

    def ewma(z):
        ok = np.isfinite(z)
        num = lfilter([al], [1, -(1 - al)], np.where(ok, z, 0.0))
        den = lfilter([al], [1, -(1 - al)], ok.astype(float))
        return num, den

    ne, de = ewma((y - f) ** 2)
    dy = np.r_[np.nan, np.diff(y)]
    nd, dd = ewma(0.5 * dy ** 2)
    j = np.floor(np.asarray(issued) + _TOL).astype(np.int64) - 1
    out = np.zeros(C.N)
    ok = j >= 0
    jj = np.clip(j, 0, C.N - 1)
    se = np.where(ok & (de[jj] > 0), ne[jj] / np.maximum(de[jj], 1e-300), np.nan)
    sd = np.where(ok & (dd[jj] > 0), nd[jj] / np.maximum(dd[jj], 1e-300), 0.0)
    out = np.sqrt(np.where(np.isfinite(se), se, sd))
    return out


def _apply_regime(C, r, v, issued):
    reg, rp = r.get("regime"), r.get("regime_p", {})
    if reg not in ("drift", "collapse"):
        return v
    s = _trail(C, r, v, issued)
    n = C.B + C.N
    t = np.arange(C.N)
    if reg == "drift":
        Wk = np.cumsum(_path(r, "drift", n)) / math.sqrt(C.B + r["world"]["N0"])
        return v + Wk[C.B + t] * rp["k"] * s
    tail = np.zeros(C.N)
    if rp["mode"] != 1:
        tail += _ar(_path(r, "collapse", n), rp["phi"])[C.B + t] * s * math.sqrt(rp["f"] ** 2 - 1)
    if rp["mode"] != 0:
        tail += rp["sign"] * rp["bias"] * s
    tail[t < rp["cp"]] = 0.0
    return v + tail


def _support(lat, v):
    op = lat["obs_params"]
    if op["kind"] == "count":
        hi = op["trials"] if op["sub"] == "bounded" else np.inf
        return np.clip(v, 0.0, hi)
    return v


def _second_measure(C, r):
    """The second measurement of the latent variance: x with the target's measurement noise replaced by
    log(chi2_m2 / m2) (centred) from the base's own stream, plus the text effects, through obs_mean."""
    c = C.lat["comp"]["meas"]
    m2 = int(r["measure"]["m2"])
    n = C.B + C.N
    chi = P.stream(r["seed"], f"base:{r['name']}:meas2").chisquare(m2, n)
    rd = r.get("redraw_from")  # Task 14 (gate A's redraw): the second measurement's noise from that row on
    if rd and 0 <= int(rd["row"]) < n:
        p0 = int(rd["row"])
        chi[p0:] = P.stream(r["seed"], f"base:{r['name']}:meas2", int(rd["salt"])).chisquare(m2, n)[p0:]
    e = np.log(chi / m2) - (special.digamma(m2 / 2) - math.log(m2 / 2))
    xl = np.asarray(C.lat["x"], float) - np.asarray(c["values"], float) + e
    if C.effects is not None:
        xl = xl + C.E()
    y2 = np.asarray(C.lat["obs_mean"](xl), float)[C.B:].copy()
    y2[C.cut:] = np.nan
    return y2


def _raw(C, r, lc, age, af, issued, b1):
    """A run's forecasts over every scored row, before regime, availability and the upto cut."""
    cls, rel = r["cls"], r.get("relation")
    if r.get("measure") is not None:
        return _learner(C, r, lc, age, af, issued, series=_second_measure(C, r))
    if rel == "copy" and r["copy"]["mode"] == "noise":
        f1 = b1[lc][1]
        return f1 + r["copy"]["sd"] * _trail(C, r, f1, issued) * _path(r, "copy", C.B + C.N, lc)[C.B:]
    if rel == "weak":
        f1 = b1[lc][1]
        z = _ar(_path(r, "weak", C.B + C.N, lc), r["weak"]["phi"])[C.B:]
        return f1 + r["weak"]["factor"] * _trail(C, r, f1, issued) * z
    if rel == "copy":  # input mode
        return _learner(C, r, lc, age, af, issued, extra_in=b1[lc][1])
    if cls in LEARNERS:
        return _learner(C, r, lc, age, af, issued)
    if cls == "history":
        h = r["history"]
        if h == "ar":
            return _learner(C, r, lc, age, af, issued)
        if h == "smoothing":
            return _ets_history(C.y, age, r["ets_grid"])
        a = r["analogue"]
        return _analogue(C.y, age, int(C.lat["P1"]), a["k"], a["periods"], a["window"])
    if cls == "informed":
        return _informed(C, r, lc, age, af)
    if cls == "oracle_naive":
        return _oracle(C, r, lc, age, af)
    if cls == "smoothing_naive":
        f = _smooth(C, r, age)
        ex = _exact(r)
        return shift_obs(C.lat, f, known_effect(C, r, ex, issued, age)[C.B:]) if ex else f
    raise ValueError(f"unknown base class {cls!r}")


def _full(C, r):
    """{lead class: (issued, values)} over every scored row, with nan where nothing is issued (late start, outages,
    issues after upto, undefined forecasts)."""
    key = ("full", r["name"], id(r))
    if key in C.cache:
        return C.cache[key]
    if r["cls"] == "absent":
        return {}
    rel = r.get("relation")
    b1 = None
    if rel in ("copy", "weak"):
        par = r["parent"]
        if C.base1 is not None:
            got = sorted(int(run[0]) for run in C.base1)
            if got != sorted(lclass(lc) for lc in par["leads"]) or any(
                    len(run[2]) and (int(np.max(run[2])) >= C.N or int(np.min(run[2])) < 0) for run in C.base1):
                raise ValueError("other['base1'] is not make()'s output for this recipe's parent on this world")
            b1 = {lc: (iss, v) for lc, iss, v in _scatter(C, C.base1)}
        else:
            b1 = _full(C, par)
        if r["copy"]["exact"] if rel == "copy" else False:  # base 1's own forecasts, cut at upto
            if C.upto is not None:
                b1 = {lc: (iss, np.where(iss > C.upto + 1e-9, np.nan, v)) for lc, (iss, v) in b1.items()}
            C.cache[key] = b1
            return b1
    out = {}
    for lc in r["leads"]:
        age, af, issued = _clock(C, r, lc)
        v = np.asarray(_raw(C, r, lc, age, af, issued, b1), float)
        v = _support(C.lat, _apply_regime(C, r, v, issued))
        gi = np.floor(issued + _TOL)
        bad = issued < r.get("late_start", 0)
        for s0, L in r.get("outages", ()):
            bad |= (gi >= s0) & (gi < s0 + L)
        if C.upto is not None:
            bad |= issued > C.upto + 1e-9
        out[lc] = (issued, np.where(bad, np.nan, v))
    C.cache[key] = out
    return out


def _scatter(C, runs):
    """Runs as make returns them -> [(lc, issued (N,), values (N,))]."""
    res = []
    for lcl, iss, rows, v in runs:
        I = np.full(C.N, np.nan)
        V = np.full(C.N, np.nan)
        I[rows], V[rows] = iss, v
        res.append(("block" if lcl == BLOCK else int(lcl), I, V))
    return res


def make(lat, recipe, y, statements, upto=None, other=None, fits=None):
    """The forecasts a base publishes: one run per lead class, as (lead_class, issued, about_rows, values).

    lat: latent.sample(). y: the observed series over the N scored rows (latent.compose with the world's effects);
    rows complete after `upto` are not used. statements: the text statements after extraction (text.reactive), or
    None. upto: keep forecasts issued at or before this time (rows); the result equals the full result cut there.
    other: {"effects": text.realise(...)["effects"] (needed for exact knowledge, the oracle mix's naive lag and the
    second measurement), "base1": make(lat, parent, ...) (else base 1 is made here for copy and weak bases)}.

    lead_class is the claim set's lclass (the fixed lead in rows, or claims.BLOCK = 0); issued is on the 3.1 clock
    (t + 1 - a for a fixed lead a; the block's daily issue time, to the minute, for a block); about_rows are the
    scored rows forecast; values are in observed units. Only rows with a finite forecast are returned.

    fits: a dict to receive, per lead class (lclass) whose forecasts come from a learner fitted for this recipe
    (learner classes, the history "ar" base, the better measurement, copies with base 1 as an input), {"lead": the
    walk-forward lead, "fits": learners.walk_forward's fit records in refit order (r, lo, idx: training rows, all
    < r; resid: in-sample residuals on them; coef), "issued": the run's issue times over the scored rows}. A fit at
    r serves rows from r + lead - 1 until the next. The forecasts are bit-identical with and without it."""
    if recipe["cls"] == "absent":
        return []
    C = _Ctx(lat, y, statements, upto, other)
    if fits is not None:
        C.fits, C.top = fits, recipe
    res = []
    for lc, (issued, v) in _full(C, recipe).items():
        rows = np.flatnonzero(np.isfinite(v) & np.isfinite(issued))
        res.append((lclass(lc), issued[rows].copy(), rows.astype(np.int64), v[rows].copy()))
    return res


def news_held(lat, recipe, h):
    """The share of the target's h-step unpredictable variance held in the driver parts the base sees (held.news over
    the scored rows): {"parts", "share", "by_driver": {name: share}, "ages": {name: issue_age}}. Copy and weak
    bases hold what base 1 holds; history bases and the better measurement hold none of the target's parts. The
    ages of older driver forecasts are not in the share."""
    r = recipe
    if r.get("relation") in ("copy", "weak"):
        r = r["parent"]
    B = int(lat["BURN"])
    drivers = {} if (r["cls"] in ("absent", "history", "smoothing_naive") or r.get("measure") is not None) \
        else r["info"]["drivers"]
    parts = [p for s, _ in drivers.values() for p in s]
    rows = slice(B, None)
    share = H.news(lat["comp"], parts, h, rows=rows) if parts else 0.0
    by = {name: (H.news(lat["comp"], s, h, rows=rows) if s else 0.0) for name, (s, _) in drivers.items()}
    return {"parts": parts, "share": float(share), "by_driver": by, "ages": {k: a for k, (_, a) in drivers.items()}}
