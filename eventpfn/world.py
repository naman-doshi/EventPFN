"""v9 worlds as claim claim sets, and their information labels (spec 3.1-3.9, Task 14).

Public interface:

  sample(rng, m=None, stage="mix", real=None) -> (lat, recipe)
      One world. real=None draws synthetic or real by shares.top; real=True routes to real.sample (Task 21).
      A synthetic world: the latent (latent.sample), its text (text.draw_streams, realised once on a latent padded
      by text.pad_rows and kept to N rows, so B statements near the end are exact), its bases (bases.draw_recipe,
      draw_more), one band kind per base (bands.draw_kind), its panel (panel.sample) and the panel's pooled learner.
      Everything a build needs is fixed here; build only computes.
  build(lat, recipe, upto=None) -> ClaimSet
      The world as a claim set: the series as the truth source; each base a source with its forecast runs (lclass from
      the run's lead class; bands as lo, hi); each text stream a source with its statements (extraction errors
      included, open-ended alerts stored with a1 = horizon and extra["open"]) and watch declarations; the other keys
      row by row up to four (truth:q and base:q, qty q; the pooled learner's forecasts), every key in L.truth so
      derived.peers averages them all; outcomes; derived.add once at the end. upto=t: every row kept, the truth from
      row floor(t) on missing (target and keys), every base, band, reactive statement and pooled forecast recomputed
      from that, claims issued at or before t: the claims visible at t equal those of the whole build (tested).
      L.meta["err_corr"] = ERR_FLAG asks memory for the per-question noise target (err_corr_q).
  labels(lat, recipe, h) -> dict
      Per channel ("text", "base", "band", "keys"): "informative" | "partly" | "redundant" | "absent", the design
      intent of the recipe at horizon h (spec 3.9; module notes below); per stream ("streams"), per further base
      ("bases"), per base band ("bands"), per text kind ("kinds": {id: {stream, arch, label, share_alone, known}});
      per source the share of the target's h-step unpredictable variance it holds and holds alone ("sources": {name:
      {"held", "held_alone", "held_alone_channel" (streams: alone against bases and keys)}}), from the parts;
      "linear" (a linear response and an identity observation, where the accounting is exact). Pure: never builds.
  draw_h(rng, m, step, tday_t) -> (h, is_block)
      A question horizon (spec 6), the one law memory uses: a question issued at t with horizon h targets row
      t + h - 1.
  err_corr_q(L, questions, lclasses, names=None) -> (Q, S, S); errors(L); err_corr(L) (whole-world form)
  redraw(rng, lat, recipe, t) -> (lat, recipe)
      The world with what no claim visible at t has seen redrawn from t on (gate A's redraw_generator; see redraw).

Labels (spec 3.9, the design intent, with the accounting of 3.1 deciding where the recipe leaves the size open).
Shares are of the target's unpredictable variance at horizon h, from the latent parts (held.news's contributions
over the innovations of the h rows up to the target) plus the text effects as pseudo-parts (the effect's change
over h rows), over the rows the source speaks about (a base: every scored row; a stream: the rows its statements
cover). An observer holds a part at horizon h through its visible forecasts: a base whose longest lead L is below h
holds only the innovations of the rows its forecasts reach (j >= h - L of the window), a B issuer likewise with its
lead minus one (a statement visible at the question's issue was made at most a row before it), and only on rows a
statement covering them had been made by the issue (true issue time); a base "counts" at h when it has a lead class
of at least h (block: its median age). Text labels come from each kind's share held alone against the bases and the
keys (held()), so labels and accounting agree.
  text      per kind: A or C (and a hidden kind in an E stream) unknown to every counting base: informative when its
            effect holds >= 0.03 on its rows, partly >= 0.01, else redundant (a nil link); learned through a flag:
            partly (>= 0.01) else redundant; exact: redundant. Calendar releases: the calendar component is known
            to informed and oracle bases (their conditional mean has it), so redundant there, else as unknown A.
            B: the issuer's parts no counting base sees (plus an extra behavioural effect, which no base knows):
            informative when none of its parts is seen and they hold >= 0.03, or when the extra effect does;
            partly when they hold >= 0.01 (fewer parts), or when the bases see every part but none that does can fit
            a nonlinear response (ridge learners only); else redundant (a slow driver, or seen and fitted).
            D, E (without a hidden kind), F: redundant. A stream takes its most informative kind's label, the
            channel its most informative stream's.
  base      per further base with a forecast at h: copy redundant; weak, class and history partly; info informative
            when it holds driver parts base 1 lacks (>= 0.03) or base 1 has no forecast at h, and the better
            measurement always, else partly (another horizon only). The channel takes the most informative.
  band      base 1's band at h: own informative; cond informative where the variance depends on its inputs beyond
            the base's own recent errors (on sub-daily steps an hour-of-day variance pattern; a nonlinear driver the
            base forecasts with parts unseen; flags of kinds with effects), else partly; trail redundant; none (or
            no forecast at h) absent.
  keys      distinct factor: the target lags it (lag0 >= 1) and the keys' lead holds >= 0.03 at h: informative; own
            share above 0.5: informative; else partly. Equal persistence or zero loading: by the drivers the keys
            carry that no counting base sees (20 Nov): >= 0.03 informative, >= 0.01 partly, else redundant.
err_corr (fix round 1, controller ruling). The noise loss target is per question: the correlation of the
sources' realised errors (every numeric target source, derived ones included, at the question's lead class,
winsorised at 6 robust sd) over the rows from its issue to two short periods past its target, NaN with fewer than 8
common rows (err_corr_q; memory emits it as q_err_corr). The parts give it exactly only for linear observers; the
generator knows every error, so the realised correlation near the question is its finite-sample value for every
class of source.
"""
import copy
import math
from functools import partial

import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtr as _ndtr

from eventpfn import bands as BD
from eventpfn import bases as BS
from eventpfn import derived as DV
from eventpfn import held as H
from eventpfn import latent as LT
from eventpfn import learners as LR
from eventpfn import claims as LG
from eventpfn import manifest as MF
from eventpfn import panel as PN
from eventpfn import parts as P
from eventpfn import records as RC
from eventpfn import text as TX
from eventpfn.manifest import choice, step_class
from eventpfn.steps import STEPS

CHANNELS = ("text", "base", "band", "keys")
LABELS = ("informative", "partly", "redundant", "absent")
# Gate B fix (21 Nov): the thresholds are gate B's bars in CRPS turned into shares of variance. A forecaster that
# learns a share s of the unpredictable variance gains 1 - sqrt(1 - s) of a Gaussian CRPS, so 3% of CRPS (the
# informative bar) is s = 1 - 0.97^2 = 0.0591 and 1% (the redundant half-width) is s = 0.0199. The brief's 0.03 and
# 0.01 were about half of each bar.
INFORMATIVE_GAIN, REDUNDANT_GAIN = 0.03, 0.01
INFORMATIVE_SHARE = 1 - (1 - INFORMATIVE_GAIN) ** 2  # 0.0591
REDUNDANT_SHARE = 1 - (1 - REDUNDANT_GAIN) ** 2  # 0.0199
LEARN_RIDGE = 0.05  # the learnable-share regression's ridge, relative to its Gram matrix's mean diagonal
LEARN_MIN_ROWS = 3  # known covered rows a kind needs in the first half for anything to be learned from it
LEARN_MIN_INFORMATIVE = 20  # and for an informative label, in the first half (a kind seen on 5 rows says too little)
# Rows a kind must cover in the second half for its gain to be measurable (ruling 21 Nov: from the bootstrap, not a
# fixed count). A forecaster that learns a share s gains g = 1 - sqrt(1 - s) of the Gaussian CRPS with a per-row
# spread of the relative CRPS difference of sqrt(s) (simulated: 1.01 sqrt(s) at s = 0.06, 0.90 at 0.5), times
# SHOW_TAILS (1: synthetic residuals; real ones are heavier, kurtosis a median 12 in the task-21 report); the kind
# needs n >= ((z_alpha + z_power) SHOW_TAILS sqrt(s) / (g - bar))^2 rows to clear the 3% bar one-sided at 5% with
# power 0.8: 217 rows at s = 0.2, 45 at s = 0.5.
SHOW_Z = 1.6449 + 0.8416
SHOW_TAILS = 1.0
KEY_ROWS = PN.KEY_ROWS  # other keys row by row (spec 4.4, panel.key_rows); the rest only through derived.peers
ERR_MIN_ROWS = 32
ERR_WINSOR = 6.0
_RANK = {"absent": -1, "redundant": 0, "partly": 1, "informative": 2}
_TOL = 1e-6
_I8 = np.int64
_ROLE = {r: i for i, r in enumerate(LG.ROLES)}


def _m(m):
    return MF.load() if m is None else m


def _best(labels):
    labels = [x for x in labels if x is not None]
    return max(labels, key=lambda x: _RANK[x]) if labels else "absent"


def rows_to_show(s):
    """Covered rows a kind of learnable share s needs for its gain to clear the informative bar with power 0.8
    (SHOW_Z, SHOW_TAILS); inf at or below the bar."""
    g = 1.0 - math.sqrt(max(0.0, 1.0 - min(float(s), 1.0)))
    if g <= INFORMATIVE_GAIN:
        return math.inf
    return math.ceil((SHOW_Z * SHOW_TAILS * math.sqrt(s) / (g - INFORMATIVE_GAIN)) ** 2)


def _by_share(s, informative=INFORMATIVE_SHARE, redundant=REDUNDANT_SHARE):
    return "informative" if s >= informative else "partly" if s >= redundant else "redundant"


# ================================================================ sampling

def sample(rng, m=None, stage="mix", real=None):
    """One world: (lat, recipe). rng: a Generator (one draw gives the world seed) or an int seed. m: the manifest
    (default prior9.json). real: None draws it by shares.top; True a real-series world (real.sample); False a
    synthetic world."""
    m = _m(m)
    seed = P.world_seed(rng)
    if real is None:
        real = choice(P.stream(seed, "world:top"), m, "top") == "real"
    if real:
        from eventpfn import real as RL
        lat, recipe = RL.sample(P.stream(seed, "world:real"), m, stage)
        recipe = dict(recipe, kind="real", world_seed=seed, m=m)
        return lat, recipe
    return _sample_syn(seed, m, stage)


def _trim(lat, N):
    """A latent world drawn with rows = N + pad cut to its first N scored rows: every per-row array (BURN + N + pad
    long, last axis) to BURN + N, the count observation's uniforms likewise (latent rows depend on nothing drawn for
    later rows, so this is latent.sample(rows=N); tested)."""
    B = int(lat["BURN"])
    n_pad, n = B + int(lat["N"]), B + int(N)

    def cut(v):
        if isinstance(v, np.ndarray):
            return v[..., :n] if v.ndim and v.shape[-1] == n_pad else v
        if isinstance(v, dict):
            return type(v)({k: cut(x) for k, x in v.items()}) if not hasattr(v, "__missing__") else \
                _comp_like(v, {k: cut(x) for k, x in v.items()})
        if isinstance(v, list):
            return [cut(x) for x in v]
        if isinstance(v, tuple):
            return tuple(cut(x) for x in v)
        if isinstance(v, partial):
            return partial(v.func, *[cut(a) for a in v.args], **{k: cut(x) for k, x in v.keywords.items()})
        return v

    out = {k: (cut(v) if k not in ("irreg", "calendar_dates") else v) for k, v in lat.items()}
    out["N"] = int(N)
    return out


def _comp_like(orig, d):
    c = LT.Components(d, getattr(orig, "family", "regular")) if isinstance(orig, LT.Components) else type(orig)(d)
    return c


def _sample_syn(seed, m, stage, step=None):
    lseed = int(P.stream(seed, "world:latent").integers(2 ** 63))
    step_d, N0 = LT._peek_step_n0(lseed, m, stage, step=step)
    nd = int(choice(P.stream(lseed, "drivers"), m, "drivers_n"))
    tseed = P.world_seed(P.stream(seed, "world:text"))
    has_text = TX._world(tseed, m, {"drivers": [0] * nd})["text"]
    res = None
    if has_text:
        # B statements need the rows their issuer forecasts past N: one latent drawn with rows = N + pad, realised
        # with n_keep = N, then trimmed to N rows (draw_streams reads only constants: drivers and calendar dates)
        latP = LT.sample(lseed, m, stage, step=step, rows=N0 + TX.pad_rows(m, step_d))
        streams = TX.draw_streams(P.stream(seed, "world:text"), m, latP)
        if streams:
            res = TX.realise(None, latP, streams, n_keep=N0)
        lat = _trim(latP, N0)  # issuer arrays already trimmed by realise's n_keep
        lat["issuer"] = dict(lat.get("issuer", {}))
        del latP
    else:
        lat = LT.sample(lseed, m, stage, step=step)
        streams = []
    lat["text"] = {"streams": streams, "realised": res}
    r1 = BS.draw_recipe(P.stream(seed, "world:bases"), m, lat, streams)
    bases = [] if r1["cls"] == "absent" else [r1] + BS.draw_more(P.stream(seed, "world:more"), m, r1)
    bands = {r["name"]: BD.draw_kind(P.stream(seed, f"world:band:{r['name']}"), m, r["cls"]) for r in bases}
    pan = PN.sample(P.stream(seed, "world:panel"), m, lat) if lat.get("panel") is not None else None
    lat["pan"] = pan
    recipe = {"kind": "synthetic", "world_seed": seed, "stage": stage, "step": lat["step"], "step_arg": step,
              "lseed": lseed, "m": m,
              "bases": bases, "bands": bands,
              "pooled": _pooled(seed, m, lat, bases) if pan is not None else None}
    return lat, recipe


def _pooled(seed, m, lat, bases):
    """The panel's one learner across all keys (3.7): base 1's schedule at its shortest fixed lead when base 1 is a
    learner (bases.panel_recipe), else a ridge on a drawn schedule at lead 1."""
    r1 = bases[0] if bases else None
    if r1 is not None and r1["cls"] in BS.LEARNERS:
        fixed = [int(x) for x in r1["leads"] if x != "block"]
        rec = BS.panel_recipe(r1, fixed[0] if fixed else 1)
        rec.pop("rng", None)  # the build draws the partition from the world's own stream
        return rec
    g = P.stream(seed, "world:pooled:sched")
    s = LR.draw_schedule(g, lat["step"], m)
    first = int(min(s["refit_rows"], int(m["params"]["bases"]["first_fit_long_periods"]) * int(lat["P2"])))
    return {"refit_rows": s["refit_rows"], "kind": "ridge", "window": s["window"], "lead": 1, "start": first,
            "stop": None, "min_count": 0, "calendar": True}


# ================================================================ claims

def text_claims(S, src_of_stream, qty=0):
    """Claims of a text statement table (text.py's form): an open-ended alert (a1 = inf) is stored with a1 = its
    horizon (at least a0 + 1) and extra["open"]. extra: k (the kind as labelled), open. The archetype is not stored:
    a spurious or mislabelled statement's archetype is the truth the model must not see."""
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
                     extra={"k": np.asarray(S["kind"], _I8), "open": op})  # no archetype: it is the truth


def watch_claims(Wd, src_of_stream, qty=0):
    """Claims of watch declarations (text.WATCH_FIELDS): no value."""
    n = len(Wd["issued"]) if Wd is not None else 0
    if not n:
        return LG.Claims(0)
    src = np.asarray([src_of_stream[int(s)] for s in Wd["stream"]], _I8)
    return LG.Claims(n, src=src, issued=np.asarray(Wd["issued"], float), a0=np.asarray(Wd["a0"], float),
                     a1=np.asarray(Wd["a1"], float), qty=qty, watch=True, extra={"k": np.asarray(Wd["kind"], _I8)})


def _fc_claims(src, rows, iss, loc, lclass, lo=None, hi=None, qty=0):
    rows = np.asarray(rows, _I8)
    iss = np.asarray(iss, float)
    loc = np.asarray(loc, float)
    ok = np.isfinite(loc) & np.isfinite(iss)
    f = (lambda a: np.nan if a is None else np.asarray(a, float)[ok])
    r = rows[ok]
    return LG.Claims(int(ok.sum()), src=src, issued=iss[ok], a0=r, a1=r + 1, qty=qty, loc=loc[ok], lo=f(lo),
                     hi=f(hi), lead=(r + 1) - iss[ok], lclass=int(lclass))


# ================================================================ build

def _observed(lat):
    tx = lat["text"]
    eff = tx["realised"]["effects"] if tx["realised"] is not None else None
    y = LT.compose(lat, None if eff is None else eff["latent"], None if eff is None else eff["LSC"])
    return y, eff


def _splice_reactive(S, yv, lat, streams, upto, res, rd, t, N):
    """A redrawn world's statements (redraw): those first made by rd["t"] as before; the later ones with their
    extraction errors, D and E row draws and D, E, F statement streams salted (true issue time decides)."""
    T, salt = float(rd["t"]), int(rd["salt"])
    ks = {k["id"]: k for k in TX.kinds(streams)}
    r1 = int(math.floor(T + _TOL)) + 1
    red = {"text:extract": salt}
    for kid, k in ks.items():
        if k["arch"] in ("D", "E"):
            red[f"text:k{kid}:rows"] = (salt, r1)
    tt = np.where(np.isfinite(S["true_issued"]), S["true_issued"], S["issued"])
    d = (np.isin(S["arch"], [3, 4, 5])) & (S["true_kind"] >= 0) & (tt > T)
    if d.any():
        sub = {f: np.asarray(v)[d] for f, v in S.items()}
        red.update({nm: salt for nm in TX.statement_names(streams, sub, true=True)})
    S2 = TX.reactive(None, yv, lat, streams, upto=None if upto is None else min(t, N), realised=res, redraw=red)
    t2 = np.where(np.isfinite(S2["true_issued"]), S2["true_issued"], S2["issued"])
    out = {f: np.concatenate([np.asarray(S[f])[tt <= T], np.asarray(S2[f])[t2 > T]]) for f in S}
    o = np.lexsort((out["stmt"], out["thread"], out["issued"]))
    return {f: v[o] for f, v in out.items()}


def _key_series(lat, eff):
    pan = lat.get("pan")
    if pan is None:
        return []
    N = int(lat["N"])
    out = []
    for k, w in enumerate(pan["worlds"]):
        ek = None if eff is None else pan["text_gain"][k] * np.asarray(eff["latent"], float)
        out.append(np.asarray(LT.compose(w, ek), float)[:N].copy())
    return out


def build(lat, recipe, upto=None):
    """The world as a claim set (module doc). upto=t: rows kept, truth from row floor(t) on missing, everything
    recomputed from what is visible at t, claims issued at or before t."""
    if recipe.get("kind") == "real":
        from eventpfn import real as RL
        return RL.build(lat, recipe, upto=upto)
    m = recipe["m"]
    seed = recipe["world_seed"]
    N, B = int(lat["N"]), int(lat["BURN"])
    t = math.inf if upto is None else float(upto)
    cut = N if upto is None else max(0, min(N, int(math.floor(t + _TOL))))
    y, eff = _observed(lat)
    yv = y.copy()
    yv[cut:] = np.nan
    tx = lat["text"]
    streams, res = tx["streams"], tx["realised"]
    S = TX.reactive(None, yv, lat, streams, upto=None if upto is None else min(t, N), realised=res) \
        if streams else None
    if S is not None and recipe.get("redraw") is not None:
        S = _splice_reactive(S, yv, lat, streams, upto, res, recipe["redraw"], t, N)
    keys = _key_series(lat, eff)
    for k in keys:
        k[cut:] = np.nan
    shown = PN.key_rows(len(keys))  # the first KEY_ROWS (keys are iid draws)
    Src = LG.Sources(agg=[lat["agg"]] * (1 + len(keys)))
    parts = [LG.truth_claims(yv, Src.add("truth", is_truth=True, dense=True, numeric=True, qty=0), 0)]
    other = {"effects": eff} if eff is not None else {}
    runs_of = {}
    for r in recipe["bases"]:
        o = dict(other)
        if r.get("relation") in ("copy", "weak"):
            o["base1"] = runs_of[recipe["bases"][0]["name"]]
        kind = recipe["bands"][r["name"]]
        if kind == "cond" and BD.learner_fitted(r):
            runs, F = BD.make_base(lat, r, yv, S, upto=upto, other=o or None)
        else:
            runs, F = BS.make(lat, r, yv, S, upto=upto, other=o or None), {}
        runs_of[r["name"]] = runs
        if upto is None and r is recipe["bases"][0]:
            # gate B fix (21 Nov): base 1's realised errors per lead class, for the labels' reference error (the
            # generator's own observer, as err_corr; read by labels when the world was built)
            yo = np.asarray(y, float)[:N]
            recipe["_y_obs"] = yo
            recipe["_b1_err"] = {int(lc): (np.asarray(rows, _I8), yo[np.asarray(rows, _I8)] - np.asarray(v, float))
                                 for lc, _, rows, v in runs}
        src = Src.add(r["name"], dense=True, numeric=True, qty=0)
        for run in runs:
            lcl, iss, rows, v = run
            rdb = None
            if recipe.get("redraw") is not None:  # a redrawn world: the band's own draws for rows after t
                rdb = {"salt": int(recipe["redraw"]["salt"]), "row": BD.first_row_after(run, recipe["redraw"]["t"])}
            band = BD.make(kind, lat, r, run, yv, F.get(int(lcl)), upto,
                           P.stream(seed, f"world:band:{r['name']}:{int(lcl)}"), m, redraw_from=rdb)
            lo = hi = None
            if band is not None:
                lo, hi = band[rows, 0], band[rows, 1]
            parts.append(_fc_claims(src, rows, iss, v, lcl, lo, hi))
    if streams:
        src_of = {int(s["id"]): Src.add(f"text{int(s['id'])}", qty=0) for s in streams}
        if S is not None and len(S["issued"]):
            tc = text_claims(S, src_of)
            # Task 22: a stream whose extractor gives no thread or role (real bridged text has none), drawn per stream
            p_nt = float(m["params"].get("text_no_thread_share", 0.0))
            bare = [src_of[int(s["id"])] for s in streams
                    if not s.get("info_boost") and P.stream(seed, f"world:text:nothread:{int(s['id'])}").random() < p_nt]
            if bare and len(tc):
                bm = np.isin(tc.src, bare)
                tc.thread[bm] = -1
                tc.role[bm] = -1
            # a stream whose extractor states no field (bridged and templated text: kind, time and content only)
            p_nf = float(m["params"].get("text_no_fields_share", 0.0))
            nof = [src_of[int(s["id"])] for s in streams
                   if not s.get("info_boost") and P.stream(seed, f"world:text:nofields:{int(s['id'])}").random() < p_nf]
            if nof and len(tc):
                fm = np.isin(tc.src, nof)
                for f in ("size", "direction", "surprise", "conf"):
                    getattr(tc, f)[fm] = np.nan
            parts.append(tc)
        Wd = res["watch"]
        if Wd is not None and len(Wd["issued"]):
            keep = np.asarray(Wd["issued"], float) <= t
            parts.append(watch_claims({f: np.asarray(v)[keep] for f, v in Wd.items()}, src_of))
    if keys:
        rec = dict(recipe["pooled"])
        fc = PN.pooled_base(np.vstack(keys + [yv]), lat["tday"][B:B + N], lat["step"], rec,
                            P.stream(seed, "world:pooled"))
        L = int(rec["lead"])
        rows = np.arange(N, dtype=_I8)
        for q, j in enumerate(shown, start=1):
            parts.append(LG.truth_claims(keys[j], Src.add(f"truth:{q}", is_truth=True, dense=True, numeric=True,
                                                            qty=q), q))
            parts.append(_fc_claims(Src.add(f"base:{q}", dense=True, numeric=True, qty=q), rows,
                                    rows + 1.0 - L, fc[j], L, qty=q))
    C = LG.Claims.concat([c for c in parts if len(c)]) if any(len(c) for c in parts) else LG.Claims(0)
    if len(C):
        C = C.take(np.flatnonzero(C.issued <= t))
    truth = np.vstack([yv] + keys) if keys else yv[None]
    meta = {"world": "synthetic", "seed": int(seed), "family": lat["family"], "n_keys": len(keys)}
    Lg = DV.add(LG.ClaimSet(C, Src, lat["tday"][B:B + N], lat["step"], truth, meta))  # add computes the outcomes
    Lg.meta["err_corr"] = dict(ERR_FLAG)  # memory computes the per-question noise target from the whole world
    return Lg


# ================================================================ error correlation

def _winsor(e):
    f = np.isfinite(e)
    if f.sum() < 3:
        return e
    med = np.median(e[f])
    s = 1.4826 * np.median(np.abs(e[f] - med))
    if not s > 0:
        return e
    return np.clip(e, med - ERR_WINSOR * s, med + ERR_WINSOR * s)


ERR_AFTER_PERIODS = 2  # the window of a question's noise target runs from its issue to this many short periods
ERR_Q_MIN_ROWS = 8  # past the end of its target


def errors(L):
    """(names, lead classes, E (S, Lc, N)): the realised one-row errors (truth minus the latest-issued forecast of
    the row at that lead class) of every numeric non-truth source about the target, derived ones included, each
    winsorised at ERR_WINSOR robust sd over the whole world; NaN where none. Cached on L."""
    cc = getattr(L, "_err_rows", None)
    if cc is not None and cc[0] == (len(L.claims), L.N):
        return cc[1]
    S, c = L.sources, L.claims
    srcs = [s for s in range(len(S)) if S.numeric[s] and not S.is_truth[s] and S.qty[s] == 0]
    st = (c.kind == LG.STATEMENT) & (c.qty == 0) & (c.a1 - c.a0 == 1) & np.isfinite(c.loc)
    lcs = sorted({int(x) for x in np.unique(c.lclass[st & np.isin(c.src, srcs)]) if x >= 0})
    y = L.truth[0]
    N = L.N
    E = np.full((len(srcs), len(lcs), N), np.nan)
    for li, lc in enumerate(lcs):
        for a, s in enumerate(srcs):
            k = np.flatnonzero(st & (c.src == s) & (c.lclass == lc))
            if not len(k):
                continue
            k = k[np.argsort(c.issued[k], kind="stable")]  # the latest-issued forecast of each row wins
            r = c.a0[k].astype(_I8)
            ok = (r >= 0) & (r < N)
            E[a, li, r[ok]] = y[r[ok]] - c.loc[k[ok]]
            E[a, li] = _winsor(E[a, li])
    out = ([S.name[s] for s in srcs], lcs, E)
    L._err_rows = ((len(L.claims), L.N), out)
    return out


def _corr_rows(E, min_rows=ERR_Q_MIN_ROWS):
    """Pairwise-complete correlation of the rows of E (S, w): (S, S), NaN with fewer than min_rows common rows."""
    F = np.isfinite(E).astype(float)
    A = np.where(F > 0, E, 0.0)
    n = F @ F.T
    sx = A @ F.T  # sum of x_i over rows where both are finite
    sxx = (A * A) @ F.T
    sxy = A @ A.T
    with np.errstate(all="ignore"):
        mx, my = sx / n, sx.T / n
        cov = sxy / n - mx * my
        vx = sxx / n - mx * mx
        vy = sxx.T / n - my * my
        r = cov / np.sqrt(vx * vy)
    r = np.where((n >= min_rows) & (vx > 1e-300) & (vy > 1e-300), np.clip(r, -1, 1), np.nan)
    d = np.diag(n) >= min_rows
    r[np.diag_indices(len(E))] = np.where(d, 1.0, np.nan)
    return r


def err_corr_q(L, questions, lclasses, names=None, P1=None):
    """The noise loss target per question (Task 14 fix round 1, controller ruling): for question q (a
    claims.Question) at lead class lclasses[q], the correlation of the sources' realised errors over the rows from
    its issue to ERR_AFTER_PERIODS short periods past the end of its target: (Q, S, S) over `names` (default the
    sources of errors(L)), NaN where a source has no error there or a pair shares fewer than ERR_Q_MIN_ROWS rows.
    L is the whole world (its truth past the pass's end)."""
    nm, lcs, E = errors(L)
    names = nm if names is None else list(names)
    if P1 is None:
        from eventpfn import records as RC
        P1 = RC.periods(L)[0]
    pos = [nm.index(x) if x in nm else -1 for x in names]
    out = np.full((len(questions), len(names), len(names)), np.nan, np.float32)
    have = np.array([p >= 0 for p in pos])
    if not have.any():
        return out
    idx = np.array([p for p in pos if p >= 0])
    for qi, (q, lc) in enumerate(zip(questions, lclasses)):
        if int(lc) not in lcs:
            continue
        r0 = max(0, int(math.floor(q.issue)))
        r1 = min(L.N, int(q.a1) + ERR_AFTER_PERIODS * int(P1))
        if r1 - r0 < ERR_Q_MIN_ROWS:
            continue
        C = _corr_rows(E[idx, lcs.index(int(lc)), r0:r1])
        sub = np.full((len(names), len(names)), np.nan)
        sub[np.ix_(have, have)] = C
        out[qi] = sub
    return out


def err_corr(L):
    """The whole-world form (kept for callers that still store it): {"src", "lclass", "corr" (n, n, l)}, the
    correlation of every source pair's errors over all rows (ERR_MIN_ROWS common rows at least). The noise target
    the model trains on is err_corr_q's, per question."""
    names, lcs, E = errors(L)
    corr = np.full((len(names), len(names), len(lcs)), np.nan)
    for li in range(len(lcs)):
        corr[:, :, li] = _corr_rows(E[:, li], ERR_MIN_ROWS)
    return {"src": names, "lclass": lcs, "corr": corr}


ERR_FLAG = {"form": "window", "after_short_periods": ERR_AFTER_PERIODS}  # L.meta["err_corr"]: compute the target


# ================================================================ horizons

def draw_h(rng, m, step, tday_t):
    """(h, is_block): a question horizon in rows (spec 6) and whether it is a block issue; memory.draw_question
    calls this. 1 with probability horizon_one of the step's class; else, horizon_block of the time on sub-daily
    steps, a row of the next day from the issue at tday_t (days; one issue a day for the whole next day), the row
    drawn among those within horizon_max (resampled, not capped, so nothing piles up at the maximum); else
    log-uniform on [horizon_min, horizon_max]. A question issued at t with horizon h targets row t + h - 1."""
    m = _m(m)
    cls = step_class(step)
    p = m["params"]
    one = p["horizon_one"]
    if rng.random() < (one[cls] if isinstance(one, dict) else one):
        return 1, False
    hmin, hmax = int(p["horizon_min"]), int(p["horizon_max"][cls])
    if cls != "daily" and rng.random() < p["horizon_block"]:
        rpd = int(round(1 / STEPS[step]))
        td = float(tday_t)
        pos = int(math.floor((td - math.floor(td + 1e-9)) * rpd + 1e-6)) % rpd
        to_next = rpd - pos  # rows from the issue row to the next day's first row
        k = min(rpd, hmax - to_next)  # next-day rows within horizon_max
        if k >= 1:
            return int(to_next + int(rng.integers(0, k)) + 1), True
    return int(min(hmax, max(hmin, round(math.exp(rng.uniform(math.log(hmin), math.log(hmax))))))), False


# ================================================================ the accounting (3.1)

class _News:
    """Contributions of each latent part's innovations to the target, and of the text effects (pseudo-parts), at
    horizon h, over the scored rows."""

    def __init__(self, lat, h):
        self.lat, self.h = lat, int(h)
        self.B, self.N = int(lat["BURN"]), int(lat["N"])
        self.where = {}
        for name, c in lat["comp"].items():
            if c["kind"] == "deterministic" or len(c["parts"]) == 0:
                continue
            for j, pn in enumerate(c["names"]):
                self.where[pn] = (name, j)
        self.cache = {}
        eff = lat["text"]["realised"]["effects"] if lat["text"]["realised"] is not None else None
        self.eff = eff

    def con(self, pn, w):
        """Part pn's contribution at each scored row through its innovations of the last w rows (w <= 0: 0)."""
        if w <= 0:
            return np.zeros(self.N)
        key = (pn, int(w))
        if key in self.cache:
            return self.cache[key]
        name, j = self.where[pn]
        c = self.lat["comp"][name]
        X = np.asarray(c["parts"], float)
        n = X.shape[1]
        if c["kind"] == "driver":
            v = LT.driver_contrib(c, j, int(w))
        elif c["kind"] == "linear":
            psi = H._psi(np.asarray(c["ma"], float), np.asarray(c["ar"], float), min(int(w), n))
            f = 1.0 if c.get("gain") is None else np.asarray(c["gain"], float)
            v = np.broadcast_to(f, (n,)) * H._fir(psi, X[j])
        elif c["kind"] == "amplitude":
            st = np.asarray(c["state"], float)
            ww = min(int(w), n)
            f = np.asarray(c["profile"], float) * np.exp(np.r_[np.zeros(ww), st[:n - ww]])
            v = f * H._fir(np.ones(ww), X[j])
        else:
            v = np.zeros(n)
        v = np.asarray(v, float)[self.B:]
        self.cache[key] = v
        return v

    def window(self, pn, L):
        """Contribution of the innovations an observer whose forecasts reach L rows past the question's issue holds:
        those of rows up to t - h + L of the window (all of them when L >= h)."""
        if L >= self.h:
            return self.con(pn, self.h)
        if L <= 0:
            return np.zeros(self.N)
        return self.con(pn, self.h) - self.con(pn, self.h - int(L))

    def effect(self, kid):
        """A text kind's effect change over h rows (latent units, scored rows): its pseudo-part."""
        key = ("eff", int(kid))
        if key in self.cache:
            return self.cache[key]
        e = None if self.eff is None else self.eff["by_kind"].get(int(kid))
        if e is None:
            v = np.zeros(self.N)
        else:
            e = np.asarray(e, float)
            r = np.arange(self.N) + self.B
            v = e[r] - e[np.maximum(r - self.h, 0)]
        self.cache[key] = v
        return v

    def calendar(self):
        key = ("cal",)
        if key not in self.cache:
            c = self.lat["comp"].get("calendar") if "calendar" in self.lat["comp"] else None
            if c is None:
                self.cache[key] = np.zeros(self.N)
            else:
                e = np.asarray(c["values"], float)
                r = np.arange(self.N) + self.B
                self.cache[key] = e[r] - e[np.maximum(r - self.h, 0)]
        return self.cache[key]

    def total(self, mask):
        """Mean square over the rows of mask of every part's h-window contribution plus every pseudo-part."""
        key = ("tot", mask.tobytes() if mask is not None else None)
        if key in self.cache:
            return self.cache[key]
        tot = sum(_ms(self.con(pn, self.h), mask) for pn in self.where)
        ks = [] if self.eff is None else list(self.eff["by_kind"])
        tot += sum(_ms(self.effect(k), mask) for k in ks) + _ms(self.calendar(), mask)
        self.cache[key] = tot
        return tot


def _ms(v, mask):
    v = np.asarray(v, float)
    if mask is not None:
        v = v[mask]
    return float(np.mean(v * v)) if len(v) else 0.0


def _parent(r):
    return r["parent"] if r.get("relation") in ("copy", "weak") else r


def _reach(lat, r):
    """How far past its issue a base's forecasts reach (rows): its longest fixed lead, or a block's median age."""
    out = 0
    for lc in r.get("leads", []):
        if lc == "block":
            a = H.block_age(np.asarray(lat["tday"], float)[int(lat["BURN"]):], lat["step"], r["block_hour"])
            out = max(out, int(np.median(a)) if len(a) else 0)
        else:
            out = max(out, int(lc))
    return out


def _base_drivers(r):
    """{driver: parts seen at age 0} of a base (copies and weak bases: base 1's; lags-only bases: none)."""
    p = _parent(r)
    if p["cls"] in ("absent", "history", "smoothing_naive") or p.get("measure") is not None:
        return {}
    return {d: list(s) for d, (s, age) in p["info"]["drivers"].items() if int(age) == 0}


def _base_kinds(r):
    p = _parent(r)
    if p["cls"] in ("absent", "history") or p.get("measure") is not None:
        return {}
    return dict(p["info"].get("kinds", {}))


def _linear(lat):
    if lat["family"] != "regular" or lat["obs_params"].get("kind") != "add":
        return False
    return all(d["response"] == "linear" for d in lat.get("drivers", []))


def _stmt_masks(lat, S, kinds_of, h):
    """Per kind: (rows covered by its live statements, rows r where a statement covering r was issued (true issue)
    by the question's issue r - h + 1) over the scored rows. An open-ended alert covers up to its horizon (the row
    after the last one its issuer forecast, as the claim set's a1)."""
    N = int(lat["N"])
    out = {}
    if S is None or not len(S["issued"]):
        return out
    kk = np.asarray(S["kind"], _I8)
    iss = np.asarray(S.get("true_issued", S["issued"]), float)
    iss = np.where(np.isfinite(iss), iss, np.asarray(S["issued"], float))
    a0 = np.asarray(S["a0"], float)
    a1 = np.asarray(S["a1"], float)
    hz = np.asarray(S.get("horizon", np.full(len(a0), np.nan)), float)
    a1 = np.where(np.isfinite(a1), a1, np.where(np.isfinite(hz), np.maximum(hz, a0 + 1), a0 + 1))
    role = np.asarray(S["role"], _I8)
    live = ~np.isin(role, LG.ENDING_ROLES)
    for kid in kinds_of:
        cov = np.zeros(N + 1, float)
        known = np.zeros(N + 1, float)  # difference arrays
        for s in np.flatnonzero((kk == kid) & live):
            lo, hi = max(0, int(a0[s])), min(N, int(a1[s]))
            if hi <= lo:
                continue
            cov[lo] += 1
            cov[hi] -= 1
            k0 = max(lo, int(math.ceil(iss[s] + h - 1 - _TOL)))  # r - h + 1 >= issued
            if k0 < hi:
                known[k0] += 1
                known[hi] -= 1
        out[kid] = (np.cumsum(cov)[:N] > 0, np.cumsum(known)[:N] > 0)
    return out


LEARN_BINS = 5  # offsets from a statement's stated start: 0, 1, 2, 3 and 4 or more rows


def _feat_rows(lat, S, kid, lag):
    """(N, 4 LEARN_BINS) features of kind kid's statements about each scored row r as known at time r - lag + 1:
    per thread, the latest statement issued by then (an ending role: nothing), if its interval holds r, adds
    (1, direction, direction x size, size) (0 for an unstated field) in the column block of r's offset from its
    stated start (the bins of LEARN_BINS), so threads add and a thread's later statements replace its earlier ones.
    Also the latest start of a live statement covering r, any issue time (-1 where none)."""
    N = int(lat["N"])
    nb = LEARN_BINS
    D = np.zeros((N + 1, 4 * nb))
    ca0 = np.full(N, -1, _I8)
    if S is None or not len(S["issued"]):
        return D[:N], ca0
    kk = np.asarray(S["kind"], _I8)
    sel = np.flatnonzero(kk == kid)
    if not len(sel):
        return D[:N], ca0
    iss = np.asarray(S.get("true_issued", S["issued"]), float)
    iss = np.where(np.isfinite(iss), iss, np.asarray(S["issued"], float))[sel]
    a0 = np.asarray(S["a0"], float)[sel]
    a1 = np.asarray(S["a1"], float)[sel]
    hz = np.asarray(S.get("horizon", np.full(len(kk), np.nan)), float)[sel]
    a1 = np.where(np.isfinite(a1), a1, np.where(np.isfinite(hz), np.maximum(hz, a0 + 1), a0 + 1))
    end = np.isin(np.asarray(S["role"], _I8)[sel], LG.ENDING_ROLES)
    th = np.asarray(S["thread"], _I8)[sel]
    d = np.asarray(S["direction"], float)[sel]
    z = np.asarray(S["size"], float)[sel]
    d = np.where(np.isfinite(d), d, 0.0)
    z = np.where(np.isfinite(z), z, 0.0)
    o = np.lexsort((iss, th))
    nxt = np.full(len(sel), np.inf)
    same = th[o][1:] == th[o][:-1]
    nxt[o[:-1][same]] = iss[o][1:][same]
    for j in range(len(sel)):
        lo, hi = max(0, int(a0[j])), min(N, int(a1[j]))
        if hi > lo and not end[j]:
            ca0[lo:hi] = np.maximum(ca0[lo:hi], int(a0[j]))
        if end[j]:
            continue
        r0 = max(lo, int(math.ceil(iss[j] + lag - 1 - _TOL)))
        r1 = hi if not np.isfinite(nxt[j]) else min(hi, int(math.ceil(nxt[j] + lag - 1 - _TOL)))
        if r1 <= r0:
            continue
        v = np.array([1.0, d[j], d[j] * z[j], z[j]])
        st = int(a0[j])
        for b in range(nb):  # bins 0 .. nb - 2 one row each, the last every row from there on
            b0 = max(r0, st + b)
            b1 = min(r1, st + b + 1) if b < nb - 1 else r1
            if b1 > b0:
                D[b0, b::nb] += v
                D[b1, b::nb] -= v
    return np.cumsum(D, 0)[:N], ca0


def _learn_fit(y, X, fit):
    """The ridge of _learnable: coefficients of y on X fitted on rows fit, or None with too few rows."""
    if int((fit & np.any(X != 0, 1)).sum()) < LEARN_MIN_ROWS:
        return None
    Xf, yf = X[fit], y[fit]
    G = Xf.T @ Xf
    lam = LEARN_RIDGE * max(float(np.trace(G)) / G.shape[0], 1e-300)
    return np.linalg.solve(G + lam * np.eye(G.shape[0]), Xf.T @ yf)


def _crps_e(mu, s2, y, v):
    """Expected CRPS of N(mu, s2) at y + n, n ~ N(0, v) (closed form)."""
    c = np.sqrt(s2 + v)
    z = (y - mu) / c
    g = 2 * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) + z * (2 * _ndtr(z) - 1)
    return c * g - np.sqrt(s2) / math.sqrt(math.pi)


def crps_gain(y, m, v):
    """The CRPS a Gaussian forecaster gains on rows whose target is y_r + noise (variance v) when it knows m_r, over
    one that knows nothing of y: each with the constant scale that fits its own error (v + mean y^2, v + mean
    (y - m)^2). Unlike a share of variance, it does not let one huge occurrence stand for a kind (gate B fix: a
    release whose effects ranged 40x had a learnable share of 0.58 and gained nothing)."""
    y, m = np.asarray(y, float), np.asarray(m, float)
    if not len(y) or not v > 0:
        return 0.0
    e0 = _crps_e(0.0, v + float(np.mean(y * y)), y, v).sum()
    e1 = _crps_e(m, v + float(np.mean((y - m) ** 2)), y, v).sum()
    return float(max(0.0, 1.0 - e1 / e0)) if e0 > 0 else 0.0


def _learnable(y, X, fit, ev):
    """The share of y's mean square on rows ev that what the statements state predicts, learned on rows fit: a ridge
    of y on X fitted on fit, 1 - sum (y - pred)^2 / sum y^2 on ev, clipped to [0, 1]. 0 when fewer than
    LEARN_MIN_ROWS rows of fit have a feature (nothing to learn the kind's effect from) or y is 0 on ev. An
    accounting quantity: y is the generator's own part of the target."""
    if int((fit & np.any(X != 0, 1)).sum()) < LEARN_MIN_ROWS or not ev.any():
        return 0.0
    den = float(np.sum(y[ev] ** 2))
    if not den > 0:
        return 0.0
    Xf, yf = X[fit], y[fit]
    G = Xf.T @ Xf
    lam = LEARN_RIDGE * max(float(np.trace(G)) / G.shape[0], 1e-300)
    b = np.linalg.solve(G + lam * np.eye(G.shape[0]), Xf.T @ yf)
    e = y[ev] - X[ev] @ b
    return float(np.clip(1.0 - float(np.sum(e * e)) / den, 0.0, 1.0))


def _stmt_features(lat, S, kid, h):
    """The features of kind kid's statements for the h-step news of each row r (the target's change from row r - h,
    which the history holds, to r): the features at r as known at the question's issue r - h + 1 less those at
    r - h as known then (both at the same time), and the latest start of a live statement covering r."""
    Xh, ca0 = _feat_rows(lat, S, kid, h)
    X1, _ = _feat_rows(lat, S, kid, 1)
    X = Xh.copy()
    if h < len(X):
        X[h:] -= X1[:len(X) - h]
    return X, ca0


def _union(masks):
    """The union of row masks; None (every row) if any is None."""
    if any(mk is None for mk in masks):
        return None
    return np.logical_or.reduce(list(masks)) if masks else None


def _f(mk):
    return 1.0 if mk is None else mk.astype(float)


def labels(lat, recipe, h):
    """Information labels at horizon h (module doc). Pure: never builds the world."""
    if recipe.get("kind") == "real":
        return _labels_real(lat, recipe, int(h))
    h = int(h)
    nw = _News(lat, h)
    N = int(lat["N"])
    allrows = np.ones(N, bool)
    late = np.arange(N) >= N // 2  # gate B's scored half (its reference is fitted on the first)
    bases = recipe["bases"]
    reach = {r["name"]: _reach(lat, r) for r in bases}
    counting = [r for r in bases if reach[r["name"]] >= h]
    resp = {d["name"]: d["response"] for d in lat.get("drivers", [])}
    streams = lat["text"]["streams"]
    res = lat["text"]["realised"]
    ks = {k["id"]: k for k in TX.kinds(streams)} if streams else {}
    issuer = lat.get("issuer", {})
    masks = _stmt_masks(lat, res["statements"] if res is not None else None, list(ks), h)
    stream_kinds = {}
    for k in ks.values():
        stream_kinds.setdefault(int(k["stream"]), []).append(k)
    # ---- holdings: part -> [(source, channel, reach, rows known or None)]; pseudo-part -> [(source, channel,
    # weight, rows known or None)]
    hold, phold = {}, {}
    for r in bases:
        for d, sees in _base_drivers(r).items():
            for pn in sees:
                hold.setdefault(pn, []).append((r["name"], "base", reach[r["name"]], None))
        if reach[r["name"]] >= h:  # an effect at the target row is held through a forecast of that row
            for kid, lab in _base_kinds(r).items():
                w = {"exact": 1.0, "flag": 0.5}.get(lab, 0.0)
                if w:
                    phold.setdefault(("k", int(kid)), []).append((r["name"], "base", w, None))
            if _parent(r)["cls"] in ("informed", "oracle_naive"):
                phold.setdefault(("cal",), []).append((r["name"], "base", 1.0, None))
    for kid, k in ks.items():
        src = f"text{k['stream']}"
        kn = masks[kid][1] if kid in masks else np.zeros(N, bool)
        if k["arch"] == "B" and not k.get("calendar") and kid in issuer:
            # a statement visible at the question's issue was made at most a row before it: its forecast reaches
            # lead - 1 rows past the issue, and only on rows a statement covering them had been made by then
            for pn in issuer[kid]["sees"]:
                hold.setdefault(pn, []).append((src, "text", int(issuer[kid]["lead"]) - 1, kn))
        if k["arch"] in "ABC" and not k.get("calendar"):
            phold.setdefault(("k", int(kid)), []).append((src, "text", 1.0, kn))
        if k.get("calendar"):
            phold.setdefault(("cal",), []).append((src, "text", 1.0, kn))
    pan = lat.get("pan")
    if pan is not None and int(pan["lag0"]) > 0 and "factor" in lat["comp"]:
        for pn in lat["comp"]["factor"]["names"]:
            hold.setdefault(pn, []).append(("keys", "keys", int(pan["lag0"]), None))

    def held(name, rows, only=None, vs=None):
        """(held, held alone) mean squares of source `name` over rows: alone against the sources vs(source,
        channel) admits (default every other source), each holding through its own window and known rows."""
        hv = al = 0.0
        for pn, who in hold.items():
            if only is not None and pn not in only:
                continue
            mine = [(L, mk) for s, ch, L, mk in who if s == name]
            if not mine:
                continue
            Lm, mm = max(L for L, _ in mine), _union([mk for _, mk in mine])
            v = _ms(nw.window(pn, Lm) * _f(mm), rows)
            hv += v
            oth = [(L, mk) for s, ch, L, mk in who if s != name and (vs is None or vs(s, ch))]
            if not oth:
                al += v
                continue
            Lo, mo = max(L for L, _ in oth), _union([mk for _, mk in oth])
            ov = _ms(nw.window(pn, min(Lm, Lo)) * _f(mm) * _f(mo), rows)
            al += max(0.0, v - ov)
        for key, who in phold.items():
            if only is not None and key not in only:
                continue
            mine = [(w, mk) for s, ch, w, mk in who if s == name]
            if not mine:
                continue
            e = nw.calendar() if key == ("cal",) else nw.effect(key[1])
            wm, mm = max(w for w, _ in mine), _union([mk for _, mk in mine])
            v = wm * _ms(e * _f(mm), rows)
            hv += v
            wo = max([w for s, ch, w, mk in who if s != name and (vs is None or vs(s, ch))], default=0.0)
            al += v * max(0.0, wm - wo) / wm
        return hv, al

    def outside(channel):
        return lambda s, ch: ch != channel

    sources, out_streams, out_kinds, out_bases, out_bands = {}, {}, {}, {}, {}
    base_shares, band_gains, keys_info = {}, {}, {}
    tot_all = nw.total(allrows)
    # gate B fix (21 Nov): the reference's error without a channel is the h-step news plus what base 1's forecast
    # misses beyond it (innovations it has not seen since its issue, its own error; _base_noise): every share below is
    # of that, not of the news alone (an oracle's error). rho = news / (news + base 1's excess), 1 without base 1 at h.
    r1c = bases[0] if bases and reach[bases[0]["name"]] >= h else None
    n_b1 = _base_noise(lat, r1c, nw, h, tot_all) if r1c is not None else 0.0
    rho = 1.0 / (1.0 + n_b1)
    rho_obs = _rho_realised(lat, recipe, nw, h, r1c)
    if rho_obs is not None:  # a built world: the reference's error read from base 1's realised errors and the naive
        rho = rho_obs
        n_b1 = 1.0 / max(rho, 1e-12) - 1.0
    for r in bases:
        hv, al = held(r["name"], allrows)
        sources[r["name"]] = {"held": hv / tot_all if tot_all > 0 else 0.0,
                              "held_alone": al / tot_all if tot_all > 0 else 0.0}
    # ---- text
    seen = {pn for pn, who in hold.items() if any(ch == "base" and L >= h for _, ch, L, _ in who)}
    for r in counting:
        p = _parent(r)
        if p["cls"] not in ("absent", "history", "smoothing_naive") and p.get("measure") is None:
            for d, (s_, age) in p["info"]["drivers"].items():
                if int(age) > 0:
                    seen.update(s_)  # an older forecast of these parts: the base sees fewer or older
    know = {}
    for r in counting:
        for kid, lab in _base_kinds(r).items():
            if _RANK_K[lab] > _RANK_K.get(know.get(int(kid), "none"), 0):
                know[int(kid)] = lab
    for sid, kl in sorted(stream_kinds.items()):
        name = f"text{sid}"
        if not any(k["id"] in masks and masks[k["id"]][0].any() for k in kl):
            if any(k["arch"] in "DEF" for k in kl):  # reports, chatter, unrelated: no effect, redundant
                out_streams[name] = "redundant"
                sources[name] = {"held": 0.0, "held_alone": 0.0, "held_alone_channel": 0.0}
            continue
        cov = np.logical_or.reduce([masks[k["id"]][0] for k in kl if k["id"] in masks])
        tot = nw.total(cov)
        hv, al = held(name, cov)
        _, alc = held(name, cov, vs=outside("text"))
        sources[name] = {"held": hv / tot if tot > 0 else 0.0, "held_alone": al / tot if tot > 0 else 0.0,
                         "held_alone_channel": alc / tot if tot > 0 else 0.0}
        labs = []
        # gate B fix (21 Nov): a kind is labelled by the share it holds alone times the share of that which what
        # its statements state can be learned to predict (_learnable: fitted on the world's first half, read on
        # the second, where gate B scores), on its covered rows of the second half (all its rows when it covers
        # none there); the stream by its kinds' learnable variance over all its covered rows, never above its best
        # kind's label (so the caps hold)
        cov_e = cov & late if (cov & late).any() else cov
        tot_e = nw.total(cov_e)
        num = 0.0
        for k in kl:
            if k["id"] not in masks or not masks[k["id"]][0].any():
                continue
            kid = int(k["id"])
            kc_all = masks[k["id"]][0]
            Xk, ca0 = _stmt_features(lat, res["statements"], kid, h)
            # read on the second half's rows of statements that start there: an occurrence that straddles the
            # middle is learned from its own first rows, which says nothing of the kind
            kc = kc_all & late & (ca0 >= N // 2)
            kc = kc if kc.any() else kc_all
            tk = nw.total(kc)
            if k.get("calendar"):
                only = {("cal",)}
                yk = nw.calendar()
            elif k["arch"] in "AC":
                only = {("k", kid)}
                yk = nw.effect(kid)
            elif k["arch"] == "B":
                iss_k = issuer.get(k["id"], {})
                only = set(iss_k.get("sees", [])) | {("k", kid)}
                yk = nw.effect(kid) + sum((nw.window(pn, int(iss_k["lead"]) - 1) for pn in iss_k.get("sees", [])),
                                          np.zeros(N))
            else:
                labs.append("redundant")  # D, E, F (a hidden kind is labelled as its own A or C kind)
                continue
            _, a_ms = held(name, kc, only=only, vs=outside("text"))
            a = a_ms / tk if tk > 0 else 0.0
            kn = masks[k["id"]][1]
            lam = _learnable(yk * kn, Xk, kc_all & ~late, kc & late)
            # the label's share: the CRPS gain of knowing what the statements predict of the kind's part (held
            # alone), on its second-half rows, against the reference's other error there, turned into a share
            ev = kc & late
            b = _learn_fit(yk * kn, Xk, kc_all & ~late)
            g = 0.0
            eff_ms = _ms(yk * kn, kc)
            if b is not None and ev.any() and eff_ms > 0 and tk > 0:
                f_alone = min(1.0, a * tk / eff_ms)
                yy = (yk * kn)[ev] * math.sqrt(f_alone)
                mm = (Xk[ev] @ b) * math.sqrt(f_alone)
                v_oth = max(tk - eff_ms * f_alone, 1e-12 * tk) / max(rho, 1e-12)
                g = crps_gain(yy, mm, v_oth)
            s = 1.0 - (1.0 - g) ** 2
            num += s * tk * float(kc.sum())
            lab = _by_share(s)
            if lab == "redundant" and a >= INFORMATIVE_SHARE:
                lab = "partly"  # held alone but not learnable from the world's own statements (a one-off date)
            n_fit = int((kc_all & ~late & np.any(Xk != 0, 1)).sum())
            n_ev = int((kc & late).sum())
            if lab == "informative" and (n_fit < LEARN_MIN_INFORMATIVE or n_ev < rows_to_show(s)):
                lab = "partly"  # too few rows to learn the kind from, or to show what it says
            if k["arch"] in "AC" and not k.get("calendar") and know.get(kid) == "flag" and lab == "informative":
                lab = "partly"  # learned through a flag (3.9)
            if k["arch"] == "B" and not k.get("calendar"):
                lab = _b_label(lab, s, k, issuer.get(k["id"]), seen, resp, counting, nw, held, name, kc, tk, outside,
                               lam)
            out_kinds[kid] = {"stream": name, "label": lab, "share_alone": a, "learnable": lam, "share": s,
                              "gain": g,
                              "arch": "cal" if k.get("calendar") else k["arch"],
                              "known": float(kn[kc].mean()) if kc.any() else 0.0}
            labs.append(lab)
        if any(k["arch"] in "DEF" for k in kl):
            labs.append("redundant")
        if labs:
            s_st = num / (tot_e * float(cov_e.sum())) if tot_e > 0 and cov_e.any() else 0.0
            sources[name]["share"] = s_st
            out_streams[name] = min(_best(labs), max(_by_share(s_st), "partly" if "partly" in labs else "redundant",
                                                     key=lambda x: _RANK[x]), key=lambda x: _RANK[x])
    # ---- further bases
    if bases:
        r1 = bases[0]
        r1_on = reach[r1["name"]] >= h
        for r in bases[1:]:
            if reach[r["name"]] < h:
                continue
            rel = r.get("relation")
            # gate B fix (21 Nov): what a further base holds that can show in a stack (_base_effective): parts of a
            # nonlinear response only when it sees the whole driver and its class can fit the response, diluted
            # by its own error and the innovations it has not seen since its issue
            ok_parts = _fit_parts(lat, r, resp) | set(phold)
            hv, _ = held(r["name"], allrows, only=ok_parts)
            _, a = held(r["name"], allrows, only=ok_parts, vs=lambda s, ch, n1=r1["name"]: s == n1)
            hv, a = (hv / tot_all, a / tot_all) if tot_all > 0 else (0.0, 0.0)
            n_b = _base_noise(lat, r, nw, h, tot_all)
            alone = a if r1_on else hv
            eff = rho * alone * alone / (alone + n_b) if alone > 0 else 0.0
            # a further base that drifts or collapses is a worse forecast in the second half, where gate B scores
            # (gate run: info bases with drift or collapse gained 0.1-0.5% at shares of 0.14-0.17)
            healthy = r.get("regime") not in ("drift", "collapse")
            fresh = _fresher(lat, r, r1, h, r1_on)
            base_shares[r["name"]] = {"held": hv, "alone_b1": a, "noise": n_b, "effective": eff, "b1_on": bool(r1_on),
                                      "healthy": healthy, "fresher": fresh}
            if rel == "copy":
                lab = "redundant"
            elif rel in ("weak", "class", "history"):
                lab = "partly"
            elif r.get("measure") is not None:
                # the better measurement: real minute bars add 1.5-2.4% (section 14.6), below the bar
                lab = "partly"
            else:
                # other driver parts or another horizon. The parts accounting shows in the forecasts of the classes
                # built from them (informed, the oracle mix); a learner's use of a driver forecast turns on its fit
                # (gate run of 21 Nov: learners realised a tenth of their parts' share or less), so a learner is
                # informative only as a much fresher forecast of the row than base 1's (another horizon), and a
                # ridge only (piecewise learners gained 0-2% there)
                cls = _parent(r)["cls"]
                parts_ok = cls in ("informed", "oracle_naive") and eff >= INFORMATIVE_SHARE \
                    and rows_to_show(eff) <= N - N // 2
                # fresher only at one step (at a short period ahead fresher learners gained -15% to +28%, median 1%:
                # the history's period terms carry most of what a fresher issue adds there)
                fresh_ok = fresh and h == 1 and cls in ("informed", "oracle_naive", "linear_learner")
                lab = "informative" if healthy and (parts_ok or fresh_ok) else "partly"
            out_bases[r["name"]] = lab
        for r in bases:
            kind = recipe["bands"][r["name"]]
            lab = _band_label(lat, r, kind, ks) if reach[r["name"]] >= h else "absent"
            if lab == "informative":  # gate B fix (21 Nov): a size test, the band's CRPS gain (band_gain)
                g = band_gain(lat, recipe, r, kind, h)
                band_gains[r["name"]] = g
                lab = "informative" if g >= _band_bar(r, kind, h) else "partly"
                if h > 1:  # ruling 21 Nov: at P1 even an oracle band (the true error sd) gained 2.8% [0.7, 4.8]
                    lab = "partly"
            out_bands[r["name"]] = lab
    return {"text": _best(list(out_streams.values())), "base": _best(list(out_bases.values())),
            "band": out_bands.get(bases[0]["name"], "absent") if bases else "absent",
            "keys": _keys_label(lat, nw, counting, keys_info, recipe.get("m"), n_b1) if pan is not None else "absent",
            "streams": out_streams, "kinds": out_kinds, "bases": out_bases, "bands": out_bands, "sources": sources,
            "base_shares": base_shares, "band_gains": band_gains, "keys_info": keys_info, "rho": rho,
            "linear": _linear(lat), "h": h}


_RANK_K = {"none": 0, "flag": 1, "exact": 2}


def _fit_parts(lat, r, resp):
    """The driver parts base r holds that its class can use: every seen part of a monotone response (linear, hinge,
    saturating); of a step or a v shape, whose value turns on the driver's level, only when it sees every part of the
    driver and is not a ridge (gate run of 21 Nov: an informed base seeing two of a step driver's three parts held
    88% of the news by the parts and was worse than base 1)."""
    out = set()
    p = _parent(r)
    for d, sees in _base_drivers(r).items():
        if resp.get(d, "linear") in ("linear", "hinge", "saturating"):
            out.update(sees)
        elif set(sees) >= set(lat["comp"][d]["names"]) and p["cls"] != "linear_learner":
            out.update(sees)
    return out


def _rho_realised(lat, recipe, nw, h, r1):
    """news / (the reference's error) over the second half, in observed units, for a built world (build caches base
    1's realised errors in recipe["_b1_err"]); None otherwise. The reference's error without a channel is taken as
    the smaller of base 1's mean squared error at the lead class read at h (_band_lc) and the h-step naive's; the news
    is the h-step news of the parts and text effects mapped through the observation's local slope (rows' mean of
    slope^2 x news^2). Count worlds' sampling noise is in both errors and in no news, so it lowers the shares, as it
    lowers every forecaster's gain. Clipped to [0, 1]."""
    cache = recipe.get("_b1_err")
    if cache is None:
        return None
    N, B = int(lat["N"]), int(lat["BURN"])
    late = np.arange(N) >= N // 2
    y = recipe["_y_obs"]
    errs = []
    if r1 is not None:
        lc = _band_lc(r1, h)
        key = LG.BLOCK if lc == "block" else lc
        if key in cache:
            rows, e = cache[key]
            ok = (rows >= N // 2) & np.isfinite(e)
            if ok.sum() >= 20:
                errs.append(float(np.mean(e[ok] ** 2)))
    d = y[h:] - y[:-h]
    d = d[(np.arange(h, N) >= N // 2) & np.isfinite(d)]
    if len(d) >= 20:
        errs.append(float(np.mean(d * d)))
    if not errs:
        return None
    x = np.asarray(lat["x"], float)[B:B + N]
    eps = 1e-4 * (float(np.nanstd(x)) + 1e-12)
    om = lat["obs_mean"]
    slope = (np.asarray(om(x + eps), float)[:N] - np.asarray(om(x - eps), float)[:N]) / (2 * eps) \
        if callable(om) else np.ones(N)
    v = sum(nw.con(pn, h) ** 2 for pn in nw.where) if nw.where else np.zeros(N)
    if nw.eff is not None:
        for k in nw.eff["by_kind"]:
            v = v + nw.effect(k) ** 2
    v = v + nw.calendar() ** 2
    news = float(np.nanmean((slope ** 2 * v)[late]))
    e_ref = min(errs)
    return float(np.clip(news / e_ref, 0.0, 1.0)) if e_ref > 0 else None


def _lead_age(lat, r, h):
    """The age in rows of base r's forecast that gate B reads at horizon h (_band_lc's lead class; a block's median
    age), or None."""
    lc = _band_lc(r, h)
    if lc is None:
        return None
    return _reach(lat, {"leads": [lc], "block_hour": r.get("block_hour")}) if lc == "block" else int(lc)


def _fresher(lat, r, r1, h, r1_on):
    """Is base r's forecast at h much fresher than base 1's: at most 2h rows old, and base 1's at least four times as
    old (or base 1 has none at h)?"""
    a = _lead_age(lat, r, h)
    if a is None or a > 2 * h:
        return False
    a1 = _lead_age(lat, r1, h) if r1_on else None
    return a1 is None or a1 >= 4 * max(a, 1)


def _base_noise(lat, r, nw, h, tot):
    """The part of base r's error at horizon h that is not the target's h-step news, in units of that news: the
    innovations of parts it does not see from its issue to the question's (the history holds them, its forecast
    does not), the informed class's own error, and the oracle mix's naive share and noise."""
    if tot <= 0:
        return 0.0
    lc = _band_lc(r, h)
    if lc is None:
        return 0.0
    L = _reach(lat, {"leads": [lc], "block_hour": r.get("block_hour")}) if lc == "block" else int(lc)
    L = max(L, h)
    p = _parent(r)
    seen = {pn for s in _base_drivers(r).values() for pn in s}
    v = 0.0
    if L > h:
        v = sum(_ms(nw.con(pn, L) - nw.con(pn, h), None) for pn in nw.where if pn not in seen)
    u2 = BS.unit_latent(lat) ** 2
    if p.get("informed") is not None:
        v += u2 * float(p["informed"]["sd"]) ** 2
    if p.get("oracle") is not None:
        o = p["oracle"]
        v += (1 - float(o["w"])) ** 2 * sum(_ms(nw.con(pn, L), None) for pn in nw.where) + u2 * float(o["eta"]) ** 2
    return v / tot


def _b_label(lab, a, k, iss, seen, resp, counting, nw, held, name, kc, tk, outside, lam=1.0):
    """B (3.9): informative only where none of the issuer's parts is seen by a counting base (or the extra
    behavioural effect alone holds enough, times the learnable share lam); partly where it sees fewer (some parts,
    or older forecasts); a ridge that sees every part of a nonlinear driver cannot fit the response, so the alert
    keeps some value."""
    if iss is None:
        return lab
    I = list(iss["sees"])
    if lab == "informative" and any(pn in seen for pn in I):
        _, e = held(name, kc, only={("k", int(k["id"]))}, vs=outside("text"))
        if lam * (e / tk if tk > 0 else 0.0) < INFORMATIVE_SHARE:
            lab = "partly"
    if lab == "redundant" and I and all(pn in seen for pn in I) and resp.get(iss.get("driver"), "linear") != "linear":
        rs = [r for r in counting if set(I) <= {pn for s in _base_drivers(r).values() for pn in s}]
        if rs and all(_parent(r)["cls"] == "linear_learner" for r in rs):
            lab = "partly"
    return lab


def _band_label(lat, r, kind, ks):
    if kind == "none":
        return "absent"
    if kind == "trail":
        return "redundant"
    if kind == "own":
        return "informative"
    return "informative" if _var_depends(lat, r, ks) else "partly"


def _band_bar(r, kind, h):
    """The gain band_gain must reach for an informative band: the bar for the own band (the error law itself), twice
    the bar for a conditional scale (a fitted estimate of that law: in the gate run of 21 Nov conditional bands with
    band_gain 0.03 to 0.06 gained 0). Never when the forecast read at h is much older than h (a fixed lead above 2h,
    or the day's block at one step): its band describes another error than the question's."""
    lc = _band_lc(r, h)
    if lc is None or (lc == "block" and h == 1) or (lc != "block" and int(lc) > 2 * h):
        return math.inf
    return INFORMATIVE_GAIN if kind == "own" else 2 * INFORMATIVE_GAIN


def _band_lc(r, h):
    """The lead class whose forecast of a row gate B reads at horizon h: the shortest fixed lead of at least h, else
    the block, else None."""
    fixed = sorted(int(x) for x in r.get("leads", []) if x != "block" and int(x) >= h)
    return fixed[0] if fixed else ("block" if "block" in r.get("leads", []) else None)


def _err_sd(lat, r, lc):
    """Per scored row, the latent sd of base r's error at lead class lc given its information (bands.own_sd's law
    with r's own information set: the unseen parts' innovations over its age, the driver responses' conditional
    spread, a volatility world's measurement noise; the informed class's own error). For a learner it is what its
    error would be with a perfect fit: the variation a conditional scale can follow."""
    B, N = int(lat["BURN"]), int(lat["N"])
    n = B + N
    info = BD._info(r)
    af = BD._ages(lat, r, lc)
    V = np.zeros(n)
    meas = 0.0
    for name, c in lat["comp"].items():
        kind = c["kind"]
        if kind == "deterministic" or len(c["parts"]) == 0:
            continue
        if lat["family"] == "vol" and name == "meas":
            meas = float(np.sum(c["pvar"]))
            continue
        if kind == "driver":
            sees, extra = info["drivers"].get(name, ([], 0))
            V += BD._drv_var(c, sees, af + int(extra), n)
        elif kind == "linear":
            V += BD._lin_var(c, af, n)
        elif kind == "amplitude":
            V += BD._amp_var(c, af, n)
    p = r if r.get("informed") is not None else (r.get("parent") or {})
    own = (BS.unit_latent(lat) * float(p["informed"]["sd"])) ** 2 if p.get("informed") is not None else 0.0
    return np.sqrt(np.maximum(V[B:] + own + meas, 0.0))


def _trail_mean(v, w):
    """Mean of v over the w rows before each row (the row's own excluded; the first row takes v[0])."""
    c = np.r_[0.0, np.cumsum(v)]
    i = np.arange(len(v))
    lo = np.maximum(i - int(w), 0)
    k = i - lo
    return np.where(k > 0, (c[i] - c[lo]) / np.maximum(k, 1), v[0])


def _crps_ratio(sd, s):
    """Mean expected CRPS of N(0, (c s)^2) on y ~ N(0, sd^2) over the rows, in units of the CRPS with c s = sd, at
    the best constant c (grid): sum sd (sqrt(2 (1 + q^2)) - q), q = c s / sd, over sum sd."""
    q0 = s / sd
    med = float(np.median(q0))
    best = math.inf
    for c in np.exp(np.linspace(-1.5, 1.5, 61)) / med:
        q = c * q0
        best = min(best, float(np.sum(sd * (np.sqrt(2 * (1 + q * q)) - q))))
    return best / float(np.sum(sd))


def band_gain(lat, recipe, r, kind, h, rows=None):
    """The CRPS a Gaussian scale that follows base r's band at horizon h gains over the best scale gate B's arm
    without it holds (a constant, or the trailing RMS of the base's errors over a short period or over the records'
    window, each times its best constant), both against the base's error sd given its information (_err_sd); for an
    own band the band's scale carries its publisher's slow error (bands.own_factor's path, drawn as the build draws
    it). The band arm also holds the records (the geometric means). rows: the rows read (default the second half,
    where gate B scores). An accounting quantity: never builds."""
    lc = _band_lc(r, h)
    if lc is None or kind in ("none", "trail"):
        return 0.0
    N = int(lat["N"])
    sd = _err_sd(lat, r, lc)
    if not np.all(np.isfinite(sd)) or not np.any(sd > 0):
        return 0.0
    sd = np.maximum(sd, 1e-12 * float(np.max(sd)))
    band = sd
    if kind == "own":
        m = recipe["m"]
        lcl = LG.BLOCK if lc == "block" else int(lc)
        g = P.stream(recipe["world_seed"], f"world:band:{r['name']}:{int(lcl)}")
        f0 = BD._logu(g, *m["params"]["band_own_error_factor"])
        band = sd * BD.own_factor(lat, g, m["params"]["bands"], f0)
    rows = (np.arange(N) >= N // 2) if rows is None else rows
    v = sd * sd
    P1 = int(lat["P1"])
    recs = [np.ones(N), np.sqrt(_trail_mean(v, max(P1, 16))), np.sqrt(_trail_mean(v, RC.WINDOW))]
    sd_r = sd[rows]
    without = min(_crps_ratio(sd_r, k[rows]) for k in recs)
    withb = min([without] + [_crps_ratio(sd_r, k[rows]) for k in [band] + [np.sqrt(band * k) for k in recs[1:]]])
    return float(max(0.0, 1.0 - withb / without))


def _var_depends(lat, r, ks):
    """Does the error variance of base r depend on what its conditional-scale band reads beyond its own recent
    errors (spec 3.5: hour, driver forecasts, event flags)? Volatility clustering alone does not count: a trailing
    record of the base's errors already carries it. Yes for: a sub-daily regular world whose noise follows the hour
    (a seasonal pattern, a sub-hourly intraday profile, the session's opening and closing); a sub-daily count world
    with a daily profile (the observation's variance follows its mean); a nonlinear driver the base forecasts with
    parts it does not see (the spread of f(d) moves with the forecast); flags of kinds with an effect (learners).
    Volatility worlds: their daily pattern, release bursts and session peaks move the mean of the log variance, not
    the error's spread (the measurement noise has a constant law), so only drivers and flags count there."""
    comp = lat["comp"]
    subdaily = lat["step"] != "1d"
    fam = lat["family"]
    if subdaily and fam in ("regular", "count"):
        c = comp.get("noise") if "noise" in comp else None
        if c is not None and (any(p.get("het") is not None for p in (c.get("params") or []))
                              or c.get("vol_profile") is not None):
            return True
        if "session" in comp:
            return True
        if fam == "count" and "seas_day" in comp:
            return True
    p = _parent(r)
    if p["cls"] not in ("absent", "history", "smoothing_naive") and p.get("measure") is None:
        for d, (sees, age) in p["info"]["drivers"].items():
            dd = next((x for x in lat.get("drivers", []) if x["name"] == d), None)
            if dd is not None and dd["response"] != "linear" and len(sees) < len(comp[d]["names"]):
                return True
        if p["cls"] in BS.LEARNERS:
            for kid, lab in p["info"].get("kinds", {}).items():
                k = ks.get(int(kid))
                if lab == "flag" and k is not None and (k.get("sg", 0) != 0 or k.get("link_mult", 0) != 0):
                    return True
    return False


def _keys_label(lat, nw, counting, info=None, m=None, n_b1=0.0):
    """The keys' label (module doc); info (a dict) receives the quantities read: kind, lag0, own_share, s_lag (the
    factor's innovations the keys' lead holds), s_carried (the carried drivers' parts no counting base sees)."""
    pan = lat["pan"]
    N = int(lat["N"])
    allrows = np.ones(N, bool)
    tot = nw.total(allrows)
    info = {} if info is None else info
    info.update(kind=pan["kind"], lag0=int(pan["lag0"]), own_share=float(lat["panel"]["own_share"]))
    if tot <= 0:
        return "redundant"
    # near-identical panels (Task 22 round 6, bd0c8e3: stations on one line, no lag) share the target's latent; where
    # the keys' averaged own noise is below the target's own share, the keys measure that latent better than the
    # target does, which is the better measurement's case: partly (ruling 21 Nov, the final gate B run's keys
    # redundant h1 cell)
    near = bool((lat.get("panel") or {}).get("near", False))
    sk = np.clip(np.asarray(pan.get("own_share", []), float), 0.0, 1.0)
    info["near"] = near
    if near and len(sk) and float(np.mean(sk)) / len(sk) < float(lat["panel"]["own_share"]):
        return "partly"
    if pan["kind"] == "distinct":
        lag0 = int(pan["lag0"])
        if lag0 > 0 and "factor" in lat["comp"]:
            # gate B fix (21 Nov): the keys show the factor's innovations of the lag0 rows before the issue, which
            # reach the target from row q on: at the target row r = q + h - 1 their part is the factor's response to
            # the innovations h to h + lag0 - 1 rows old, con(h + lag0) - con(h) (the window of the last h rows
            # holds none of them: it was 0 at every lag). The history does not show them yet, so the share is of
            # the reference's unpredictable variance, the h-step news plus this part.
            v = sum(_ms(nw.con(pn, nw.h + lag0) - nw.con(pn, nw.h), allrows) for pn in lat["comp"]["factor"]["names"])
            # the keys show those innovations through their own noise: key k's standardised one-step news is the
            # factor's in a share 1 - s_k (s_k its own share), so the average of G keys holds the factor's at a
            # signal fraction a^2 / (a^2 + mean(s_k) / G), a = mean sqrt(1 - s_k) (gate B fix, 21 Nov: an oracle that
            # knows the factor exactly gained 10.5% at P1 where the keys gave 1.3%)
            sk = np.clip(np.asarray(pan.get("own_share", []), float), 0.0, 1.0)
            snr = 1.0
            if len(sk):
                a2 = float(np.mean(np.sqrt(1.0 - sk))) ** 2
                snr = a2 / (a2 + float(np.mean(sk)) / len(sk)) if a2 > 0 else 0.0
            v *= snr
            s = v / (tot * (1.0 + n_b1) + v)
            info["s_lag"] = s
            info["keys_snr"] = snr
            # horizon-aware (ruling 21 Nov): the lead holds this much at h only; and measurable on the scored half
            return "informative" if s >= INFORMATIVE_SHARE and rows_to_show(s) <= N - N // 2 else "partly"
        # lag0 = 0: the keys show the factor's state, which the target's own history holds mixed with its own
        # component; no innovation the bases lack (gate run of 21 Nov: own share above 0.5 gained 0 at both
        # horizons), so in between whatever the own share
        return "partly"
    seen = {pn for r in counting for s in _base_drivers(r).values() for pn in s}
    carried = {pn for key in pan["carries"] for d in key for pn in d["parts"]}
    s = sum(_ms(nw.con(pn, nw.h), allrows) for pn in carried if pn not in seen) / tot
    info["s_carried"] = s
    # gate B fix (21 Nov): the keys also carry the target's text effects (per-key gains) and, in shared-seasonal
    # panels (Task 22), its stochastic seasonal components; more series showing the same shift or amplitude say
    # more about it than the target alone (gate run: zero-loading panels of that kind gained 12-14%)
    know = {}
    for r in counting:
        for kid, lab in _base_kinds(r).items():
            know[int(kid)] = max(know.get(int(kid), "none"), lab, key=lambda x: _RANK_K[x])
    eff = nw.eff["by_kind"] if nw.eff is not None else {}
    text_on = float(np.max(pan["text_gain"])) > 0 if len(pan["text_gain"]) else False
    unknown_eff = any(np.any(np.asarray(v) != 0) for k, v in eff.items() if know.get(int(k), "none") != "exact")
    PK = (m or MF.load())["params"]["panel_key"]
    shared = bool(P.stream(pan["seed"], "panel:seas").random() < float(PK.get("shared_seasonal_share", 0.0)))
    stoch_seas = shared and any(c["kind"] in ("amplitude", "linear") for nm, c in lat["comp"].items()
                                if nm.startswith("seas") or nm == "calendar")
    info.update(text_effects=bool(text_on and unknown_eff), shared_stochastic_seasonal=bool(stoch_seas))
    if (text_on and unknown_eff) or stoch_seas:
        return "partly"
    # gate B fix (21 Nov): the other keys show the carried drivers up to the issue, never their innovations of the
    # h rows to the target, which s counts; so drivers no counting base sees make the panel in between, not
    # informative (gate run: 0 to 1.6% where s was 0.1 to 0.9)
    return "partly" if s >= REDUNDANT_SHARE else "redundant"


# ================================================================ real-series worlds

def _labels_real(lat, recipe, h):
    """Design-intent labels of a real-series world (spec 3.8), from what the world drew (lat["events"]): text by event
    kind (holidays and injected effects by the learners' knowledge; foresight news partly, redundant when a base has
    the signal's parts or its effective correlation with the residual, lat["foresight"]["rho_eff"], is below 0.1,
    or the lead is too short; level foresight, reports, chatter and unrelated kinds redundant); further bases by
    kind (the operator forecast informative, other kinds partly);
    base 1's band (bank quantiles and conditional scales informative, trailing quantiles redundant); other keys
    partly (real siblings, their information unknown). No accounting: real worlds are not linear."""
    ev = lat.get("events", "none")
    bs = recipe.get("bases", [])
    learners = [b for b in bs if b.get("kind") == "learner"]

    def reach(b):
        if b.get("kind") in ("bank",):
            return 1
        if b.get("kind") == "opfc":
            return 24 if lat["step"] == "1h" else 1
        return max([int(x) for x in b.get("leads", []) if x != "block"] + [1 if "block" in b.get("leads", []) else 0])

    cnt = [b for b in learners if reach(b) >= h]
    if ev in ("holidays", "injected"):
        best = max([_RANK_K[v] for b in cnt for k, v in b.get("know", {}).items() if k != "foresight"] + [0])
        text = {0: "informative", 1: "partly", 2: "redundant"}[best]
    elif ev == "foresight_alerts":
        fs = lat.get("foresight") or {}
        iss = (lat.get("text") or {}).get("issuer") or {}
        lead = max([int(d.get("lead", 0)) for d in iss.values()] + [int(fs.get("lead", 0) or 0)])
        if lead - 1 < h:  # a statement visible at the issue reaches lead - 1 rows past it: not the target row
            text = "redundant"
        elif fs.get("variant") == "news":  # by the realised signal's correlation with the residual (rho_eff)
            kn = [b.get("know", {}).get("foresight", "none") for b in cnt]
            rho = float(fs.get("rho_eff", fs.get("rho", 0.0)))
            rho = rho if np.isfinite(rho) else 0.0
            # 21 Nov ruling: at most partly. The alerts shift the reference residual (t > 2 in 83% of 120 hourly
            # worlds of the real corpus) but the pooled CRPS gain stays below the informative bar (task-21 report)
            text = "redundant" if "same_parts" in kn or rho < 0.1 else "partly"
        else:
            text = "redundant"
    elif ev == "reports_chatter_unrelated":
        text = "redundant"
    else:
        text = "absent"
    on = [b for b in bs if reach(b) >= h]
    base = _best(["informative" if b["kind"] == "opfc" else "partly" for b in on[1:]]) if len(on) > 1 else "absent"
    band = "absent"
    if bs and reach(bs[0]) >= h:
        b = bs[0]
        if b["kind"] == "bank":
            band = "informative" if b["which"] == "qlgbm" else "redundant"
        else:
            band = {"conditional": "informative", "trailing": "redundant"}.get(b.get("band"), "absent")
    keys = "partly" if lat.get("keys") else "absent"
    return {"text": text, "base": base, "band": band, "keys": keys, "streams": {}, "bases": {}, "bands": {},
            "sources": {}, "linear": False, "h": h}


# ================================================================ redraw (gate A)

def _boot_idx(n, row, P1, g, n_src):
    """Source indices for rows row .. n - 1: a block bootstrap aligned on the phase (blocks of one short period,
    each from a start of the same phase mod P1 anywhere in rows 0 .. n_src - block), so a part's volatility,
    regime and jump paths and its intraday and seasonal patterns are redrawn with their law."""
    b = max(8, min(int(P1), 2048))
    idx = np.empty(max(0, n - row), _I8)
    p = row
    while p < n:
        L = min(b, n - p)
        cand = np.arange(p % P1, max(1, n_src - L + 1), P1)
        cand = cand[cand != p] if len(cand) > 1 else cand
        s0 = int(cand[int(g.integers(len(cand)))]) if len(cand) else 0
        idx[p - row:p - row + L] = s0 + np.arange(L)
        p += L
    return idx


def _redraw_latent(lat, row, g, seen, cache, n_src):
    """lat with every part no observer sees replaced from latent row `row` on (cache: part name -> bootstrap
    indices, shared by the target and its keys, so the factor and the drivers stay one process); responses,
    values and x recomputed; count uniforms and irregular runs from the row redrawn."""
    lat2 = dict(lat)
    comp = LT.Components(dict(lat["comp"]), lat["family"])
    n = len(lat["x"])
    P1 = int(lat["P1"])
    dx = np.zeros(n)

    def tail(pn, X):
        if pn not in cache:
            cache[pn] = _boot_idx(len(X), row, P1, g, n_src)
        ix = cache[pn][:max(0, n - row)]
        return X[ix] - X[row:]

    for name in list(comp.keys()):
        c = comp[name]
        if c["kind"] == "deterministic" or len(c["parts"]) == 0 or row >= n:
            continue
        X = np.array(c["parts"], float)
        D = np.zeros_like(X)
        for j, pn in enumerate(c["names"]):
            if pn not in seen:
                D[j, row:] = tail(pn, X[j])
        if not D.any():
            continue
        c = dict(c)
        c["parts"] = X + D
        if c.get("part_sig") is not None and np.ndim(c["part_sig"]) == 2:
            ps = np.array(c["part_sig"], float)
            for j, pn in enumerate(c["names"]):
                if pn not in seen and pn in cache:
                    ps[j, row:] = ps[j][cache[pn][:n - row]]
            c["part_sig"] = ps
        old = np.asarray(c["values"], float)
        if c["kind"] == "linear":
            gain = 1.0 if c.get("gain") is None else np.asarray(c["gain"], float)
            new = old + gain * lfilter(c["ma"], c["ar"], D.sum(0))
        elif c["kind"] == "amplitude":
            st = np.asarray(c["state"], float) + np.cumsum(D.sum(0))
            c["state"] = st
            new = np.asarray(c["profile"], float) * np.exp(st)
        elif c["kind"] == "driver":
            d = np.array(c["d"], float)
            subs = []
            for sub in c["subs"]:
                sub = dict(sub)
                ds = lfilter(sub["ma"], sub["ar"], D[np.asarray(sub["idx"], int)].sum(0))
                sub["values"] = np.asarray(sub["values"], float) + ds
                d = d + ds
                subs.append(sub)
            c["subs"], c["d"], c["state"] = subs, d, d
            c["base"] = LT.respond(c["resp"], d)
            new = np.asarray(c["gain"], float) * c["base"]
        else:
            continue
        new = np.array(new, float)
        new[:row] = old[:row]  # rows before t bit-identical
        if c["kind"] == "driver":
            c["base"] = np.r_[np.asarray(lat["comp"][name]["base"], float)[:row], c["base"][row:]]
        c["values"] = new
        comp[name] = c
        dx += new - old
    nz = comp["noise"] if "noise" in comp else None  # Task 7 leak fix round 2: the scale follows the redrawn noise
    if (nz is not None and nz is not lat["comp"].get("noise") and np.ndim(nz.get("part_sig")) == 2
            and "noise_K" in lat and np.ndim(lat["sig"]) == 1 and row < n):
        sig0 = np.asarray(lat["sig"], float)
        sig2 = np.sqrt((np.asarray(nz["part_sig"], float) ** 2).sum(0)) / float(lat["noise_K"])
        sig2[:row] = sig0[:row]
        lat2["sig"] = sig2
        oc = comp["outlier"] if "outlier" in comp else None
        if oc is not None and oc.get("gain") is not None and np.ndim(oc["gain"]) == 1:  # outliers are sized by sig
            oc = dict(oc)
            cur = np.asarray(oc["values"], float)
            v2 = sig2 * lfilter(oc["ma"], oc["ar"], np.asarray(oc["parts"], float).sum(0))
            v2[:row] = cur[:row]
            oc["gain"], oc["values"] = sig2, v2
            dx += v2 - cur
            comp["outlier"] = oc
    lat2["comp"] = comp
    x2 = np.asarray(lat["x"], float) + dx
    x2[:row] = np.asarray(lat["x"], float)[:row]
    lat2["x"] = x2
    ob = lat["obs"]
    if isinstance(ob, partial) and getattr(ob.func, "__name__", "") == "_obs_count":
        a = list(ob.args)
        U = np.array(a[-1], float)  # (2, n): the zero-inflation and the count uniforms (latent._family_obs)
        u0 = row - (n - U.shape[-1])  # the uniforms may cover the scored rows only
        if 0 <= u0 < U.shape[-1]:
            k = U.shape[-1] - u0
            U[..., u0:] = g.random(U.shape[:-1] + (k,))
            if U.ndim == 2 and U.shape[0] == 2:
                U[1, u0:] = np.clip(U[1, u0:], 1e-12, 1 - 1e-12)
        a[-1] = U
        lat2["obs"] = partial(ob.func, *a, **ob.keywords)
    B = int(lat["BURN"])
    N0 = int(lat.get("N0", lat["N"]))  # runs are drawn within the drawn length, never in the pad
    r0 = row - B
    ir = dict(lat["irreg"])
    for key in ("stale", "missing", "gaps"):
        runs = []
        for s0, L in ir.get(key, ()):
            if r0 <= s0 < N0 and N0 - L >= r0:
                s0 = int(g.integers(r0, N0 - L + 1))
            runs.append((s0, L))
        ir[key] = runs
    lat2["irreg"] = ir
    return lat2


def _seen_parts(lat, bases):
    seen = set()
    for r in bases:
        p = _parent(r)
        if p.get("cls") not in ("absent", "history", "smoothing_naive", None) and p.get("measure") is None:
            for d, (s, age) in p["info"]["drivers"].items():
                seen.update(s)
    for iss in lat.get("issuer", {}).values():
        seen.update(iss["sees"])
    return seen


def _redraw_bases(bases, lat, t, salt, g):
    """Deep copies of the base recipes whose own-error, regime, copy and weak paths are drawn afresh from the first
    latent row no forecast issued by t is about (bases._path's redraw_from), with regime times (frozen stop,
    collapse row), outages and late starts after t redrawn after t."""
    out = copy.deepcopy([{k: v for k, v in r.items() if k != "world"} for r in bases])
    for r, r0 in zip(out, bases):  # keep the shared world dict (constants) by reference
        r["world"] = r0.get("world")
        if r.get("parent") is not None:
            r["parent"]["world"] = r0["parent"].get("world")
    B = int(lat["BURN"])
    tdall = np.asarray(lat["tday"], float)
    day = np.floor(tdall + 1e-9).astype(_I8)
    rt = int(math.floor(float(t) + _TOL))
    N0 = int(lat.get("N0", lat["N"]))
    step = lat["step"]
    todo = list(out) + [r["parent"] for r in out if r.get("parent") is not None]
    for r in todo:
        if r.get("cls") == "absent":
            continue
        reach = 0
        for lc in r.get("leads", []):
            reach = max(reach, BS.block_amax(step, r["block_hour"]) if lc == "block" else int(lc))
        p0 = B + rt + reach + 1  # not clamped: past the last row nothing is redrawn (bases._path skips p0 >= n)
        pd = int(day[min(p0, len(tdall) - 1)] - day[0] + 1) if p0 < len(tdall) else int(day[-1] - day[0] + 2)
        r["redraw_from"] = {"salt": int(salt), "row": p0, "day": pd}
        rp = r.get("regime_p") or {}
        lo_, hi_ = int(0.2 * N0), int(0.9 * N0)  # the frozen and collapse rows' law, U(0.2, 0.9) N0
        if "stop" in rp and rp["stop"] > rt and rt + 1 >= lo_ and rt + 1 < hi_:  # else the original draw keeps the law
            rp["stop"] = int(g.integers(rt + 1, hi_ + 1))
        if "cp" in rp and rp["cp"] > rt + reach and rt + reach + 1 >= lo_ and rt + reach + 1 < hi_:
            rp["cp"] = int(g.integers(rt + reach + 1, hi_ + 1))
        if r.get("late_start", 0) > rt:
            r["late_start"] = int(g.integers(rt + 1, max(rt + 2, int(0.3 * N0) + 1)))
        r["outages"] = [((int(g.integers(rt + 1, max(rt + 2, N0))) if s0 > rt else s0), L)
                        for s0, L in r.get("outages", ())]
    return out


def _redraw_text(lat, recipe, latP, t, salt, N):
    """realise again on the redrawn padded latent with text's row-level redraw (TX.AFTER = (salt, t)): every draw of
    A, B, C and calendar kinds that nothing issued by t and no effect row before floor(t) has used is drawn again
    (statements after t, occurrences realised after t, stories and releases announced after t with their dates and
    arrivals, C stories' fire or fizzle, length and reversal when the shock row is after t, B issuers' error and
    sub-region noise from the first row no update issued by t forecast), and a thread announced by t goes on from
    the state its earlier statements were made in. Not spliced: statements and watch declarations issued by t and
    the effect rows before floor(t) come out unchanged by construction (gate A checks it)."""
    return TX.realise(None, latP, lat["text"]["streams"], redraw={TX.AFTER: (int(salt), float(t))}, n_keep=N)


def redraw(rng, lat, recipe, t):
    """(lat, recipe) with what no claim visible at t has seen redrawn from t on (module doc; Task 14 fix round 1):
    the unseen latent parts (linear, driver and amplitude parts, with their volatility, regime and jump paths),
    the factor, count uniforms and irregular runs, in the target and its keys; the text realisation's draws nothing
    issued by t has used (text's row-level redraw, _redraw_text); the extraction errors and reactive draws of
    statements after t (spliced in build); the bases' own-error, regime, copy and weak paths and their regime,
    outage and late-start times; the bands' own draws for rows after t (bands.make's redraw_from, in build). Real-series worlds: real.redraw when real.py has it, else the base
    recipes' part only (recipe["redraw"] carries t and the salt for real.build)."""
    g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    salt = int(g.integers(1, 2 ** 31))
    if recipe.get("kind") == "real":
        from eventpfn import real as RL
        if hasattr(RL, "redraw"):
            return RL.redraw(g, lat, recipe, t)
        rec2 = dict(recipe, redraw={"t": float(t), "salt": salt})
        ent = copy.copy(recipe["bases"])
        recs = [e["recipe"] for e in ent if e.get("kind") == "learner" and "recipe" in e]
        if recs:
            new = iter(_redraw_bases(recs, {"BURN": 0, "tday": lat["tday"], "N": lat["N"], "step": lat["step"]},
                                     t, salt, g))
            ent = [dict(e, recipe=next(new)) if e.get("kind") == "learner" and "recipe" in e else e for e in ent]
        rec2["bases"] = ent
        return lat, rec2
    B, N = int(lat["BURN"]), int(lat["N"])
    rt = int(math.floor(float(t) + _TOL))
    row = B + rt
    seen = _seen_parts(lat, recipe["bases"])
    cache = {}
    m = recipe["m"]
    tx = lat["text"]
    if tx["realised"] is not None:
        # the step argument the world was sampled with (None for the mixture: a given step skips latent's step draw
        # and moves its stage draw, so passing recipe["step"] would give another world)
        latP = LT.sample(recipe["lseed"], m, recipe["stage"], step=recipe.get("step_arg"),
                         rows=N + TX.pad_rows(m, lat["step"]))
        latP = _redraw_latent(latP, row, g, seen, cache, B + N)
        text2 = _redraw_text(lat, recipe, latP, t, salt, N)
        lat2 = _trim(latP, N)  # its issuers' error and region noise are the redrawn ones (realise's n_keep trims them)
        lat2["issuer"] = dict(lat2.get("issuer", {}))
        lat2["text"] = {"streams": tx["streams"], "realised": text2}
    else:
        lat2 = _redraw_latent(lat, row, g, seen, cache, B + N)
        lat2["text"] = tx
    pan = lat.get("pan")
    if pan is not None:
        pan2 = dict(pan)
        pan2["worlds"] = [_redraw_latent(w, row, g, seen, cache, B + N) for w in pan["worlds"]]
        lat2["pan"] = pan2
    rec2 = dict(recipe)
    rec2["bases"] = _redraw_bases(recipe["bases"], lat, t, salt, g)
    rec2["redraw"] = {"t": float(t), "salt": salt}
    return lat2, rec2
