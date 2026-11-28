"""The factor panel (spec 3.7): the other keys of a panel world, built on the common factor that latent.sample drew
with the target (lat["panel"], Task 4), and the pooled learner that is the panel's base.

Spec 3.7: "Each key, the target included, is `loading x common factor + its own component`. The key's own share of
variance is U(0.05, 0.95). 2-40 other keys, log-uniform. [...] Drivers and text are shared with per-key gains."
Spec 3.8: "Other keys on real series are other series of the same dataset on the same timestamps."

Each other key k is a latent world of its own (latent.sample(..., key=...)) on the target's step, family, drawn
length and timestamps, from its own seed:
  own part   every structural component the target has a law for (trend, changepoints, walks, seasonality, shifts,
             noise, outliers, calendar, the family's components, sub-hourly structure), drawn independently with the
             target's laws; its own observation map (its own count uniforms on count worlds), rounding, stale,
             missing runs and gaps (drawn within the drawn length N0, as the target's are; rows past N0 have none);
  factor     loads_k * F, F the target's factor unlagged (the target lags it by lag0, so every key leads it), with
             loads_k^2 / psi2(F) = (1 - s_k) / s_k * (the key's own non-driver one-step news), s_k ~ U(own_share): the
             key's own share of one-step news, measured as the target's is (latent._panel);
  drivers    each of the target's driver components times a per-key gain a_ki ~ U(panel_key.driver_gain);
  text       the target's text effects (latent units) times a per-key gain b_k ~ U(panel_key.text_gain);
  seasonal   in a share panel_key.shared_seasonal_share of panels (stream "panel:seas") every key carries the
             target's seasonal and calendar components times a gain ~ U(panel_key.shared_seasonal_gain) (stream
             "panel:key<k>:seas") instead of its own (Task 22: real panels share the calendar; transit's keys' one-row
             changes correlate at 0.99, the prior's p99 was 0.88);
  late start with probability panel_key.late_start_share a key's rows before frac x N0 are missing, frac
             log-uniform on panel_key.late_start_frac_logu (Task 22: the rate of corpus v3's sibling keys, 1.0%;
             their late fractions ran 0.0002 to 0.79), from the stream "panel:key<k>:late".
In "equal" panels F has the target's own filter; in "zero" panels the target does not load on F, the keys do.

Public interface:
  sample(rng, m, lat) -> dict | None                     None when the world has no panel
  keys(lat, pan, recipe, upto=None, effects=None, target=None) -> list[dict]
  pooled_base(Y, tday, step, recipe, rng) -> (K, n)      one walk-forward learner fitted across all series in Y
  KEY_ROWS = 4; key_rows(n, fixed=None) -> list[int]     which of n other keys are claims row by row (the rest are
                                                         in the truth only); world, real, realrows and eventpfn9_eval

Randomness: the panel seed's stream "panel:G" gives G; "panel:key<k>" gives key k's own share and gains;
"panel:key<k>:world" gives key k's world seed, whose parts draw from their own named streams. Every per-row draw
takes one value per row and the constants are tied to the drawn length (lat["N0"]), so a key's value on row t is
unchanged when the world is cut or extended after t (latent.sample(rows=...)) or `upto` cuts it.
"""
import hashlib
import math

import numpy as np

from eventpfn import latent as LT
from eventpfn import learners as LR
from eventpfn import parts as P

E6 = P.E6
KEY_ROWS = 4  # other keys as claims row by row (spec 4.4) = memory.MAX_KEYS; the rest only through derived.peers


def key_rows(n, fixed=None):
    """Which of n other keys a claim set shows claim by claim (truth and base, quantities 1, 2, ... in the order
    returned); every other key is in the claim set's truth only, so derived.peers averages all n. At most KEY_ROWS.

    The training rule: a world's keys come in an order that says nothing about them (a synthetic world's are iid
    draws; a real world's a uniform random subset of the window's siblings), and the first KEY_ROWS are shown. So
    fixed=None (world.build, real.build): the first min(n, KEY_ROWS), in the order given.

    A real dataset's keys are a fixed list whose order does say something (alphabetical regions or coins), and
    every key's claim set would show the same few. fixed=(dataset, key) (realrows.claim set, eventpfn9_eval.key_claim_set):
    a uniform random order of the n others, from a seed fixed per (dataset, key), and its first KEY_ROWS; the
    shown keys are then a uniform random subset, as in training, drawn independently per key, and the same in
    every run and in both callers. Indices into the n others (the key's own series left out), in drawn order."""
    n = int(n)
    if fixed is None or n == 0:
        return list(range(min(n, KEY_ROWS)))
    ds, k = fixed
    h = int.from_bytes(hashlib.blake2b(f"key_rows|{ds}|{int(k)}".encode(), digest_size=8).digest(), "little")
    return [int(j) for j in np.random.default_rng(h).permutation(n)[:KEY_ROWS]]


def _G(seed, m):
    lo, hi = m["params"]["panel_keys"]
    g = P.stream(seed, "panel:G")
    return int(min(hi, math.floor(float(E6.logu(g, float(lo), float(hi) + 1.0)))))  # log-uniform integers lo..hi


def sample(rng, m, lat):
    """The other keys of a panel world (None when lat has no panel). rng: an int seed or a Generator (one draw), or
    None for the world's own seed. Returns
      G           number of other keys (panel_keys, log-uniform on the integers)
      worlds      [G] each key's latent world (latent.sample dict: x, comp, obs, irreg, panel = {key: True, loads,
                  own_share, news0, ...}, drivers = the target's drivers with gain times a_ki and key_gain a_ki)
      loads       (G,) each key's loading on F
      own_share   (G,) each key's own share s_k of one-step news
      drv_gain    (G, number of target drivers) a_ki, columns in lat["drivers"] order
      text_gain   (G,) b_k
      carries     [G] for the information labels (Task 14, gate B): per key, the target driver parts it carries,
                  [{"driver": name, "parts": the driver's part names in lat["comp"], "gain": a_ki}] (a_ki > 0 for
                  every driver, so every key carries every target driver); a panel cell is redundant only where the
                  target's bases already see these drivers
      kind, lag0  copied from lat["panel"]; seed: the panel seed."""
    pan = lat.get("panel")
    if pan is None:
        return None
    seed = lat["seed"] if rng is None else P.world_seed(rng)
    PK = m["params"]["panel_key"]
    G = _G(seed, m)
    drv = list(lat.get("drivers") or ())
    worlds, shares, dg, tg, carries = [], [], [], [], []
    near = bool(pan.get("near", False))  # Task 22: near-identical keys (latent._panel draws it with the target)
    shared = bool(P.stream(seed, "panel:seas").random() < float(PK.get("shared_seasonal_share", 0.0))) or near
    gr = PK["near_gain"] if near else None
    for k in range(G):
        g = P.stream(seed, f"panel:key{k}")
        s = float(g.uniform(*(PK["near_own_share"] if near else m["params"]["own_share"])))
        a = [float(g.uniform(*(gr or PK["driver_gain"]))) for _ in drv]
        b = float(g.uniform(*(gr or PK["text_gain"])))
        wseed = int(P.stream(seed, f"panel:key{k}:world").integers(2 ** 63))
        sg = float(P.stream(seed, f"panel:key{k}:seas").uniform(*(gr or PK["shared_seasonal_gain"]))) if shared else None
        w = LT.sample(wseed, m, rows=lat["N"], key={"target": lat, "own_share": s, "drv_gain": a, "seas_gain": sg})
        gl = P.stream(seed, f"panel:key{k}:late")  # its own stream: no other draw moves
        if gl.random() < float(PK.get("late_start_share", 0.0)):  # Task 22: a key listed after the world starts
            fr = float(E6.logu(gl, *PK["late_start_frac_logu"]))  # (corpus v3 siblings: 1.0% of keys)
            w["irreg"] = dict(w["irreg"], missing=list(w["irreg"]["missing"]) + [(0, max(1, round(fr * int(w["N0"]))))])
        worlds.append(w)
        shares.append(s)
        dg.append(a)
        tg.append(b)
        carries.append([{"driver": d["name"], "parts": list(lat["comp"][d["name"]]["names"]), "gain": ai}
                        for d, ai in zip(drv, a)])
    return {"G": G, "worlds": worlds, "loads": np.array([w["panel"]["loads"] for w in worlds]),
            "own_share": np.array(shares), "drv_gain": np.array(dg, float).reshape(G, len(drv)),
            "text_gain": np.array(tg), "carries": carries, "kind": pan["kind"], "lag0": pan["lag0"], "seed": seed}


def _effects(lat, effects):
    if effects is None:
        return None
    B, N = lat["BURN"], lat["N"]
    e = np.asarray(effects, float)
    if len(e) == N:
        e = np.r_[np.zeros(B), e]
    if len(e) != B + N:
        raise ValueError("effects must cover N or BURN + N rows")
    return e


def _recipe(recipe):
    r = dict(kind="ridge", window=None, lead=1, start=0, stop=None, min_count=0, calendar=True)
    r.update(recipe)
    if "refit_rows" not in r:
        raise ValueError("recipe needs refit_rows")
    return r


def pooled_base(Y, tday, step, recipe, rng):
    """One walk-forward learner (learners.walk_forward) fitted across all K series in Y (K, n) at once, so a fit
    made at refit time r trains on every series' rows before r, and serves every series. Each series gets its own
    features (learners.features at min_age = lead); rows are interleaved by time (stacked row t K + k), and the
    schedule (refit_rows, window, start, stop) and lead are mapped onto the stacked rows so that each series sees
    exactly the fits a single-series walk_forward on the same schedule would. No key indicator: a global model.
    learners' min_train_rows (20) counts stacked rows, so a refit needs 20 usable rows across all keys (ceil(20 / K)
    time rows when every key is present), the same number of training rows a single-series fit needs.
    recipe: kind ("ridge" | "piecewise"), refit_rows, window (None: expanding), lead (1), start (0), stop (None),
    min_count (0), calendar (True). Returns the (K, n) forecasts, nan before the first fit.

    Each series is fitted in its own units (Task 22): centred on the median and scaled by 1.4826 MAD (else the sd)
    of its finite rows before the first fit (row `start`, or `refit_rows` when start is 0; no forecast exists before
    it, so this is causal), and its forecasts mapped back. On raw stacked series, keys whose scales differ by orders
    of magnitude got forecasts at the other keys' scale (outcomes of 1e5 in a key's own frame, gate C). A series
    with fewer than 8 such rows (a late start) keeps its raw units."""
    r = _recipe(recipe)
    Y = np.atleast_2d(np.asarray(Y, float))
    K, n = Y.shape
    L = int(r["lead"])
    r0 = min(n, int(r["start"]) if int(r["start"]) > 0 else int(r["refit_rows"]))
    cen, scl = np.zeros(K), np.ones(K)
    for k in range(K):
        v = Y[k, :r0]
        v = v[np.isfinite(v)]
        if len(v) >= 8:
            c = float(np.median(v))
            s = 1.4826 * float(np.median(np.abs(v - c)))
            s = s if s > 0 else float(np.std(v))
            if s > 0:
                cen[k], scl[k] = c, s
    Y = (Y - cen[:, None]) / scl[:, None]
    Fs = [LR.features(Y[k], tday, step, min_age=L, calendar=r["calendar"]) for k in range(K)]
    X = np.empty((n * K, Fs[0].shape[1]))
    ys = np.empty(n * K)
    for k in range(K):
        X[k::K] = Fs[k]
        ys[k::K] = Y[k]
    X = LR.Features(X, Fs[0].layout)
    fc, _ = LR.walk_forward(X, ys, int(r["refit_rows"]) * K, None if r["window"] is None else int(r["window"]) * K,
                            r["kind"], rng, min_count=int(r["min_count"]), lead=(L - 1) * K + 1,
                            start=int(r["start"]) * K, stop=None if r["stop"] is None else int(r["stop"]) * K)
    return np.stack([cen[k] + scl[k] * fc[k::K] for k in range(K)])


def keys(lat, pan, recipe, upto=None, effects=None, target=None):
    """Each other key's series and pooled-learner base over the scored rows [0, upto) (default all N).
    effects: the target's text effects in latent units (N or BURN + N rows), shared with per-key gains. target: the
    target's observed series over the same rows; when given, the target is one more series in the pooled fit (the
    panel's base is one learner across all keys) and a last dict with target=True carries its pooled base.
    recipe: the pooled learner (see pooled_base); recipe["rng"] (a Generator) or recipe["seed"] seeds the piecewise
    learner's partition, else the panel seed's "panel:pooled" stream. Returns, per other key k:
      key, x (latent over BURN + upto rows, effects included), y (observed: latent.compose of the key's world, its
      irregularities applied), base (the pooled forecast at recipe's lead), load, own_share, carries."""
    B, N = lat["BURN"], lat["N"]
    U = N if upto is None else int(upto)
    if not 0 <= U <= N:
        raise ValueError("upto must be in [0, N]")
    n = B + U
    eff = _effects(lat, effects)
    out = []
    for k, w in enumerate(pan["worlds"]):
        ek = None if eff is None else pan["text_gain"][k] * eff
        x = w["x"][:n] if ek is None else w["x"][:n] + ek[:n]
        y = LT.compose(w, ek)[:U]
        out.append({"key": k, "x": x, "y": y, "load": float(pan["loads"][k]),
                    "own_share": float(pan["own_share"][k]), "carries": pan["carries"][k]})
    Y = [d["y"] for d in out]
    if target is not None:
        t = np.asarray(target, float)
        if len(t) < U:
            raise ValueError("target must cover the upto rows")
        Y.append(t[:U])
    r = dict(recipe)
    rng = r.pop("rng", None)
    if rng is None:
        rng = (np.random.default_rng(r.pop("seed")) if "seed" in r
               else P.stream(pan["seed"], "panel:pooled"))
    r.pop("seed", None)
    if U == 0 or not Y:
        bases = np.full((len(Y), U), np.nan)
    else:
        bases = pooled_base(np.vstack(Y), lat["tday"][B:n], lat["step"], r, rng)
    for d, b in zip(out, bases):
        d["base"] = b
    if target is not None:
        out.append({"key": "target", "target": True, "y": Y[-1], "base": bases[-1]})
    return out
