"""Independent innovation parts (spec 3.1).

A stochastic component's innovation is the sum of k parts drawn independently, each with its own tails, volatility
path and jumps. Nothing is drawn first and split afterwards. Each part draws from its own random stream, derived
from the world seed and the part's name (plus an optional salt), so one part can be redrawn with every other part
unchanged.

What belongs where. A part's *parameters* (tail df, skew, volatility settings, jump rate and size range) are world
parameters: the caller draws them from its own component stream (`params`) and passes them in `spec`. Everything
drawn over time (the t innovations, the volatility innovations and regime breaks, the jump times and sizes) comes
from the part's stream. So redrawing a part redraws its path with the same law, and the component's scale, which
depends only on parameters, stays fixed.

Units. Each part is `scale * sqrt(w_j) * u_j` with u_j of unit variance in expectation: the diffuse term is the
standardised (centred, unit-variance) skewed t times a volatility path with E[sig^2] = 1, and the jump term is
divided by its expected per-row standard deviation. Variances are therefore in proportion to the weights.
`v8_scale(p)` is the standard deviation v8's own draw of a part with these parameters has (MAD-unit t innovations,
volatility path normalised by its median), so `scale = component_scale(weights, params)` makes a single-part
component the same law as v8's.

Causality. Volatility paths are normalised by constants from the parameters, never by the path: the
stochastic-volatility path by its stationary second moment, the seasonal pattern by its mean square over the phase,
and each regime break's factor by sqrt(E f^2), so E[sig^2] = 1. Every draw over rows takes one value per row from
its own sub-stream, so row t depends on nothing drawn for later rows: a part over n rows is the first n rows of the
same part over more rows. Breaks and jumps given as a count (v8's regimes and level shifts) are placed over the
world's length (`span`), and rows past it get them at the same mean rate. Starting from a state (`continue_from`)
is Task 16.
"""
import hashlib
import math
from functools import lru_cache

import numpy as np
from scipy import integrate, special
from scipy.signal import lfilter

from eventpfn import _helpers as _d

E6 = _d  # self-contained tnoise / logu / _MAD_T helpers


# ================================================================ streams

@lru_cache(maxsize=4096)
def _words(name):
    h = hashlib.sha256(name.encode()).digest()
    return tuple(int.from_bytes(h[i:i + 4], "little") for i in range(0, 16, 4))


def world_seed(rng):
    """The world seed: an int is used as it is; a Generator gives one draw."""
    if isinstance(rng, (int, np.integer)):
        return int(rng)
    return int(rng.integers(2 ** 63))


def stream(seed, name, salt=0):
    """The random stream of `name` in the world `seed`. A different salt redraws that stream only."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(salt), *_words(name)]))


# ================================================================ part parameters

def params(rng, m, kind):
    """One part's parameters, drawn from `rng` (the component's stream) with the manifest's v8_series values.
    kind "noise": v8's innovation (tail df, skew, stochastic volatility, seasonal heteroskedasticity, regimes);
    "gauss": a Gaussian part with no volatility path or jumps (v8's random walk and slow level)."""
    V = m["params"]["v8_series"]
    p = {"df": math.inf, "skew": 0.0, "sv": None, "het": None, "regimes": None, "jump": None, "jump_share": 0.0}
    if kind == "gauss":
        return p
    if kind != "noise":
        raise KeyError(kind)
    p["df"] = float(rng.choice(V["tail_df"]))
    p["skew"] = float(rng.normal(0, V["skew_sd"])) if rng.random() < V["p_skew"] else 0.0
    if rng.random() < V["p_sv"]:
        p["sv"] = (float(rng.uniform(*V["sv_phi"])), float(rng.uniform(*V["sv_amp"])))
    if rng.random() < V["p_het"]:
        p["het"] = (float(rng.uniform(*V["het_amp"])), float(rng.uniform(0, 2 * np.pi)))
    if rng.random() < V["p_regimes"]:
        p["regimes"] = {"count": list(V["regime_count"]), "factor_logu": list(V["regime_factor_logu"])}
    return p


def jump_only(jump):
    """Parameters of a part that is jumps only. jump: {"rate": r} or {"count": [lo, hi]} (jumps over the part's
    rows), "size": "normal" (N(0, s)) or "signed" (+-s), "size_logu": [lo, hi] (s log-uniform per jump)."""
    return {"df": math.inf, "skew": 0.0, "sv": None, "het": None, "regimes": None, "jump": dict(jump),
            "jump_share": 1.0}


# ================================================================ moments

def _mad(df):
    if math.isinf(df):
        return 1.0
    if df not in E6._MAD_T:
        E6.tnoise(np.random.default_rng(0), df, 1)  # fills v8's cache, same value v8 uses
    return E6._MAD_T[df]


@lru_cache(maxsize=4096)
def eps_moments(df, skew):
    """(mean, sd) of v8's innovation: sinh(arcsinh(T / MAD) + skew), T ~ t_df (normal for df = inf)."""
    M = _mad(df)
    if skew == 0:
        return 0.0, (1.0 if math.isinf(df) else math.sqrt(df / (df - 2)) / M)
    if math.isinf(df):
        pdf = lambda t: math.exp(-0.5 * t * t) / math.sqrt(2 * math.pi)
    else:
        lc = special.gammaln((df + 1) / 2) - special.gammaln(df / 2) - 0.5 * math.log(df * math.pi)
        pdf = lambda t: math.exp(lc - (df + 1) / 2 * math.log1p(t * t / df))
    g = lambda t: math.sinh(math.asinh(t / M) + skew)
    m1 = integrate.quad(lambda t: g(t) * pdf(t), -np.inf, np.inf, limit=200)[0]
    m2 = integrate.quad(lambda t: g(t) ** 2 * pdf(t), -np.inf, np.inf, limit=200)[0]
    return m1, math.sqrt(max(m2 - m1 ** 2, 1e-12))


def _logu_m2(lo, hi):
    """E[s^2] for s log-uniform on [lo, hi]."""
    return (hi ** 2 - lo ** 2) / (2 * math.log(hi / lo)) if hi > lo else lo ** 2


def jump_var(jump, span):
    """Expected jump variance per row; a count of jumps is spread over `span` rows."""
    rate = jump["rate"] if "rate" in jump else (sum(jump["count"]) / 2) / span
    return rate * _logu_m2(*jump["size_logu"])


@lru_cache(maxsize=64)
def regime_rms2(count, factor_logu, paths=20_000, grid=500):
    """E[mean(f^2) / median(f)^2] of v8's regime path (breaks at uniform times, each multiplying the scale by a
    log-uniform factor, normalised by the path median): a fixed-seed Monte Carlo, cached."""
    g = np.random.default_rng(0)
    lo, hi = count
    flo, fhi = factor_logu
    out = np.empty(paths)
    t = np.arange(grid) / grid
    for i in range(paths):
        k = int(g.integers(lo, hi + 1))
        tb, lf = g.uniform(0, 1, k), np.log(E6.logu(g, flo, fhi, k))
        ls = (lf[None, :] * (t[:, None] >= tb[None, :])).sum(1)
        out[i] = np.mean(np.exp(2 * (ls - np.median(ls))))
    return float(out.mean())


def vol_ratio(p):
    """v8's rms / median of a part's volatility path: SV exp(amp^2), seasonal sqrt(I0(2 amp)), regimes
    sqrt(regime_rms2); 1 for a part with no volatility path."""
    r = 1.0
    if p["sv"] is not None:
        r *= math.exp(p["sv"][1] ** 2)
    if p["het"] is not None:
        r *= math.sqrt(special.i0(2 * p["het"][0]))
    if p["regimes"] is not None:
        r *= math.sqrt(regime_rms2(tuple(p["regimes"]["count"]), tuple(p["regimes"]["factor_logu"])))
    return r


def v8_scale(p, span):
    """The standard deviation of v8's own draw of a part with parameters p: MAD-unit t innovations on a volatility
    path normalised by its median (eps sd times vol_ratio), or the jumps' sd."""
    if p["jump_share"] >= 1:
        return math.sqrt(jump_var(p["jump"], span))
    return eps_moments(p["df"], p["skew"])[1] * vol_ratio(p)


def component_scale(weights, plist, span):
    """Scale that gives each part v8's variance for its parameters on average: sqrt(sum_j w_j v8_scale_j^2)."""
    return math.sqrt(sum(w * v8_scale(p, span) ** 2 for w, p in zip(weights, plist)))


# ================================================================ draw
# Every draw over rows takes one value per row from its own sub-stream ("<name>#<what>"), so a part over n rows is
# the first n rows of the same part over more rows. Breaks and jumps given as a count are placed uniformly over the
# first `span` rows (v8's law over the world's length); rows past the span get them at the same mean rate.

def _sub(seed, name, salt, what):
    return stream(seed, f"{name}#{what}", salt)


def _breaks(seed, name, salt, what, n, span, count, draw_size):
    """Values at break rows: `count` [lo, hi] breaks uniform on [0, span), then a mean-rate Bernoulli past the span.
    draw_size(sub, k) gives k break sizes, drawing from sub(label) streams. Returns (rows, sizes) with rows < n."""
    g = _sub(seed, name, salt, what)
    k = int(g.integers(count[0], count[1] + 1))
    idx = g.integers(0, span, k) if span > 0 else np.zeros(0, int)
    v = draw_size(lambda lab: _sub(seed, name, salt, f"{what}/{lab}"), k)
    keep = idx < n
    idx, v = idx[keep], v[keep]
    if n > span:
        extra = n - span
        hit = _sub(seed, name, salt, what + "+").random(extra) < (sum(count) / 2) / max(span, 1)
        vb = draw_size(lambda lab: _sub(seed, name, salt, f"{what}+/{lab}"), extra)
        idx, v = np.r_[idx, span + np.flatnonzero(hit)], np.r_[v, vb[hit]]
    return idx.astype(int), v


def _vol(seed, name, salt, p, n, span, tday, het_period):
    lsig = np.zeros(n)
    if p["sv"] is not None:
        phi, amp = p["sv"]
        e = _sub(seed, name, salt, "sv").normal(0, 1, n)
        lsig += lfilter([1], [1, -phi], e) * amp * math.sqrt(1 - phi ** 2) - amp ** 2
    if p["het"] is not None:
        amp, ph = p["het"]
        lsig += amp * np.sin(2 * np.pi * np.asarray(tday)[:n] / het_period + ph) - 0.5 * math.log(special.i0(2 * amp))
    if p["regimes"] is not None:
        flo, fhi = p["regimes"]["factor_logu"]
        lnorm = 0.5 * math.log(_logu_m2(flo, fhi))
        idx, lf = _breaks(seed, name, salt, "reg", n, span, p["regimes"]["count"],
                          lambda sub, k: np.log(E6.logu(sub("f"), flo, fhi, k)) - lnorm)
        steps = np.zeros(n)
        np.add.at(steps, idx, lf)
        lsig += np.cumsum(steps)
    return np.exp(lsig)


def _size(jump, sub, k):
    """k jump sizes: magnitudes and signs (or normal draws) from separate per-row sub-streams."""
    s = E6.logu(sub("mag"), *jump["size_logu"], k)
    if jump["size"] == "normal":
        return sub("z").normal(0, 1, k) * s
    if jump["size"] == "signed":
        return sub("sign").choice([-1, 1], k) * s
    raise KeyError(jump["size"])


def _jumps(seed, name, salt, jump, n, span):
    J = np.zeros(n)
    if "rate" in jump:
        hit = _sub(seed, name, salt, "jmask").random(n) < jump["rate"]
        v = _size(jump, lambda lab: _sub(seed, name, salt, f"jrate/{lab}"), n)
        J[hit] = v[hit]
        return J
    idx, v = _breaks(seed, name, salt, "jcount", n, span, jump["count"], lambda sub, k: _size(jump, sub, k))
    np.add.at(J, idx, v)
    return J


def draw(rng, n, k, weights, spec, info=None):
    """k innovation parts over n rows (k x n), drawn independently.

    rng: the world seed (int) or a Generator that gives it. weights: k non-negative numbers, variances in proportion
    to them (normalised to sum 1). spec: {"parts": k parameter dicts (params / jump_only), "names": k unique part
    names (default "p0".."p{k-1}"), "scale": the component's standard deviation (default 1), "span": rows over which
    counted breaks and jumps are placed (default n; latent passes the world's length), "tday": time in days of each
    row (needed by a seasonal volatility pattern), "het_period": its period in days, "salt": {name: int} to redraw
    named parts}. info: a dict that receives "sig" (k x n, each part's conditional sd of its diffuse term, in the
    part's units) and "jumps" (k x n, its jump term).

    Row t of every part depends only on draws for rows <= t and on `span`: draw(.., n) equals the first n rows of
    draw(.., n2) for n2 > n with the same spec."""
    seed = world_seed(rng)
    names = list(spec.get("names") or [f"p{j}" for j in range(k)])
    plist = spec["parts"]
    if len(names) != k or len(plist) != k or len(set(names)) != k:
        raise ValueError("spec needs k parts and k unique names")
    w = np.asarray(weights, float)
    if w.shape != (k,) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be k non-negative numbers, not all zero")
    w = w / w.sum()
    scale = float(spec.get("scale", 1.0))
    span = int(spec.get("span") or n)
    salt = spec.get("salt") or {}
    out = np.zeros((k, n))
    sig_all, jmp_all = np.zeros((k, n)), np.zeros((k, n))
    for j, (name, p) in enumerate(zip(names, plist)):
        sl = salt.get(name, 0)
        s = scale * math.sqrt(w[j])
        q = float(p["jump_share"])
        if q < 1:
            df = p["df"]
            g = _sub(seed, name, sl, "eps")
            eps = g.normal(0, 1, n) if math.isinf(df) else E6.tnoise(g, df, n)
            if p["skew"] != 0:
                eps = np.sinh(np.arcsinh(eps) + p["skew"])
            mu, sd = eps_moments(df, p["skew"])
            sig = _vol(seed, name, sl, p, n, span, spec.get("tday"), spec.get("het_period", 1.0))
            sig_all[j] = s * math.sqrt(1 - q) * sig
            out[j] = sig_all[j] * (eps - mu) / sd
        if p["jump"] is not None and q > 0:
            jmp_all[j] = s * math.sqrt(q) * _jumps(seed, name, sl, p["jump"], n, span) / math.sqrt(jump_var(p["jump"], span))
            out[j] += jmp_all[j]
    if info is not None:
        info.update(sig=sig_all, jumps=jmp_all, names=names, weights=w, scale=scale, span=span)
    return out


def dirichlet_weights(rng, m, k):
    """Part weights for k parts: Dirichlet with the manifest's alpha."""
    if k == 1:
        return np.ones(1)
    return rng.dirichlet(np.full(k, float(m["params"]["parts"]["dirichlet_alpha"])))


def n_parts(rng, m):
    lo, hi = m["params"]["parts"]["n_range"]
    return int(rng.integers(lo, hi + 1))
