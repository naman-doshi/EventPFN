"""Forecasts held by an observer (spec 3.1): the one definition every base, text issuer and re-run uses.

An observer sees some innovation parts exactly and the rest not at all. Its forecast of row t, issued with issue age
a (it knows every row up to t - a, so a one-row-ahead forecast has a = 1 and the row's own innovation is never
known), is

    what was predictable at the issue time  +  the later innovations of the parts it sees  +  its own error.

For a linear component, values_t = g_t * sum_j psi_j e_{t-j} with psi the impulse response of ma / ar and e the sum
of the parts. The part of it not known at issue is the innovations of rows t - a + 1 .. t, and of those the observer
lacks only the unseen parts', so

    forecast_t = values_t - g_t * sum_{j < a} psi_j u_{t-j},     u = the sum of the unseen parts.

The predictable part is the conditional mean: every part has mean zero. Nothing in it depends on randomness after
the issue except through the seen parts (and the gain g, which multiplies the whole component and, for outliers,
multiplies a predictable part that is exactly zero). Any initial filter state is in `values` and so counts as known.

A seasonal amplitude walk (values = profile * exp(s), s the cumulated parts) gives the conditional mean of the
lognormal: profile * exp(s_t - U_t + V_t / 2), with U_t the unseen increments of rows t - a + 1 .. t and V_t their
expected variance (scale^2 * the unseen weights per row). The correction is exact for Gaussian parts, which are what
the walk has. A deterministic component is known at every issue.

A driver (Task 4; kind "driver") has values g_t * f(d_t): d the driver, a sum of linear sub-processes (each with its
own filter and parts) and a deterministic part, f its response. Its held forecast is the conditional mean of the
response, E[g_t f(dhat_t + U_t)] with dhat_t the held forecast of d (exact, as for a linear component) and U_t ~ N(0,
V_t), V_t the expected variance of the unseen innovations of rows t - a + 1 .. t (sum_{j < a} psi_j^2 times each
unseen part's expected variance per row). This is exact for a linear response, and for a nonlinear one when the
unseen parts are Gaussian; for jumps or spells it is the Gaussian approximation. `driver_forecast` gives dhat itself
(the forecast of the driver a base or issuer holds).

`comp` is one component (latent.sample()["comp"][name]) or a world's whole comp dict. Parts in `sees` are given by
index or by name ("noise/p1"); on a whole world, indices run over the parts of every component in dict order.
"""
import math

import numpy as np
from scipy.signal import fftconvolve, lfilter

from eventpfn.latent import driver_contrib, respond
from eventpfn.steps import STEPS

_FIR_DIRECT = 256  # FIR lengths up to this use lfilter, longer ones an FFT convolution
_TOL = 1e-6        # rows: issue times on a row boundary, to float error


# ================================================================ inputs

def _is_component(c):
    return isinstance(c, dict) and "parts" in c and "kind" in c


def _components(comp):
    if _is_component(comp):
        return [comp]
    if isinstance(comp, dict) and all(_is_component(c) for c in comp.values()):
        return list(comp.values())
    raise TypeError("comp must be a component or a dict of components")


def _masks(comps, sees):
    """Per component, a boolean mask of the parts the observer sees."""
    names = [nm for c in comps for nm in _names(c)]
    index = {nm: i for i, nm in enumerate(names)}
    flat = np.zeros(len(names), bool)
    for s in sees:
        if isinstance(s, str):
            if s not in index:
                raise KeyError(f"no part named {s!r}")
            flat[index[s]] = True
        elif isinstance(s, (int, np.integer)) and not isinstance(s, bool):
            if not 0 <= s < len(names):
                raise IndexError(f"part index {s} out of range ({len(names)} parts)")
            flat[s] = True
        else:
            raise TypeError(f"a part is an index or a name, not {s!r}")
    out, i = [], 0
    for c in comps:
        k = len(c["parts"])
        out.append(flat[i:i + k])
        i += k
    return out


def _names(c):
    k = len(c["parts"])
    nm = list(c.get("names") or [f"p{j}" for j in range(k)])
    if len(nm) != k:
        raise ValueError("a component needs one name per part")
    return nm


def _ages(issue_age, n):
    """issue_age as an int (constant) or an int array over the n rows; every age >= 1."""
    a = np.asarray(issue_age)
    if a.ndim == 0:
        a = a.reshape(1)
    elif a.shape != (n,):
        raise ValueError(f"issue_age must be a scalar or cover the {n} rows")
    if a.dtype.kind == "f":
        if not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
            raise ValueError("issue ages are whole rows")
        a = a.astype(np.int64)
    elif a.dtype.kind not in "iu":
        raise ValueError("issue ages are whole rows")
    if np.any(a < 1):
        raise ValueError("an issue age is at least 1 row: a row's own innovation is never known at its issue")
    a = a.astype(np.int64)
    if np.all(a == a[0]):
        return int(a[0])
    return a


def _error(own_error, n):
    if own_error is None:
        return 0.0
    e = np.asarray(own_error, float)
    if e.ndim == 0:
        return float(e)
    if e.shape != (n,):
        raise ValueError(f"own_error must be a scalar or cover the {n} rows")
    return e


# ================================================================ the innovations not known at issue

def _psi(ma, ar, L):
    imp = np.zeros(L)
    imp[0] = 1.0
    return lfilter(ma, ar, imp)


def _fir(psi, u):
    if len(psi) <= _FIR_DIRECT:
        return lfilter(psi, [1.0], u)
    return fftconvolve(u, psi)[:len(u)]


def recent(ma, ar, u, age):
    """sum_{j < a_t} psi_j u_{t-j} (u before row 0 is zero): the response at row t to the innovations u of rows
    t - a_t + 1 .. t, psi the impulse response of ma / ar. age: an int or an int array over the rows."""
    ma, ar, u = np.asarray(ma, float), np.asarray(ar, float), np.asarray(u, float)
    n = len(u)
    if isinstance(age, int):
        return _fir(_psi(ma, ar, min(age, n)), u)
    # per-row ages: the response U to all of u, less its free response from the state after the row known last
    U = lfilter(ma, ar, u)
    nz = max(len(ar), len(ma)) - 1
    if nz == 0:  # no memory: only the row's own innovation
        return U
    t = np.arange(n)
    last = t - age
    order = np.argsort(last, kind="stable")
    ls = last[order]
    cut = np.flatnonzero(np.diff(ls)) + 1
    pred = np.zeros(n)
    zi, pos = np.zeros(nz), 0
    for grp in np.split(order, cut):
        s = int(last[grp[0]])
        if s < 0:  # issued before the first row: nothing of u is known
            continue
        if s + 1 > pos:
            _, zi = lfilter(ma, ar, u[pos:s + 1], zi=zi)
            pos = s + 1
        H = int(grp.max()) - s
        free = lfilter(ma, ar, np.zeros(H), zi=zi)[0]
        pred[grp] = free[grp - s - 1]
    return U - pred


# ================================================================ the forecast

def _one(c, seen, age, n):
    kind = c["kind"]
    if kind == "deterministic" or np.all(seen):
        return np.asarray(c["values"], float).copy()
    X = np.asarray(c["parts"], float)
    u = X[~seen].sum(0)
    if kind == "linear":
        S = recent(c["ma"], c["ar"], u, age)
        g = 1.0 if c.get("gain") is None else np.asarray(c["gain"], float)
        return c["values"] - g * S
    if kind == "amplitude":
        if not (np.allclose(c["ar"], [1.0, -1.0]) and np.allclose(c["ma"], [1.0])):
            raise ValueError("an amplitude component is a walk: ar [1, -1], ma [1]")
        S = recent([1.0], [1.0, -1.0], u, age)
        w = np.asarray(c["weights"], float)
        v = float(c["scale"]) ** 2 * float(w[~seen].sum())  # expected variance per row of the unseen increments
        V = v * np.minimum(age, np.arange(n) + 1)
        return np.asarray(c["profile"], float) * np.exp(np.asarray(c["state"], float) - S + 0.5 * V)
    if kind == "driver":
        dhat, V = _driver_mean(c, seen, age, n)
        return np.asarray(c["gain"], float) * expect(c["resp"], dhat, np.sqrt(V))
    raise KeyError(f"no held forecast for a component of kind {kind!r}")


_GH = np.polynomial.hermite.hermgauss(40)


def expect(resp, mu, sd):
    """E[f(mu + sd Z)], Z standard normal, for a driver response (latent.respond): closed forms for linear, hinge,
    v_shape and step, 40-node Gauss-Hermite for saturating; sd = 0 gives f(mu)."""
    mu, sd = np.broadcast_arrays(np.asarray(mu, float), np.asarray(sd, float))
    k, s, kind = resp["k"], resp["sign"], resp["kind"]
    pos = sd > 0
    sdp = np.where(pos, sd, 1.0)
    if kind == "linear":
        return s * (mu - k)
    if kind == "saturating":
        x, w = _GH
        v = sum(wi * np.tanh((mu + math.sqrt(2) * sd * xi - k) / resp["w"]) for xi, wi in zip(x, w)) / math.sqrt(math.pi)
        return s * v
    from scipy.special import ndtr
    phi = lambda z: np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    if kind == "hinge":
        mp = s * (mu - k)
        z = mp / sdp
        return np.where(pos, mp * ndtr(z) + sd * phi(z), np.maximum(mp, 0.0))
    if kind == "v_shape":
        dl = mu - k
        z = dl / sdp
        return s * np.where(pos, dl * (1 - 2 * ndtr(-z)) + 2 * sd * phi(z), np.abs(dl))
    if kind == "step":
        return s * np.where(pos, ndtr((mu - k) / sdp), (mu > k).astype(float))
    raise KeyError(f"unknown response {kind!r}")


def _driver_mean(c, seen, age, n):
    """(dhat, V): the held forecast of a driver's d and the expected variance of its unseen recent innovations."""
    X, pv = np.asarray(c["parts"], float), np.asarray(c["pvar"], float)
    dhat, V = np.asarray(c["d"], float).copy(), np.zeros(n)
    k = np.minimum(age, np.arange(n) + 1)
    for sub in c["subs"]:
        idx = np.asarray(sub["idx"], int)
        un = idx[~seen[idx]]
        if len(un) == 0:
            continue
        dhat -= recent(sub["ma"], sub["ar"], X[un].sum(0), age)
        c2 = np.cumsum(_psi(np.asarray(sub["ma"], float), np.asarray(sub["ar"], float), int(np.max(k))) ** 2)
        V += float(pv[un].sum()) * c2[k - 1]
    return dhat, V


def driver_forecast(c, sees, issue_age, own_error=None):
    """The held forecast of a driver's own value d (not of its effect on the series): what was predictable at the
    issue time plus the later innovations of the parts in `sees`, plus own_error. c: a driver component
    (latent.sample()["comp"]["drv<i>"]); sees: its parts by index or name."""
    if c.get("kind") != "driver":
        raise TypeError("driver_forecast takes a driver component")
    n = len(c["values"])
    age = _ages(issue_age, n)
    seen = _masks([c], sees)[0]
    return _driver_mean(c, seen, age, n)[0] + _error(own_error, n)


def forecast(comp, sees, issue_age, own_error):
    """An observer's forecast of a component (or, given a world's comp dict, of the latent series x = the sum of its
    components): what was predictable at the issue time, plus the later innovations of the parts in `sees`, plus
    `own_error`.

    comp: a component of latent.sample()["comp"], or that whole dict. sees: the parts the observer sees, by index or
    by name. issue_age: rows from the row known last to the row forecast (>= 1), an int or an int array over the
    rows (block_age gives one). own_error: None, a scalar, or an array over the rows, added once.
    Returns an array over the component's rows (BURN + N for a latent world)."""
    comps = _components(comp)
    n = len(comps[0]["values"])
    if any(len(c["values"]) != n for c in comps):
        raise ValueError("components cover different rows")
    age = _ages(issue_age, n)
    out = np.zeros(n)
    for c, seen in zip(comps, _masks(comps, sees)):
        out += _one(c, seen, age, n)
    return out + _error(own_error, n)


def block_age(tday, step, issue_hour):
    """Issue ages of a block forecast issued once a day at `issue_hour` (hours, minutes as fractions) for the whole
    next day: a row of day D (floor of its start time in days) is forecast at D - 1 + issue_hour / 24, from every row
    complete by then. The age is the row's index less that of the last complete row, so it is also the lead in rows
    when the issue is on a row boundary. Returns an int array over the rows."""
    if step not in STEPS:
        raise KeyError(f"unknown step {step!r}")
    issue_hour = float(issue_hour)
    if not 0 <= issue_hour < 24:
        raise ValueError("issue_hour is in [0, 24)")
    dt = STEPS[step]
    tday = np.asarray(tday, float)
    day = np.floor(tday + _TOL * dt)
    issue = day - 1 + issue_hour / 24
    # row r is complete at the issue iff its end tday_r + dt <= issue; rows run back from t in steps of dt
    return (np.ceil((tday - issue) / dt - _TOL) + 1).astype(np.int64)


# ================================================================ shares of the news

def news(comp, sees, h, rows=None):
    """The share of the h-step unpredictable part held in the parts `sees`: for each part, the mean square over
    `rows` of its contribution to the innovations of rows t - h + 1 .. t at row t (g_t * sum_{j < h} psi_j x_{t-j};
    for an amplitude walk, to first order, profile_t * exp(s_{t-h}) * the part's increments), as a share of the sum
    over every part. Realised values, as latent.one_step_news, which this equals at h = 1.

    comp: a component or a world's comp dict. rows: a slice or index of rows to average over (a latent world's scored
    rows are slice(BURN, None)); None takes every row."""
    if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1:
        raise ValueError("h is a whole number of rows, at least 1")
    h = int(h)
    comps = _components(comp)
    tot = seen_tot = 0.0
    for c, seen in zip(comps, _masks(comps, sees)):
        if c["kind"] == "deterministic" or len(c["parts"]) == 0:
            continue
        if c["kind"] == "driver":  # contributions through the response, gain_t * (f(d_t) - f(d_t - r_t))
            for j in range(len(c["parts"])):
                con = driver_contrib(c, j, h)
                ms = float(np.mean((con if rows is None else con[rows]) ** 2))
                tot += ms
                if seen[j]:
                    seen_tot += ms
            continue
        X = np.asarray(c["parts"], float)
        n = X.shape[1]
        if c["kind"] == "linear":
            psi = _psi(np.asarray(c["ma"], float), np.asarray(c["ar"], float), min(h, n))
            f = 1.0 if c.get("gain") is None else np.asarray(c["gain"], float)
        elif c["kind"] == "amplitude":
            psi = np.ones(min(h, n))
            st = np.asarray(c["state"], float)
            f = np.asarray(c["profile"], float) * np.exp(np.r_[np.zeros(min(h, n)), st[:n - h]] if h < n
                                                         else np.zeros(n))
        else:
            raise KeyError(f"no news share for a component of kind {c['kind']!r}")
        f = np.broadcast_to(f, (n,))
        for j in range(len(X)):
            con = f * _fir(psi, X[j])
            ms = float(np.mean((con if rows is None else con[rows]) ** 2))
            tot += ms
            if seen[j]:
                seen_tot += ms
    return 0.0 if tot <= 0 else seen_tot / tot
