"""Bands (spec 3.5): the 5% and 95% points a base's publisher states around its forecast.

One band per (base, lead class), each made from that lead class's run (bases.make returns one run per lead class).
Four kinds, drawn per band from the manifest's `band` shares:

  cond   The base's own conditional scale. log(|residual| + delta) is regressed (ridge on standardised columns) on
         the hour of day (two Fourier harmonics, sub-daily steps), each driver forecast the base holds and its square,
         the base's event flags, and the log trailing RMS of its residuals ("recent absolute residuals"). The 5% and
         95% points are the fitted scale times the empirical quantiles of the standardised residuals of the fit.
         Learners: refit with the learner, on its in-sample residuals (bases.make's fits hook, through
         `make_base`); the recent term at a training row is the trailing RMS of in-sample residuals up to the row's
         lead before it. Other classes have no in-sample fit: the scale model is refit on a schedule drawn as a
         learner's (learners.draw_schedule) on the base's past out-of-sample errors known at the refit.
  trail  The 5% and 95% quantiles of the base's out-of-sample errors of this lead class known at the issue (rows r
         with r + 1 <= the issue time), over a trailing window of rows (log-uniform `trail_window_rows`), added to the
         forecast.
  own    Informed class only: the quantiles of the base's own error given its information, centred on its point,
         times a factor log-uniform in `band_own_error_factor`. The error is the unseen parts' innovations of rows
         t - a + 1 .. t (the parts held.forecast leaves out, with each part's variance as known at the issue and any
         deterministic volatility profile at its own row), the driver responses' conditional variance (Gauss-Hermite
         over held's driver forecast), and the base's own error (sd x the world's one-step innovation unit, as
         bases._informed draws it). Gaussian in latent units, except in volatility worlds, where the measurement
         noise log(chi2_m / m) keeps its own law. Mapped through the observation's local map at the base's point;
         count worlds add the observation's own variance. The factor carries a slow log-AR(1) error path
         (`own_factor_log_sd`, `own_factor_halflife_short_periods`): the publisher estimates its spread. Copies with noise and weak bases scale it by
         sqrt(1 + k^2) (k their noise factor in units of base 1's error).
  none   No band.

Causality. A band of row t, issued at s, uses errors of rows r with r + 1 <= s only, inputs known at s (held driver
forecasts at the base's own age, flags from statements issued by s), and fits made at refit times <= s from rows
before the refit. `lat["obs"]` is never used. make(upto=u) equals the full band cut at u.

Every share and range is read from the manifest (`shares.band`, `params.band_own_error_factor`, `params.bands`).
"""
import argparse
import bisect
import csv
import functools
import math
from pathlib import Path

import numpy as np
from scipy import special, stats
from scipy.signal import lfilter

from eventpfn import bases as BS
from eventpfn import held as H
from eventpfn import latent as LT
from eventpfn import learners as LR
from eventpfn import manifest
from eventpfn.claims import BLOCK
from eventpfn.steps import STEPS

try:
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=True, nogil=True)
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False

    def _njit(f):
        return f


_RESP_KINDS = {"linear": 0, "hinge": 1, "v_shape": 2, "saturating": 3, "step": 4}


@_njit
def _resp_var_nb(kind_id, k, s, w_sat, mu, sd, gx, gw):
    n = len(mu)
    out = np.empty(n)
    if kind_id == 0:
        ss = s * s
        for i in range(n):
            v = ss * sd[i] * sd[i]
            out[i] = v if v > 0.0 else 0.0
        return out
    sqrt2 = math.sqrt(2.0)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    m = len(gx)
    for i in range(n):
        mui = mu[i]
        sdi = sqrt2 * sd[i]
        f1 = 0.0
        f2 = 0.0
        for q in range(m):
            d = mui + sdi * gx[q]
            if kind_id == 1:
                v = s * (d - k)
                f = v if v > 0.0 else 0.0
            elif kind_id == 2:
                f = s * abs(d - k)
            elif kind_id == 3:
                f = s * math.tanh((d - k) / w_sat)
            else:
                f = s if d > k else 0.0
            wq = gw[q]
            f1 += wq * f
            f2 += wq * f * f
        f1 *= inv_sqrt_pi
        f2 *= inv_sqrt_pi
        v = f2 - f1 * f1
        out[i] = v if v > 0.0 else 0.0
    return out

KINDS = ("cond", "trail", "own", "none")
LABELS = {"conditional_scale": "cond", "trailing_quantiles": "trail", "own_error_quantiles": "own", "none": "none"}
Q = (0.05, 0.95)
Z95 = float(stats.norm.ppf(0.95))
_TOL = 1e-6
_EPS = 1e-9  # issue times on a row boundary, to float error

_M = None


def _m(m=None):
    global _M
    if m is not None:
        return m
    if _M is None:
        _M = manifest.load()
    return _M


def _cfg(m=None):
    return _m(m)["params"]["bands"]


def _logu(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


# ================================================================ kinds

def draw_kind(rng, m, cls):
    """A band kind for a base of class `cls`: shares.band, with the own-error share given to the conditional scale
    for every class but "informed"; an absent base has none."""
    if cls == "absent":
        return "none"
    k = LABELS[manifest.choice(rng, m, "band")]
    return "cond" if k == "own" and cls != "informed" else k


# ================================================================ runs and the clock

def _run(base, N):
    """A run as bases.make returns it, (lead_class, issued, about_rows, values) -> (lc, issued (N,), values (N,)),
    lc the lead in rows or "block"."""
    lcl, iss, rows, v = base
    I = np.full(N, np.nan)
    V = np.full(N, np.nan)
    rows = np.asarray(rows, np.int64)
    I[rows] = np.asarray(iss, float)
    V[rows] = np.asarray(v, float)
    return ("block" if int(lcl) == BLOCK else int(lcl)), I, V


def _info(recipe):
    return recipe.get("info") or recipe.get("parent", {}).get("info") or {"drivers": {}, "kinds": {}, "calendar": False}


def _ages(lat, recipe, lc):
    """Issue ages over BURN + N rows: an int for a fixed lead, an int array for a block (held.block_age)."""
    if lc != "block":
        return int(lc)
    af = H.block_age(np.asarray(lat["tday"], float), lat["step"], recipe["block_hour"])
    return int(af[0]) if np.all(af == af[0]) else af


def issue_clock(lat, recipe, lc):
    """The issue time of every scored row's forecast at lead class lc, on the 3.1 clock (bases._clock's rule):
    t + 1 - a at a fixed lead a; for a block, the day's issue D - 1 + block_hour / 24, to the minute."""
    B, N = int(lat["BURN"]), int(lat["N"])
    t = np.arange(N, dtype=float)
    if lc != "block":
        return t + 1 - int(lc)
    dt = STEPS[lat["step"]]
    mpr = int(round(dt * 1440))
    tdall = np.asarray(lat["tday"], float)
    day = np.floor(tdall[B:] + _TOL * dt)
    return np.round((day - 1 + recipe["block_hour"] / 24 - tdall[B]) * 1440) / mpr


def _known(I):
    """u_t = floor(issued_t): the errors of rows r < u_t are known at the issue (row r's outcome is issued at r + 1)."""
    u = np.floor(np.where(np.isfinite(I), I, -1) + _EPS).astype(np.int64)
    return u


def _cut_y(y, N, upto):
    y = np.asarray(y, float).copy()
    if len(y) != N:
        raise ValueError(f"y must cover the world's {N} scored rows")
    if upto is not None:
        y[max(0, min(N, int(math.floor(float(upto) + _TOL)))):] = np.nan  # rows complete after upto are never read
    return y


def _ewma_rms(e, hl):
    """sqrt of the EWMA (half-life hl rows) of e^2 over the finite e up to each row (nan before any)."""
    al = 1 - 0.5 ** (1 / max(float(hl), 1e-9))
    ok = np.isfinite(e)
    num = lfilter([al], [1, -(1 - al)], np.where(ok, e * e, 0.0))
    den = lfilter([al], [1, -(1 - al)], ok.astype(float))
    return np.where(den > 1e-12, np.sqrt(np.maximum(num, 0) / np.maximum(den, 1e-300)), np.nan)


def _at(v, j):
    """v[j] where 0 <= j < len(v), else nan."""
    ok = (j >= 0) & (j < len(v))
    return np.where(ok, v[np.clip(j, 0, max(len(v) - 1, 0))], np.nan)


# ================================================================ trail

def _trailing_q(e, u, W, nmin):
    """Per row: the Q quantiles (numpy's linear rule) of the finite e[r] with u - W <= r < u; nan with fewer than
    nmin. u must not decrease where it is used (rows with u < 0 get nan)."""
    from eventpfn import derived as DV
    N = len(e)
    u = np.asarray(u, np.int64)
    if DV._HAVE_NUMBA:
        e = np.asarray(e, float)
        uc = np.clip(u, 0, N)
        uu, inv = np.unique(uc, return_inverse=True)
        qs = np.asarray(Q, float)
        cnt, A, B = DV._sw_quant(e, uu, int(W), qs)
        ok = cnt >= max(int(nmin), 1)
        res = np.full((len(uu), 2), np.nan)
        if ok.any():
            h = (cnt[ok, None] - 1) * qs[None, :]
            a = np.floor(h)
            res[ok] = A[ok] + (h - a) * (B[ok] - A[ok])
        return res[inv.ravel()]
    out = np.full((len(u), 2), np.nan)
    order = np.argsort(u, kind="stable")
    win = []  # sorted finite errors of rows [lo, hi)
    lo = hi = 0
    for i in order:
        ui = int(u[i])
        if ui <= 0:
            continue
        ui = min(ui, N)
        while hi < ui:
            if np.isfinite(e[hi]):
                bisect.insort(win, float(e[hi]))
            hi += 1
        while lo < max(0, ui - W):
            if np.isfinite(e[lo]):
                del win[bisect.bisect_left(win, float(e[lo]))]
            lo += 1
        n = len(win)
        if n < nmin:
            continue
        for k, p in enumerate(Q):
            h = (n - 1) * p
            a = int(math.floor(h))
            b = min(a + 1, n - 1)
            out[i, k] = win[a] + (h - a) * (win[b] - win[a])
    return out


# ================================================================ inputs of the conditional scale

def inputs(lat, recipe, lc, statements=None, issued=None):
    """(N, k) inputs of the conditional scale for the base's run at lead class lc (a lead in rows or "block"), each
    known at the row's issue: sin and cos of 1 and 2 cycles a day of the hour (sub-daily steps), each driver forecast
    in the base's information (held.driver_forecast at the base's age plus its issue_age) and its square, and its
    event flags (learners only, bases.flag_columns from statements issued by the forecast's issue)."""
    B, N = int(lat["BURN"]), int(lat["N"])
    info = _info(recipe)
    cols = []
    if lat["step"] != "1d":
        h = 2 * np.pi * np.mod(np.asarray(lat["tday"], float)[B:], 1.0)
        cols += [np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)]
    af = _ages(lat, recipe, lc)
    world_drv = recipe.get("world", {}).get("drivers", {})
    for name in world_drv:
        if name in info.get("drivers", {}):
            sees, extra = info["drivers"][name]
            d = H.driver_forecast(lat["comp"][name], sees, af + int(extra))[B:]
            cols += [d, d * d]
    fl = [k for k, v in info.get("kinds", {}).items() if v == "flag"]
    if fl and recipe["cls"] in BS.LEARNERS and statements is not None:
        iss = issue_clock(lat, recipe, lc) if issued is None else np.asarray(issued, float)
        cols += list(BS.flag_columns(statements, fl, iss, N).T)
    return np.column_stack(cols) if cols else np.zeros((N, 0))


# ================================================================ the conditional scale model

@_njit
def _solve_spd_or_ge_nb(A, rhs, m):
    """Solve m x m linear system A x = rhs (Cholesky first for SPD, pivoted Gaussian elimination fallback)."""
    # Cholesky L L^T = A
    L = np.zeros((m, m))
    ok = True
    for i in range(m):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 0.0:
                    ok = False
                    break
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
        if not ok:
            break
    x = np.zeros(m)
    if ok:
        y = np.zeros(m)
        for i in range(m):
            s = rhs[i]
            for k in range(i):
                s -= L[i, k] * y[k]
            y[i] = s / L[i, i]
        for i in range(m - 1, -1, -1):
            s = y[i]
            for k in range(i + 1, m):
                s -= L[k, i] * x[k]
            x[i] = s / L[i, i]
        return x
    # Pivoted Gaussian elimination fallback
    M = A.copy()
    b = rhs.copy()
    for i in range(m):
        piv = i
        mv = abs(M[i, i])
        for r in range(i + 1, m):
            av = abs(M[r, i])
            if av > mv:
                mv = av
                piv = r
        if piv != i:
            for c in range(i, m):
                tmp = M[i, c]
                M[i, c] = M[piv, c]
                M[piv, c] = tmp
            tmp = b[i]
            b[i] = b[piv]
            b[piv] = tmp
        d = M[i, i]
        if d == 0.0:
            continue
        for r in range(i + 1, m):
            f = M[r, i] / d
            for c in range(i + 1, m):
                M[r, c] -= f * M[i, c]
            b[r] -= f * b[i]
    for i in range(m - 1, -1, -1):
        s = b[i]
        for c in range(i + 1, m):
            s -= M[i, c] * x[c]
        x[i] = s / M[i, i] if M[i, i] != 0.0 else 0.0
    return x


@_njit
def _scale_nb(X, lo, hi, mu, sd, beta, c0):
    n, d = X.shape
    out = np.full(n, c0)
    for j in range(d):
        bj = beta[j]
        if bj == 0.0:
            continue
        loj = lo[j]
        hij = hi[j]
        muj = mu[j]
        sdj = sd[j]
        for i in range(n):
            v = X[i, j]
            if not math.isfinite(v):
                v = muj
            if v < loj:
                v = loj
            elif v > hij:
                v = hij
            out[i] += (v - muj) / sdj * bj
    for i in range(n):
        out[i] = math.exp(out[i])
    return out


@_njit
def _scale_fit_rows_nb(Z, rec, e, rows, min_rows, delta_frac, lam, q0, q1,
                       lo_out, hi_out, mu_out, sd_out, beta_out):
    """Fit conditional scale model on Z[rows], rec[rows], e[rows]. Returns (ok, c0, qlo, qhi)."""
    kz = Z.shape[1]
    d = kz + 1
    nr = len(rows)
    if nr < min_rows:
        return False, 0.0, 0.0, 0.0
    # Collect valid rows
    ok_idx = np.empty(nr, np.int64)
    n = 0
    for i in range(nr):
        r = rows[i]
        ev = e[r]
        rv = rec[r]
        if not (math.isfinite(ev) and math.isfinite(rv)):
            continue
        good = True
        for j in range(kz):
            if not math.isfinite(Z[r, j]):
                good = False
                break
        if good:
            ok_idx[n] = r
            n += 1
    if n < min_rows:
        return False, 0.0, 0.0, 0.0
    sum_ae = 0.0
    for i in range(n):
        sum_ae += abs(e[ok_idx[i]])
    delta = delta_frac * (sum_ae / n) + 1e-300
    ell = np.empty(n)
    sum_ell = 0.0
    for i in range(n):
        v = math.log(abs(e[ok_idx[i]]) + delta)
        ell[i] = v
        sum_ell += v
    c0 = sum_ell / n
    # Per-column min, max, mean, sd
    act = np.empty(d, np.int64)
    nact = 0
    for j in range(d):
        mn = np.inf
        mx = -np.inf
        s1 = 0.0
        if j < kz:
            for i in range(n):
                v = Z[ok_idx[i], j]
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
                s1 += v
        else:
            for i in range(n):
                v = rec[ok_idx[i]]
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
                s1 += v
        muj = s1 / n
        s2 = 0.0
        if j < kz:
            for i in range(n):
                dv = Z[ok_idx[i], j] - muj
                s2 += dv * dv
        else:
            for i in range(n):
                dv = rec[ok_idx[i]] - muj
                s2 += dv * dv
        sdj = math.sqrt(s2 / n)
        lo_out[j] = mn
        hi_out[j] = mx
        mu_out[j] = muj
        beta_out[j] = 0.0
        if sdj > 1e-9 * (abs(muj) + 1.0):
            sd_out[j] = sdj
            act[nact] = j
            nact += 1
        else:
            sd_out[j] = 1.0
    if nact > 0:
        Xs = np.empty((n, nact))
        for a in range(nact):
            j = act[a]
            muj = mu_out[j]
            sdj = sd_out[j]
            if j < kz:
                for i in range(n):
                    Xs[i, a] = (Z[ok_idx[i], j] - muj) / sdj
            else:
                for i in range(n):
                    Xs[i, a] = (rec[ok_idx[i]] - muj) / sdj
        A = np.zeros((nact, nact))
        rhs = np.zeros(nact)
        inv_n = 1.0 / n
        for a in range(nact):
            rs = 0.0
            for i in range(n):
                rs += Xs[i, a] * (ell[i] - c0)
            rhs[a] = rs * inv_n
            for b in range(a, nact):
                s = 0.0
                for i in range(n):
                    s += Xs[i, a] * Xs[i, b]
                v = s * inv_n
                if a == b:
                    v += lam
                A[a, b] = v
                A[b, a] = v
        ba = _solve_spd_or_ge_nb(A, rhs, nact)
        for a in range(nact):
            beta_out[act[a]] = ba[a]
    # Compute standardised residuals z = e / max(scale, 1e-300) column-by-column
    acc = np.full(n, c0)
    for j in range(d):
        bj = beta_out[j]
        if bj == 0.0:
            continue
        muj = mu_out[j]
        sdj = sd_out[j]
        if j < kz:
            for i in range(n):
                acc[i] += (Z[ok_idx[i], j] - muj) / sdj * bj
        else:
            for i in range(n):
                acc[i] += (rec[ok_idx[i]] - muj) / sdj * bj
    z = np.empty(n)
    for i in range(n):
        sc = math.exp(acc[i])
        if sc < 1e-300:
            sc = 1e-300
        z[i] = e[ok_idx[i]] / sc
    z.sort()
    h0 = q0 * (n - 1)
    i0 = int(math.floor(h0))
    j0 = int(math.ceil(h0))
    qv0 = z[i0] + (h0 - i0) * (z[j0] - z[i0])
    h1 = q1 * (n - 1)
    i1 = int(math.floor(h1))
    j1 = int(math.ceil(h1))
    qv1 = z[i1] + (h1 - i1) * (z[j1] - z[i1])
    return True, c0, qv0, qv1


@_njit
def _cond_nonlearner_nb(Z, rec, e, I, V, R, window_val, min_rows, max_rows, delta_frac, lam, q0, q1, eps):
    """Compiled non-learner _cond refit + apply loop (exact equivalent to _cond else branch)."""
    N = len(V)
    kz = Z.shape[1]
    d = kz + 1
    out = np.full((N, 2), np.nan)
    known = np.empty(N, np.bool_)
    for i in range(N):
        ok = math.isfinite(e[i])
        if ok:
            for j in range(kz):
                if not math.isfinite(Z[i, j]):
                    ok = False
                    break
        known[i] = ok
    # Prefix indices of known rows for O(1) window slicing
    kpos = np.empty(N, np.int64)
    nk = 0
    for i in range(N):
        if known[i]:
            kpos[nk] = i
            nk += 1
    max_fits = N // R + 1
    lo_a = np.empty((max_fits, d))
    hi_a = np.empty((max_fits, d))
    mu_a = np.empty((max_fits, d))
    sd_a = np.empty((max_fits, d))
    bt_a = np.empty((max_fits, d))
    c0_a = np.empty(max_fits)
    ql_a = np.empty(max_fits)
    qh_a = np.empty(max_fits)
    rs_a = np.empty(max_fits)
    nf = 0
    p_lo = 0
    p_hi = 0
    lo_tmp = np.empty(d)
    hi_tmp = np.empty(d)
    mu_tmp = np.empty(d)
    sd_tmp = np.empty(d)
    bt_tmp = np.empty(d)
    sub_buf = np.empty(min(N, max_rows) + 1, np.int64)
    for r in range(R, N + 1, R):
        lo = 0 if window_val < 0 else max(0, r - window_val)
        while p_hi < nk and kpos[p_hi] < r:
            p_hi += 1
        while p_lo < p_hi and kpos[p_lo] < lo:
            p_lo += 1
        cnt = p_hi - p_lo
        if cnt >= min_rows:
            step = (cnt + max_rows - 1) // max_rows if cnt > max_rows else 1
            ns = 0
            idx = p_lo
            while idx < p_hi:
                sub_buf[ns] = kpos[idx]
                ns += 1
                idx += step
            ok, c0, qlo, qhi = _scale_fit_rows_nb(Z, rec, e, sub_buf[:ns], min_rows, delta_frac, lam, q0, q1,
                                                  lo_tmp, hi_tmp, mu_tmp, sd_tmp, bt_tmp)
            if ok:
                for j in range(d):
                    lo_a[nf, j] = lo_tmp[j]
                    hi_a[nf, j] = hi_tmp[j]
                    mu_a[nf, j] = mu_tmp[j]
                    sd_a[nf, j] = sd_tmp[j]
                    bt_a[nf, j] = bt_tmp[j]
                c0_a[nf] = c0
                ql_a[nf] = qlo
                qh_a[nf] = qhi
                rs_a[nf] = float(r)
                nf += 1
    if nf == 0:
        return out
    for i in range(N):
        vi = V[i]
        if not math.isfinite(vi):
            continue
        ii = I[i]
        if not math.isfinite(ii):
            continue
        t = ii + eps
        # searchsorted(rs_a[:nf], t, side="right") - 1
        lo_s = 0
        hi_s = nf
        while lo_s < hi_s:
            mid = (lo_s + hi_s) >> 1
            if rs_a[mid] <= t:
                lo_s = mid + 1
            else:
                hi_s = mid
        fj = lo_s - 1
        if fj < 0:
            continue
        acc = c0_a[fj]
        for j in range(d):
            bj = bt_a[fj, j]
            if bj == 0.0:
                continue
            v = Z[i, j] if j < kz else rec[i]
            if not math.isfinite(v):
                v = mu_a[fj, j]
            if v < lo_a[fj, j]:
                v = lo_a[fj, j]
            elif v > hi_a[fj, j]:
                v = hi_a[fj, j]
            acc += (v - mu_a[fj, j]) / sd_a[fj, j] * bj
        sc = math.exp(acc)
        out[i, 0] = vi + sc * ql_a[fj]
        out[i, 1] = vi + sc * qh_a[fj]
    return out


def _scale_fit(Z, rec, e, cfg):
    """A fit of log(|e| + delta) on [Z, rec] (ridge on standardised columns, inputs clamped to their training range at
    prediction), and the Q quantiles of the standardised residuals e / scale. None with too few rows."""
    if _HAVE_NUMBA:
        Z = np.ascontiguousarray(Z, float)
        rec = np.ascontiguousarray(rec, float)
        e = np.ascontiguousarray(e, float)
        d = Z.shape[1] + 1
        lo = np.empty(d)
        hi = np.empty(d)
        mu = np.empty(d)
        sd = np.empty(d)
        beta = np.empty(d)
        ok, c0, qlo, qhi = _scale_fit_rows_nb(
            Z, rec, e, np.arange(len(e), dtype=np.int64),
            int(cfg["cond_min_rows"]), float(cfg["cond_delta_frac_mean_abs"]),
            float(cfg["cond_ridge_lambda"]), float(Q[0]), float(Q[1]), lo, hi, mu, sd, beta)
        if not ok:
            return None
        return dict(lo=lo, hi=hi, mu=mu, sd=sd, beta=beta, c0=c0, q=np.array([qlo, qhi]))
    X = np.column_stack([Z, rec])
    ok = np.isfinite(e) & np.isfinite(X).all(1)
    if ok.sum() < int(cfg["cond_min_rows"]):
        return None
    X, e = X[ok], e[ok]
    n = len(e)
    ae = np.abs(e)
    delta = float(cfg["cond_delta_frac_mean_abs"]) * float(ae.mean()) + 1e-300
    ell = np.log(ae + delta)
    lo, hi = X.min(0), X.max(0)
    mu = X.mean(0)
    sd = X.std(0)
    act = sd > 1e-9 * (np.abs(mu) + 1)
    beta = np.zeros(X.shape[1])
    c0 = float(ell.mean())
    if act.any():
        Xs = (X[:, act] - mu[act]) / sd[act]
        A = Xs.T @ Xs / n + float(cfg["cond_ridge_lambda"]) * np.eye(int(act.sum()))
        beta[act] = np.linalg.solve(A, Xs.T @ (ell - c0) / n)
    fit = dict(lo=lo, hi=hi, mu=mu, sd=np.where(act, sd, 1.0), beta=beta, c0=c0)
    z = e / np.maximum(_scale(fit, X), 1e-300)
    fit["q"] = np.quantile(z, Q)
    return fit


def _scale(fit, X):
    """exp of the fitted log scale at inputs X (nan inputs at the training mean, clamped to the training range)."""
    if _HAVE_NUMBA:
        return _scale_nb(np.ascontiguousarray(X, float), fit["lo"], fit["hi"], fit["mu"], fit["sd"],
                         fit["beta"], float(fit["c0"]))
    X = np.where(np.isfinite(X), X, fit["mu"])
    X = np.clip(X, fit["lo"], fit["hi"])
    acc = np.full(len(X), fit["c0"])
    for j in np.flatnonzero(fit["beta"]):  # column by column: a row's value never depends on the other rows (BLAS
        acc += (X[:, j] - fit["mu"][j]) / fit["sd"][j] * fit["beta"][j]  # blocks round with the shape)
    return np.exp(acc)


def _subsample(rows, cap):
    s = int(math.ceil(len(rows) / cap)) if len(rows) > cap else 1
    return rows[::s]


def _learner_fit(d, Z, lead, N, cfg, hl):
    """A scale fit on one learner fit's in-sample residuals (d: walk_forward's fits entry): training rows d["idx"]
    (all < d["r"]), the recent term at row j the trailing RMS of the in-sample residuals of rows <= j - lead."""
    idx, res = np.asarray(d["idx"], np.int64), np.asarray(d["resid"], float)
    lo = int(d["lo"])
    if not len(idx):
        return None
    seg = np.full(int(d["r"]) - lo, np.nan)
    seg[idx - lo] = res
    rms = _ewma_rms(seg, hl)
    pick = _subsample(np.arange(len(idx)), int(cfg["cond_fit_rows_max"]))
    j = idx[pick]
    rec = np.log(_at(rms, j - lo - lead) + 1e-300)
    rec[~np.isfinite(rec)] = np.nan
    fit = _scale_fit(Z[j], rec, res[pick], cfg)
    if fit is not None:
        fit["r"] = int(d["r"])
        fit["coef"] = np.asarray(d["coef"], float).copy()  # the learner model it was made on
    return fit


def make_base(lat, recipe, y, statements, upto=None, other=None):
    """bases.make, and for a learner base each lead class's conditional-scale fits on its in-sample residuals.

    Returns (runs, F): runs as bases.make returns them; F {lclass: {"lclass", "Z": inputs (N, k), "lead": the
    learner's walk-forward lead, "fits": [scale fits in refit order, each with the r and coef of the learner fit it
    was made on]}} for each lead class whose forecasts come from a learner fitted for this recipe (learner classes,
    the history "ar" base, the better measurement, copies with base 1 as an input), from bases.make's fits hook.
    Pass F[lclass] to make("cond", ...). Other bases give {}."""
    cfg = _cfg()
    hl = _recent_hl(lat, cfg)
    raw = {}
    runs = BS.make(lat, recipe, y, statements, upto=upto, other=other, fits=raw)
    S = statements
    if S is not None and upto is not None and len(S["issued"]):  # as bases.make cuts them
        keep = np.asarray(S["issued"], float) <= float(upto)
        S = {k: (np.asarray(v)[keep] if hasattr(v, "__len__") and len(v) == len(keep) else v) for k, v in S.items()}
    N = int(lat["N"])
    F = {}
    for lcl, rec in raw.items():
        lc = "block" if int(lcl) == BLOCK else int(lcl)
        Z = inputs(lat, recipe, lc, S, rec["issued"])
        lead = int(rec["lead"])
        fits = []
        for d in rec["fits"]:
            f = _learner_fit(d, Z, lead, N, cfg, hl)
            if f is not None:
                fits.append(f)
        F[int(lcl)] = {"lclass": int(lcl), "Z": Z, "lead": lead, "fits": fits}
    return runs, F


def learner_fitted(recipe):
    """Whether a recipe's forecasts come from a learner fitted for it (so its cond band needs make_base's F)."""
    rel = recipe.get("relation")
    if rel == "weak" or (rel == "copy" and recipe["copy"].get("mode") != "input"):
        return False
    return recipe["cls"] in BS.LEARNERS or recipe.get("history") == "ar" or recipe.get("measure") is not None


def serving(F, N):
    """Per scored row, the index into F["fits"] of the scale fit in force (-1 before the first): a fit made on the
    learner fit at r serves rows from r + lead - 1 until the next, as that learner fit does."""
    starts = np.array([f["r"] + int(F["lead"]) - 1 for f in F["fits"]], np.int64)
    if len(starts) > 1 and not np.all(np.diff(starts) > 0):
        raise ValueError("learner fits must be in strictly increasing refit order")
    return np.searchsorted(starts, np.arange(N), side="right") - 1


def _recent_hl(lat, cfg):
    return max(1.0, float(cfg["cond_recent_halflife_short_periods"]) * float(lat["P1"]))


def _cond(lat, recipe, lc, I, V, e, u, F, rng, cfg, m):
    N = len(V)
    hl = _recent_hl(lat, cfg)
    rec_pred = np.log(_at(_ewma_rms(e, hl), u - 1) + 1e-300)  # errors of rows < u_t, known at the issue
    rec_pred[~np.isfinite(rec_pred)] = np.nan
    F = F or {}
    sched = LR.draw_schedule(rng, lat["step"], m)  # drawn always, so the band's draws do not depend on F
    Z = F.get("Z")
    if Z is None:
        Z = inputs(lat, recipe, lc, None, np.where(np.isfinite(I), I, issue_clock(lat, recipe, lc)))
    Z = np.asarray(Z, float)
    if Z.shape[0] != N:
        raise ValueError("F['Z'] must cover the world's scored rows")
    out = np.full((N, 2), np.nan)
    if learner_fitted(recipe) and F.get("fits") is None:
        raise ValueError("a learner-fitted base's cond band needs make_base's F for its lead class")
    if F.get("fits") is not None:  # a learner: one scale fit per learner fit, in force where the fit is
        if "lclass" in F and int(F["lclass"]) != (BLOCK if lc == "block" else int(lc)):
            raise ValueError(f"F is for lead class {F['lclass']}, the run for {lc}")
        fits = F["fits"]
        k = serving(F, N)
    else:  # refit on the base's out-of-sample errors known at each refit time
        R, window = int(sched["refit_rows"]), sched["window"]
        if _HAVE_NUMBA:
            return _cond_nonlearner_nb(
                np.ascontiguousarray(Z, float), np.ascontiguousarray(rec_pred, float),
                np.ascontiguousarray(e, float), np.ascontiguousarray(I, float), np.ascontiguousarray(V, float),
                R, -1 if window is None else int(window), int(cfg["cond_min_rows"]), int(cfg["cond_fit_rows_max"]),
                float(cfg["cond_delta_frac_mean_abs"]), float(cfg["cond_ridge_lambda"]),
                float(Q[0]), float(Q[1]), _EPS)
        fits, rs = [], []
        cur = None
        known = np.isfinite(e) & np.isfinite(Z).all(1)
        for r in range(R, N + 1, R):
            lo = 0 if window is None else max(0, r - int(window))
            rows = lo + np.flatnonzero(known[lo:r])  # row j's outcome is issued at j + 1 <= r
            if len(rows) >= int(cfg["cond_min_rows"]):
                rows = _subsample(rows, int(cfg["cond_fit_rows_max"]))
                f = _scale_fit(Z[rows], rec_pred[rows], e[rows], cfg)
                if f is not None:
                    cur = f
            if cur is not None and (not fits or fits[-1] is not cur):
                fits.append(cur)
                rs.append(r)
        starts = np.asarray(rs, float)
        k = np.searchsorted(starts, np.where(np.isfinite(I), I, -np.inf) + _EPS, side="right") - 1
    X = np.column_stack([Z, rec_pred])
    for j, f in enumerate(fits):
        rows = np.flatnonzero((k == j) & np.isfinite(V))
        if len(rows):
            s = _scale(f, X[rows])
            out[rows, 0] = V[rows] + s * f["q"][0]
            out[rows, 1] = V[rows] + s * f["q"][1]
    return out


# ================================================================ own: the informed base's own error

def _part_var(c, n):
    """(S, D): per-row variance of a linear component's summed innovation parts as known at that row (stochastic
    volatility and regimes, jumps at their expected variance), divided by its deterministic volatility profile D
    (the sub-hourly intraday profile, or 1), and D itself."""
    if c.get("part_sig") is None:  # parts with constant expected variances (latent._lin)
        return np.full(n, float(np.sum(c["pvar"]))), np.ones(n)
    D = np.asarray(c.get("vol_profile", np.ones(n)), float) ** 2
    sig = np.asarray(c["part_sig"], float)
    v = (sig ** 2).sum(0)
    w = np.asarray(c["weights"], float)
    sc = float(c["scale"])
    for j, p in enumerate(c.get("params") or []):
        q = float(p.get("jump_share", 0.0)) if p.get("jump") is not None else 0.0
        if q > 0:
            v = v + sc ** 2 * w[j] * q * D
    return v / np.maximum(D, 1e-300), D


def _psi2(ma, ar, L):
    imp = np.zeros(max(int(L), 1))
    imp[0] = 1.0
    return lfilter(np.asarray(ma, float), np.asarray(ar, float), imp) ** 2


def _wsum(w2, D, a, n):
    """sum_{j < a_t, j <= t} w2_j D_{t - j} (a an int or an int array over the n rows)."""
    if np.ndim(a) == 0:
        a = int(a)
        if np.all(D == D[0]):
            c2 = np.cumsum(w2[:a])
            return D[0] * c2[np.minimum(a, np.arange(n) + 1) - 1]
        return lfilter(w2[:a], [1.0], D)
    a = np.asarray(a, np.int64)
    out = np.zeros(n)
    t = np.arange(n)
    for j in range(int(a.max())):
        on = (j < a) & (t - j >= 0)
        out[on] += w2[j] * D[t[on] - j]
    return out


def _lin_var(c, af, n):
    a = af if np.ndim(af) == 0 else np.asarray(af, np.int64)
    k = np.maximum(np.arange(n) - a, 0)  # the last row known at the issue
    S, D = _part_var(c, n)
    w2 = _psi2(c["ma"], c["ar"], int(np.max(a)))
    g2 = 1.0 if c.get("gain") is None else np.broadcast_to(np.asarray(c["gain"], float), (n,))[k] ** 2
    return g2 * S[k] * _wsum(w2, D, a, n)


def _amp_var(c, af, n):
    a = af if np.ndim(af) == 0 else np.asarray(af, np.int64)
    k = np.maximum(np.arange(n) - a, 0)
    Va = float(c["scale"]) ** 2 * float(np.sum(c["weights"])) * np.minimum(a, np.arange(n) + 1)
    m2 = (np.asarray(c["profile"], float) * np.exp(np.asarray(c["state"], float)[k])) ** 2
    return m2 * np.exp(Va) * np.expm1(Va)


_GH = np.polynomial.hermite.hermgauss(40)


def _resp_var(resp, mu, sd):
    if _HAVE_NUMBA and resp["kind"] in _RESP_KINDS:
        x, w = _GH
        return _resp_var_nb(_RESP_KINDS[resp["kind"]], float(resp["k"]), float(resp["sign"]),
                            float(resp.get("w", 1.0)), np.asarray(mu, float), np.asarray(sd, float), x, w)
    x, w = _GH
    f1 = np.zeros_like(mu)
    f2 = np.zeros_like(mu)
    for xi, wi in zip(x, w):
        f = LT.respond(resp, mu + math.sqrt(2) * sd * xi)
        f1 = f1 + wi * f
        f2 = f2 + wi * f * f
    f1, f2 = f1 / math.sqrt(math.pi), f2 / math.sqrt(math.pi)
    return np.maximum(f2 - f1 * f1, 0.0)


def _drv_var(c, sees, af, n):
    """The conditional variance of a driver's response given held.driver_forecast's dhat: the unseen parts'
    expected variance (pvar) through each sub-process's filter over the last a rows, Gauss-Hermite over the
    response."""
    names = list(c["names"])
    seen = np.zeros(len(names), bool)
    for p_ in sees:
        seen[names.index(p_) if isinstance(p_, str) else int(p_)] = True
    a = af if np.ndim(af) == 0 else np.asarray(af, np.int64)
    dhat = H.driver_forecast(c, sees, af)
    pv = np.asarray(c["pvar"], float)
    k = np.minimum(a, np.arange(n) + 1)
    Vd = np.zeros(n)
    for sub in c["subs"]:
        idx = np.asarray(sub["idx"], int)
        un = idx[~seen[idx]]
        if len(un):
            Vd += float(pv[un].sum()) * np.cumsum(_psi2(sub["ma"], sub["ar"], int(np.max(k))))[k - 1]
    g = np.broadcast_to(np.asarray(c["gain"], float), (n,))
    return g ** 2 * _resp_var(c["resp"], dhat, np.sqrt(np.maximum(Vd, 0.0)))


def own_sd(lat, recipe, lc, y):
    """(sd, meas_sd): the latent sd of the informed base's error given its information over the scored rows, without
    a volatility world's measurement noise, and that noise's sd (0 elsewhere)."""
    B, N = int(lat["BURN"]), int(lat["N"])
    n = B + N
    r = recipe if recipe.get("informed") is not None else recipe["parent"]
    info = _info(recipe)
    af = _ages(lat, recipe, lc)
    V = np.zeros(n)
    meas = 0.0
    for name, c in lat["comp"].items():
        kind = c["kind"]
        if kind == "deterministic" or len(c["parts"]) == 0:
            continue
        if lat["family"] == "vol" and name == "meas":
            meas = math.sqrt(float(np.sum(c["pvar"])))
            continue
        if kind == "driver":
            sees, extra = info["drivers"].get(name, ([], 0))
            V += _drv_var(c, sees, af + int(extra), n)
        elif kind == "linear":
            V += _lin_var(c, af, n)
        elif kind == "amplitude":
            V += _amp_var(c, af, n)
        else:
            raise KeyError(f"no own-error variance for a component of kind {kind!r}")
    u = BS.unit_latent(lat)  # the unit of the informed base's own error
    sd = np.sqrt(V[B:] + (u * float(r["informed"]["sd"])) ** 2)
    rel = recipe.get("relation")
    if rel == "copy" and not recipe["copy"].get("exact", False):
        sd = sd * math.sqrt(1 + float(recipe["copy"].get("sd", 0.0)) ** 2)
    elif rel == "weak":
        sd = sd * math.sqrt(1 + float(recipe["weak"]["factor"]) ** 2)
    return sd, meas


@functools.lru_cache(maxsize=64)
def _meas_table(mm, K=4000):
    """Q quantiles of rho Z + M / sd(M) (Z standard normal, M = log(chi2_m / m) centred) on a grid of rho."""
    p = (np.arange(K) + 0.5) / K
    M = np.log(stats.chi2.ppf(p, mm) / mm) - (special.digamma(mm / 2) - math.log(mm / 2))
    M = M / math.sqrt(float(special.polygamma(1, mm / 2)))
    rho = np.logspace(-3, 3, 61)
    out = np.zeros((len(rho), 2))
    for i, rh in enumerate(rho):
        for k, q in enumerate(Q):
            lo, hi = -40.0, 40.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if np.mean(special.ndtr((mid - M) / rh)) < q:
                    lo = mid
                else:
                    hi = mid
            out[i, k] = 0.5 * (lo + hi)
    return np.log(rho), out


def own_factor(lat, rng, cfg, f0, redraw_from=None):
    """The own band's factor per scored row: f0 times exp(eta), eta a slow stationary AR(1) in logs with sd
    log-uniform own_factor_log_sd and half-life log-uniform own_factor_halflife_short_periods (x P1 rows): the
    publisher estimates its spread with an error of its own. Row t depends on draws for rows <= t only.
    redraw_from = {"salt", "row"} (gate A's redraw): the innovations of scored rows >= row come from a salted stream,
    so the factor of every earlier row is unchanged and the path goes on from its state there."""
    N = int(lat["N"])
    sd = _logu(rng, *cfg["own_factor_log_sd"])
    hl = _logu(rng, *cfg["own_factor_halflife_short_periods"]) * float(lat["P1"])
    phi = 0.5 ** (1 / hl)
    zs = int(rng.integers(0, 2 ** 63))
    z = np.random.default_rng(zs).normal(0, 1, N)  # prefix-stable in N
    if redraw_from:
        p0 = max(0, int(redraw_from["row"]))
        if p0 < N:
            z[p0:] = np.random.default_rng([zs, int(redraw_from["salt"])]).normal(0, 1, N)[p0:]
    eta = lfilter([sd * math.sqrt(1 - phi ** 2)], [1, -phi], z[1:], zi=[phi * sd * z[0]])[0] if N > 1 else np.zeros(0)
    return f0 * np.exp(np.r_[sd * z[:1], eta])


def _own(lat, recipe, lc, V, y, rng, m, redraw_from=None):
    f = own_factor(lat, rng, _m(m)["params"]["bands"], _logu(rng, *_m(m)["params"]["band_own_error_factor"]),
                   redraw_from)
    sd, meas = own_sd(lat, recipe, lc, y)
    if meas > 0:
        lr, tab = _meas_table(int(lat["comp"]["meas"].get("m", lat["obs_params"].get("m"))))
        x = np.clip(np.log(np.maximum(sd / meas, 1e-300)), lr[0], lr[-1])
        qlo = meas * np.interp(x, lr, tab[:, 0])
        qhi = meas * np.interp(x, lr, tab[:, 1])
        big = sd / meas > math.exp(lr[-1])  # beyond the grid: the Gaussian part dominates
        qlo = np.where(big, -Z95 * np.sqrt(sd ** 2 + meas ** 2), qlo)
        qhi = np.where(big, Z95 * np.sqrt(sd ** 2 + meas ** 2), qhi)
    else:
        qlo, qhi = -Z95 * sd, Z95 * sd
    Vf = np.where(np.isfinite(V), V, 0.0)
    lo = BS.shift_obs(lat, Vf, f * qlo)
    hi = BS.shift_obs(lat, Vf, f * qhi)
    op = lat["obs_params"]
    if op["kind"] == "count":
        mu = np.maximum(Vf, 0.0)
        if op["sub"] == "bounded":
            T = float(op["trials"])
            p = np.clip(mu / T, 0, 1)
            vo = T * p * (1 - p)
            top = T
        else:
            z = float(op.get("zero", 0.0))
            vo = mu * (1 + z * mu / max(1 - z, 1e-12))
            top = np.inf
        dl = np.sqrt((Vf - lo) ** 2 + (f * Z95) ** 2 * vo)
        dh = np.sqrt((hi - Vf) ** 2 + (f * Z95) ** 2 * vo)
        lo, hi = np.clip(Vf - dl, 0, top), np.clip(Vf + dh, 0, top)
    return np.column_stack([lo, hi])


# ================================================================ make

def first_row_after(base, t):
    """The first scored row from which every forecast of a run (bases.make's (lead_class, issued, about_rows,
    values)) is issued after t: one past the last row whose forecast is issued at or before t (0 when none is).
    A band's own draws for rows from here on can be redrawn without changing a claim issued by t (make's
    redraw_from)."""
    _, iss, rows, _ = base
    vis = np.asarray(iss, float) <= float(t)
    return int(np.asarray(rows, np.int64)[vis].max()) + 1 if vis.any() else 0


def make(kind, lat, recipe, base, y, F, upto, rng, m=None, redraw_from=None):
    """The band of one run of a base: (N, 2) array of the 5% and 95% points over the world's scored rows, nan where
    the run has no forecast, nothing is known yet, or the forecast is issued after `upto`; None for kind "none".

    kind: "cond" | "trail" | "own" | "none" (draw_kind). lat: latent.sample(). recipe: the base's recipe
    (bases.draw_recipe / draw_more). base: one run as bases.make returns it, (lead_class, issued, about_rows,
    values). y: the observed series over the N scored rows (rows complete after upto are not read). F: for "cond",
    make_base's F[lead_class] for a learner, else None or {"Z": inputs(...)} (inputs with event flags need the
    statements, so a learner's band should come from make_base); ignored otherwise. upto: issue time cut (rows), or
    None. rng: a Generator for the band's own draws (the own factor; trail window; cond schedule), which do not
    depend on upto or N. m: the manifest (default prior9.json).

    redraw_from = {"salt", "row"} (gate A's redraw, Task 14 fix round 1's gap): the band's draws that belong to
    scored rows >= row are drawn from a salted stream and every earlier row's band is bit-identical (pass
    first_row_after(base, t) as the row). The only per-row draws are the own factor's log-AR innovations. The trail
    window and the cond refit schedule (refit rows and window) are single draws that shape the band of every row,
    those before t included, so they are world constants a redraw keeps (as a base's own constants); a cond refit
    after t is made on the redrawn errors known at it."""
    if kind not in KINDS:
        raise ValueError(f"unknown band kind {kind!r}")
    if kind == "own" and recipe.get("cls") != "informed":
        raise ValueError(f"an own-error band is for the informed class only, not {recipe.get('cls')!r}")
    if kind == "none":
        return None
    m = _m(m)
    cfg = m["params"]["bands"]
    N = int(lat["N"])
    lc, I, V = _run(base, N)
    yv = _cut_y(y, N, upto)
    if upto is not None:
        V = np.where(I <= float(upto) + _EPS, V, np.nan)
    e = yv - V
    u = _known(I)
    if kind == "trail":
        W = int(round(_logu(rng, *cfg["trail_window_rows"])))
        qe = _trailing_q(e, u, W, int(cfg["trail_min_errors"]))
        out = V[:, None] + qe
    elif kind == "own":
        out = _own(lat, recipe, lc, V, yv, rng, m, redraw_from)
    else:
        out = _cond(lat, recipe, lc, I, V, e, u, F, rng, cfg, m)
    out[~np.isfinite(V)] = np.nan
    return out


# ================================================================ gate C: realised coverage per kind

def coverage(worlds=200, out="results/v9/bands/coverage.csv", seed=0, rows_max=2000, m=None):
    """Realised coverage of every band kind on fresh worlds, for gate C: each world's bases (draw_recipe, draw_more),
    each lead class, each kind the class may have (own for the informed class only). Writes one CSV row per (world,
    base, lead class, kind) with the share of the band's rows (finite band and truth) where lo <= y <= hi, the median
    width over the median absolute error, and the row count; returns the per-kind summary {kind: (n bands, median
    coverage, pooled coverage)}. rows_max caps each world's scored rows (the Mac: at most 2,000)."""
    from eventpfn import text

    m = _m(m)
    rows_out, pooled = [], {k: [0, 0] for k in KINDS if k != "none"}
    for w in range(worlds):
        s = seed + w
        lat0 = LT.sample(s, m)
        lat = LT.sample(s, m, rows=min(int(lat0["N"]), int(rows_max))) if lat0["N"] > rows_max else lat0
        st = text.draw_streams(s, m, lat)
        rz = text.realise(s, lat, st) if st else None
        eff = rz["effects"] if rz else None
        y = LT.compose(lat, effects=None if eff is None else eff["latent"])
        S = text.reactive(s, y, lat, st, realised=rz) if st else None
        other = {"effects": eff} if eff else None
        r1 = BS.draw_recipe(s, m, lat, st)
        recs = [r1] + BS.draw_more(s, m, r1)
        b1 = None
        for r in recs:
            if r["cls"] == "absent":
                continue
            runs, Fs = make_base(lat, r, y, S, other=dict(other or {}, base1=b1) if b1 is not None else other)
            if r is r1:
                b1 = runs
            for run in runs:
                for kind in ("cond", "trail", "own"):
                    if kind == "own" and r["cls"] != "informed":
                        continue
                    g = np.random.default_rng([s, int(r["seed"]) % (2 ** 32), int(run[0]), KINDS.index(kind)])
                    b = make(kind, lat, r, run, y, Fs.get(run[0]), None, g, m)
                    lo, hi = b[:, 0], b[:, 1]
                    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(y)
                    if ok.sum() == 0:
                        continue
                    inside = (y[ok] >= lo[ok]) & (y[ok] <= hi[ok])
                    _, _, V = _run(run, int(lat["N"]))
                    mae = float(np.median(np.abs(y[ok] - V[ok])))
                    rows_out.append(dict(world=s, step=lat["step"], family=lat["family"], obs=lat["obs_params"]["kind"],
                                         base=r["name"], cls=r["cls"], relation=r.get("relation") or "",
                                         regime=r.get("regime", ""), lclass=int(run[0]), kind=kind, n=int(ok.sum()),
                                         coverage=float(inside.mean()),
                                         width_over_mae=float(np.median(hi[ok] - lo[ok]) / mae) if mae > 0 else np.nan))
                    pooled[kind][0] += int(inside.sum())
                    pooled[kind][1] += int(ok.sum())
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = ["world", "step", "family", "obs", "base", "cls", "relation", "regime", "lclass", "kind", "n", "coverage",
            "width_over_mae"]
    with open(p, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for row in rows_out:
            wr.writerow(row)
    summ = {}
    for k in pooled:
        cv = [r_["coverage"] for r_ in rows_out if r_["kind"] == k]
        summ[k] = (len(cv), float(np.median(cv)) if cv else np.nan,
                   pooled[k][0] / pooled[k][1] if pooled[k][1] else np.nan)
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bands (spec 3.5): realised coverage per kind for gate C")
    ap.add_argument("cmd", choices=["coverage"])
    ap.add_argument("--worlds", type=int, default=200)
    ap.add_argument("--rows-max", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/v9/bands/coverage.csv")
    a = ap.parse_args(argv)
    summ = coverage(a.worlds, a.out, a.seed, a.rows_max)
    for k, (n, med, pool) in summ.items():
        print(f"{k:6s} bands {n:5d}  median coverage {med:.3f}  pooled {pool:.3f}  (nominal 0.90)")


if __name__ == "__main__":
    main()
