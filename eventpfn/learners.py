"""Walk-forward learners for v9 bases (spec 3.4): a ridge learner, a piecewise (tree-like) learner and the smoothing
and naive family. Every fitted object uses rows before the row it speaks about.

The clock (3.1): a forecast of row t at lead L is issued at t - L + 1 and uses rows <= t - L. A fit made at refit
time r uses training rows j < r (their values are issued by r), and is used for every row t whose issue time
t - L + 1 is at or after r, until the next fit. Before the first fit the learner emits nan.

Constants and ranges come from prior9.json `params.learners`.
"""
import math

import numpy as np

from eventpfn import _helpers as _d
from eventpfn import manifest, steps

try:
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=True, nogil=True)
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False

    def _njit(f):
        return f


@_njit
def _pw_chunk_nb(Lw, cell, a, b, K):
    """Chunk statistics (S, G, cnt, Mr) over rows [a, b) of Lw and cell in one pass."""
    q = Lw.shape[1]
    S = np.zeros(q)
    G = np.zeros((q, q))
    cnt = np.zeros(K)
    Mr = np.zeros((K, q))
    for i in range(a, b):
        c = cell[i]
        cnt[c] += 1.0
        for j in range(q):
            v = Lw[i, j]
            S[j] += v
            Mr[c, j] += v
            for l in range(j, q):
                G[j, l] += v * Lw[i, l]
    for j in range(q):
        for l in range(j + 1, q):
            G[l, j] = G[j, l]
    return S, G, cnt, Mr


@_njit
def _ets_smooth_nb(y, P, alpha, gamma):
    N = len(y)
    lev = np.full(N, np.nan)
    srow = np.zeros(N)
    s = np.zeros(P)
    ell = np.nan
    for j in range(N):
        ph = j % P
        yj = y[j]
        if math.isfinite(yj):
            if ell != ell:
                ell = yj - s[ph]
            e = yj - ell - s[ph]
            ell += alpha * e
            s[ph] += gamma * e
        lev[j] = ell
        srow[j] = s[ph]
    return lev, srow


def _pw_chunk(Lw, cell, a, b, K):
    if _HAVE_NUMBA:
        return _pw_chunk_nb(Lw, cell, a, b, K)
    Lc = Lw[a:b]
    cc = cell[a:b]
    O = np.zeros((len(cc), K))
    O[np.arange(len(cc)), cc] = 1.0
    return Lc.sum(0), Lc.T @ Lc, np.bincount(cc, minlength=K).astype(float), O.T @ Lc


def _chunk_ranges(a_, b_, CH=4096):
    """Split [a_, b_) on fixed CH-row block boundaries: [(start, end, block_id or -1)]."""
    if a_ >= b_:
        return []
    ba = a_ // CH
    bb = (b_ - 1) // CH
    if ba == bb:
        return [(a_, b_, ba if a_ == ba * CH and b_ == (ba + 1) * CH else -1)]
    out = [(a_, (ba + 1) * CH, ba if a_ == ba * CH else -1)]
    for k in range(ba + 1, bb):
        out.append((k * CH, (k + 1) * CH, k))
    out.append((bb * CH, b_, bb if b_ == (bb + 1) * CH else -1))
    return out

_CFG = None


def _cfg():
    global _CFG
    if _CFG is None:
        _CFG = manifest.load()["params"]["learners"]
    return _CFG


# ================================================================ features

class Features(np.ndarray):
    """A feature matrix that carries its column layout. Row slices keep the layout; never slice its columns."""

    def __new__(cls, a, layout):
        obj = np.asarray(a, float).view(cls)
        obj.layout = layout
        return obj

    def __array_finalize__(self, obj):
        self.layout = getattr(obj, "layout", None)


def _ffill(y):
    """Forward fill; nan before the first finite value (no back fill)."""
    ok = np.isfinite(y)
    idx = np.where(ok, np.arange(len(y)), -1)
    np.maximum.accumulate(idx, out=idx)
    out = np.where(idx >= 0, y[np.maximum(idx, 0)], np.nan)
    return out


def features(y, tday, step, extra=None, min_age=1, calendar=True, flags=None):
    """Feature matrix for a learner whose information is `min_age` rows old.

    Columns, in order (see `.layout`): hour of day (0-24, zero on daily steps) and weekday (0-6), used only as the
    piecewise learner's partition inputs; v8's calendar terms (if `calendar`); lags of forward-filled y at min_age,
    min_age + 1, min_age + 2 and P1, P2 where those are >= min_age; then `extra` (N,) or (N, k), whose first column
    is the piecewise learner's third partition input (put the driver forecast there).

    A lag at row t is the last value observed at or before t - L. A lag reaching before the series start is the
    first observed value, provided that value is known at the issue time; otherwise nan. Extra columns whose
    finite values are all 0 or 1 are flags (gated by `min_count` in `walk_forward`), unless `flags` lists the
    extra-column indices that are flags.
    """
    y = np.asarray(y, float)
    tday = np.asarray(tday, float)
    N = len(y)
    if len(tday) != N:
        raise ValueError("y and tday differ in length")
    min_age = int(min_age)
    if min_age < 1:
        raise ValueError("min_age must be at least 1")
    P1, P2, _ = steps.periods(step)
    sub = step != "1d"
    lags = sorted({min_age, min_age + 1, min_age + 2} | {P for P in (P1, P2) if P >= min_age})
    ok = np.isfinite(y)
    f0 = int(np.argmax(ok)) if ok.any() else N
    yb = _ffill(y)
    if f0 < N:
        yb[:f0] = y[f0]
    t = np.arange(N)
    known = t - min_age >= f0
    cols = []
    if calendar:
        hour = (tday % 1.0) * 24.0 if sub else np.zeros(N)
        wday = np.floor(tday) % 7
        cal = _d.calendar(tday, sub).astype(float)
    else:
        hour, wday, cal = np.zeros(N), np.zeros(N), np.zeros((N, 0))
    for L in lags:
        v = yb[np.maximum(t - L, 0)]
        v[~known] = np.nan
        cols.append(v)
    lag = np.column_stack(cols)
    if extra is None:
        ex = np.zeros((N, 0))
    else:
        ex = np.asarray(extra, float)
        ex = ex.reshape(N, -1)
    c_cal = 2
    c_lag = c_cal + cal.shape[1]
    c_ex = c_lag + lag.shape[1]
    if flags is None:
        fl = [j for j in range(ex.shape[1])
              if np.isfinite(ex[:, j]).any() and np.isin(ex[np.isfinite(ex[:, j]), j], (0.0, 1.0)).all()]
    else:
        fl = sorted(int(j) for j in flags)
    layout = dict(hour=0, wday=1, cal=slice(c_cal, c_lag), lags=slice(c_lag, c_ex), extra=slice(c_ex, c_ex + ex.shape[1]),
                  first_extra=c_ex if ex.shape[1] else None, flags=tuple(c_ex + j for j in fl),
                  lag_rows=tuple(lags), min_age=min_age, ncol=c_ex + ex.shape[1])
    return Features(np.column_stack([hour, wday, cal, lag, ex]), layout)


# ================================================================ walk-forward

def _schedule(N, R, lead, start, stop):
    first = int(start) if start > 0 else R
    last = N - lead  # a fit at r first speaks about row r + lead - 1
    rs = list(range(first, last + 1, R)) if first <= last else []
    if stop is not None:
        rs = [r for r in rs if r < stop]
    return rs


def _rowdot(X, cols, mu, beta):
    """sum_j (X[:, cols[j]] - mu[j]) * beta[j], column by column, so a row's value never depends on which other
    rows are in X (a BLAS product rounds differently with the block size, which would break truncation)."""
    out = np.zeros(len(X))
    for c, m, b in zip(cols, mu, beta):
        out += (X[:, c] - m) * b
    return out


_REBUILD = 256  # refits between rebuilds of a rolling window's Gram matrix
_INCREMENTAL = True  # False: every piecewise refit gathers and bins all its rows again (fit_ref; the tests' oracle)


def _solve(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


class _Ridge:
    """Ridge on standardised columns, from running sums of the shifted design [D, y] over usable rows."""

    def __init__(self, X, y, w, design, flags, min_count, lam):
        self.D = design
        self.flags = np.array([np.flatnonzero(design == c)[0] for c in flags], int)
        Z = np.column_stack([X[:, design], y])
        Z = np.where(w[:, None], Z, 0.0)
        u0 = np.flatnonzero(w)[0]
        self.shift = Z[u0].copy()
        self.Zs = np.where(w[:, None], Z - self.shift, 0.0)
        self.w = w
        self.cw = np.r_[0, np.cumsum(w)]
        self.cs = np.vstack([np.zeros(Z.shape[1]), np.cumsum(self.Zs, 0)])
        self.cnz = np.vstack([np.zeros((1, len(flags)), int), np.cumsum((X[:, flags] != 0) & w[:, None], 0)])
        self.S2 = np.zeros((Z.shape[1], Z.shape[1]))
        self.lo = self.hi = 0
        self.moves = 0
        self.min_count, self.lam = min_count, lam

    def _move(self, lo, hi):
        self.moves += 1
        if lo > 0 and self.moves % _REBUILD == 0:  # a rolling window: rebuild so drift does not grow with length
            B = self.Zs[lo:hi]
            self.S2 = B.T @ B
            self.lo, self.hi = lo, hi
            return
        if hi > self.hi:
            B = self.Zs[self.hi:hi]
            self.S2 += B.T @ B
        if lo > self.lo:
            B = self.Zs[self.lo:lo]
            self.S2 -= B.T @ B
        self.lo, self.hi = lo, hi

    def fit(self, lo, hi, resid=True, drop_cols=None):
        self._move(lo, hi)
        n = self.cw[hi] - self.cw[lo]
        S1 = self.cs[hi] - self.cs[lo]
        mean = S1 / n
        C = self.S2 / n - np.outer(mean, mean)
        p = len(self.D)
        sd = np.sqrt(np.maximum(np.diag(C)[:p], 0.0))
        tol = 1e-9 * (np.abs(self.shift[:p]) + np.abs(mean[:p])) + 1e-300
        act = sd > tol
        if drop_cols is not None:
            act[drop_cols] = False
        if len(self.flags):
            nz = self.cnz[hi] - self.cnz[lo]
            act[self.flags[nz < self.min_count]] = False
        a = np.flatnonzero(act)
        beta = np.zeros(p)
        if len(a):
            s = sd[a]
            Rm = C[np.ix_(a, a)] / np.outer(s, s)
            rhs = C[a, p] / s
            beta[a] = _solve(Rm + self.lam * np.eye(len(a)), rhs) / s
        if not resid:
            return dict(mean=mean, beta=beta, act=a)
        idx = lo + np.flatnonzero(self.w[lo:hi])
        Zt = self.Zs[idx]
        resid = Zt[:, p] - mean[p] - (Zt[:, a] - mean[a]) @ beta[a]
        return dict(mean=mean, beta=beta, act=a, idx=idx, resid=resid)

    def predict(self, X, m):
        a = m["act"]
        return m["mean"][-1] + self.shift[-1] + _rowdot(X, self.D[a], self.shift[a] + m["mean"][a], m["beta"][a])

    def coef(self, m, ncol):
        c = np.zeros(ncol)
        c[self.D] = m["beta"]
        return c


class _Piecewise:
    """One-hot cells of a joint random partition of hour, weekday and the first extra column, plus a ridge-linear
    part in the lags and the other extra columns. Partition inputs are clamped to the training range."""

    def __init__(self, X, y, w, layout, min_count, lam, kappa, rng, cfg):
        self.X, self.y, self.w = X, y, w
        self.min_count, self.lam, self.kappa = min_count, lam, kappa
        hb = int(rng.integers(cfg["pw_hour_bins"][0], cfg["pw_hour_bins"][1] + 1))
        self.hcuts = np.sort(rng.choice(np.arange(1, 24), hb - 1, replace=False)).astype(float)
        g = int(rng.integers(cfg["pw_wday_groups"][0], cfg["pw_wday_groups"][1] + 1))
        self.wgroup = rng.integers(0, g, 7)
        self.G = g
        eb = int(rng.integers(cfg["pw_extra_bins"][0], cfg["pw_extra_bins"][1] + 1))
        self.eu = np.sort(rng.random(eb - 1))
        self.hb, self.eb = hb, eb
        self.K = hb * g * eb
        self.hc, self.wc, self.ec = layout["hour"], layout["wday"], layout["first_extra"]
        ex = list(range(layout["extra"].start, layout["extra"].stop))
        self.lin = np.array(list(range(layout["lags"].start, layout["lags"].stop)) + [c for c in ex if c != self.ec], int)
        self.flags = set(layout["flags"])
        self.e_flag = self.ec is not None and self.ec in self.flags
        fl = [c for c in layout["flags"]]
        self.fl_cols = np.array(fl, int)
        self.cnz = np.vstack([np.zeros((1, len(fl)), int), np.cumsum((X[:, fl] != 0) & w[:, None], 0)])
        pc = [self.hc, self.wc] + ([self.ec] if self.ec is not None else [self.hc])
        self.P = np.ascontiguousarray(X[:, pc])
        Z = np.column_stack([X[:, self.lin], y])
        self.shift = Z[np.flatnonzero(w)[0]].copy()
        self.Ls = np.where(w[:, None], Z - self.shift, 0.0)
        # what fit carries from one refit to the next (fit's docstring): the usable rows, gathered once
        self.widx = np.flatnonzero(w)
        self.Pw = self.P[self.widx]
        self.Lw = self.Ls[self.widx]
        self.cw = np.r_[0, np.cumsum(w)]
        self._cell_key, self._cell, self._cell_n, self._cell_a = None, np.zeros(len(self.widx), np.int64), 0, 0
        self._sg_blk, self._sg_pref = {}, [(np.zeros(self.Lw.shape[1]), np.zeros((self.Lw.shape[1], self.Lw.shape[1])))]
        self._mr_key, self._mr_blk, self._mr_pref = None, {}, []
        self._rng_n, self._rng = 0, None

    def _count(self, c, lo, hi):
        j = int(np.flatnonzero(self.fl_cols == c)[0])
        return self.cnz[hi, j] - self.cnz[lo, j]

    def _cells(self, X, m, cols=None):
        hc, wc, ec = cols or (self.hc, self.wc, self.ec)
        h = np.clip(X[:, hc], m["hr"][0], m["hr"][1])
        wd = np.clip(X[:, wc], m["wr"][0], m["wr"][1])
        hi = np.searchsorted(self.hcuts, h, side="right")
        wi = self.wgroup[np.clip(np.nan_to_num(wd), 0, 6).astype(int)]
        if self.ec is None or not m["e_on"]:
            ei = np.full(len(X), self.eb - 1)
        else:
            e = np.clip(X[:, ec], m["er"][0], m["er"][1])
            cuts = m["er"][0] + self.eu * (m["er"][1] - m["er"][0])
            ei = np.searchsorted(cuts, e, side="right")
        return (hi * self.G + wi) * self.eb + ei

    def fit(self, lo, hi, resid=True):
        """The fit on the usable rows in [lo, hi): fit_ref's result, bit for bit (tests compare them), without
        gathering and binning every training row again at each refit. A training row's hour and weekday clip are the
        identity on its own training range, so its cell changes only with the extra column's range and use: the cells
        are cached under that key and extended. With an expanding window (lo = 0) the training rows are a prefix of the
        usable rows (a view of them, gathered once), the ranges are running minima and maxima, and the per-cell sums
        of the complete 8,192-row chunks are kept as fit_ref's running total, to which only the rest is added."""
        if not _INCREMENTAL:
            return self.fit_ref(lo, hi, resid)
        a_, b_ = int(self.cw[lo]), int(self.cw[hi])
        idx = self.widx[a_:b_]
        n, K = len(idx), self.K
        Pt = self.Pw[a_:b_]
        if a_ == 0 and self._rng is not None and b_ >= self._rng_n:  # running ranges (min and max are exact)
            mn, mx = self._rng
            if b_ > self._rng_n:
                nw = self.Pw[self._rng_n:b_]
                mn, mx = np.minimum(mn, nw.min(0)), np.maximum(mx, nw.max(0))
        else:
            mn, mx = Pt.min(0), Pt.max(0)
        self._rng_n, self._rng = (b_, (mn, mx)) if a_ == 0 else (0, None)
        m = dict(hr=(mn[0], mx[0]), wr=(mn[1], mx[1]))
        m["e_on"] = self.ec is not None and (not self.e_flag or self._count(self.ec, lo, hi) >= self.min_count)
        if self.ec is not None:
            m["er"] = (mn[2], mx[2])
        key = (m.get("er"), m["e_on"])
        if key != self._cell_key:
            self._cell_key, self._cell_n, self._cell_a = key, 0, a_
        if self._cell_a > a_ or self._cell_n < b_:
            if self._cell_a > a_ or self._cell_n < self._cell_a:
                self._cell_a, self._cell_n = a_, a_
            self._cell[self._cell_n:b_] = self._cells(self.Pw[self._cell_n:b_], m, (0, 1, 2))
            self._cell_n = b_
        cell = self._cell[a_:b_]
        Lt = self.Lw[a_:b_]
        p = Lt.shape[1] - 1
        CH = 4096
        if self._mr_key != key:
            self._mr_key = key
            self._mr_blk = {}
            self._mr_pref = [(np.zeros(K), np.zeros((K, p + 1)))]
        if a_ == 0:
            nfull = b_ // CH
            while len(self._mr_pref) <= nfull:
                k = len(self._mr_pref) - 1
                if k in self._mr_blk and k in self._sg_blk:
                    sc, gc = self._sg_blk[k]
                    cc_, mc = self._mr_blk[k]
                else:
                    sc, gc, cc_, mc = _pw_chunk(self.Lw, self._cell, k * CH, (k + 1) * CH, K)
                    if k not in self._sg_blk:
                        self._sg_blk[k] = (sc, gc)
                    self._mr_blk[k] = (cc_, mc)
                if len(self._sg_pref) <= k + 1:
                    ps, pg = self._sg_pref[-1]
                    self._sg_pref.append((ps + sc, pg + gc))
                pc, pm = self._mr_pref[-1]
                self._mr_pref.append((pc + cc_, pm + mc))
            S = self._sg_pref[nfull][0].copy()
            G = self._sg_pref[nfull][1].copy()
            cnt = self._mr_pref[nfull][0].copy()
            Mr = self._mr_pref[nfull][1].copy()
            c_from = nfull * CH
            if c_from < b_:
                sc, gc, cc_, mc = _pw_chunk(self.Lw, self._cell, c_from, b_, K)
                S += sc
                G += gc
                cnt += cc_
                Mr += mc
        else:
            S = np.zeros(p + 1)
            G = np.zeros((p + 1, p + 1))
            cnt = np.zeros(K)
            Mr = np.zeros((K, p + 1))
            for s0, e0, blk in _chunk_ranges(a_, b_, CH):
                if blk >= 0:
                    if blk in self._mr_blk and blk in self._sg_blk:
                        sc, gc = self._sg_blk[blk]
                        cc_, mc = self._mr_blk[blk]
                    else:
                        sc, gc, cc_, mc = _pw_chunk(self.Lw, self._cell, s0, e0, K)
                        if blk not in self._sg_blk:
                            self._sg_blk[blk] = (sc, gc)
                        self._mr_blk[blk] = (cc_, mc)
                else:
                    sc, gc, cc_, mc = _pw_chunk(self.Lw, self._cell, s0, e0, K)
                S += sc
                G += gc
                cnt += cc_
                Mr += mc
        return self._finish(m, n, K, p, S, G, cnt, Mr, Lt, cell, idx, lo, hi, resid)

    def fit_ref(self, lo, hi, resid=True):
        """The fit as first written (every training row gathered and binned at each refit): the reference."""
        a_, b_ = int(self.cw[lo]), int(self.cw[hi])
        idx = lo + np.flatnonzero(self.w[lo:hi])
        n, K = len(idx), self.K
        Pt = self.P[idx]
        m = dict(hr=(Pt[:, 0].min(), Pt[:, 0].max()), wr=(Pt[:, 1].min(), Pt[:, 1].max()))
        m["e_on"] = self.ec is not None and (not self.e_flag or self._count(self.ec, lo, hi) >= self.min_count)
        if self.ec is not None:
            m["er"] = (Pt[:, 2].min(), Pt[:, 2].max())
        cell = self._cells(Pt, m, (0, 1, 2))
        Lt = self.Ls[idx]  # shifted [lin..., y], so sums do not cancel on large levels
        p = Lt.shape[1] - 1
        S = np.zeros(p + 1)
        G = np.zeros((p + 1, p + 1))
        cnt = np.zeros(K)
        Mr = np.zeros((K, p + 1))
        for s0, e0, _ in _chunk_ranges(a_, b_, 4096):
            sc, gc, cc_, mc = _pw_chunk(Lt, cell, s0 - a_, e0 - a_, K)
            S += sc
            G += gc
            cnt += cc_
            Mr += mc
        return self._finish(m, n, K, p, S, G, cnt, Mr, Lt, cell, idx, lo, hi, resid)

    def _finish(self, m, n, K, p, S, G, cnt, Mr, Lt, cell, idx, lo, hi, resid):
        mu = S / n
        C = G / n - np.outer(mu, mu)
        sd = np.sqrt(np.maximum(np.diag(C)[:p], 0.0))
        tol = 1e-9 * (np.abs(mu[:p]) + np.abs(self.shift[:p])) + 1e-300
        act = sd > tol
        for j, c in enumerate(self.lin):
            if c in self.flags and self._count(c, lo, hi) < self.min_count:
                act[j] = False
        a = np.flatnonzero(act)
        q = len(a)
        s = sd[a]
        A = np.zeros((K + q, K + q))
        A[np.arange(K), np.arange(K)] = cnt + self.kappa
        M = (Mr[:, a] - np.outer(cnt, mu[a])) / s
        A[:K, K:] = M
        A[K:, :K] = M.T
        A[K:, K:] = n * C[np.ix_(a, a)] / np.outer(s, s) + self.lam * n * np.eye(q)
        b = np.r_[Mr[:, p] - cnt * mu[p], n * C[a, p] / s]
        sol = _solve(A, b)
        slope = sol[K:] / s
        m.update(ymu=mu[p] + self.shift[p], cell_eff=sol[:K], slope=slope, mu=mu[a] + self.shift[a], act=a, idx=idx)
        if resid:
            m["resid"] = Lt[:, p] - (mu[p] + sol[:K][cell] + (Lt[:, a] - mu[a]) @ slope)
        return m

    def predict(self, X, m):
        cell = self._cells(X, m)
        a = m["act"]
        out = m["ymu"] + m["cell_eff"][cell] + _rowdot(X, self.lin[a], m["mu"], m["slope"])
        bad = ~np.isfinite(X[:, [self.hc, self.wc]]).all(1)
        if self.ec is not None and m["e_on"]:
            bad |= ~np.isfinite(X[:, self.ec])
        return np.where(bad, np.nan, out)

    def coef(self, m, ncol):
        c = np.zeros(ncol)
        c[self.lin[m["act"]]] = m["slope"]
        if self.ec is not None and m["e_on"]:
            c[self.ec] = np.nan  # partitioned, not linear
        return c


def walk_forward(F, y, refit_rows, window, kind, rng, min_count=0, lead=1, start=0, stop=None, fits=None,
                 quantiles=False, mask_cols=None):
    """Walk-forward forecasts of y from features F.

    refit_rows: rows between refits (R). window: None for an expanding window, else the rolling window in rows.
    kind: "ridge" (on calendar terms, lags and extra) or "piecewise" (needs a `Features` layout). A flag column is
    zeroed until it has `min_count` non-zero training rows in the window. lead: the forecast lead in rows (use
    `features(min_age=lead + stale)`). Refits are at start, start + R, ... (start = 0: R, 2R, ...), never at or
    after `stop` (the fit then stays frozen). A refit with fewer than `min_train_rows` usable training rows is
    skipped and the previous fit stays in force. A fit's forecasts are clipped to its training targets' range widened
    by `forecast_range_margin` ranges a side (Task 22: unbounded ridge and piecewise extrapolation reached 1e88
    window scales in gate C's worlds; a real forecaster never emits values so far beyond what it has seen).

    A row with any nan in F is never a training row and gets a nan forecast.

    Returns (forecast (N,), resid_quantiles): with `quantiles=True`, resid_quantiles is (N, 2), the in-sample
    residual quantiles (`resid_q` levels) of the fit in force at each row, nan before the first fit; otherwise None
    (the in-sample residuals, the cost of a band, are then not computed). The forecast is nan before the first fit.
    If `fits` is a list, each fit appends a dict with r, lo, idx (training rows), resid (in-sample residuals on idx),
    coef (raw-unit linear coefficient per column of F); residuals are computed for it whatever `quantiles` is.
    """
    cfg = _cfg()
    X = np.asarray(F, float)
    y = np.asarray(y, float)
    N = len(y)
    if X.shape[0] != N:
        raise ValueError("F and y differ in length")
    if kind not in ("ridge", "piecewise"):
        raise ValueError(f"unknown learner kind {kind!r}")
    layout = getattr(F, "layout", None)
    if layout is not None and layout["ncol"] != X.shape[1]:
        raise ValueError("F's columns no longer match its layout")
    if kind == "piecewise" and layout is None:
        raise ValueError("the piecewise learner needs a Features layout (use learners.features)")
    R, lead = int(refit_rows), int(lead)
    if R < 1 or lead < 1:
        raise ValueError("refit_rows and lead must be at least 1")
    fc = np.full(N, np.nan)
    rq = np.full((N, 2), np.nan) if quantiles else None
    need = quantiles or fits is not None
    w = np.isfinite(y) & np.isfinite(X).all(1)
    rs = _schedule(N, R, lead, start, stop)
    if not rs or not w[:rs[-1]].any():
        return fc, rq
    lam, qs = float(cfg["ridge_lambda_per_row"]), [float(v) for v in cfg["resid_q"]]
    margin = float(cfg.get("forecast_range_margin", np.inf))
    nmin = int(cfg["min_train_rows"])
    if kind == "ridge":
        if layout is None:
            design, flags = np.arange(X.shape[1]), []
        else:
            design = np.arange(2, X.shape[1])
            flags = list(layout["flags"])
        model = _Ridge(X, y, w, design, flags, min_count, lam)
        mc_idx, mc_mask = (None, None)
        if mask_cols is not None:
            cols_m, mc_mask = mask_cols
            mc_idx = np.array([np.flatnonzero(design == c)[0] for c in cols_m], int)
    else:
        model = _Piecewise(X, y, w, layout, min_count, lam, float(cfg["cell_prior_rows"]), rng, cfg)
        mc_idx, mc_mask = (None, None)
    cw = np.r_[0, np.cumsum(w)]
    cur = None
    yr, yr_n = None, 0  # running (min, max) of the usable targets below yr_n (expanding windows)
    for k, r in enumerate(rs):
        lo = 0 if window is None else max(0, r - int(window))
        if cw[r] - cw[lo] >= nmin:
            if mc_idx is not None and mc_mask[k]:
                m = model.fit(lo, r, resid=need, drop_cols=mc_idx)
            else:
                m = model.fit(lo, r, resid=need)
            # Task 22: a fit's forecasts stay within margin ranges of what it trained on
            if lo == 0 and _INCREMENTAL:
                yn = y[yr_n:r][w[yr_n:r]]
                if len(yn):
                    yr = (yn.min(), yn.max()) if yr is None else (min(yr[0], yn.min()), max(yr[1], yn.max()))
                yr_n = r
                ymn, ymx = yr if yr is not None else (None, None)
                if ymn is not None and (ymn == 0 or ymx == 0):  # which zero a reduction keeps: the full one decides
                    yt = y[lo:r][w[lo:r]]
                    ymn, ymx = yt.min(), yt.max()
            else:
                yt = y[lo:r][w[lo:r]]
                ymn, ymx = (yt.min(), yt.max()) if len(yt) else (None, None)
            span = float(ymx - ymn) if ymn is not None else 0.0
            bound = (float(ymn) - margin * span, float(ymx) + margin * span) if ymn is not None else (-np.inf, np.inf)
            cur = (m, np.quantile(m["resid"], qs) if quantiles else None, bound)
            if fits is not None:
                idx, resid = m["idx"], m["resid"]
                fits.append(dict(r=r, lo=lo, idx=idx, resid=resid, coef=model.coef(m, X.shape[1])))
        if cur is None:
            continue
        a = r + lead - 1
        b = (rs[k + 1] + lead - 1) if k + 1 < len(rs) else N
        b = min(b, N)
        seg = np.clip(model.predict(X[a:b], cur[0]), *cur[2])
        fc[a:b] = np.where(np.isfinite(X[a:b]).all(1), seg, np.nan)  # an input's outage is the base's outage
        if quantiles:
            rq[a:b] = cur[1]
    return fc, rq


# ================================================================ smoothing and naive family

def smooth(y, tday, step, kind, rng, lead=1):
    """History-only forecasts of y at `lead` rows: "snaive" (the value one period back, k periods where the lead
    exceeds one), "phase_mean" (mean of the last m same-phase values) or "ets" (exponential smoothing with an
    additive seasonal profile). The period is P2 with probability `p_long_period`, else P1. nan until defined."""
    cfg = _cfg()
    y = np.asarray(y, float)
    N = len(y)
    if len(np.asarray(tday)) != N:
        raise ValueError("y and tday differ in length")
    lead = int(lead)
    if lead < 1:
        raise ValueError("lead must be at least 1")
    P1, P2, _ = steps.periods(step)
    P = P2 if rng.random() < float(cfg["p_long_period"]) else P1
    k = math.ceil(lead / P)
    t = np.arange(N)
    yc = _ffill(y)

    def back(v, off):
        out = np.full(N, np.nan)
        if off < N:
            out[off:] = v[:N - off]
        return out

    if kind == "snaive":
        return back(yc, k * P)
    if kind == "phase_mean":
        mm = int(rng.integers(cfg["phase_mean_periods"][0], cfg["phase_mean_periods"][1] + 1))
        S = np.column_stack([back(y, (k + i) * P) for i in range(mm)])
        n = np.isfinite(S).sum(1)
        mean = np.where(n > 0, np.nansum(S, 1) / np.maximum(n, 1), np.nan)
        return np.where(n > 0, mean, back(yc, k * P))
    if kind == "ets":
        lo, hi = cfg["ets_alpha"]
        alpha = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
        lo, hi = cfg["ets_gamma"]
        gamma = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
        lev, srow = _ets_smooth_nb(y, int(P), alpha, gamma)
        f = back(lev, lead) + back(srow, k * P)
        f[:min(N, k * P)] = back(lev, lead)[:min(N, k * P)]  # no seasonal estimate yet: the profile starts at 0
        return f
    raise ValueError(f"unknown smoothing kind {kind!r}")


# ================================================================ schedule

def draw_schedule(rng, step, m=None):
    """Refit interval (log-uniform `base_refit_days`, in rows of the step) and window (`base_window`: None for an
    expanding window, else rolling, log-uniform `rolling_window_days`, at least one refit interval)."""
    m = m or manifest.load()
    rpd = 1.0 / steps.STEPS[step]
    lo, hi = m["params"]["base_refit_days"]
    R = max(1, int(round(float(np.exp(rng.uniform(math.log(lo), math.log(hi)))) * rpd)))
    window = None
    if manifest.choice(rng, m, "base_window") == "rolling":
        lo, hi = m["params"]["learners"]["rolling_window_days"]
        window = max(R, int(m["params"]["learners"]["min_train_rows"]),
                     int(round(float(np.exp(rng.uniform(math.log(lo), math.log(hi)))) * rpd)))
    return dict(refit_rows=R, window=window)
