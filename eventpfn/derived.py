"""Derived sources (spec 4.4): sources computed from the claim set's own claims that make claims and are trusted by their
records like any other.

Public interface (Tasks 13, 14, 18, 23, 25 and 40 build on it):

  add(L, window=None, manifest=None) -> ClaimSet     the derived sources below, with outcomes; RECORD claims rebuilt
  without(L, srcs) -> ClaimSet                       = claims.without(L, srcs, rederive=add, keep_dropped=True)
  at_question(L, question) -> Claims               last and drift about the question's interval at its horizon
  combine(L, members, lclass, half_life, shrink, prior_var=None, blend=0.0, min_outcomes=16, min_sources=2,
          src=-1) -> (Claims, weights)            the Bates-Granger combination of `members` at one lead class
  lead_set(L, issue_row=inf) -> sorted lead classes  of the non-derived numeric target sources (first used <= issue_row), 1 always
  BG_NAME(setting) -> source name, NAMES           the fixed derived source names

Derived sources, each emitting one-row forecasts of every target row for each lead class in lead_set(L) (a fixed
lead h: issued at r - h + 1; BLOCK: per row, the earliest block issue of any non-derived numeric target source),
each from what is visible at its issue time (rows below u = floor(issued)):
  ar(<base>)   per base and lead class of that base: base + mu + rho (e_prev - mu), v8's AR(1)+bias correction; mu
               the mean of the last 28 visible errors in the window, rho their lag-1 autocorrelation over the window
               (0 with fewer than 8 pairs), e_prev the last; needs 8 visible errors. Parent: the base.
  snaive       y[r - k P1], the smallest k >= 1 whose row is visible. Parent: the truth.
  phase_mean   mean of the visible same-phase values y[r - k P1] inside the window. Parent: the truth.
  peers        (other keys only) a non-numeric claim per row: surprise = the mean local surprise of the other keys
               at lag 1 (local_surprise: median / 1.4826 MAD of the 64 rows before, else their sd), size = their
               mean one-row change y_k[u - 1] - y_k[u - 2], each over its own window scale (1.4826 MAD of the key's
               visible window rows, at least 16, else their sd; v8's panel rule; a constant window gives a change
               of 0). Both scales take the sd when the MAD is degenerate, below PEER_DEGEN (1e-4) of the window's
               range, not only when it is 0, so a key's change over its scale is at most 1 / PEER_DEGEN (both rows
               are in the window) and is clipped there (PEER_SIZE_CAP); no floor depends on the level, so a change
               of units a y + b (a > 0) leaves both unchanged, and
               values within PEER_SNAP (1e-8) of 0 are 0; extra: peer_lz (n, 3) lags 1-3, peer_lz_n (n, 3),
               peer_d1, peer_n (keys used for the change). Keys with a missing row are skipped and counted out.
               Parents: the other keys' truth sources.
  last         y[j], j the newest finite row visible at the issue. Band: the 5% and 95% points of its own visible
               errors in the window (at least 16), added to its point. Parent: the truth.
  drift        y[j] + (y[j] - y[j - 1]) (no claim when row j - 1 is missing). Band as last. Parent: the truth.
  bg:hl<H>:sh<S>  per manifest params.derived_bg setting: the members' points (the non-derived numeric target
               sources, last and drift, at the lead class) weighted by scripts/bench/stack_bars.bg_weights from their
               common visible outcome errors; absent with fewer than min_sources members forecasting the row or
               fewer than min_outcomes common visible outcomes. Members missing at a row are left out and the weights
               computed on the members present. The band is the point plus the weighted mean of the banded
               members' band offsets (weights renormalised over them); none if no member has a band. Parents: the
               members.

Choices made where the spec leaves one open (task-15-report.md): the window (records.WINDOW, 1,024 rows, or
L.meta["window"]) for ar, phase_mean, the band quantiles and peers' scales; snaive and phase_mean carry no band;
the rule that a derived source with one parent that has gone is not made again (L.meta["derived_made"]); a derived
source dropped by name stays dropped (L.meta["derived_off"], written by claims.without); bg and peers are rebuilt
only when one of their parents went (claims.without keeps them otherwise); after a drop, derived claims at a lead
class no longer in lead_set(L) are pruned with their outcomes.
"""
import math

import numpy as np

try:  # rolling order statistics are one compiled sliding pass (numba, in the box setups); numpy partitions without it
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=True, nogil=True)
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    import warnings
    warnings.warn("numba is not installed: derived's rolling medians and quantiles run on numpy partitions, far "
                  "slower (pip install numba==0.68.1)", RuntimeWarning, stacklevel=2)
    _HAVE_NUMBA = False

    def _njit(f):
        return f

from eventpfn import claims as LG
from eventpfn import records as RC

_I8 = np.int64
AR_MU_ROWS = 28
AR_MIN = 8
BAND_MIN = 16
BAND_Q = (0.05, 0.95)
LOCW, LZ_MIN, LZ_CLIP = 64, 4, 10.0
PEER_MIN = 16
# peers' local surprises and cross-key means are in units of each key's own dispersion; one within PEER_SNAP of 0
# is 0. Below that it is what is left of an exact cancellation (a median midway between two grid values, two keys'
# equal and opposite values averaged): rounding of the units, about 1e-12 (1e-10 at 1e6 ticks to the level), which
# a change of units y -> a y + b moves and a relative comparison cannot tell from signal. A key's own change over
# its scale is an exact difference and is not snapped.
PEER_SNAP = 1e-8
# peers' scales (local_surprise's 64 rows, a key's window rows): 1.4826 MAD unless it is degenerate, below PEER_DEGEN
# of the window's range (max - min of its finite values, 0 only for a constant window), when the window's sd is the
# scale. Without it a MAD of 0 took the sd but a MAD of 1e-17 next to a range of 1e10 (a key that sat at 9e-14 for
# half the window, then rose to 1e10) was the scale: a change of 1e10 over it was 1e26, and after y -> a y + b with
# b = 12.5 median |y| those 1e-17 differences round away, the MAD is 0, the sd is the scale and the change is 4
# (gate A, 21 Nov: sizes 4.1e20 against 12.3 and 1.2e26 against 15.9). Ratios of order statistics move with no unit,
# so the switch is unchanged by a y + b. Real windows keep their MAD: a 64-row window needs a move 1e4 times its
# typical deviation (a price spike from a flat cent-quantised market) to reach it, and the surprise is clipped at
# 10 long before that. Both rows of a change are in the window, so |change| <= range and a key's change over a
# MAD scale is at most 1 / PEER_DEGEN; PEER_SIZE_CAP clips at that bound (over an sd scale it is below sqrt(2 n)).
PEER_DEGEN = 1e-4
PEER_SIZE_CAP = 1.0 / PEER_DEGEN
NAMES = ("snaive", "phase_mean", "peers", "last", "drift")


def BG_NAME(setting):
    return f"bg:hl{setting['halflife_rows']:g}:sh{setting['shrinkage']:g}"


def _bg_cfg(manifest=None):
    return (RC.manifest() if manifest is None else manifest)["params"]["derived_bg"]


def _bg_weights():
    from eventpfn._helpers import bg_weights
    return bg_weights


# ------------------------------------------------------------------------------------------------ helpers

def _targets(L):
    """Non-derived numeric non-truth sources about the target."""
    S = L.sources
    return [s for s in range(len(S)) if S.numeric[s] and not S.derived[s] and not S.is_truth[s] and S.qty[s] == 0]


def _one_row(L, src, lc):
    """Source src's one-row forecasts of the target at lead class lc, the latest-issued per row: (rows, issued,
    loc, lo, hi) sorted by row."""
    c = L.claims
    m = np.flatnonzero((c.kind == LG.STATEMENT) & (c.src == src) & (c.qty == 0) & ~c.watch & (c.lclass == lc)
                       & (c.a1 - c.a0 == 1) & np.isfinite(c.loc) & (c.a0 >= 0))  # rows past the truth too
    return _one_row_of(c, m)


def _one_row_of(c, m):
    if not len(m):
        z = np.zeros(0)
        return np.zeros(0, _I8), z, z, z, z
    o = m[np.lexsort((m, c.issued[m], c.a0[m]))]
    r = c.a0[o].astype(_I8)
    keep = np.r_[r[1:] != r[:-1], True]
    o = o[keep]
    return c.a0[o].astype(_I8), c.issued[o], c.loc[o], c.lo[o], c.hi[o]


class _OneRows:
    """_one_row(L, src, lc) for many (src, lc) of one claim set whose claims do not change: the mask shared by all of
    them once, each result once (the same arrays as _one_row's)."""

    def __init__(self, L):
        c = L.claims
        self.c = c
        self.base = np.flatnonzero((c.kind == LG.STATEMENT) & (c.qty == 0) & ~c.watch & (c.a1 - c.a0 == 1)
                                   & np.isfinite(c.loc) & (c.a0 >= 0))
        self.src, self.lc = c.src[self.base], c.lclass[self.base]
        self.memo = {}

    def __call__(self, src, lc):
        key = (int(src), int(lc))
        if key not in self.memo:
            self.memo[key] = _one_row_of(self.c, self.base[(self.src == src) & (self.lc == lc)])
        return self.memo[key]


def lead_set(L, issue_row=np.inf):
    """Lead classes of the non-derived numeric target sources' forecasts, plus 1; with issue_row, only those first
    used at or before it (point in time)."""
    c, S = L.claims, L.sources
    tg = _targets(L)
    m = (c.kind == LG.STATEMENT) & np.isin(c.src, tg) & (c.qty == 0) & (c.lclass >= 0) & (c.issued <= issue_row)
    return sorted({1} | {int(v) for v in np.unique(c.lclass[m])})


def _issue_rows(L, lc):
    """(rows, issue times) at which derived sources forecast at lead class lc: lead 1 from the first row; another
    fixed lead only from the first issue of a non-derived target forecast at that lead (a lead class is not
    revealed before a source has used it)."""
    N = L.N
    if lc != LG.BLOCK:
        r = np.arange(N + lc, dtype=_I8)  # issued 1 .. N: rows up to N + lc - 1, past the truth's end
        s = (r - lc + 1).astype(float)
        ok = (s >= 1) & (s <= N)
        if lc != 1:
            c = L.claims
            m = (c.kind == LG.STATEMENT) & np.isin(c.src, _targets(L)) & (c.qty == 0) & (c.lclass == lc)
            ok &= s >= (c.issued[m].min() if m.any() else np.inf)
        return r[ok], s[ok]
    # Task 21: the earliest block issue of any target source per row (point in time: a world cut at t has the same
    # earliest issue for every row whose earliest is at or before t; "the first source with block claims" was not,
    # when that source starts after t and a later one before it)
    c = L.claims
    m = np.flatnonzero((c.kind == LG.STATEMENT) & np.isin(c.src, _targets(L)) & (c.qty == 0) & ~c.watch
                       & (c.lclass == LG.BLOCK) & (c.a1 - c.a0 == 1) & np.isfinite(c.loc) & (c.a0 >= 0))
    if not len(m):
        return np.zeros(0, _I8), np.zeros(0)
    o = m[np.lexsort((c.issued[m], c.a0[m]))]
    r = c.a0[o].astype(_I8)
    first = np.r_[True, r[1:] != r[:-1]]
    return r[first], c.issued[o][first]


def _u(iss, N):
    return np.clip(np.floor(iss).astype(_I8), 0, N)


def _last_index(y):
    """last[u] = newest finite row < u (-1 if none), u = 0 .. N."""
    N = len(y)
    a = np.where(np.isfinite(y), np.arange(N), -1)
    return np.r_[-1, np.maximum.accumulate(a)] if N else np.array([-1])


def _windows(x, u, W):
    """Rows x[u - W .. u - 1] for each u (nan before row 0): (len(u), W), a view."""
    xp = np.r_[np.full(W, np.nan), np.asarray(x, float)]
    return np.lib.stride_tricks.sliding_window_view(xp, W)[np.asarray(u, _I8)]


def _lerp(a, b, t):
    """numpy.quantile's linear interpolation, term for term."""
    d = b - a
    out = a + d * t
    return np.where(t >= 0.5, b - d * (1 - t), out)


def _row_quantiles(V, qs, nmin=1):
    """Per row of V: np.quantile of its finite values at qs (linear method) and the count; nan with fewer than nmin.
    Rows are grouped by their count so each group is one np.partition."""
    V = np.asarray(V, float)
    n = len(V)
    out = np.full((n, len(qs)), np.nan)
    fin = np.isfinite(V)
    cnt = fin.sum(1)
    if not n:
        return out, cnt
    X = np.where(fin, V, np.inf)
    for c in np.unique(cnt):
        if c < max(nmin, 1):
            continue
        g = np.flatnonzero(cnt == c)
        vi = np.array([q * (c - 1) for q in qs])  # numpy's virtual index for the linear method: q (n - 1)
        lo = np.floor(vi).astype(_I8)
        hi = np.minimum(lo + 1, c - 1)
        kth = np.unique(np.r_[lo, hi])
        P = np.partition(X[g], kth, axis=1)
        t = vi - lo
        out[g] = _lerp(P[:, lo], P[:, hi], t[None, :])
    return out, cnt


def _row_medians(V, nmin=1):
    """Per row: np.median of its finite values (nan with fewer than nmin) and the count."""
    V = np.asarray(V, float)
    n = len(V)
    out = np.full(n, np.nan)
    fin = np.isfinite(V)
    cnt = fin.sum(1)
    X = np.where(fin, V, np.inf)
    for c in np.unique(cnt):
        if c < max(nmin, 1):
            continue
        g = np.flatnonzero(cnt == c)
        k1, k2 = (c - 1) // 2, c // 2
        P = np.partition(X[g], sorted({k1, k2}), axis=1)
        out[g] = P[:, k1] if k1 == k2 else (P[:, k1] + P[:, k2]) / 2
    return out, cnt


def _rolling_quantiles_ref(e, u, W, qs, nmin, chunk=2048):
    """_rolling_quantiles by a numpy partition of every window (the reference, and the path without numba)."""
    N = len(e)
    u = np.clip(np.asarray(u, _I8), 0, N)
    out = np.full((len(u), len(qs)), np.nan)
    uu, inv = np.unique(u, return_inverse=True)
    res = np.full((len(uu), len(qs)), np.nan)
    for a in range(0, len(uu), chunk):
        res[a:a + chunk] = _row_quantiles(_windows(e, uu[a:a + chunk], W), qs, nmin)[0]
    out[:] = res[inv.ravel()]
    return out


def _rolling_quantiles(e, u, W, qs, nmin):
    """Per u: quantiles of e[max(0, u - W):u] over its finite values (nan where fewer than nmin): numpy.quantile's
    linear method, the order statistics read off a sorted sliding window (_sw_quant) and interpolated by _lerp as
    _row_quantiles does, so the values are those of _rolling_quantiles_ref bit for bit."""
    if not _HAVE_NUMBA:  # pragma: no cover
        return _rolling_quantiles_ref(e, u, W, qs, nmin)
    e = np.asarray(e, float)
    N = len(e)
    u = np.clip(np.asarray(u, _I8), 0, N)
    qs = np.asarray(qs, float)
    out = np.full((len(u), len(qs)), np.nan)
    uu, inv = np.unique(u, return_inverse=True)
    cnt, A, B = _sw_quant(e, uu, int(W), qs)
    ok = cnt >= max(nmin, 1)
    res = np.full((len(uu), len(qs)), np.nan)
    if ok.any():
        vi = qs[None, :] * (cnt[ok, None] - 1)  # numpy's virtual index for the linear method: q (n - 1)
        lo = np.floor(vi).astype(_I8)
        res[ok] = _lerp(A[ok], B[ok], vi - lo)
    out[:] = res[inv.ravel()]
    return out


# ------------------------------------------------------------------------------------------------ sliding windows
# The trailing window x[max(0, u - W):u] of each u (ascending) kept as a sorted array of its finite values: a step
# removes the rows that left and inserts the rows that came (binary search and a shift), or re-sorts the window when
# many rows changed. Medians, the MAD and quantiles are order statistics, read off it exactly; they are the values a
# numpy partition gives (equal values are equal bits, except that +0.0 and -0.0 are equal and a window holding both
# may give either sign of a zero, as np.partition may).

@_njit
def _sw_insert(s, c, v):
    lo, hi = 0, c
    while lo < hi:
        mid = (lo + hi) >> 1
        if s[mid] <= v:
            lo = mid + 1
        else:
            hi = mid
    for i in range(c, lo, -1):
        s[i] = s[i - 1]
    s[lo] = v
    return c + 1


@_njit
def _sw_remove(s, c, v):
    lo, hi = 0, c
    while lo < hi:
        mid = (lo + hi) >> 1
        if s[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    p = lo
    if v == 0.0:  # remove the zero of v's own sign, so the window holds exactly its rows' values
        neg = math.copysign(1.0, v) < 0
        q = p
        while q < c and s[q] == 0.0:
            if (math.copysign(1.0, s[q]) < 0) == neg:
                p = q
                break
            q += 1
    for i in range(p, c - 1):
        s[i] = s[i + 1]
    return c - 1


@_njit
def _sw_advance(x, s, c, a, b, a2, b2):
    """s[:c], the sorted finite values of x[a:b], moved to those of x[a2:b2] (a <= a2, b <= b2); the new count."""
    if a2 >= b or (a2 - a) + (b2 - b) > 64:
        c = 0
        for i in range(a2, b2):
            v = x[i]
            if math.isfinite(v):
                s[c] = v
                c += 1
        s[:c].sort()
        return c
    for i in range(a, a2):
        v = x[i]
        if math.isfinite(v):
            c = _sw_remove(s, c, v)
    for i in range(b, b2):
        v = x[i]
        if math.isfinite(v):
            c = _sw_insert(s, c, v)
    return c


@_njit
def _sw_kth_dev(s, m, p, na, nb, k):
    """The k-th smallest (0-based) of the na deviations below the median (s[p - 1], s[p - 2], ..., increasing) and
    the nb above it (s[p], s[p + 1], ..., increasing): k + 1 values taken, i of them from below."""
    lo = max(0, k + 1 - nb)
    hi = min(k + 1, na)
    while lo < hi:
        i = (lo + hi) >> 1
        j = k + 1 - i
        if abs(s[p - 1 - i] - m) < abs(s[p + j - 1] - m):
            lo = i + 1
        else:
            hi = i
    i = lo
    j = k + 1 - i
    out = -np.inf
    if i > 0:
        out = abs(s[p - i] - m)
    if j > 0:
        v = abs(s[p + j - 1] - m)
        if v > out:
            out = v
    return out


@_njit
def _blk_insert(blk, blen, ord_b, bmax, free_st, nfree, nblk, v):
    if nblk == 0:
        s = free_st[nfree - 1]
        nfree -= 1
        ord_b[0] = s
        blk[s, 0] = v
        blen[s] = 1
        bmax[0] = v
        return nfree, 1
    lo, hi = 0, nblk - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if bmax[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    bi = lo
    s = ord_b[bi]
    L = blen[s]
    lo, hi = 0, L
    while lo < hi:
        mid = (lo + hi) >> 1
        if blk[s, mid] <= v:
            lo = mid + 1
        else:
            hi = mid
    for i in range(L, lo, -1):
        blk[s, i] = blk[s, i - 1]
    blk[s, lo] = v
    L += 1
    blen[s] = L
    bmax[bi] = blk[s, L - 1]
    if L == 64:
        s2 = free_st[nfree - 1]
        nfree -= 1
        for j in range(32):
            blk[s2, j] = blk[s, 32 + j]
        blen[s] = 32
        blen[s2] = 32
        for j in range(nblk, bi + 1, -1):
            ord_b[j] = ord_b[j - 1]
            bmax[j] = bmax[j - 1]
        ord_b[bi + 1] = s2
        bmax[bi] = blk[s, 31]
        bmax[bi + 1] = blk[s2, 31]
        nblk += 1
    return nfree, nblk


@_njit
def _blk_remove(blk, blen, ord_b, bmax, free_st, nfree, nblk, v):
    lo, hi = 0, nblk - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if bmax[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    bi = lo
    s = ord_b[bi]
    L = blen[s]
    lo, hi = 0, L
    while lo < hi:
        mid = (lo + hi) >> 1
        if blk[s, mid] < v:
            lo = mid + 1
        else:
            hi = mid
    p = lo
    if v == 0.0:
        neg = math.copysign(1.0, v) < 0
        bi2, p2 = bi, p
        while bi2 < nblk:
            s2 = ord_b[bi2]
            L2 = blen[s2]
            while p2 < L2:
                val = blk[s2, p2]
                if val != 0.0:
                    bi2 = nblk
                    break
                if (math.copysign(1.0, val) < 0) == neg:
                    bi, p = bi2, p2
                    bi2 = nblk
                    break
                p2 += 1
            bi2 += 1
            p2 = 0
    s = ord_b[bi]
    L = blen[s]
    for i in range(p, L - 1):
        blk[s, i] = blk[s, i + 1]
    L -= 1
    blen[s] = L
    if L == 0:
        free_st[nfree] = s
        nfree += 1
        for j in range(bi, nblk - 1):
            ord_b[j] = ord_b[j + 1]
            bmax[j] = bmax[j + 1]
        nblk -= 1
    else:
        bmax[bi] = blk[s, L - 1]
        if L < 16:
            if bi + 1 < nblk and L + blen[ord_b[bi + 1]] <= 48:
                sr = ord_b[bi + 1]
                Lr = blen[sr]
                for j in range(Lr):
                    blk[s, L + j] = blk[sr, j]
                blen[s] = L + Lr
                bmax[bi] = blk[s, L + Lr - 1]
                free_st[nfree] = sr
                nfree += 1
                for j in range(bi + 1, nblk - 1):
                    ord_b[j] = ord_b[j + 1]
                    bmax[j] = bmax[j + 1]
                nblk -= 1
            elif bi > 0 and blen[ord_b[bi - 1]] + L <= 48:
                sl = ord_b[bi - 1]
                Ll = blen[sl]
                for j in range(L):
                    blk[sl, Ll + j] = blk[s, j]
                blen[sl] = Ll + L
                bmax[bi - 1] = blk[sl, Ll + L - 1]
                free_st[nfree] = s
                nfree += 1
                for j in range(bi, nblk - 1):
                    ord_b[j] = ord_b[j + 1]
                    bmax[j] = bmax[j + 1]
                nblk -= 1
    return nfree, nblk


@_njit
def _blk_rebuild(x, a2, b2, blk, blen, ord_b, bmax, free_st, tmp):
    c = 0
    for i in range(a2, b2):
        v = x[i]
        if math.isfinite(v):
            tmp[c] = v
            c += 1
    if c > 1:
        tmp[:c].sort()
    maxb = len(free_st)
    for i in range(maxb):
        free_st[i] = maxb - 1 - i
    nfree = maxb
    nblk = 0
    pos = 0
    while pos < c:
        sz = min(32, c - pos)
        s = free_st[nfree - 1]
        nfree -= 1
        for j in range(sz):
            blk[s, j] = tmp[pos + j]
        blen[s] = sz
        ord_b[nblk] = s
        bmax[nblk] = tmp[pos + sz - 1]
        nblk += 1
        pos += sz
    return c, nfree, nblk


@_njit
def _blk_advance(x, blk, blen, ord_b, bmax, free_st, tmp, c, nfree, nblk, a, b, a2, b2):
    if a2 >= b or (a2 - a) + (b2 - b) > 128:
        return _blk_rebuild(x, a2, b2, blk, blen, ord_b, bmax, free_st, tmp)
    for i in range(a, a2):
        v = x[i]
        if math.isfinite(v):
            nfree, nblk = _blk_remove(blk, blen, ord_b, bmax, free_st, nfree, nblk, v)
            c -= 1
    for i in range(b, b2):
        v = x[i]
        if math.isfinite(v):
            nfree, nblk = _blk_insert(blk, blen, ord_b, bmax, free_st, nfree, nblk, v)
            c += 1
    return c, nfree, nblk


@_njit
def _blk_at(blk, ord_b, boff, nblk, idx):
    lo, hi = 0, nblk - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if boff[mid + 1] <= idx:
            lo = mid + 1
        else:
            hi = mid
    return blk[ord_b[lo], idx - boff[lo]]


@_njit
def _blk_kth_dev(blk, ord_b, boff, nblk, m, p, na, nb, k):
    lo = max(0, k + 1 - nb)
    hi = min(k + 1, na)
    while lo < hi:
        i = (lo + hi) >> 1
        j = k + 1 - i
        if abs(_blk_at(blk, ord_b, boff, nblk, p - 1 - i) - m) < abs(_blk_at(blk, ord_b, boff, nblk, p + j - 1) - m):
            lo = i + 1
        else:
            hi = i
    i = lo
    j = k + 1 - i
    out = -np.inf
    if i > 0:
        out = abs(_blk_at(blk, ord_b, boff, nblk, p - i) - m)
    if j > 0:
        v = abs(_blk_at(blk, ord_b, boff, nblk, p + j - 1) - m)
        if v > out:
            out = v
    return out


@_njit
def _sw_med_mad_blk(x, u, W):
    n = len(u)
    cnt = np.zeros(n, np.int64)
    dcnt = np.zeros(n, np.int64)
    med = np.full(n, np.nan)
    mad = np.full(n, np.nan)
    rg = np.full(n, np.nan)
    maxb = (W // 16) + 16
    blk = np.empty((maxb, 64))
    blen = np.zeros(maxb, np.int64)
    ord_b = np.empty(maxb, np.int64)
    bmax = np.empty(maxb)
    free_st = np.empty(maxb, np.int64)
    for i in range(maxb):
        free_st[i] = maxb - 1 - i
    boff = np.empty(maxb + 1, np.int64)
    tmp = np.empty(max(W, 1))
    c, nfree, nblk, a, b = 0, maxb, 0, 0, 0
    for k in range(n):
        b2 = u[k]
        a2 = max(0, b2 - W)
        c, nfree, nblk = _blk_advance(x, blk, blen, ord_b, bmax, free_st, tmp, c, nfree, nblk, a, b, a2, b2)
        a, b = a2, b2
        cnt[k] = c
        if c == 0:
            continue
        boff[0] = 0
        for bi in range(nblk):
            boff[bi + 1] = boff[bi] + blen[ord_b[bi]]
        k1, k2 = (c - 1) // 2, c // 2
        v1 = _blk_at(blk, ord_b, boff, nblk, k1)
        v2 = v1 if k1 == k2 else _blk_at(blk, ord_b, boff, nblk, k2)
        m = v1 if k1 == k2 else (v1 + v2) / 2
        med[k] = m
        vmin = blk[ord_b[0], 0]
        vmax = bmax[nblk - 1]
        rg[k] = vmax - vmin
        if k1 != k2 and v1 < m <= v2:
            p = k2
        elif m <= v1 and (k1 == 0 or _blk_at(blk, ord_b, boff, nblk, k1 - 1) < m):
            p = k1
        else:
            lo, hi = 0, c
            while lo < hi:
                mid = (lo + hi) >> 1
                if _blk_at(blk, ord_b, boff, nblk, mid) < m:
                    lo = mid + 1
                else:
                    hi = mid
            p = lo
        if p == 0 or (math.isfinite(m) and math.isfinite(abs(vmin - m))):
            na = p
        else:
            lo, hi = 0, p
            while lo < hi:
                mid = (lo + hi) >> 1
                if math.isfinite(abs(_blk_at(blk, ord_b, boff, nblk, p - 1 - mid) - m)):
                    lo = mid + 1
                else:
                    hi = mid
            na = lo
        if p == c or (math.isfinite(m) and math.isfinite(abs(vmax - m))):
            nb = c - p
        else:
            lo, hi = 0, c - p
            while lo < hi:
                mid = (lo + hi) >> 1
                if math.isfinite(abs(_blk_at(blk, ord_b, boff, nblk, p + mid) - m)):
                    lo = mid + 1
                else:
                    hi = mid
            nb = lo
        dc = na + nb
        dcnt[k] = dc
        if dc == 0:
            continue
        j1, j2 = (dc - 1) // 2, dc // 2
        d1 = _blk_kth_dev(blk, ord_b, boff, nblk, m, p, na, nb, j1)
        mad[k] = d1 if j1 == j2 else (d1 + _blk_kth_dev(blk, ord_b, boff, nblk, m, p, na, nb, j2)) / 2
    return cnt, med, dcnt, mad, rg


@_njit
def _sw_quant_blk(x, u, W, qs):
    n = len(u)
    nq = len(qs)
    cnt = np.zeros(n, np.int64)
    A = np.full((n, nq), np.nan)
    B = np.full((n, nq), np.nan)
    maxb = (W // 16) + 16
    blk = np.empty((maxb, 64))
    blen = np.zeros(maxb, np.int64)
    ord_b = np.empty(maxb, np.int64)
    bmax = np.empty(maxb)
    free_st = np.empty(maxb, np.int64)
    for i in range(maxb):
        free_st[i] = maxb - 1 - i
    boff = np.empty(maxb + 1, np.int64)
    tmp = np.empty(max(W, 1))
    c, nfree, nblk, a, b = 0, maxb, 0, 0, 0
    for k in range(n):
        b2 = u[k]
        a2 = max(0, b2 - W)
        c, nfree, nblk = _blk_advance(x, blk, blen, ord_b, bmax, free_st, tmp, c, nfree, nblk, a, b, a2, b2)
        a, b = a2, b2
        cnt[k] = c
        if c == 0:
            continue
        boff[0] = 0
        for bi in range(nblk):
            boff[bi + 1] = boff[bi] + blen[ord_b[bi]]
        for jq in range(nq):
            vi = qs[jq] * (c - 1)
            lo = int(math.floor(vi))
            hi = min(lo + 1, c - 1)
            A[k, jq] = _blk_at(blk, ord_b, boff, nblk, lo)
            B[k, jq] = _blk_at(blk, ord_b, boff, nblk, hi)
    return cnt, A, B


@_njit
def _sw_med_mad(x, u, W):
    """Per u (ascending): the count of finite values in x[max(0, u - W):u], their median (np.median's even-count
    rule), the count of finite deviations |x - median|, their median and the values' range (max - min); nan where a
    count is 0."""
    if W > 96:
        return _sw_med_mad_blk(x, u, W)
    n = len(u)
    cnt = np.zeros(n, np.int64)
    dcnt = np.zeros(n, np.int64)
    med = np.full(n, np.nan)
    mad = np.full(n, np.nan)
    rg = np.full(n, np.nan)
    s = np.empty(max(W, 1))
    c, a, b = 0, 0, 0
    for k in range(n):
        b2 = u[k]
        a2 = max(0, b2 - W)
        c = _sw_advance(x, s, c, a, b, a2, b2)
        a, b = a2, b2
        cnt[k] = c
        if c == 0:
            continue
        k1, k2 = (c - 1) // 2, c // 2
        v1 = s[k1]
        v2 = v1 if k1 == k2 else s[k2]
        m = v1 if k1 == k2 else (v1 + v2) / 2
        med[k] = m
        rg[k] = s[c - 1] - s[0]
        # values below m (s[:p]) give deviations increasing downwards, the rest increasing upwards; a deviation that
        # overflows is not finite and is left out, as the partition of the finite deviations leaves it out
        if k1 != k2 and v1 < m <= v2:
            p = k2
        elif m <= v1 and (k1 == 0 or s[k1 - 1] < m):
            p = k1
        else:
            lo, hi = 0, c
            while lo < hi:
                mid = (lo + hi) >> 1
                if s[mid] < m:
                    lo = mid + 1
                else:
                    hi = mid
            p = lo
        if p == 0 or (math.isfinite(m) and math.isfinite(abs(s[0] - m))):
            na = p
        else:
            lo, hi = 0, p  # finite deviations below: a prefix of s[p - 1], s[p - 2], ...
            while lo < hi:
                mid = (lo + hi) >> 1
                if math.isfinite(abs(s[p - 1 - mid] - m)):
                    lo = mid + 1
                else:
                    hi = mid
            na = lo
        if p == c or (math.isfinite(m) and math.isfinite(abs(s[c - 1] - m))):
            nb = c - p
        else:
            lo, hi = 0, c - p
            while lo < hi:
                mid = (lo + hi) >> 1
                if math.isfinite(abs(s[p + mid] - m)):
                    lo = mid + 1
                else:
                    hi = mid
            nb = lo
        dc = na + nb
        dcnt[k] = dc
        if dc == 0:
            continue
        j1, j2 = (dc - 1) // 2, dc // 2
        d1 = _sw_kth_dev(s, m, p, na, nb, j1)
        mad[k] = d1 if j1 == j2 else (d1 + _sw_kth_dev(s, m, p, na, nb, j2)) / 2
    return cnt, med, dcnt, mad, rg


@_njit
def _sw_quant(x, u, W, qs):
    """Per u (ascending): the count c of finite values in x[max(0, u - W):u] and, per q, the order statistics
    numpy.quantile's linear method interpolates: at floor(q (c - 1)) (A) and the next, at most c - 1 (B)."""
    if W > 96:
        return _sw_quant_blk(x, u, W, qs)
    n = len(u)
    nq = len(qs)
    cnt = np.zeros(n, np.int64)
    A = np.full((n, nq), np.nan)
    B = np.full((n, nq), np.nan)
    s = np.empty(max(W, 1))
    c, a, b = 0, 0, 0
    for k in range(n):
        b2 = u[k]
        a2 = max(0, b2 - W)
        c = _sw_advance(x, s, c, a, b, a2, b2)
        a, b = a2, b2
        cnt[k] = c
        if c == 0:
            continue
        for jq in range(nq):
            vi = qs[jq] * (c - 1)
            lo = int(math.floor(vi))
            hi = min(lo + 1, c - 1)
            A[k, jq] = s[lo]
            B[k, jq] = s[hi]
    return cnt, A, B


def _claims(src, rows, iss, loc, lc, lo=np.nan, hi=np.nan, **kw):
    rows = np.asarray(rows, _I8)
    iss = np.asarray(iss, float)
    return LG.Claims(len(rows), src=src, issued=iss, a0=rows, a1=rows + 1, qty=0, loc=loc, lo=lo, hi=hi,
                     lead=(rows + 1) - iss, lclass=lc, **kw)


def _with_band(src, rows, iss, loc, lc, W, y):
    """Claims with the trailing 5-95% quantiles of the source's own visible errors as the band."""
    N = len(y)
    e = _err_rows(rows, loc, y)
    Qb = _rolling_quantiles(e, _u(iss, N), W, BAND_Q, BAND_MIN)
    return _claims(src, rows, iss, loc, lc, loc + Qb[:, 0], loc + Qb[:, 1])


# ------------------------------------------------------------------------------------------------ the simple sources

@_njit
def _phase_mean_nb(y, rows, u, P1, W):
    """Exact phase_mean in O(1) memory: per i, mean of finite y[rows[i] - (k0 + m) * P1] in [max(0, u[i] - W), N)."""
    n = len(rows)
    N = len(y)
    K = W // P1 + 1
    ok = np.zeros(n, np.bool_)
    val = np.empty(n)
    for i in range(n):
        r = rows[i]
        ui = u[i]
        d = r - ui + 1
        k0 = (d + P1 - 1) // P1 if d > 0 else 1
        if k0 < 1:
            k0 = 1
        lo = ui - W
        if lo < 0:
            lo = 0
        s = 0.0
        cnt = 0
        j = r - k0 * P1
        for _ in range(K):
            if j < lo:
                break
            if j < N:
                v = y[j]
                if v == v:
                    s += v
                    cnt += 1
            j -= P1
        if cnt > 0:
            ok[i] = True
            val[i] = s / cnt
    return ok, val


def _simple(L, name, src, W):
    """Claims of snaive / phase_mean / last / drift at every lead class."""
    y = L.truth[0]
    N = L.N
    P1, _ = RC.periods(L)
    li = _last_index(y)
    parts = []
    for lc in lead_set(L):
        rows, iss = _issue_rows(L, lc)
        if not len(rows):
            continue
        u = _u(iss, N)
        if name in ("last", "drift"):
            j = li[u]
            ok = j >= 0
            if name == "drift":
                ok &= j >= 1
                ok[ok] &= np.isfinite(y[j[ok] - 1])
            j = j[ok]
            loc = y[j] if name == "last" else 2 * y[j] - y[j - 1]
            if len(j):
                parts.append(_with_band(src, rows[ok], iss[ok], loc, lc, W, y))
        elif name == "snaive":
            k = np.maximum(1, np.ceil((rows - u + 1) / P1).astype(_I8))  # smallest k with r - k P1 < u
            j = rows - k * P1
            ok = j >= 0
            ok[ok] &= np.isfinite(y[j[ok]])
            if ok.any():
                parts.append(_claims(src, rows[ok], iss[ok], y[j[ok]], lc))
        elif name == "phase_mean":
            ok, vm = _phase_mean_nb(np.ascontiguousarray(y, float), np.ascontiguousarray(rows, _I8),
                                    np.ascontiguousarray(u, _I8), int(P1), int(W))
            if ok.any():
                parts.append(_claims(src, rows[ok], iss[ok], vm[ok], lc))
    return LG.Claims.concat(parts)


def _err_rows(rows, loc, y):
    """Errors y - loc on the truth's rows (forecasts of rows past the truth have none yet)."""
    e = np.full(len(y), np.nan)
    inside = rows < len(y)
    e[rows[inside]] = y[rows[inside]] - np.asarray(loc)[inside]
    return e


def _ar(L, base, src, W):
    """v8's AR(1)+bias corrected base at each of the base's lead classes."""
    y = L.truth[0]
    N = L.N
    parts = []
    for lc in RC.lead_classes(L, base):
        if lc < 0:
            continue
        rows, iss, loc, _, _ = _one_row(L, base, int(lc))
        if not len(rows):
            continue
        e = _err_rows(rows, loc, y)
        fin = np.isfinite(e)
        u = _u(iss, N)
        lo = np.maximum(0, u - W)
        # finite errors in [lo, u): positions in the finite sequence
        fidx = np.flatnonzero(fin)
        fe = e[fidx]
        cs = np.r_[0, np.cumsum(fe)]
        ku = np.searchsorted(fidx, u)  # finite rows < u
        kl = np.searchsorted(fidx, lo)  # finite rows < lo
        nwin = ku - kl
        ok = nwin >= AR_MIN
        k28 = np.maximum(kl, ku - AR_MU_ROWS)
        with np.errstate(all="ignore"):
            mu = (cs[ku] - cs[k28]) / np.maximum(ku - k28, 1)
        eprev = np.where(ku > 0, fe[np.maximum(ku - 1, 0)] if len(fe) else 0.0, np.nan)
        # rho over pairs (j, j + 1), both finite, lo <= j, j + 1 < u
        pa = np.r_[fin[:-1] & fin[1:], False] if N else np.zeros(0, bool)
        a_ = np.where(pa, e, 0.0)
        b_ = np.where(pa, np.r_[e[1:], 0.0], 0.0)
        C = [np.r_[0, np.cumsum(x)] for x in (pa.astype(float), a_, b_, a_ * a_, b_ * b_, a_ * b_)]
        jhi = np.maximum(u - 1, lo)  # pairs with j < u - 1
        n_, sa, sb, saa, sbb, sab = (Cx[jhi] - Cx[lo] for Cx in C)
        with np.errstate(all="ignore"):
            va = saa - sa * sa / n_
            vb = sbb - sb * sb / n_
            cov = sab - sa * sb / n_
            den = np.sqrt(np.maximum(va, 0) * np.maximum(vb, 0))
            rho = np.where((n_ >= AR_MIN) & (den > 0), np.clip(cov / den, -0.99, 0.99), 0.0)
        rho = np.where(np.isfinite(rho), rho, 0.0)
        val = loc + mu + rho * (eprev - mu)
        ok &= np.isfinite(val)
        if ok.any():
            parts.append(_claims(src, rows[ok], iss[ok], val[ok], int(lc)))
    return LG.Claims.concat(parts)


# ------------------------------------------------------------------------------------------------ peers

def _peer_scale(smad, rg, sd):
    """Peers' scale rule, per window: smad (1.4826 MAD; nan when too few deviations) unless it is below PEER_DEGEN of
    the range rg (0 and nan included), then sd(z), the sd of the windows z (a boolean mask) that need it; 0 for a
    constant window (range 0)."""
    s = np.array(smad, float)
    with np.errstate(all="ignore"):
        const = rg == 0
        z = ~(s >= PEER_DEGEN * rg) & ~const
        if z.any():
            s[z] = sd(z)
    s[const] = 0.0
    return s


def _one_scale(smad, rg, v):
    """_peer_scale for one window v of finite values, with nan for a constant window (window_scale's rule)."""
    if rg == 0:
        return np.nan
    if smad >= PEER_DEGEN * rg:
        return smad
    sd = float(v.std())
    return sd if sd > 0 else np.nan


def local_surprise(y):
    """Per row r: (y[r] - median) / scale over the finite values among the 64 rows before r (at least 4), clipped to
    +-10; nan where y[r] is missing or the history is short. The scale is 1.4826 MAD, else (MAD below PEER_DEGEN of
    the window's range, 0 included) the window's sd; in a constant window (range 0) the surprise is 0 at the
    window's value and +-10 off it. eventpfn8._lz_rows floors the MAD at 1e-9 + 1e-6 |median| instead, which depends
    on the level: on flat keys (MAD 0) that floor decided the value, and a change of units y -> a y + b changed it.
    This rule is unchanged by a change of units with a > 0 and uses the same 64 rows. Median, MAD and range from the
    sliding window (_sw_med_mad), the sd by np.nanstd of the same window rows: local_surprise_ref's values bit for
    bit."""
    if not _HAVE_NUMBA:  # pragma: no cover
        return local_surprise_ref(y)
    y = np.asarray(y, float)
    N = len(y)
    out = np.full(N, np.nan)
    if N < 2:
        return out
    cnt, m, dcnt, mad, rg = _sw_med_mad(y, np.arange(N, dtype=_I8), LOCW)  # rows r - 64 .. r - 1
    ok = (cnt >= LZ_MIN) & np.isfinite(y)
    if ok.any():
        s = _peer_scale(1.4826 * np.where(dcnt[ok] >= LZ_MIN, mad[ok], np.nan), rg[ok],
                        lambda z: np.nanstd(_windows(y, np.flatnonzero(ok)[z], LOCW), 1))
        d = y[ok] - m[ok]
        with np.errstate(all="ignore"):
            out[ok] = np.where(s > 0, np.clip(d / np.where(s > 0, s, 1.0), -LZ_CLIP, LZ_CLIP),
                               np.sign(d) * LZ_CLIP)
    return out


def window_scale(v):
    """A key's window scale (finite values): 1.4826 MAD, else (MAD below PEER_DEGEN of the range) sd (v8's panel
    rule); nan with fewer than 16 values or a constant window (no scale). v8 fell back on max(|median| 1e-3, 1e-6)
    for a constant window, a level-relative floor; with nan the scale changes by the factor |a| under y -> a y + b,
    whatever b. The MAD and range from the sorted values (_sw_med_mad), the sd by v.std() of the finite values:
    window_scale_ref's value bit for bit."""
    if not _HAVE_NUMBA:  # pragma: no cover
        return window_scale_ref(v)
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < PEER_MIN:
        return np.nan
    _, _, dcnt, mad, rg = _sw_med_mad(v, np.array([n], _I8), n)
    if dcnt[0] != n:  # a deviation overflowed: np.median keeps it, the sliding kernel leaves it out
        return window_scale_ref(v)
    return _one_scale(1.4826 * float(mad[0]), float(rg[0]), v)


def window_scales(y, u, W, chunk=2048):
    """window_scale(y[max(0, u - W):u]) for each u, vectorised, except that a constant window (at least 16 values)
    gives 0 rather than nan: the caller (_peers) divides a change inside that window, which is exactly 0. The MAD
    and range from the sliding window (_sw_med_mad, u in any order), the sd (MAD degenerate) by np.nanstd of the
    window rows: window_scales_ref's values bit for bit."""
    if not _HAVE_NUMBA:  # pragma: no cover
        return window_scales_ref(y, u, W, chunk)
    y = np.asarray(y, float)
    u = np.asarray(u, _I8)
    out = np.full(len(u), np.nan)
    if not len(u):
        return out
    o = np.argsort(u, kind="stable")
    uo = u[o]
    if (uo < 0).any() or (uo > len(y)).any():
        return window_scales_ref(y, u, W, chunk)  # windows past the series (not used by _peers)
    cnt, _, dcnt, mad, rg = _sw_med_mad(y, uo, int(W))
    ok = cnt >= PEER_MIN
    if not ok.any():
        return out
    uk = uo[ok]

    def sd(z):  # quantised, stale or degenerate windows: the window's sd
        b_ = uk[z]
        return np.concatenate([np.nanstd(_windows(y, b_[a:a + chunk], W), 1) for a in range(0, len(b_), chunk)])
    out[o[ok]] = _peer_scale(1.4826 * np.where(dcnt[ok] >= PEER_MIN, mad[ok], np.nan), rg[ok], sd)
    return out


def local_surprise_ref(y):
    """local_surprise by numpy partitions of every window (the reference, and the path without numba).

    Per row r: (y[r] - median) / scale over the finite values among the 64 rows before r (at least 4), clipped to
    +-10; nan where y[r] is missing or the history is short. The scale is 1.4826 MAD, else (MAD 0) the window's sd;
    in a constant window the surprise is 0 at the window's value and +-10 off it. eventpfn8._lz_rows floors the MAD
    at 1e-9 + 1e-6 |median| instead, which depends on the level: on flat keys (MAD 0) that floor decided the value,
    and a change of units y -> a y + b changed it. This rule is unchanged by a change of units with a > 0 and uses
    the same 64 rows."""
    y = np.asarray(y, float)
    N = len(y)
    out = np.full(N, np.nan)
    if N < 2:
        return out
    V = _windows(y, np.arange(N), LOCW)  # V[r] = rows r - 64 .. r - 1
    m, cnt = _row_medians(V, LZ_MIN)
    ok = (cnt >= LZ_MIN) & np.isfinite(y)
    if ok.any():
        s, _ = _row_medians(np.abs(V[ok] - m[ok, None]), LZ_MIN)
        Vk = V[ok]
        s = _peer_scale(1.4826 * s, _row_range(Vk), lambda z: np.nanstd(Vk[z], 1))
        d = y[ok] - m[ok]
        with np.errstate(all="ignore"):
            out[ok] = np.where(s > 0, np.clip(d / np.where(s > 0, s, 1.0), -LZ_CLIP, LZ_CLIP),
                               np.sign(d) * LZ_CLIP)
    return out


def _row_range(V):
    """Per row of V (at least one finite value): max - min of its finite values (as _sw_med_mad: +-inf left out)."""
    f = np.isfinite(V)
    return np.where(f, V, -np.inf).max(1) - np.where(f, V, np.inf).min(1)


def window_scale_ref(v):
    """window_scale by np.median (the reference, and the path without numba).

    A key's window scale (finite values): 1.4826 MAD, else sd (v8's panel rule); nan with fewer than 16 values or
    a constant window (no scale). v8 fell back on max(|median| 1e-3, 1e-6) for a constant window, a level-relative
    floor; with nan the scale changes by the factor |a| under y -> a y + b, whatever b."""
    v = v[np.isfinite(v)]
    if len(v) < PEER_MIN:
        return np.nan
    m_ = float(np.median(v))
    sk = 1.4826 * float(np.median(np.abs(v - m_)))
    return _one_scale(sk, float(v.max() - v.min()), v)


def window_scales_ref(y, u, W, chunk=2048):
    """window_scales by numpy partitions of every window (the reference, and the path without numba).

    window_scale(y[max(0, u - W):u]) for each u, vectorised, except that a constant window (at least 16 values)
    gives 0 rather than nan: the caller (_peers) divides a change inside that window, which is exactly 0."""
    y = np.asarray(y, float)
    u = np.asarray(u, _I8)
    out = np.full(len(u), np.nan)
    for a in range(0, len(u), chunk):
        V = _windows(y, u[a:a + chunk], W)
        m, cnt = _row_medians(V, PEER_MIN)
        ok = cnt >= PEER_MIN
        if not ok.any():
            continue
        s, _ = _row_medians(np.abs(V[ok] - m[ok, None]), PEER_MIN)
        Vk = V[ok]
        sk = _peer_scale(1.4826 * s, _row_range(Vk), lambda z: np.nanstd(Vk[z], 1))
        o = out[a:a + chunk]
        o[ok] = sk
    return out


def _peers(L, src, W):
    N, Q = L.N, L.Q
    if Q < 2:
        return LG.Claims(0)
    keys = list(range(1, Q))
    K = len(keys)
    # per u = 0 .. N (rows below u visible): lags 1-3 of each key's local surprise, and its last change in scale
    LZ = np.full((K, N + 3), np.nan)
    D1 = np.full((K, N + 1), np.nan)
    uall = np.arange(N + 1)
    for a, q in enumerate(keys):
        yk = L.truth[q]
        lz = local_surprise(yk)
        lz[np.abs(lz) < PEER_SNAP] = 0.0
        LZ[a, 3:] = lz  # LZ[:, 3 + r]
        ch = np.full(N + 1, np.nan)
        ch[2:] = yk[1:N] - yk[:N - 1]  # ch[u] = y[u - 1] - y[u - 2]
        need = np.flatnonzero(np.isfinite(ch))
        if len(need):
            sc = window_scales(yk, need, W)
            with np.errstate(all="ignore"):  # a constant window (scale 0) holds both rows: its change is 0
                D1[a, need] = np.clip(np.where(sc > 0, ch[need] / np.where(sc > 0, sc, 1.0),
                                               np.where(sc == 0, 0.0, np.nan)), -PEER_SIZE_CAP, PEER_SIZE_CAP)
    lz_lag = np.stack([LZ[:, 3 + uall - 1 - g] for g in range(3)], 2)  # (K, N + 1, 3); index >= 0 by the pad
    for g in range(3):
        lz_lag[:, uall - 1 - g < 0, g] = np.nan
    flz = np.isfinite(lz_lag)
    lzn_all = flz.sum(0)
    with np.errstate(all="ignore"):
        lzm_all = np.where(lzn_all > 0, np.where(flz, lz_lag, 0).sum(0) / np.maximum(lzn_all, 1), np.nan)
    fd = np.isfinite(D1)
    d1n_all = fd.sum(0)
    with np.errstate(all="ignore"):
        d1m_all = np.where(d1n_all > 0, np.where(fd, D1, 0).sum(0) / np.maximum(d1n_all, 1), np.nan)
    lzm_all[np.abs(lzm_all) < PEER_SNAP] = 0.0
    d1m_all[np.abs(d1m_all) < PEER_SNAP] = 0.0
    parts = []
    for lc in lead_set(L):
        rows, iss = _issue_rows(L, lc)
        if not len(rows):
            continue
        u = _u(iss, N)
        ok = (lzn_all[u].sum(1) > 0) | (d1n_all[u] > 0)
        if not ok.any():
            continue
        r_, s_, i_ = rows[ok], iss[ok], u[ok]
        parts.append(LG.Claims(len(r_), src=src, issued=s_, a0=r_, a1=r_ + 1, qty=0, lead=(r_ + 1) - s_, lclass=lc,
                               surprise=lzm_all[i_, 0], size=d1m_all[i_],
                               extra={"peer_lz": lzm_all[i_], "peer_lz_n": lzn_all[i_].astype(_I8),
                                      "peer_d1": d1m_all[i_], "peer_n": d1n_all[i_].astype(_I8)}))
    return LG.Claims.concat(parts)


# ------------------------------------------------------------------------------------------------ the combination

def _member_rows(L, m, lc, N, one=None):
    """Per row 0 .. N - 1 (N >= the truth's length, rows past it included): member m's point, band offsets and
    issue time at lead class lc (nan where none). one: _one_row(L, m, lc) if already made."""
    F, lo, hi, iss = (np.full(N, np.nan) for _ in range(4))
    r, i_, loc, l_, h_ = _one_row(L, m, lc) if one is None else one
    F[r], lo[r], hi[r], iss[r] = loc, l_ - loc, h_ - loc, i_
    return F, lo, hi, iss


def combine(L, members, lclass, half_life, shrink, prior_var=None, blend=0.0, min_outcomes=16, min_sources=2,
            src=-1, one_rows=None, t_end=None):
    """The Bates-Granger combination of the members' one-row forecasts at lead class `lclass`. Weights for a row
    issued at s come from bg_weights on the members' errors of rows below floor(s), i.e. outcomes visible at s,
    computed separately for each set of members that forecast a row; rows past the truth's end that the members
    forecast are combined too. Where members issue a row at different times (two block sources at different hours),
    the row gets one combination per distinct member issue time, each from the members issued by then and issued
    then (Task 14: point in time). Returns (claims with source `src`, the weight matrix (rows, len(members)) of each
    row's latest-issued combination, 0 for a member left out of it, nan where the row has no claim). one_rows: a
    _OneRows of L (add shares one across settings and lead classes). t_end: when set, only combinations issued at or
    before t_end are computed."""
    from eventpfn import _helpers as SB
    bg_weights = _bg_weights()
    bg_at = SB.bg_weights_at if bg_weights is SB.bg_weights else None
    N = L.N
    k = len(members)
    one = [_one_row(L, m, lclass) if one_rows is None else one_rows(m, lclass) for m in members]
    NX = max([N] + [int(o[0].max()) + 1 for o in one if len(o[0])])  # rows past the truth that members forecast
    y = np.r_[L.truth[0], np.full(NX - N, np.nan)]
    Fm = np.full((NX, k), np.nan)
    LO, HI, IS = Fm.copy(), Fm.copy(), Fm.copy()
    for a, m in enumerate(members):
        Fm[:, a], LO[:, a], HI[:, a], IS[:, a] = _member_rows(L, m, lclass, NX, one[a])
    E = y[:, None] - Fm
    Wout = np.full((NX, k), np.nan)
    present_all = np.isfinite(Fm)
    # Task 14: members can issue a row at different times (two block sources at different hours). One combination
    # per distinct member issue time of the row, each from the members issued by then, so a world cut between the
    # two issues shows the same claim (point in time); rows whose members share one issue time are unchanged.
    ISf = np.where(present_all, IS, np.inf)
    stages = np.sort(ISf, 1)
    parts = []
    for j in range(k):
        tau = stages[:, j]
        dup = (j > 0) & (tau == stages[:, j - 1]) if j else np.zeros(NX, bool)
        cand = np.isfinite(tau) & ~dup
        if t_end is not None:
            cand &= tau <= t_end
        if not cand.any():
            continue
        present = present_all & (ISf <= tau[:, None]) & cand[:, None]
        cl = _combine_at(present, IS, Fm, LO, HI, E, N, NX, k, half_life, shrink, prior_var, blend, min_outcomes,
                         min_sources, bg_weights, Wout, lclass, src, bg_at=bg_at)
        if cl is not None:
            parts.append(cl)
    if not parts:
        return LG.Claims(0), Wout
    return (parts[0] if len(parts) == 1 else LG.Claims.concat(parts)), Wout


def _patterns(P):
    """np.unique(P, axis=0, return_inverse=True) of a boolean matrix (inverse flat), the rows read as integer codes
    (first column the highest bit: np.unique's order of rows compared left to right) for up to 62 columns."""
    k = P.shape[1]
    if k > 62:  # pragma: no cover
        pats, pinv = np.unique(P, axis=0, return_inverse=True)
        return pats, pinv.ravel()
    bit = np.left_shift(1, np.arange(k - 1, -1, -1, dtype=_I8))
    codes, pinv = np.unique(P.astype(_I8) @ bit, return_inverse=True)
    return (codes[:, None] & bit[None, :]) != 0, pinv.ravel()


def _combine_at(present, IS, Fm, LO, HI, E, N, NX, k, half_life, shrink, prior_var, blend, min_outcomes,
                min_sources, bg_weights, Wout, lclass, src, bg_at=None):
    npres = present.sum(1)
    rows_ok = np.flatnonzero(npres >= min_sources)
    if not len(rows_ok):
        return None
    pats, pinv = _patterns(present[rows_ok])
    iss = np.nanmax(np.where(present, IS, -np.inf), 1)
    loc = np.full(NX, np.nan)
    lo = np.full(NX, np.nan)
    hi = np.full(NX, np.nan)
    for p, pat in enumerate(pats):
        cols = np.flatnonzero(pat)
        rr = rows_ok[pinv == p]
        u = _u(iss[rr], N)
        umax = int(u.max()) if len(u) else 0
        Es = E[:umax, cols]
        common = np.r_[0, np.cumsum(np.isfinite(Es).all(1))]
        good = common[u] >= min_outcomes
        rr, u = rr[good], u[good]
        if not len(rr):
            continue
        if bg_at is not None:
            w = bg_at(Es, half_life, shrink, u, prior_var=prior_var, blend=blend)
        else:
            Wp = bg_weights(E[:, cols], half_life, shrink, prior_var=prior_var, blend=blend)  # (NX + 1, kc)
            w = Wp[u]
        Wrow = np.zeros((len(rr), k))
        Wrow[:, cols] = w
        Wout[rr] = Wrow
        loc[rr] = (w * Fm[rr][:, cols]).sum(1)
        bl, bh = LO[rr][:, cols], HI[rr][:, cols]
        fb = np.isfinite(bl) & np.isfinite(bh)
        wb = np.where(fb, w, 0)
        sb = wb.sum(1)
        has = fb.any(1) & (sb > 0)
        with np.errstate(all="ignore"):
            lo[rr] = np.where(has, loc[rr] + (wb * np.nan_to_num(bl)).sum(1) / np.where(sb > 0, sb, 1), np.nan)
            hi[rr] = np.where(has, loc[rr] + (wb * np.nan_to_num(bh)).sum(1) / np.where(sb > 0, sb, 1), np.nan)
    r = np.flatnonzero(np.isfinite(loc))
    if not len(r):
        return None
    return _claims(src, r, iss[r], loc[r], lclass, lo[r], hi[r])


# ------------------------------------------------------------------------------------------------ add / without

def _names(L):
    return {n: i for i, n in enumerate(L.sources.name)}


def _strip_records(L):
    c = L.claims
    rec = np.flatnonzero(c.kind == LG.RECORD)
    qs = []
    if len(rec):
        seen = set()
        for i in rec:
            key = (float(c.issued[i]), float(c.a0[i]), float(c.a1[i]), int(c.qty[i]))
            if key not in seen:
                seen.add(key)
                qs.append(RC.question_of(c, i))
        L = LG._subset(L, np.flatnonzero(c.kind != LG.RECORD))
    return L, qs


def _prune_lead_classes(L):
    """L without the derived claims (and their outcomes) at lead classes no longer in lead_set(L): what is left of
    a dropped source's own lead class."""
    c, S = L.claims, L.sources
    ls = lead_set(L)
    bad = (c.kind == LG.STATEMENT) & S.derived[c.src] & (c.lclass >= 0) & ~np.isin(c.lclass, ls)
    if not bad.any():
        return L
    o = c.kind == LG.OUTCOME
    bad[o] |= bad[np.clip(c.ref[o], 0, len(c) - 1)]  # their outcomes too
    return LG._subset(L, np.flatnonzero(~bad))


def _append(L, parts, sources):
    claims = LG.Claims.concat([L.claims] + [p for p in parts if p is not None and len(p)])
    return LG.ClaimSet(claims, sources, L.tday, L.step, L.truth, L.meta)


def add(L, window=None, manifest=None):
    """L with the derived sources (module doc) added and outcomes recomputed. A source already present (by name) is
    skipped; one with a single parent that was made before and has gone (L.meta["derived_made"]) is not made again;
    bg and peers are rebuilt when missing unless listed in L.meta["derived_off"]. RECORD claims in L are dropped and
    rebuilt (records.all) for the questions they were made for."""
    W = RC._window(L, window)
    cfg = _bg_cfg(manifest)
    L, qs = _strip_records(L)
    L = _prune_lead_classes(L)
    meta = dict(L.meta)
    made = set(meta.get("derived_made", ()))
    off = set(meta.get("derived_off", ()))
    meta["window"] = W
    S = L.sources.copy()
    have = _names(L)
    truth0 = next((i for i in range(len(S)) if S.is_truth[i] and S.qty[i] == 0), None)
    parts = []
    new = []

    def want(name, multi):
        if name in have or name in off:
            return False
        return multi or name not in made

    L0 = LG.ClaimSet(L.claims, S, L.tday, L.step, L.truth, meta)
    for b in _targets(L0):
        nm = f"ar({S.name[b]})"
        if want(nm, False):
            s = S.add(nm, dense=True, numeric=True, derived=True, parents=(b,), qty=0)
            parts.append(_ar(L0, b, s, W))
            new.append(nm)
    for nm in ("snaive", "phase_mean", "last", "drift"):
        if want(nm, False) and truth0 is not None:
            s = S.add(nm, dense=True, numeric=True, derived=True, parents=(truth0,), qty=0)
            parts.append(_simple(L0, nm, s, W))
            new.append(nm)
    if L.Q > 1 and want("peers", True):
        par = tuple(i for i in range(len(S)) if S.is_truth[i] and S.qty[i] >= 1 and not S.derived[i])
        s = S.add("peers", dense=True, numeric=False, derived=True, parents=par, qty=0)
        parts.append(_peers(L0, s, W))
        new.append("peers")
    L1 = _append(L0, parts, S)  # no outcomes yet: bg reads the members' forecasts and the truth, not outcomes
    S = L1.sources
    have = _names(L1)
    members = _targets(L1) + [have[n] for n in ("last", "drift") if n in have]
    bgp = []
    one_rows = _OneRows(L1)  # L1's claims stay as they are through the loop
    for st in cfg["settings"]:
        nm = BG_NAME(st)
        if not want(nm, True):
            continue
        s = S.add(nm, dense=True, numeric=True, derived=True, parents=tuple(members), qty=0)
        new.append(nm)
        for lc in lead_set(L1):
            mem = [m for m in members if len(one_rows(m, lc)[0])]
            if len(mem) < cfg["min_sources"]:
                continue
            cl, _ = combine(L1, mem, lc, st["halflife_rows"], st["shrinkage"], min_outcomes=cfg["min_outcomes"],
                            min_sources=cfg["min_sources"], src=s, one_rows=one_rows)
            bgp.append(cl)
    meta = dict(L1.meta)
    meta["derived_made"] = sorted(made | set(new))
    base_L = LG.ClaimSet(LG.Claims.concat([L1.claims] + bgp), S, L1.tday, L1.step, L1.truth, meta)
    out_m = base_L.claims.kind == LG.OUTCOME
    base = LG._subset(base_L, np.flatnonzero(~out_m)) if out_m.any() else base_L
    bc, bS = base.claims, base.sources
    y0, bN, agg0 = base.truth[0], base.N, bS.agg[0]
    ans = np.flatnonzero((bc.kind == LG.STATEMENT) & (bc.qty == 0) & ~bS.is_truth[bc.src] & (bc.a1 <= bN)
                         & (bc.a0 >= 0))
    cons_cache = None
    if len(ans):
        ans, a0, a1, val, level = LG._answers(bc, y0, agg0, ans)
        iss, lc = bc.issued[ans], bc.lclass[ans]
        cons_src = LG.consensus_sources(bS)
        cands = LG.consensus_cands(bc, cons_src)
        F = LG.consensus_matrix(bc, cands, a0, a1, lc, iss, agg0)
        cons_all = LG.consensus(F)
        fields = LG.outcome_fields(bc.src[ans], ans, a0, a1, iss, lc, val, level, cons_all)
        cl2 = LG._append_fields(bc, len(ans), fields)
        cons_cache = (cons_src, cands, ans, a0, a1, val, level, F, cons_all, bN)
    else:
        cl2 = LG._append_fields(bc, 0, {})
    L2 = LG.ClaimSet(cl2, bS, base.tday, base.step, base.truth, base.meta)
    if qs:
        recs = [RC.all(L2, q.issue, q, window=W) for q in qs]
        L2 = LG.ClaimSet(LG.Claims.concat([L2.claims] + recs), L2.sources, L2.tday, L2.step, L2.truth, L2.meta)
    if cons_cache is not None:
        L2._cons_cache = (L2.claims, len(L2.claims), *cons_cache)
    return L2


def without(L, srcs):
    """claims.without(L, srcs, rederive=add, keep_dropped=True): the derived sources among srcs stay removed (their
    names go into L.meta["derived_off"]); a derived source with several parents is rebuilt only when one of its
    parents went."""
    return LG.without(L, srcs, rederive=add, keep_dropped=True)


def at_question(L, question):
    """Claims of last and drift about the question's interval, issued at its issue time (the question's horizon):
    the newest visible truth value, and that plus its last one-row change; one claim per row of the interval and,
    for an interval of several rows, one about the whole interval. No band (Task 23 may add one from the records).
    Their lead class is the question's horizon h when it is in lead_set(L, question.issue), else the nearest fixed
    lead class there (the smaller on a tie), so the claims match the class whose records they are judged by. Only
    lead classes first used at or before the question's issue count: a later one cannot change the answer."""
    have = _names(L)
    fixed = [lc for lc in lead_set(L, question.issue) if lc >= 1]
    h = int(question.h)
    lcq = h if h in fixed else min(fixed, key=lambda v: (abs(v - h), v))
    y = L.truth[0]
    li = _last_index(y)
    u = int(np.clip(math.floor(question.issue), 0, L.N))
    j = li[u]
    if j < 0:
        return LG.Claims(0)
    a0 = int(math.floor(question.a0))
    rows = np.arange(a0, a0 + question.rows)
    ivals = [(r, r + 1) for r in rows] + ([(a0, a0 + question.rows)] if question.rows > 1 else [])
    parts = []
    for nm in ("last", "drift"):
        if nm not in have:
            continue
        if nm == "drift" and not (j >= 1 and np.isfinite(y[j - 1])):
            continue
        v = y[j] if nm == "last" else 2 * y[j] - y[j - 1]
        A0 = np.array([a for a, _ in ivals], _I8)
        A1 = np.array([b for _, b in ivals], _I8)
        iss = float(question.issue)
        parts.append(LG.Claims(len(A0), src=have[nm], issued=iss, a0=A0, a1=A1, qty=0, loc=v, lead=(A0 + 1) - iss,
                               lclass=lcq))
    return LG.Claims.concat(parts)
