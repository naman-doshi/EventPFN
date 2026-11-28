"""Self-contained numerical helpers used by the EventPFN prior and derived sources."""
import math
import numpy as np
from scipy.signal import lfilter

try:
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=False, nogil=True)
    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

    def _njit(f):
        return f


POST = np.array([0, 1, 2, 3])
LONG = np.array([5, 7, 14, 21, 30])
_MAD_T = {}


def logu(rng, lo, hi, size=None):
    return np.exp(rng.uniform(math.log(lo), math.log(hi), size))


def tnoise(rng, df, n):
    if df not in _MAD_T:
        _MAD_T[df] = np.median(np.abs(np.random.default_rng(0).standard_t(df, 200_000))) * 1.4826
    return rng.standard_t(df, n) / _MAD_T[df]


def periods(step):
    """(short period in rows, long period in rows, phase periods in days)."""
    return (24, 168, (1.0, 7.0)) if step < 1 else (7, 364, (7.0, 365.25))


def calendar(td, hourly):
    """Hour of day (hourly only), weekday (day 0 = Monday, EPOCH 2019-12-30), weekend, day of year, hourly flag."""
    td = np.asarray(td, float)
    wd = np.floor(td) % 7
    hr = 2 * np.pi * (td % 1.0)
    doy = 2 * np.pi * (td % 365.25) / 365.25
    h = float(hourly)
    return np.c_[
        np.sin(hr) * h, np.cos(hr) * h,
        np.sin(2 * np.pi * wd / 7), np.cos(2 * np.pi * wd / 7),
        wd >= 5,
        np.sin(doy), np.cos(doy),
        np.full(len(td), h),
    ]


def kernel(rng, hs):
    """Post-event location profile over offsets hs >= 0, normalised to peak magnitude 1."""
    hs = np.asarray(hs, float)
    u = rng.random()
    if u < 0.5:
        v = rng.uniform(0, 1) ** hs
    elif u < 0.75:
        v = (1 + hs / rng.uniform(0.5, 3)) ** (-rng.uniform(0.2, 1.5))
    elif u < 0.85:
        a = rng.uniform(0.3, 0.9)
        v = a * rng.uniform(0, 0.6) ** hs + (1 - a) * rng.uniform(0.7, 0.98) ** hs
    else:
        b = rng.integers(1, 4)
        v = np.where(hs < b, rng.uniform(0, 0.5) * (hs / b), rng.uniform(0.75, 0.97) ** (hs - b))
    return v / max(np.abs(v).max(), 1e-9)


# ---------------------------------------------------------------- Online Bates-Granger weights

@_njit
def _solve_ones_nb(C, k, L, w):
    ok = True
    for i in range(k):
        for j in range(i + 1):
            s = C[i, j]
            for m in range(j):
                s -= L[i, m] * L[j, m]
            if i == j:
                if not (s > 0.0) or not math.isfinite(s):
                    ok = False
                    break
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
        if not ok:
            break
    if ok:
        for i in range(k):
            s = 1.0
            for m in range(i):
                s -= L[i, m] * w[m]
            w[i] = s / L[i, i]
        for i in range(k - 1, -1, -1):
            s = w[i]
            for m in range(i + 1, k):
                s -= L[m, i] * w[m]
            w[i] = s / L[i, i]
        return True
    A = C.copy()
    b = np.ones(k)
    for col in range(k):
        piv = col
        best = abs(A[col, col])
        for r in range(col + 1, k):
            v = abs(A[r, col])
            if v > best:
                best = v
                piv = r
        if not (best > 0.0) or not math.isfinite(best):
            return False
        if piv != col:
            for j in range(col, k):
                tmp = A[col, j]
                A[col, j] = A[piv, j]
                A[piv, j] = tmp
            tmp = b[col]
            b[col] = b[piv]
            b[piv] = tmp
        invp = 1.0 / A[col, col]
        for r in range(col + 1, k):
            fac = A[r, col] * invp
            for j in range(col + 1, k):
                A[r, j] -= fac * A[col, j]
            b[r] -= fac * b[col]
    for i in range(k - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, k):
            s -= A[i, j] * w[j]
        w[i] = s / A[i, i]
    return True


@_njit
def _eval_w_nb(S, k, shrink, blend, C, L, w, w_out):
    invk = 1.0 / k
    tr = 0.0
    for i in range(k):
        tr += S[i, i]
    if not (tr > 0.0) or not math.isfinite(tr) or shrink >= 1.0:
        for i in range(k):
            w_out[i] = invk
        return
    c1 = 1.0 - shrink
    diag_add = (shrink + 1e-12) * tr * invk
    for i in range(k):
        for j in range(k):
            C[i, j] = c1 * S[i, j]
        C[i, i] += diag_add
    solved = _solve_ones_nb(C, k, L, w)
    if solved:
        s = 0.0
        all_fin = True
        for i in range(k):
            v = w[i]
            if not math.isfinite(v):
                all_fin = False
                break
            if v < 0.0:
                v = 0.0
            w[i] = v
            s += v
        if all_fin and s > 0.0:
            inv_s = (1.0 - blend) / s
            b_add = blend * invk
            for i in range(k):
                w_out[i] = w[i] * inv_s + b_add
            return
    for i in range(k):
        w_out[i] = invk


@_njit
def _bg_weights_at_nb(E, a, shrink, has_prior, prior_var, blend, qu):
    n, k = E.shape
    m = len(qu)
    W = np.empty((m, k))
    if m == 0:
        return W
    S = np.zeros((k, k))
    if has_prior:
        for i in range(k):
            S[i, i] = prior_var
    C = np.empty((k, k))
    L = np.empty((k, k))
    w_tmp = np.empty(k)
    w_last = np.full(k, 1.0 / k)
    dirty = True
    one_m_a = 1.0 - a
    max_u = qu[m - 1]
    if max_u > n:
        max_u = n
    qi = 0
    for i in range(max_u + 1):
        while qi < m and qu[qi] == i:
            if dirty:
                _eval_w_nb(S, k, shrink, blend, C, L, w_tmp, w_last)
                dirty = False
            for j in range(k):
                W[qi, j] = w_last[j]
            qi += 1
        if i == max_u or qi >= m:
            break
        ok = True
        for j in range(k):
            if not math.isfinite(E[i, j]):
                ok = False
                break
        if ok:
            for r in range(k):
                er = E[i, r]
                for c in range(r, k):
                    val = a * S[r, c] + one_m_a * (er * E[i, c])
                    S[r, c] = val
                    S[c, r] = val
            dirty = True
    return W


@_njit
def _bg_weights_all_nb(E, a, shrink, has_prior, prior_var, blend):
    n, k = E.shape
    W = np.empty((n + 1, k))
    S = np.zeros((k, k))
    if has_prior:
        for i in range(k):
            S[i, i] = prior_var
    C = np.empty((k, k))
    L = np.empty((k, k))
    w_tmp = np.empty(k)
    w_last = np.full(k, 1.0 / k)
    _eval_w_nb(S, k, shrink, blend, C, L, w_tmp, w_last)
    for j in range(k):
        W[0, j] = w_last[j]
    one_m_a = 1.0 - a
    for i in range(n):
        ok = True
        for j in range(k):
            if not math.isfinite(E[i, j]):
                ok = False
                break
        if ok:
            for r in range(k):
                er = E[i, r]
                for c in range(r, k):
                    val = a * S[r, c] + one_m_a * (er * E[i, c])
                    S[r, c] = val
                    S[c, r] = val
            _eval_w_nb(S, k, shrink, blend, C, L, w_tmp, w_last)
        for j in range(k):
            W[i + 1, j] = w_last[j]
    return W


def bg_weights(errors, half_life, shrink, *, prior_var=None, blend=0.0):
    """Online Bates-Granger combination weights from exponentially discounted error second moments."""
    E = np.asarray(errors, float)
    n, k = E.shape
    a = 0.5 ** (1.0 / half_life)
    if _HAVE_NUMBA:
        return _bg_weights_all_nb(
            np.ascontiguousarray(E, float), float(a), float(shrink),
            prior_var is not None, 0.0 if prior_var is None else float(prior_var), float(blend),
        )
    ok = np.isfinite(E).all(1)
    Ev = E[ok]
    X = (Ev[:, :, None] * Ev[:, None, :]).reshape(len(Ev), k * k)
    Sv = lfilter([1 - a], [1, -a], X, axis=0) if len(Ev) else np.zeros((0, k * k))
    if prior_var is not None:
        Sv = Sv + (a ** np.arange(1, len(Ev) + 1))[:, None] * (prior_var * np.eye(k)).reshape(1, -1)
    S0 = np.zeros(k * k) if prior_var is None else (prior_var * np.eye(k)).reshape(-1)
    seen = np.concatenate([[0], np.cumsum(ok)])
    S = np.vstack([S0[None], Sv])[seen].reshape(n + 1, k, k)
    tr = np.trace(S, axis1=1, axis2=2)
    C = (1 - shrink) * S + (shrink * tr / k)[:, None, None] * np.eye(k)[None]
    W = np.full((n + 1, k), 1.0 / k)
    good = tr > 0
    if good.any():
        Cg = C[good] + (1e-12 * tr[good] / k)[:, None, None] * np.eye(k)[None]
        w = np.linalg.solve(Cg, np.ones((good.sum(), k, 1)))[..., 0]
        w = np.maximum(w, 0)
        s = w.sum(1)
        w = np.where((s > 0)[:, None] & np.isfinite(w).all(1, keepdims=True), w / np.where(s > 0, s, 1)[:, None],
                     1.0 / k)
        W[good] = w
    return (1 - blend) * W + blend / k


def bg_weights_at(errors, half_life, shrink, u, *, prior_var=None, blend=0.0):
    """bg_weights(errors, half_life, shrink, ...)[u] evaluated only at positions u."""
    u = np.asarray(u, np.int64)
    E = np.asarray(errors, float)
    n, k = E.shape
    if not len(u):
        return np.empty((0, k))
    if not _HAVE_NUMBA:
        return bg_weights(E, half_life, shrink, prior_var=prior_var, blend=blend)[u]
    a = 0.5 ** (1.0 / half_life)
    uu, inv = np.unique(u, return_inverse=True)
    Wu = _bg_weights_at_nb(
        np.ascontiguousarray(E, float), float(a), float(shrink),
        prior_var is not None, 0.0 if prior_var is None else float(prior_var), float(blend),
        np.ascontiguousarray(uu, np.int64),
    )
    return Wu[inv.ravel()]
