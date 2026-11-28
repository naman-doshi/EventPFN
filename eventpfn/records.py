"""Records (spec 4.3): a source's track record, its visible outcome errors pooled over a chosen set of rows.

Public interface (Tasks 17, 21, 23 and 40 build on it):

  SELECTORS = ("last_period", "window", "phase", "phase_dayclass", "while_stream", "while_similar", "while_any")
  SPANS = ("window", "all")            span codes 0, 1 (the RECORD claim's `span` field)
  STATS                               names of the 11 statistics, in order
  WINDOW, SIM_FLOOR                   manifest params.records: the native window in rows (1,024, spec 5.1; L.meta["window"]
                                      overrides it) and the similarity floor tau (0.4)
  manifest() -> dict                  the manifest, loaded once
  record(L, src, selector, issue_row, question, lead=None, span="window", window=None) -> ndarray[11]
  unit_scale(L, issue_row, window=None) -> float   the target's visible sd, the unit of log_sd's floor
  sd_floor(emax, unit) -> float       that floor: SD_FLOOR max(max|e|, unit), else (both 0) 1e-12
  all(L, issue_row, question, window=None) -> Claims    RECORD claims, one per source x lead class x selector x span
  similarity(c1, c2) -> float         cosine of two content vectors (0 when either is zero or not finite)
  sim_weight(cos) -> weight           max(cos - tau, 0) / (1 - tau), the while_similar row weight
  question_statements(L, issue_row, question) -> claim indices
  target_phase(L, question) -> (phase, day class)   from question.tday when set (Task 23 fix round 1)

The statistics (STATS), over the selected rows' visible outcomes of the source at one lead class:
  0 log_count      log(1 + n); for while_similar n is the effective count, the sum of the rows' similarity weights
                   (n when every weight is 1, near 0 when no earlier statement is similar)
  1 mean           (weighted) mean error
  2 median         (weighted) median error
  3 log_sd         log of the (weighted, population) sd, floored at 1e-6 max(max|e|, unit) (sd_floor), unit the
                   sd of the target's truth visible at the issue (unit_scale: rows [t - W, t), else every row below
                   t). The floor moves with the units, so log_sd moves by log a under y -> a y + b; an absolute 1e-12
                   floor did not, and all-zero errors (a count world's exact forecasts) gave log 1e-12 in any units
                   (gate A question_affine, 21 Nov). With every visible truth row equal and every error 0 there is
                   no unit and the floor is 1e-12
  4 last           the error at the latest selected row
  5 rho            lag-1 autocorrelation over pairs of adjacent selected rows that both hold an error (v8's rule: at
                   least 8 pairs, else 0; clipped to +-0.99); 0 too when either side's spread over the pairs is at
                   most the log_sd floor (sum of squared deviations <= pairs x floor^2): errors that small are
                   round-off of the level, whose correlation the units decide
  6 mean_change    (weighted) mean one-row change of the truth at the selected rows: the outcome's value minus the
                   truth one row before its interval (y[r] - y[r - 1] for a one-row outcome). Level measures are
                   elevated after any large move; this says whether the selected rows were rows of movement. It
                   depends on the source only through which rows hold its visible outcomes, so two sources with
                   outcomes on the same rows get the same value
  7 share_finite   (weighted) share of the selected rows that hold a visible error
  8 band_cover     share of outcomes inside the source's own 5-95% band (band_inside: an outcome on an edge, within
                   rounding of the values or 1e-9 of the target's scale, counts
                   1/2, so the share does not change with the units)
  9 band_ratio     median of |error| / the band's half-width
  10 has_band      1 when at least one selected outcome has a band; else 0 and stats 8-9 are 0
Fewer than 2 selected outcomes with a finite error give eleven zeros (count 0), never nan.

Choices made where the spec leaves one open (task-15-report.md):
  * The error of a numeric source's outcome is truth minus its forecast (loc[outcome] - loc[ref]). A text source has
    no location, so its error is the outcome's err_level (what the quantity did over the interval against its level
    when the statement was made), one quantity in every world and row. err_consensus is not used: it needs a numeric
    forecast of the whole interval visible at the statement's issue, which a lead-1 base never has for an
    announcement, so it is missing for most statements and would mix with err_level row by row. What the bases
    missed while a stream spoke is in the bases' own while_stream / while_similar records.
  * An outcome sits at the row of its interval's start (a0). Per row the latest-issued claim's outcome among those
    visible at issue_row is kept (de-duplication after the visibility check, so a later claim never displaces one).
  * Only sources with a statement about the target issued at or before issue_row have records, and only the lead
    classes of those statements: a stream that has not yet spoken is not revealed.
  * The selected rows: last_period = rows [t - P1, t), window = rows [t - W, t), with t = floor(issue_row) (rows
    below t are the ones whose truth is visible); phase = rows with the question's phase (row of day, or weekday on
    daily steps, from tday); phase_dayclass = also its day class (weekday or weekend; on daily steps the same as
    phase); while_stream = rows inside the intervals of visible statements of the streams that have a statement
    about the question's interval; while_similar = the same rows weighted by sim_weight of the largest similarity of
    a covering statement to one of the question's statements (tau = 0.4: with kind centres drawn at random and
    per-coordinate content noise up to sd 0.2, unrelated contents keep a median effective count of 0 of 60 rows and
    same-kind ones 66-97% of their weight; the sweep is in task-15-report.md); while_any = rows inside any visible statement about
    the quantity. Span "window" keeps rows >= t - W; "all" keeps every row. Watch declarations are not speech.
  * The question's statements: visible non-watch statements by non-numeric sources about the question's quantity
    whose interval overlaps the question's.
  * `lead=None` means lead class 1 if the source has it (among statements visible at issue_row), else its most
    common lead class.
  * A RECORD claim: src, issued = issue_row, a0 / a1 = the question's interval, qty, kind RECORD, lclass, selector
    (index in SELECTORS), span (index in SPANS), stats; lead nan (the claim set checks lead against a0).
"""
import math

import numpy as np

from eventpfn import claims as LG
from eventpfn import manifest as MF

_MANIFEST = None


def manifest():
    """prior9.json, loaded once per process (derived.add uses it too)."""
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = MF.load()
    return _MANIFEST


SELECTORS = ("last_period", "window", "phase", "phase_dayclass", "while_stream", "while_similar", "while_any")
SPANS = ("window", "all")
WINDOW_ONLY = ("last_period", "window")
STATS = ("log_count", "mean", "median", "log_sd", "last", "rho", "mean_change", "share_finite", "band_cover",
         "band_ratio", "has_band")
WINDOW = int(manifest()["params"]["records"]["window_rows"])
SIM_FLOOR = float(manifest()["params"]["records"]["similarity_floor"])
MIN_COUNT = 2
MIN_PAIRS = 8
SD_FLOOR = 1e-6
SD_FLOOR_ABS = 1e-12  # no unit: every visible truth row equal and every error 0
_I8 = np.int64

try:  # _paint_max is compiled when numba is there (it is on every box); plain Python otherwise
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=True, nogil=True)
    _njit_f = _nb_njit(cache=True, nogil=True, error_model="numpy")  # float division by 0 gives inf / nan, as numpy
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    def _njit(f):
        return f
    _njit_f = _njit
    _HAVE_NUMBA = False


# ------------------------------------------------------------------------------------------------ time and phase

def _step_days(L):
    return LG._step_days(L.step)


def periods(L):
    """(P1, rows per day): the short period in rows and rows per day (1 on daily steps)."""
    sd = _step_days(L)
    if sd >= 1:
        return 7, 1
    rpd = int(round(1 / sd))
    return rpd, rpd


def _tday(L, rows):
    rows = np.asarray(rows, _I8)
    td = np.empty(len(rows))
    N = L.N
    inside = (rows >= 0) & (rows < N)
    td[inside] = L.tday[rows[inside]]
    sd = _step_days(L)
    if (~inside).any():
        last = L.tday[N - 1] if N else 0.0
        first = L.tday[0] if N else 0.0
        r = rows[~inside]
        td[~inside] = np.where(r >= N, last + (r - (N - 1)) * sd, first + r * sd)
    return td


def phase_of(L, rows):
    """Phase index of rows: row of day on sub-daily steps, weekday on daily steps."""
    P1, rpd = periods(L)
    td = _tday(L, rows)
    return np.floor(td * rpd + 1e-6).astype(_I8) % P1


def target_phase(L, question):
    """(phase, day class) of the question's first target row: from question.tday when it is set (Task 23 fix round 1;
    a time the question knows), else from tday extrapolated past the claim set's last row."""
    if getattr(question, "tday", None) is None:
        q0 = int(math.floor(question.a0))
        return int(phase_of(L, [q0])[0]), int(dayclass_of(L, [q0])[0])
    P1, rpd = periods(L)
    td = float(question.tday)
    return int(math.floor(td * rpd + 1e-6)) % P1, int(math.floor(td + 1e-9) % 7 >= 5)


def dayclass_of(L, rows):
    """1 on weekend days (tday's weekday 5 or 6, day 0 = Monday as eventpfn_direct.calendar), else 0."""
    td = _tday(L, rows)
    return (np.floor(td + 1e-9).astype(_I8) % 7 >= 5).astype(_I8)


def _window(L, window):
    if window is not None:
        return int(window)
    return int(L.meta.get("window", WINDOW))


# ------------------------------------------------------------------------------------------------ similarity

def similarity(c1, c2):
    """Cosine of two content vectors (the generator adds the world's noise to the contents); 0 when either vector
    is zero or not finite."""
    a = np.asarray(c1, float).ravel()
    b = np.asarray(c2, float).ravel()
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.clip(a @ b / (na * nb), -1, 1))


def sim_weight(cos, floor=None):
    """A similarity's weight in while_similar records: max(cos - tau, 0) / (1 - tau), tau = SIM_FLOOR (manifest
    params.records.similarity_floor), so unrelated noisy contents count for about nothing."""
    tau = SIM_FLOOR if floor is None else floor
    return np.maximum(np.asarray(cos, float) - tau, 0) / (1 - tau)


def _cos_matrix(A, B):
    A = np.where(np.isfinite(A), A, 0).astype(float)
    B = np.where(np.isfinite(B), B, 0).astype(float)
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    with np.errstate(all="ignore"):
        M = (A @ B.T) / (na[:, None] * nb[None, :])
    return np.clip(np.where(np.isfinite(M), M, 0), -1, 1)


# The similarity a while_similar record reads (coordinator ruling, 21 Nov): each (statement, target statement) cosine
# from its two vectors alone, in a fixed order: entries as float64 with non-finite ones 0, the norm the square root
# of the sum of squares added in dimension order, the dot product added in dimension order, then dot / (|a| |b|),
# a non-finite quotient 0. No BLAS: a pair's value does not depend on the batch, the other rows, the shapes or the
# memory layout, so pairs may be reused anywhere. A statement's similarity is the largest over the target statements,
# clipped to [-1, 1], with -0.0 as +0.0 (the largest is the same whatever the order: ties need no rule).

@_njit_f
def _row64(X, i, out):
    """Row i of X as float64 into out (non-finite entries 0); returns its norm (squares added in order)."""
    s = 0.0
    for k in range(X.shape[1]):
        x = np.float64(X[i, k])
        if not np.isfinite(x):
            x = 0.0
        out[k] = x
        s += x * x
    return np.sqrt(s)


@_njit_f
def _pair(a, na, B, j, nb):
    """cos of a (float64, norm na) and row j of B (float64, norm nb): dot added in order, non-finite -> 0."""
    dot = 0.0
    for k in range(a.shape[0]):
        dot += a[k] * B[j, k]
    c = dot / (na * nb)
    if not np.isfinite(c):
        c = 0.0
    return c


@_njit_f
def _rows64(X):
    n, d = X.shape
    out = np.empty((n, d))
    nrm = np.empty(n)
    for i in range(n):
        nrm[i] = _row64(X, i, out[i])
    return out, nrm


@_njit_f
def _cos_max_nb(A, B, out):
    Bc, nB = _rows64(B)
    a = np.empty(A.shape[1])
    for i in range(A.shape[0]):
        na = _row64(A, i, a)
        best = -np.inf
        for j in range(Bc.shape[0]):
            c = _pair(a, na, Bc, j, nB[j])
            if c > best:
                best = c
        out[i] = min(max(best, -1.0), 1.0) + 0.0


@_njit_f
def _cos_top_nb(A, B, K, tv, tj):
    """Per row i of A: its K largest pair cosines against B's rows in decreasing order (tv), with their B rows (tj);
    equal values keep the smaller B row first. Unfilled slots: tv -inf, tj -1."""
    Bc, nB = _rows64(B)
    a = np.empty(A.shape[1])
    for i in range(A.shape[0]):
        na = _row64(A, i, a)
        for s in range(K):
            tv[i, s] = -np.inf
            tj[i, s] = -1
        cnt = 0
        for j in range(Bc.shape[0]):
            c = _pair(a, na, Bc, j, nB[j])
            if cnt < K:
                p = cnt
                cnt += 1
            elif c > tv[i, K - 1]:
                p = K - 1
            else:
                continue
            while p > 0 and c > tv[i, p - 1]:
                tv[i, p] = tv[i, p - 1]
                tj[i, p] = tj[i, p - 1]
                p -= 1
            tv[i, p] = c
            tj[i, p] = j


def _cos_max(A, B):
    """Per row of A, its similarity to B's rows (B not empty): the largest fixed-order pair cosine, clipped to
    [-1, 1] (module note above)."""
    A = np.ascontiguousarray(A).reshape(len(A), -1)
    B = np.ascontiguousarray(B).reshape(len(B), -1)
    out = np.empty(len(A))
    if len(A):
        _cos_max_nb(A, B, out)
    return out


def _cos_max_blas(A, B):
    """The similarity before the 21 Nov ruling (one BLAS product, np.linalg.norm): kept to count the decisions the
    fixed order moved (tests/v9/test_pass_drop.py, speed-pass-report.md)."""
    A = np.where(np.isfinite(A), A, 0).astype(float)
    B = np.where(np.isfinite(B), B, 0).astype(float)
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    with np.errstate(all="ignore"):
        M = A @ B.T
        M /= na[:, None] * nb[None, :]
    M[~np.isfinite(M)] = 0
    return np.clip(M.max(1), -1, 1)


# ------------------------------------------------------------------------------------------------ the error series

def _text_mask(L):
    c, S = L.claims, L.sources
    return (c.kind == LG.STATEMENT) & ~c.watch & ~S.numeric[c.src] & ~S.is_truth[c.src] & ~S.derived[c.src]


def _cache(L):
    key = (len(L.claims), L.N)
    cc = getattr(L, "_records_cache", None)
    if cc is None or cc.get("_key") != key:
        cc = {"_key": key}
        L._records_cache = cc
    return cc


def _series(L, src, lclass):
    """Every outcome of the source at lead class lclass, sorted by start row, then by the answered claim's issue
    time, then by index (no de-duplication here: _stats keeps the latest-issued visible one per row): dict of arrays
    slot (row), iss (outcome issue time), err, tru (truth over the interval), chg (one-row change), lo, hi. A text
    source's error is always err_level (module doc)."""
    cc = _cache(L)
    k = ("ser", int(src), int(lclass))
    if k in cc:
        return cc[k]
    c, S = L.claims, L.sources
    o = np.flatnonzero((c.kind == LG.OUTCOME) & (c.src == src) & (c.lclass == lclass) & (c.qty == 0))
    ref = c.ref[o]
    if S.numeric[src]:
        err = c.loc[o] - c.loc[ref]
    else:
        err = c.err_level[o]
    slot = c.a0[o].astype(_I8)
    order = np.lexsort((o, c.issued[ref], slot))
    o, ref, err, slot = o[order], ref[order], err[order], slot[order]
    y = L.truth[0]
    prev = np.where(slot >= 1, y[np.clip(slot - 1, 0, max(L.N - 1, 0))], np.nan) if L.N else np.zeros(len(slot))
    tru = c.loc[o]
    tu = tie_units(L)
    unit = tu[np.clip(slot, 0, max(L.N - 1, 0))] if L.N else np.zeros(len(slot))
    out = dict(slot=slot, iss=c.issued[o], err=err, tru=tru, chg=tru - prev, lo=c.lo[ref], hi=c.hi[ref], unit=unit)
    cc[k] = out
    return out


def lead_classes(L, src, issue_row=np.inf):
    """Lead classes of the source's statements about the target issued at or before issue_row (sorted)."""
    c = L.claims
    m = (c.kind == LG.STATEMENT) & (c.src == src) & (c.qty == 0) & ~c.watch & (c.issued <= issue_row)
    return np.unique(c.lclass[m]).astype(_I8)


def _default_lead(L, src, issue_row=np.inf):
    c = L.claims
    m = (c.kind == LG.STATEMENT) & (c.src == src) & (c.issued <= issue_row)
    v = c.lclass[m]
    if not len(v):
        return 1
    if (v == 1).any():
        return 1
    u, n = np.unique(v, return_counts=True)
    return int(u[np.argmax(n)])


# ------------------------------------------------------------------------------------------------ the selected rows

def open_mask(c):
    """Per claim: open-ended (extra["open"]: a forecast alert that reached its issuer's horizon, stored with a1 = the
    horizon; Task 10, controller ruling of 20 Nov). False where the extra is absent."""
    o = c.extra.get("open")
    return np.zeros(len(c), bool) if o is None else np.asarray(o, bool)


def superseded(L):
    """Per claim: the issue time of the next statement of its thread (same source, quantity and thread >= 0, among
    the non-watch text statements; ties in array order), inf for none. Cached per claims object (claim sets are not
    edited in place). The one rule of Task 23's in-force counts and of the coverage of open claims."""
    c = L.claims
    cc = getattr(L, "_superseded", None)
    if cc is not None and cc[0] is c and cc[1] == len(c):
        return cc[2]
    sup = np.full(len(c), np.inf)
    m = np.flatnonzero(_text_mask(L) & (c.thread >= 0))
    if len(m):
        o = m[np.lexsort((m, c.issued[m], c.thread[m], c.qty[m], c.src[m]))]
        same = (c.src[o][1:] == c.src[o][:-1]) & (c.qty[o][1:] == c.qty[o][:-1]) & (c.thread[o][1:] == c.thread[o][:-1])
        sup[o[:-1][same]] = c.issued[o][1:][same]
    L._superseded = (c, len(c), sup)
    return sup


def cover_end(L, idx, t):
    """The end (exclusive row) of claims idx as known at time t: a1, except for an open claim, which covers rows
    until the row its thread's next statement is made in (floor of its issue) when that is issued by t, and without
    end otherwise (Task 23's in-force rule)."""
    c = L.claims
    idx = np.asarray(idx, _I8)
    a1 = c.a1[idx].astype(float)
    op = open_mask(c)[idx]
    if not op.any():
        return a1
    sup = superseded(L)[idx]
    end = np.where(sup <= t, np.floor(sup), np.inf)
    return np.where(op, end, a1)


def question_statements(L, issue_row, question):
    """Indices of the question's statements: visible non-watch statements of non-numeric sources about the
    question's quantity whose interval (an open one: while in force, cover_end) overlaps [question.a0, question.a1)."""
    c = L.claims
    m = np.flatnonzero(_text_mask(L) & (c.qty == question.qty) & (c.issued <= issue_row) & (c.a0 < question.a1))
    return m[cover_end(L, m, issue_row) > question.a0]


@_njit
def _cover_bool_nb(a0_all, a1_all, op_all, sup_all, has_open, idx, hi_row, t):
    """Unweighted _cover in one fused pass: zero intermediate arrays, bit-exact to _cover(weights=None)."""
    d = np.zeros(hi_row + 1, np.int64)
    for k in range(len(idx)):
        ci = idx[k]
        v0 = a0_all[ci]
        if v0 != v0:
            lo = 0
        else:
            lo = int(v0)
            if lo < 0:
                lo = 0
            elif lo > hi_row:
                lo = hi_row
        if has_open and op_all[ci]:
            sv = sup_all[ci]
            if sv <= t:
                e = math.floor(sv)
            else:
                e = float(hi_row)
        else:
            e = float(a1_all[ci])
        if e != e or e <= 0.0:
            hi = 0
        elif e >= hi_row:
            hi = hi_row
        else:
            hi = int(e)
        d[lo] += 1
        d[hi] -= 1
    out = np.empty(hi_row, np.float64)
    acc = 0
    for r in range(hi_row):
        acc += d[r]
        out[r] = 1.0 if acc > 0 else 0.0
    return out


@_njit
def _cover_slice_rows_nb(a0_all, a1_all, op_all, sup_all, has_open, idx, lo_row, hi_row, t):
    """Sorted int64 row indices in [lo_row, hi_row) covered by any claim in idx as known at t (bit-exact)."""
    n = hi_row - lo_row
    if n <= 0 or len(idx) == 0:
        return np.empty(0, np.int64)
    d = np.zeros(n + 1, np.int64)
    for k in range(len(idx)):
        ci = idx[k]
        v0 = a0_all[ci]
        if v0 != v0:
            lo = 0
        else:
            lo = int(v0)
            if lo < lo_row:
                lo = lo_row
            elif lo > hi_row:
                lo = hi_row
        if has_open and op_all[ci]:
            sv = sup_all[ci]
            if sv <= t:
                e = math.floor(sv)
            else:
                e = float(hi_row)
        else:
            e = float(a1_all[ci])
        if e != e or e <= lo_row:
            continue
        elif e >= hi_row:
            hi = hi_row
        else:
            hi = int(e)
        if hi > lo:
            d[lo - lo_row] += 1
            d[hi - lo_row] -= 1
    out = np.empty(n, np.int64)
    acc = 0
    m = 0
    for i in range(n):
        acc += d[i]
        if acc > 0:
            out[m] = lo_row + i
            m += 1
    return out[:m]


def _open_info(L):
    """Cached (op_mask, has_open, superseded) per claims object, avoiding repeated O(N_claims) op.any() scans."""
    c = L.claims
    cc = getattr(L, "_open_info", None)
    if cc is not None and cc[0] is c and cc[1] == len(c):
        return cc[2], cc[3], cc[4]
    op = open_mask(c)
    has_open = bool(op.any()) if c.extra.get("open") is not None else False
    sup = superseded(L) if has_open else np.zeros(0)
    L._open_info = (c, len(c), op, has_open, sup)
    return op, has_open, sup


def _cover_slice_rows(L, idx, lo_row, hi_row, t=np.inf):
    """Sorted int64 rows in [lo_row, hi_row) covered by statements `idx` at time t (without allocating 0..hi_row)."""
    if not len(idx) or hi_row <= lo_row:
        return np.zeros(0, _I8)
    c = L.claims
    if _HAVE_NUMBA:
        op, has_open, sup = _open_info(L)
        return _cover_slice_rows_nb(c.a0, c.a1, op, sup, has_open, np.asarray(idx, _I8), int(lo_row), int(hi_row), float(t))
    v = _cover(L, idx, hi_row, t=t)
    return (np.flatnonzero(v[lo_row:] > 0) + lo_row).astype(_I8)


@_njit
def _cover_weighted_slice_nb(a0_all, a1_all, op_all, sup_all, has_open, idx, w, lo_row, hi_row, t):
    """Fused Numba weighted coverage on [lo_row, hi_row): returns (flag, rows, ws).
    flag == 1 means NaN or -0.0 weight encountered on an overlapping claim -> caller falls back to _cover_ref."""
    n = hi_row - lo_row
    m_in = len(idx)
    if n <= 0 or m_in == 0:
        return 0, np.empty(0, np.int64), np.empty(0, np.float64)
    # Collect overlapping claims with w > 0, checking for NaN or -0.0
    a0s = np.empty(m_in, np.int64)
    a1s = np.empty(m_in, np.int64)
    ws = np.empty(m_in, np.float64)
    k = 0
    for i in range(m_in):
        ci = idx[i]
        v0 = a0_all[ci]
        if v0 != v0:
            lo = 0
        else:
            lo = int(v0)
            if lo < lo_row:
                lo = lo_row
            elif lo > hi_row:
                lo = hi_row
        if has_open and op_all[ci]:
            sv = sup_all[ci]
            if sv <= t:
                e = math.floor(sv)
            else:
                e = float(hi_row)
        else:
            e = float(a1_all[ci])
        if e != e or e <= lo_row:
            continue
        elif e >= hi_row:
            hi = hi_row
        else:
            hi = int(e)
        if hi <= lo:
            continue
        wi = w[i]
        if wi != wi or (wi == 0.0 and math.copysign(1.0, wi) < 0.0):
            return 1, np.empty(0, np.int64), np.empty(0, np.float64)
        if wi > 0.0:
            a0s[k] = lo - lo_row
            a1s[k] = hi - lo_row
            ws[k] = wi
            k += 1
    if k == 0:
        return 0, np.empty(0, np.int64), np.empty(0, np.float64)
    # Sort decreasing by ws[:k] (insertion sort for tiny k, mergesort otherwise)
    out = np.zeros(n, np.float64)
    if k == 1:
        r0 = a0s[0]
        r1 = a1s[0]
        wv0 = ws[0]
        for r in range(r0, r1):
            out[r] = wv0
    else:
        if k <= 32:
            for i in range(1, k):
                vi = ws[i]
                l0 = a0s[i]
                l1 = a1s[i]
                j = i - 1
                while j >= 0 and ws[j] < vi:
                    ws[j + 1] = ws[j]
                    a0s[j + 1] = a0s[j]
                    a1s[j + 1] = a1s[j]
                    j -= 1
                ws[j + 1] = vi
                a0s[j + 1] = l0
                a1s[j + 1] = l1
            _paint_max(a0s[:k], a1s[:k], ws[:k], out)
        else:
            o = np.argsort(-ws[:k], kind="mergesort")
            _paint_max(a0s[:k][o], a1s[:k][o], ws[:k][o], out)
    rows = np.empty(n, np.int64)
    wout = np.empty(n, np.float64)
    m = 0
    for i in range(n):
        v = out[i]
        if v > 0.0:
            rows[m] = lo_row + i
            wout[m] = v
            m += 1
    return 0, rows[:m], wout[:m]


def _cover_weighted_slice(L, idx, weights, lo_row, hi_row, t=np.inf):
    """(rows, w) in [lo_row, hi_row) with weight > 0 for statements `idx` at time t (without allocating 0..hi_row)."""
    n = int(hi_row) - int(lo_row)
    if not len(idx) or n <= 0:
        return np.zeros(0, _I8), np.zeros(0)
    c = L.claims
    if _HAVE_NUMBA:
        op, has_open, sup = _open_info(L)
        flag, r, wv = _cover_weighted_slice_nb(
            c.a0, c.a1, op, sup, has_open, np.asarray(idx, _I8), np.asarray(weights, float),
            int(lo_row), int(hi_row), float(t))
        if flag == 0:
            return r, wv
        full = _cover_ref(L, idx, hi_row, weights, t)
        r = (np.flatnonzero(full[lo_row:] > 0) + lo_row).astype(_I8)
        return r, full[r]
    a0 = np.clip(c.a0[idx].astype(_I8), lo_row, hi_row)
    a1 = np.clip(np.minimum(cover_end(L, idx, t), hi_row), lo_row, hi_row).astype(_I8)
    w = np.asarray(weights, float)
    ov = a1 > a0
    if not ov.any():
        return np.zeros(0, _I8), np.zeros(0)
    wc = w[ov]
    if np.isnan(wc).any() or ((wc == 0) & np.signbit(wc)).any():
        full = _cover_ref(L, idx, hi_row, weights, t)
        r = (np.flatnonzero(full[lo_row:] > 0) + lo_row).astype(_I8)
        return r, full[r]
    keep = ov & (w > 0)
    if not keep.any():
        return np.zeros(0, _I8), np.zeros(0)
    k = np.flatnonzero(keep)
    o = k[np.argsort(-w[k], kind="stable")]
    out = np.zeros(n)
    _paint_max(a0[o] - lo_row, a1[o] - lo_row, w[o], out)
    r_rel = np.flatnonzero(out > 0)
    return (r_rel + lo_row).astype(_I8), out[r_rel]


def _cover(L, idx, hi_row, weights=None, t=np.inf):
    """Per row < hi_row: 1 (or the largest weight) where a statement in idx covers it as known at time t (an open
    one until its thread supersedes it, cover_end), 0 elsewhere. The same values as _cover_ref (which expands every
    statement into its rows): the counts by bincount, the weighted rows painted in decreasing weight, each row once
    (_paint_max); a row's value is the fold of np.maximum from +0.0 over the weights covering it, i.e. the largest
    weight when it is above 0, else +0.0 (nan or -0.0 weights: _cover_ref)."""
    if hi_row <= 0:
        return np.zeros(0)
    if not len(idx):
        return np.zeros(hi_row)
    c = L.claims
    if weights is None and _HAVE_NUMBA:
        op, has_open, sup = _open_info(L)
        return _cover_bool_nb(c.a0, c.a1, op, sup, has_open, np.asarray(idx, _I8), int(hi_row), float(t))
    out = np.zeros(hi_row)
    a0 = np.clip(c.a0[idx].astype(_I8), 0, hi_row)
    a1 = np.clip(np.minimum(cover_end(L, idx, t), hi_row), 0, hi_row).astype(_I8)
    if weights is None:
        d = np.bincount(a0, minlength=hi_row + 1) - np.bincount(a1, minlength=hi_row + 1)
        return (np.cumsum(d)[:-1] > 0).astype(float)
    w = np.asarray(weights, float)
    keep = (a1 > a0) & (w > 0)
    wc = w[a1 > a0]
    if np.isnan(wc).any() or ((wc == 0) & np.signbit(wc)).any():
        # nan, or a -0.0 weight: np.maximum's result for (+0.0, -0.0) is the platform's (+0.0 on arm64, -0.0 from
        # x86 SIMD), so the reference's fold decides the zero's sign
        return _cover_ref(L, idx, hi_row, weights, t)
    k = np.flatnonzero(keep)
    o = k[np.argsort(-w[k], kind="stable")]
    _paint_max(a0[o], a1[o], w[o], out)
    return out


@_njit
def _paint_max(a0, a1, w, out):
    """out[r] = w[i] for the first interval i (in the given order, decreasing weight) covering row r; rows already
    painted are skipped through nxt (the next row at or after r not yet painted, with path halving)."""
    n = len(out)
    nxt = np.arange(n + 1)
    for i in range(len(a0)):
        r = a0[i]
        while nxt[r] != r:  # find
            nxt[r] = nxt[nxt[r]]
            r = nxt[r]
        while r < a1[i]:
            out[r] = w[i]
            nxt[r] = r + 1
            r = r + 1
            while nxt[r] != r:
                nxt[r] = nxt[nxt[r]]
                r = nxt[r]


def _cover_ref(L, idx, hi_row, weights=None, t=np.inf):
    """_cover by expanding every statement into its rows (the reference the tests compare _cover with)."""
    out = np.zeros(max(hi_row, 0))
    if not len(idx) or hi_row <= 0:
        return out
    c = L.claims
    a0 = np.clip(c.a0[idx].astype(_I8), 0, hi_row)
    a1 = np.clip(np.minimum(cover_end(L, idx, t), hi_row), 0, hi_row).astype(_I8)
    if weights is None:
        d = np.zeros(hi_row + 1)
        np.add.at(d, a0, 1)
        np.add.at(d, a1, -1)
        return (np.cumsum(d)[:-1] > 0).astype(float)
    n = a1 - a0
    keep = n > 0
    if not keep.any():
        return out
    rows = np.repeat(a0[keep], n[keep]) + (np.arange(n[keep].sum()) - np.repeat(np.r_[0, np.cumsum(n[keep])[:-1]],
                                                                               n[keep]))
    np.maximum.at(out, rows, np.repeat(weights[keep], n[keep]))
    return out


def _row_weights(L, selector, issue_row, question, span, W, qst=None):
    """Weights (0 = not selected) for rows 0 .. min(t, N) - 1, t = floor(issue_row)."""
    t = int(math.floor(issue_row))
    hi = max(0, min(t, L.N))
    w = np.zeros(hi)
    if hi == 0:
        return w
    lo = 0 if span == "all" else max(0, t - W)
    rows = np.arange(hi)
    if selector == "last_period":
        P1, _ = periods(L)
        w[max(0, t - P1):hi] = 1
        return w
    if selector == "window":
        w[lo:hi] = 1
        return w
    if selector in ("phase", "phase_dayclass"):
        ph, dc = target_phase(L, question)
        sel = phase_of(L, rows) == ph
        if selector == "phase_dayclass":
            sel &= dayclass_of(L, rows) == dc
        w[sel] = 1
        w[:lo] = 0
        return w
    c = L.claims
    vis_text = _text_mask(L) & (c.qty == question.qty) & (c.issued <= issue_row)
    if selector == "while_any":
        w = _cover(L, np.flatnonzero(vis_text), hi, t=issue_row)
    else:
        if qst is None:
            qst = question_statements(L, issue_row, question)
        if not len(qst):
            return w
        idx = np.flatnonzero(vis_text & np.isin(c.src, np.unique(c.src[qst])))
        if selector == "while_stream":
            w = _cover(L, idx, hi, t=issue_row)
        elif selector == "while_similar":
            sim = _cos_max(c.content[idx], c.content[qst]) if len(idx) else np.zeros(0)
            w = _cover(L, idx, hi, sim_weight(sim), t=issue_row)
        else:
            raise ValueError(f"unknown selector {selector!r}")
    w[:lo] = 0
    return w


# ------------------------------------------------------------------------------------------------ the statistics

# An edge, and a band of no width, is a difference within EDGE_TOL x (|tru| + |lo| + |hi|) + EDGE_UNIT x unit:
# the rounding of lo = point + quantile (a few float64 ulps of the values, 2e-16 each; 1e-13 holds every tie with
# room), plus 1e-9 of the target's scale (tie_units), so values a units change cannot tell apart are tied in any
# units. With the level term alone (1e-9, later 1e-12) a shift of b = 12.5 median |y| moved the tolerance: an
# outcome 5e-9 of the level past a band's top became an edge (band_cover moved by 8e-4), and on real series that sit
# at 0 with 1e-13 of round-off (bands at 3.7e-14 about a truth of 0) every such outcome went from outside or inside
# to an edge (gate A question_affine, 21 Nov: band_cover up to 0.5, band_ratio up to 0.13 from widths of 1e-16).
EDGE_TOL = 1e-13
EDGE_UNIT = 1e-9
TIE_BLOCK = 256
TIE_ROWS = 1024


def tie_units(L):
    """Per row r of the target: the unit of band ties for an outcome starting at r, the sd of the target's finite
    truth in the TIE_ROWS rows before b = TIE_BLOCK x floor(r / TIE_BLOCK) (b = r in the first block), else (fewer
    than 2 values or all equal) of all its rows below b, else 0. Rows below b <= r only, read at the outcome's issue
    (after r): causal, the same on a world cut later, and a y + b moves it by a (cached per claim set)."""
    cc = _cache(L)
    if "tie" in cc:
        return cc["tie"]
    y = L.truth[0] if L.N else np.zeros(0)
    N = len(y)
    out = np.zeros(N)
    starts = list(range(min(N, TIE_BLOCK))) + list(range(TIE_BLOCK, N, TIE_BLOCK))
    for i, b in enumerate(starts):
        u = 0.0
        for lo in (max(0, b - TIE_ROWS), 0):
            v = y[lo:b]
            v = v[np.isfinite(v)]
            if len(v) >= 2 and v.max() > v.min():
                u = float(v.std())
                break
        out[b:starts[i + 1] if i + 1 < len(starts) else N] = u
    cc["tie"] = out
    return out


def _tie_tol(lo, hi, unit, tru=0.0):
    return EDGE_TOL * (np.abs(tru) + np.abs(lo) + np.abs(hi)) + EDGE_UNIT * np.asarray(unit, float)


def band_width_ok(lo, hi, unit=0.0):
    """A band with width: hi - lo above the tie tolerance (a narrower one is a point, as an edge is)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    with np.errstate(invalid="ignore"):
        return (hi - lo) > _tie_tol(lo, hi, unit)


def band_inside(tru, lo, hi, unit=0.0):
    """Band membership, tie-safe and unit-free: 1 strictly inside, 0 outside, 1/2 on an edge, an edge being within
    EDGE_TOL x (|tru| + |lo| + |hi|) + EDGE_UNIT x unit of it (unit: tie_units at the outcome's row). Bands that are
    quantiles of the source's own errors put errors exactly on an edge on quantised series; a hard <= rule then flips
    with the units."""
    tru, lo, hi = (np.asarray(v, float) for v in (tru, lo, hi))
    tol = _tie_tol(lo, hi, unit, tru)
    on = (np.abs(tru - lo) <= tol) | (np.abs(tru - hi) <= tol)
    inside = (tru > lo) & (tru < hi)
    return np.where(on, 0.5, inside.astype(float))


def _wmedian(v, w):
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    cw = np.cumsum(w)
    tot = cw[-1]
    if np.all(w == w[0]):
        return float(np.median(v))
    i = int(np.searchsorted(cw, 0.5 * tot))
    if i < len(v) - 1 and math.isclose(cw[i], 0.5 * tot, rel_tol=1e-12):
        return float(0.5 * (v[i] + v[i + 1]))
    return float(v[min(i, len(v) - 1)])


def unit_scale(L, issue_row, window=None):
    """The target's scale visible at issue_row, the unit of log_sd's floor: the sd of its finite truth rows in
    [t - W, t), t = floor(issue_row), else (fewer than 2 values or all equal) of all its finite rows below t; 0 when
    those are all equal too. Rows below t only, so a world cut at the issue gives the same value."""
    t = max(0, min(int(math.floor(issue_row)), L.N)) if np.isfinite(issue_row) else L.N
    y = L.truth[0]
    W = _window(L, window)
    for lo in (max(0, t - W), 0):
        v = y[lo:t]
        v = v[np.isfinite(v)]
        if len(v) >= 2 and v.max() > v.min():
            return float(v.std())
    return 0.0


def sd_floor(emax, unit):
    """log_sd's floor: SD_FLOOR x max(max|e|, unit), else (both 0) SD_FLOOR_ABS."""
    f = SD_FLOOR * max(emax, unit)
    return f if f > 0 else SD_FLOOR_ABS


def _stats(ser, rw, issue_row, unit=0.0):
    """The 11 statistics from a source's series and the row weights rw (rows 0 .. len(rw) - 1); unit: unit_scale at
    the issue."""
    out = np.zeros(len(STATS))
    n_rows = len(rw)
    if not n_rows or not len(ser["slot"]):
        return out
    slot = ser["slot"]
    vis = (ser["iss"] <= issue_row) & (slot >= 0) & (slot < n_rows) & np.isfinite(ser["err"])
    vis[vis] &= rw[slot[vis]] > 0
    j = np.flatnonzero(vis)
    if len(j):  # one outcome per row among the visible ones: the latest-issued claim's (the series' sort order)
        sj = slot[j]
        j = j[np.r_[sj[1:] != sj[:-1], True]]
    if len(j) < MIN_COUNT:
        return out
    e = ser["err"][j]
    w = rw[slot[j]]
    sw = w.sum()
    if not sw > 1e-12:
        return out
    neff = sw
    mean = float((w * e).sum() / sw)
    var = float((w * (e - mean) ** 2).sum() / sw)
    sd = math.sqrt(max(var, 0.0))
    floor = sd_floor(float(np.abs(e).max()), unit)
    out[0] = math.log1p(neff)
    out[1] = mean
    out[2] = _wmedian(e, w)
    out[3] = math.log(max(sd, floor))
    out[4] = e[np.argmax(slot[j])]
    # lag-1 autocorrelation over adjacent selected rows that both hold an error
    R = np.flatnonzero(rw > 0)
    ER = np.full(n_rows, np.nan)
    ER[slot[j]] = e
    ER = ER[R]
    a_, b_ = ER[:-1], ER[1:]
    pr = np.isfinite(a_) & np.isfinite(b_)
    if pr.sum() >= MIN_PAIRS:
        a_, b_ = a_[pr], b_[pr]
        da, db = a_ - a_.mean(), b_ - b_.mean()
        saa, sbb = (da ** 2).sum(), (db ** 2).sum()
        den = math.sqrt(saa * sbb)
        lim = len(a_) * floor * floor  # either side within the floor: round-off, no correlation to report
        out[5] = float(np.clip((da * db).sum() / den, -0.99, 0.99)) if den > 0 and saa > lim and sbb > lim else 0.0
    ch = ser["chg"][j]
    fc = np.isfinite(ch)
    out[6] = float((w[fc] * ch[fc]).sum() / w[fc].sum()) if fc.any() else 0.0
    out[7] = float(sw / rw.sum())
    lo, hi = ser["lo"][j], ser["hi"][j]
    fb = np.isfinite(lo) & np.isfinite(hi) & (hi >= lo)
    if fb.any():
        tru = ser["tru"][j][fb]
        wb = w[fb]
        un = ser["unit"][j][fb]
        out[8] = float((wb * band_inside(tru, lo[fb], hi[fb], un)).sum() / wb.sum())
        hw = 0.5 * (hi[fb] - lo[fb])
        pos = band_width_ok(lo[fb], hi[fb], un)
        if pos.any():
            out[9] = _wmedian(np.abs(e[fb][pos]) / hw[pos], wb[pos])
        out[10] = 1.0
    return out


def record(L, src, selector, issue_row, question, lead=None, span="window", window=None):
    """The source's record (STATS) over the rows chosen by `selector`, from its outcomes at lead class `lead` that
    are visible at issue_row (module doc). span: "window" (rows >= floor(issue_row) - W) or "all" (every outcome
    visible at issue_row); last_period and window have the window span only."""
    if selector not in SELECTORS:
        raise ValueError(f"unknown selector {selector!r}")
    if span not in SPANS:
        raise ValueError(f"unknown span {span!r}")
    if span == "all" and selector in WINDOW_ONLY:
        raise ValueError(f"{selector} has the window span only")
    lc = _default_lead(L, src, issue_row) if lead is None else int(lead)
    W = _window(L, window)
    rw = _row_weights(L, selector, issue_row, question, span, W)
    return _stats(_series(L, src, lc), rw, issue_row, unit_scale(L, issue_row, W))


def _record_sources(L, issue_row):
    """Non-truth sources with a statement about the target issued at or before issue_row: a stream that has not
    spoken yet has no record (its existence is not visible)."""
    c, S = L.claims, L.sources
    m = (c.kind == LG.STATEMENT) & (c.qty == 0) & (c.issued <= issue_row)
    has = np.zeros(len(S), bool)
    has[np.unique(c.src[m])] = True
    return [s for s in range(len(S)) if has[s] and not S.is_truth[s]]


def all(L, issue_row, question, window=None):  # noqa: A001 (the brief's name)
    """RECORD claims for the question: for every non-truth source with a statement about the target visible at
    issue_row, every lead class of its visible statements, every selector, and both spans (the window span alone
    for last_period and window)."""
    W = _window(L, window)
    qst = question_statements(L, issue_row, question)
    pairs = [(sel, sp) for sel in SELECTORS for sp in SPANS if not (sp == "all" and sel in WINDOW_ONLY)]
    rws = {p: _row_weights(L, p[0], issue_row, question, p[1], W, qst) for p in pairs}
    unit = unit_scale(L, issue_row, W)
    rows = []
    for s in _record_sources(L, issue_row):
        for lc in lead_classes(L, s, issue_row):
            ser = _series(L, s, int(lc))
            for sel, sp in pairs:
                rows.append((s, int(lc), SELECTORS.index(sel), SPANS.index(sp), _stats(ser, rws[(sel, sp)],
                                                                                        issue_row, unit)))
    n = len(rows)
    if not n:
        return LG.Claims(0)
    td = np.nan if getattr(question, "tday", None) is None else float(question.tday)
    return LG.Claims(n, extra={"tday": np.full(n, td)}, src=[r[0] for r in rows], issued=float(issue_row),
                     a0=float(question.a0),
                     a1=float(question.a1), qty=question.qty, kind=LG.RECORD, lclass=[r[1] for r in rows],
                     selector=[r[2] for r in rows], span=[r[3] for r in rows], stats=np.array([r[4] for r in rows]))


def question_of(c, i):
    """The Question a RECORD claim i was made for (issued, a0, a1, qty, and its target time from extra["tday"] when
    the record carries one)."""
    iss, a0, a1 = float(c.issued[i]), float(c.a0[i]), float(c.a1[i])
    h = int(round(a0 - iss + 1))
    td = c.extra.get("tday")
    td = float(td[i]) if td is not None and np.isfinite(td[i]) else None
    return LG.Question(iss if not iss.is_integer() else int(iss), h, int(round(a1 - a0)), int(c.qty[i]), td)
