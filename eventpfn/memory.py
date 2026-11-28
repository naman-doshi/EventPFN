"""Memory and questions (spec 5.1-5.5, 5.7's question frame; Task 23): one window of a claim claim set as the pass dict
that the v9 network reads (scripts/v9/PASS_CONTRACT.md is the interface; model.py consumes it).

Public interface (Tasks 22, 24, 25, 26 and 40 build on it):

  C_NAMES, C_FIELDS                   the claim schema (spec 4.1): one float32 row per claim, C_FIELDS columns
  TYPES, ROLES, ENDING_ROLES          claim types (one-hot), statement roles (codes = index) and the roles that end
                                      a thread's statement in force
  frame(L, t0, qty=0) -> (med, sc)    the pass frame of a quantity (spec 5.5); the scale floored at FRAME_FLOOR
                                      of the quantity's longer-run scale before t0
  build(L, t_end, cfg) -> dict        the memory keys of the pass (from window_claim_set(L, t_end))
  questions(rng, m, L, t_end, cfg, passmem=None, given=None, truth=None) -> dict   the question keys of the pass
  question_frame(L, question, t0=None, look_all=None, one=None, lcs=None, window=None) -> (centre, scale)
                                      spec 5.7's candidate frame
  window_claim_set(L, t_end) -> ClaimSet   the claims issued by t_end and the rows before it (views of the world's
                                      claims sorted once by issue time)
  drop(rng, L, m=None) -> (ClaimSet, dropped names)           per-pass source dropout through claims.without
  windows(rng, L, cfg, n=4) -> list[int]                    window ends, at least `tail` rows apart
  make_pass(rng, m, L, t_end, cfg, dropout=True) -> dict    window, drop, build and questions merged
  Records(L, window).batch([(t, question), ...]) -> (Claims, owner)   records.all for many questions (numba)
  draw_question(rng, m, L, issue, step_class=None) -> Question   horizon, interval and quantity (spec 6)
  encode(L, claims, ref_time, fr, ...) -> (rows, src)       claim set claims (statements, forecasts, outcomes, records)
                                                            to claim rows
  encode_values(values, rows, ref_time, fr, qty, src, typ) -> rows   truth values (the last 8 values, history) to
                                                            claim rows
  day_clock(L) -> callable(t_rows, as_of=None) -> days      the clock that turns claim set times into pass times

Times. The claim set runs on rows (spec 3.1: row r's truth is issued at r + 1); the pass is in float64 days. ClaimSet time
t in (k, k + 1] maps to tday[k] + (t - k) step_days (tday of row k at most ceil(as_of) - 1 when `as_of` is given, so
a time ahead of what is known is extrapolated from the clock as known then: whole and cut worlds give the same day).
The map is strictly increasing when rows are at least one step apart, so "issued at or before" is the same in rows
and in days; rows closer than that are pushed apart first (a running maximum, which depends on earlier rows only).

Visibility (spec 4.6, 5.4): a memory token's claims are all issued at or before its t_issue; a question's claims
are all issued at or before its issue time; the pass frame and the profile tokens use only rows before t0 and
outcomes issued by t0; the pre-t0 statement tokens are chosen as of t0 and the tail ones earliest first. The tests
compare every question's inputs on the whole world and on claims.cut(L, issue).

ClaimSets are treated as immutable once built: the caches attached to a claim set (_by_issue, _first_use, _qf_outcomes,
_day_clock, records' _superseded and _records_cache) are keyed on its claims (or tday) object and length, so a
claim set edited in place must be rebuilt (claims.ClaimSet(...)) rather than reused.

Choices made where the spec leaves one open (task-23-report.md lists them all):
  * Claim rows hold times in rows relative to the owning token's issue time (a question's: its issue time), as
    sign(x) log(1 + |x|); values in the frame of their quantity; errors divided by the frame's scale; text fields in
    the issuer's own units; record statistics framed in the target's frame, whatever the question's quantity (they are
    statistics of target outcomes: mean, median, last and mean change / sc; log_sd - log sc).
  * A row token: the target's truth (a claim with no value when the row is missing), the truth of up to four other
    keys (row by row, spec 4.4), every outcome issued in (r, r + 1] (numeric and text) with the answered claim's
    issue time, lead, location, band and text fields, the other keys' bases' latest forecasts of the row with their
    errors, the lead-1 claim of a derived non-numeric source (peers) issued in (r, r + 1], and a count per text
    stream of its statements about the target in force at the row (nonzero counts only, so a silent stream is not
    revealed). In force (text.force_spans' rule): floor(issued) <= r, covering r, not a watch declaration, not
    superseded by a later statement of its thread (same source and thread >= 0) with floor(its issue) <= r, and not
    itself of an ending role; an open-ended statement (extra["open"]: a1 is its issuer's horizon) is in force past
    a1 until its thread supersedes it, and carries an "open" flag in its claim rows.
  * Coarse tokens: consecutive spans before the native window (mid tier, then far tier), not clock-aligned; per
    quantity (target and up to four keys) the aggregate (claims.aggregate) framed, with log(1 + finite rows) and the
    log sd in the stats slots (framed, at least log 1e-6: records.SD_FLOOR of the frame's scale, so a constant span
    and its round-off read alike in any units).
  * Profile tokens: hour of day x day class (48) on sub-daily steps, weekday (7) on daily steps, over every row
    before t0; per token the target's statistics at that phase and each numeric source's error statistics per lead
    class (outcomes issued by t0). The token's interval is the phase's next occurrence after t0. Their log sd
    (framed values, two at least) is floored as records floors it, at records.sd_floor(max |v|, 1) in frame units.
  * Questions: the target rows' and path rows' claims are capped at 64 rows each (the first 64 target rows, the 64
    path rows nearest the target), the rest in at most 32 coarse spans per source; statements about the target and
    about the short period after it are capped at the 64 most recent each; last and drift come from
    derived.at_question only (their claim set claims are not repeated); quantities other than the target are drawn
    among the keys shown row by row.
  * err holds the non-derived numeric sources' one-row outcome errors (the sources of q_fc); the lead classes of the
    pass are those of claims issued by t0 (a class first used later is not revealed), 1 when there are none.
  * Roles are codes into claims.ROLES (shared with text.py), one-hot in the claim row; a thread's later statement
    supersedes its earlier ones from the row it is made in, and one of ENDING_ROLES is not itself in force.
  * Records come from Records, a batched records.all (same claims, same order, statistics within 1e-12; tested),
    with the records' window = the native window (cfg["n_native"], spec 4.3). A question's target phase comes from
    its Question.tday (the clock as known at its issue; the real calendar at scoring).
  * code_seed: L.meta["code_seed"] when the world sets it (Task 14 should), else a hash of tday[0], the first 16
    target rows and the step, so every pass cut from one world (and every cut of it) carries the same value.
  * Times inside claims are rows; the pass clock (t_issue, t_about, q_issue, q_about, t_end) is days. t_end is
    mapped as known at t0, so it is the same for every question's cut; q_about is the target's own tday plus half
    its length.
"""
import dataclasses
import hashlib
import math

import numpy as np

try:  # the records' statistics are one compiled pass (numba, in the box setups); plain Python without it
    from numba import njit as _nb_njit
    _njit = _nb_njit(cache=True, nogil=True)
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    import warnings
    warnings.warn("numba is not installed: memory.Records runs as plain Python, far slower (pip install "
                  "numba==0.68.1)", RuntimeWarning, stacklevel=2)
    _HAVE_NUMBA = False

    def _njit(f):
        return f

from eventpfn import claims as LG
from eventpfn import records as RC
from eventpfn import steps as ST

_I8, _F8, _F4 = np.int64, np.float64, np.float32

TYPES = ("truth", "forecast", "outcome", "text", "count", "record", "profile", "last", "target")
ROLES = LG.ROLES  # one shared list (Tasks 9, 10): the role field indexes it
ENDING_ROLES = LG.ENDING_ROLES  # pauses, reverses, cancels: the thread is no longer in force from that statement on
MAX_KEYS = 4  # other keys shown row by row (spec 4.4)
CAP_ROWS = 64  # row claims of a question's target and path (spec 5.3)
CAP_SPANS = 32  # coarse spans per source beyond the row claims
CAP_STATEMENTS = 64  # statements about the target and about the period after, each
N_LAST = 8

C_NAMES = (
    [f"type_{t}" for t in TYPES]
    + ["src_truth", "src_dense", "src_numeric", "src_derived", "other_qty"]
    + ["t_issued", "t_a0", "t_len", "lead", "is_block"]
    + ["loc", "lo", "hi", "has_loc", "has_band"]
    + ["err", "err_level", "err_consensus", "has_err"]
    + ["size", "direction", "surprise", "conf", "has_size", "has_direction", "has_surprise", "has_conf"]
    + [f"content_{i}" for i in range(LG.NCONTENT)]
    + ["has_thread"] + [f"role_{r}" for r in ROLES] + ["watch", "open", "count"]
    + [f"stat_{s}" for s in RC.STATS]
    + [f"sel_{s}" for s in RC.SELECTORS] + ["span_all"]
    + ["vol_scale"]
)
C_FIELDS = len(C_NAMES)
IDX = {n: i for i, n in enumerate(C_NAMES)}
FLAG_FIELDS = tuple(n for n in C_NAMES if n.startswith(("type_", "src_", "has_", "sel_")) or n in (
    "other_qty", "is_block", "watch", "open", "span_all", "stat_has_band"))
_CONTENT = slice(IDX["content_0"], IDX["content_0"] + LG.NCONTENT)
_STATS = slice(IDX["stat_log_count"], IDX["stat_log_count"] + LG.NSTATS)
_SEL0 = IDX["sel_" + RC.SELECTORS[0]]


# ================================================================================================ steps and clock

def _sd(L):
    return LG._step_days(L.step)


def step_name(L):
    if isinstance(L.step, str):
        return L.step
    sd = _sd(L)
    return min(ST.STEPS, key=lambda k: abs(math.log(ST.STEPS[k] / sd)))


def step_class(L):
    sd = _sd(L)
    if sd >= 1 - 1e-9:
        return "daily"
    if sd >= 1 / 24 - 1e-12:
        return "hourly"
    return "subhourly"


def _rpd(L):
    return max(1, int(round(1 / _sd(L))))


def day_clock(L):
    """f(t, as_of=None) -> days (module doc). Cached on the claims."""
    cached = getattr(L, "_day_clock", None)
    if cached is not None and cached[0] is L.tday and cached[1] == len(L.tday):
        return cached[2]
    sd = _sd(L)
    td = np.asarray(L.tday, float)
    N = len(td)
    if N > 1:  # rows closer than a step are pushed apart (a running maximum: depends on earlier rows only)
        k = np.arange(N) * sd
        td = np.maximum.accumulate(td - k) + k

    def f(t, as_of=None):
        if isinstance(t, (int, float, np.integer, np.floating)):
            tf = float(t)
            if N == 0:
                return tf * sd
            k = int(math.ceil(tf)) - 1
            if as_of is not None:
                ka = int(math.ceil(float(as_of))) - 1
                if ka < k:
                    k = ka
            if k < 0:
                k = 0
            elif k >= N:
                k = N - 1
            return float(td[k]) + (tf - k) * sd
        t = np.asarray(t, float)
        if N == 0:
            return t * sd
        k = np.ceil(t) - 1
        if as_of is not None:
            k = np.minimum(k, np.ceil(np.asarray(as_of, float)) - 1)
        k = np.clip(k, 0, N - 1).astype(_I8)
        return td[k] + (t - k) * sd

    L._day_clock = (L.tday, N, f)
    return f


def _tday_at(L, rows, as_of):
    """tday of rows as known at time as_of (extrapolated past the last row started by then)."""
    if isinstance(rows, (int, float, np.integer, np.floating)):
        return float(day_clock(L)(float(rows) + 0.5, as_of)) - 0.5 * _sd(L)
    rows = np.asarray(rows, float)
    return day_clock(L)(rows + 0.5, as_of) - 0.5 * _sd(L)


# ================================================================================================ frames

# The frame's scale is floored at FRAME_FLOOR of the quantity's longer-run scale: 1.4826 MAD (else sd) of its finite
# rows among the FRAME_LONG x n rows before t0. A calm or near-constant window (night-time solar, a stale price, a
# synthetic key with a 384-row MAD of 0.002 next to longer-run moves of 1) gave scales that put the pass's other
# claims at 1e4 to 1e9 frame units (gate C, 21 Nov: 7.4% of passes held a claim above 1e4). Both scales are order
# statistics of rows before t0, so the floor is causal and moves with the units (a y + b: scale x a).
FRAME_FLOOR = 0.05
FRAME_LONG = 16


def _robust_scale(v):
    """1.4826 MAD of the finite values v, else their sd, else 0 (all equal, or fewer than 2)."""
    if len(v) < 2:
        return 0.0
    m = float(np.median(v))
    sc = 1.4826 * float(np.median(np.abs(v - m)))
    if sc > 0:
        return sc
    return float(v.std()) if v.max() > v.min() else 0.0


def frame(L, t0, qty=0):
    """(median, scale) of the quantity's finite rows among the last n = max(384, rows in 7 days) rows before t0
    (rows r with r + 1 <= t0): scale 1.4826 MAD, else the sd, floored at FRAME_FLOOR x the scale of the last
    FRAME_LONG x n rows before t0 (_robust_scale; every row before t0 when those are all equal). With every visible
    row equal, the scale of those rows and the numeric forecasts of the quantity issued by t0 (a key of zeros that
    a base forecasts at 600 read 2e6 against 600 after a change of units: the old fallback, max(|median| 1e-3,
    1e-6), depends on the level); with those equal too, that fallback. (0, 1) with no finite row."""
    n = max(384, int(round(7 / _sd(L))))
    t = int(math.floor(t0))
    hi = max(0, min(t, L.N))
    y = L.truth[qty]
    v = y[max(0, hi - n):hi] if t > 0 else np.zeros(0)
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    med = float(np.median(v))
    sc = 1.4826 * float(np.median(np.abs(v - med)))
    if not sc > 0:
        sc = float(v.std()) if v.max() > v.min() else 0.0
    vl = y[max(0, hi - FRAME_LONG * n):hi]
    sl = _robust_scale(vl[np.isfinite(vl)])
    if not sl > 0 and hi > FRAME_LONG * n:  # equal over the long window: any earlier row
        va = y[:hi]
        sl = _robust_scale(va[np.isfinite(va)])
    sc = max(sc, FRAME_FLOOR * sl)
    if not sc > 0:  # every visible row equal (a key of zeros): the spread of the visible forecasts about it
        c, S = L.claims, L.sources
        m = ((c.qty == qty) & (c.kind == LG.STATEMENT) & S.numeric[c.src] & ~S.is_truth[c.src] & (c.issued <= t0)
             & np.isfinite(c.loc))
        if m.any():
            sc = _robust_scale(np.r_[v, c.loc[m]])
    if not sc > 0:  # nothing visible moves: no unit (every framed value is then 0 whatever the scale)
        sc = max(abs(med) * 1e-3, 1e-6)
    return med, sc


class Frames:
    """Per quantity: med, sc, and the volatility scale field (log sc for a logmeanexp quantity, else 0)."""

    def __init__(self, L, t0):
        self.med = np.zeros(L.Q)
        self.sc = np.ones(L.Q)
        for q in range(L.Q):
            self.med[q], self.sc[q] = frame(L, t0, q)
        agg = np.array([L.sources.agg[q] for q in range(L.Q)])
        self.vol = np.where(agg == "logmeanexp", np.log(self.sc), 0.0)


# ================================================================================================ claim rows

def _slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


def _put(X, name, v, has=None):
    """Column `name` = v with nan -> 0; `has` (a flag column) = 1 where v is finite."""
    v = np.broadcast_to(np.asarray(v, float), (len(X),))
    f = np.isfinite(v)
    X[:, IDX[name]] = np.where(f, v, 0.0)
    if has is not None:
        X[:, IDX[has]] = np.maximum(X[:, IDX[has]], f)


def _rows(n, typ):
    X = np.zeros((n, C_FIELDS), _F8)
    X[:, IDX["type_" + typ]] = 1.0
    return X


def _src_facts(X, L, src):
    S = L.sources
    src = np.asarray(src, _I8)
    ok = src >= 0
    s = np.clip(src, 0, max(len(S) - 1, 0))
    for nm, arr in (("src_truth", S.is_truth), ("src_dense", S.dense), ("src_numeric", S.numeric),
                    ("src_derived", S.derived)):
        X[:, IDX[nm]] = np.where(ok, arr[s] if len(S) else False, False)


def _times(X, issued, a0, a1, ref_time):
    _put(X, "t_issued", _slog(np.asarray(issued, float) - ref_time))
    _put(X, "t_a0", _slog(np.asarray(a0, float) - ref_time))
    _put(X, "t_len", np.log1p(np.maximum(np.asarray(a1, float) - np.asarray(a0, float), 0)))


def _lead(X, lead, lclass):
    lead = np.asarray(lead, float)
    _put(X, "lead", np.where(np.isfinite(lead), _slog(lead), np.nan))
    X[:, IDX["is_block"]] = np.asarray(lclass) == LG.BLOCK


def _qty(X, fr, qty):
    qty = np.asarray(qty, _I8)
    X[:, IDX["other_qty"]] = qty != 0
    X[:, IDX["vol_scale"]] = fr.vol[np.clip(qty, 0, len(fr.vol) - 1)]


def _text(X, c, idx):
    for nm in ("size", "direction", "surprise", "conf"):
        _put(X, nm, getattr(c, nm)[idx], "has_" + nm)
    ct = c.content[idx].astype(float)
    X[:, _CONTENT] = np.where(np.isfinite(ct), ct, 0.0)
    th = c.thread[idx]
    X[:, IDX["has_thread"]] = th >= 0
    ro = c.role[idx]
    ok = (ro >= 0) & (ro < len(ROLES))
    X[np.flatnonzero(ok), IDX["role_" + ROLES[0]] + ro[ok]] = 1.0
    X[:, IDX["watch"]] = c.watch[idx]
    X[:, IDX["open"]] = RC.open_mask(c)[idx]


def _framed(v, fr, qty):
    q = np.asarray(qty, _I8)
    return (np.asarray(v, float) - fr.med[q]) / fr.sc[q]


_T0 = IDX["type_" + TYPES[0]]
_T_TRUTH = TYPES.index("truth")
_T_FC = TYPES.index("forecast")
_T_OUT = TYPES.index("outcome")
_T_TXT = TYPES.index("text")
_T_REC = TYPES.index("record")
_T_LAST = TYPES.index("last")
_I_STRUTH = IDX["src_truth"]
_I_SDENSE = IDX["src_dense"]
_I_SNUM = IDX["src_numeric"]
_I_SDER = IDX["src_derived"]
_I_OQTY = IDX["other_qty"]
_I_TISS = IDX["t_issued"]
_I_TA0 = IDX["t_a0"]
_I_TLEN = IDX["t_len"]
_I_LEAD = IDX["lead"]
_I_BLK = IDX["is_block"]
_I_LOC = IDX["loc"]
_I_LO = IDX["lo"]
_I_HI = IDX["hi"]
_I_HLOC = IDX["has_loc"]
_I_HBAND = IDX["has_band"]
_I_ERR = IDX["err"]
_I_ERRL = IDX["err_level"]
_I_ERRC = IDX["err_consensus"]
_I_HERR = IDX["has_err"]
_I_SZ = IDX["size"]
_I_DIR = IDX["direction"]
_I_SUR = IDX["surprise"]
_I_CONF = IDX["conf"]
_I_HSZ = IDX["has_size"]
_I_HDIR = IDX["has_direction"]
_I_HSUR = IDX["has_surprise"]
_I_HCONF = IDX["has_conf"]
_I_CONT0 = IDX["content_0"]
_NCONT = LG.NCONTENT
_I_HTH = IDX["has_thread"]
_I_ROLE0 = IDX["role_" + ROLES[0]]
_NROLE = len(ROLES)
_I_WATCH = IDX["watch"]
_I_OPEN = IDX["open"]
_I_STAT0 = _STATS.start
_NSTAT = LG.NSTATS
_I_SEL0_ = _SEL0
_I_SPALL = IDX["span_all"]
_I_VOL = IDX["vol_scale"]
_K_STMT = int(LG.STATEMENT)
_K_OUT = int(LG.OUTCOME)
_K_REC = int(LG.RECORD)
_K_BLK = int(LG.BLOCK)


@_njit
def _slog1(x):
    if x > 0.0:
        return math.log1p(x)
    if x < 0.0:
        return -math.log1p(-x)
    return 0.0


@_njit
def _encode_nb(idx, refs, ref_time, ref_scalar, fr_med, fr_sc, fr_vol, s_truth, s_dense, s_num, s_der,
               c_src, c_kind, c_qty, c_iss, c_a0, c_a1, c_lead, c_lcl, c_loc, c_lo, c_hi, c_errl, c_errc,
               c_sz, c_dir, c_sur, c_conf, c_cont, c_th, c_role, c_watch, c_open, c_stats, c_sel, c_span,
               L_src, L_iss, L_lead, L_loc, L_lo, L_hi, L_sz, L_dir, L_sur, L_conf, L_cont, L_th, L_role, L_watch,
               L_open, out, src_out):
    n = len(idx)
    nS = len(s_truth)
    nQ = len(fr_vol)
    sc0 = fr_sc[0]
    log_sc0 = math.log(sc0)
    for i in range(n):
        j = idx[i]
        s = c_src[j]
        k = c_kind[j]
        q = c_qty[j]
        src_out[i] = s
        rt = ref_time[0] if ref_scalar else ref_time[i]
        med = fr_med[q]
        sc = fr_sc[q]
        if k == _K_REC:
            out[i, _T0 + _T_REC] = 1.0
        elif k == _K_OUT:
            out[i, _T0 + _T_OUT] = 1.0
        elif s_truth[s]:
            out[i, _T0 + _T_TRUTH] = 1.0
        elif s_num[s]:
            out[i, _T0 + _T_FC] = 1.0
        else:
            out[i, _T0 + _T_TXT] = 1.0
        if s >= 0 and nS > 0:
            if s_truth[s]:
                out[i, _I_STRUTH] = 1.0
            if s_dense[s]:
                out[i, _I_SDENSE] = 1.0
            if s_num[s]:
                out[i, _I_SNUM] = 1.0
            if s_der[s]:
                out[i, _I_SDER] = 1.0
        if q != 0:
            out[i, _I_OQTY] = 1.0
        qc = q if q >= 0 else 0
        if qc >= nQ:
            qc = nQ - 1
        out[i, _I_VOL] = fr_vol[qc]
        if k != _K_OUT:
            iss = c_iss[j]
            a0 = c_a0[j]
            if not math.isfinite(a0):
                a0 = iss
            a1 = c_a1[j]
            if not math.isfinite(a1):
                a1 = iss
            ti = _slog1(iss - rt)
            if math.isfinite(ti):
                out[i, _I_TISS] = ti
            ta = _slog1(a0 - rt)
            if math.isfinite(ta):
                out[i, _I_TA0] = ta
            tl = math.log1p(a1 - a0 if a1 > a0 else 0.0)
            if math.isfinite(tl):
                out[i, _I_TLEN] = tl
            lc = c_lcl[j]
            ld = (float(lc) if lc >= 1 else np.nan) if k == _K_REC else c_lead[j]
            if math.isfinite(ld):
                out[i, _I_LEAD] = _slog1(ld)
            if lc == _K_BLK:
                out[i, _I_BLK] = 1.0
            if k == _K_STMT:
                v = (c_loc[j] - med) / sc
                if math.isfinite(v):
                    out[i, _I_LOC] = v
                    out[i, _I_HLOC] = 1.0
                v = (c_lo[j] - med) / sc
                if math.isfinite(v):
                    out[i, _I_LO] = v
                    out[i, _I_HBAND] = 1.0
                v = (c_hi[j] - med) / sc
                if math.isfinite(v):
                    out[i, _I_HI] = v
                    out[i, _I_HBAND] = 1.0
            v = c_sz[j]
            if math.isfinite(v):
                out[i, _I_SZ] = v
                out[i, _I_HSZ] = 1.0
            v = c_dir[j]
            if math.isfinite(v):
                out[i, _I_DIR] = v
                out[i, _I_HDIR] = 1.0
            v = c_sur[j]
            if math.isfinite(v):
                out[i, _I_SUR] = v
                out[i, _I_HSUR] = 1.0
            v = c_conf[j]
            if math.isfinite(v):
                out[i, _I_CONF] = v
                out[i, _I_HCONF] = 1.0
            for m in range(_NCONT):
                cv = float(c_cont[j, m])
                if math.isfinite(cv):
                    out[i, _I_CONT0 + m] = cv
            if c_th[j] >= 0:
                out[i, _I_HTH] = 1.0
            ro = c_role[j]
            if 0 <= ro < _NROLE:
                out[i, _I_ROLE0 + ro] = 1.0
            if c_watch[j]:
                out[i, _I_WATCH] = 1.0
            if c_open[j]:
                out[i, _I_OPEN] = 1.0
            if k == _K_REC:
                st0 = float(c_stats[j, 0])
                live = st0 > 0.0
                for m in range(_NSTAT):
                    sv = float(c_stats[j, m])
                    if m == 1 or m == 2 or m == 4 or m == 6:
                        sv = sv / sc0
                    elif m == 3:
                        sv = (sv - log_sc0) if live else 0.0
                    if math.isfinite(sv):
                        out[i, _I_STAT0 + m] = sv
                sel = c_sel[j]
                if sel >= 0:
                    out[i, _I_SEL0_ + sel] = 1.0
                if c_span[j] == 1:
                    out[i, _I_SPALL] = 1.0
        else:
            rf = refs[i]
            iss = L_iss[rf]
            a0 = c_a0[j]
            a1 = c_a1[j]
            ti = _slog1(iss - rt)
            if math.isfinite(ti):
                out[i, _I_TISS] = ti
            ta = _slog1(a0 - rt)
            if math.isfinite(ta):
                out[i, _I_TA0] = ta
            tl = math.log1p(a1 - a0 if a1 > a0 else 0.0)
            if math.isfinite(tl):
                out[i, _I_TLEN] = tl
            ld = L_lead[rf]
            if math.isfinite(ld):
                out[i, _I_LEAD] = _slog1(ld)
            if c_lcl[j] == _K_BLK:
                out[i, _I_BLK] = 1.0
            fc = L_loc[rf] if s_num[L_src[rf]] else np.nan
            v = (fc - med) / sc
            if math.isfinite(v):
                out[i, _I_LOC] = v
                out[i, _I_HLOC] = 1.0
            v = (L_lo[rf] - med) / sc
            if math.isfinite(v):
                out[i, _I_LO] = v
                out[i, _I_HBAND] = 1.0
            v = (L_hi[rf] - med) / sc
            if math.isfinite(v):
                out[i, _I_HI] = v
                out[i, _I_HBAND] = 1.0
            v = (c_loc[j] - fc) / sc
            if math.isfinite(v):
                out[i, _I_ERR] = v
                out[i, _I_HERR] = 1.0
            v = c_errl[j] / sc
            if math.isfinite(v):
                out[i, _I_ERRL] = v
                out[i, _I_HERR] = 1.0
            v = c_errc[j] / sc
            if math.isfinite(v):
                out[i, _I_ERRC] = v
                out[i, _I_HERR] = 1.0
            v = L_sz[rf]
            if math.isfinite(v):
                out[i, _I_SZ] = v
                out[i, _I_HSZ] = 1.0
            v = L_dir[rf]
            if math.isfinite(v):
                out[i, _I_DIR] = v
                out[i, _I_HDIR] = 1.0
            v = L_sur[rf]
            if math.isfinite(v):
                out[i, _I_SUR] = v
                out[i, _I_HSUR] = 1.0
            v = L_conf[rf]
            if math.isfinite(v):
                out[i, _I_CONF] = v
                out[i, _I_HCONF] = 1.0
            for m in range(_NCONT):
                cv = float(L_cont[rf, m])
                if math.isfinite(cv):
                    out[i, _I_CONT0 + m] = cv
            if L_th[rf] >= 0:
                out[i, _I_HTH] = 1.0
            ro = L_role[rf]
            if 0 <= ro < _NROLE:
                out[i, _I_ROLE0 + ro] = 1.0
            if L_watch[rf]:
                out[i, _I_WATCH] = 1.0
            if L_open[rf]:
                out[i, _I_OPEN] = 1.0


@_njit
def _encode_values_nb(values, rows, ref_time, ref_scalar, fr_med, fr_sc, fr_vol, qty, qty_scalar,
                      src, src_scalar, has_L, s_truth, s_dense, s_num, s_der, typ_col, out):
    n = len(values)
    nS = len(s_truth)
    nQ = len(fr_vol)
    tlen = math.log1p(1.0)
    for i in range(n):
        out[i, typ_col] = 1.0
        q = qty[0] if qty_scalar else qty[i]
        if q != 0:
            out[i, _I_OQTY] = 1.0
        qc = q if q >= 0 else 0
        if qc >= nQ:
            qc = nQ - 1
        out[i, _I_VOL] = fr_vol[qc]
        if has_L and nS > 0:
            s = src[0] if src_scalar else src[i]
            if s >= 0:
                if s_truth[s]:
                    out[i, _I_STRUTH] = 1.0
                if s_dense[s]:
                    out[i, _I_SDENSE] = 1.0
                if s_num[s]:
                    out[i, _I_SNUM] = 1.0
                if s_der[s]:
                    out[i, _I_SDER] = 1.0
        r = rows[i]
        rt = ref_time[0] if ref_scalar else ref_time[i]
        ti = _slog1(r + 1.0 - rt)
        if math.isfinite(ti):
            out[i, _I_TISS] = ti
        ta = _slog1(r - rt)
        if math.isfinite(ta):
            out[i, _I_TA0] = ta
        out[i, _I_TLEN] = tlen
        v = (values[i] - fr_med[q]) / fr_sc[q]
        if math.isfinite(v):
            out[i, _I_LOC] = v
            out[i, _I_HLOC] = 1.0


def encode(L, c, ref_time, fr, idx=None, refs=None, dtype=_F8):
    """Claim rows (n, C_FIELDS) and their sources for claim set claims c[idx] (c defaults to L.claims): a
    statement of the truth source -> truth, of a numeric source -> forecast, of any other -> text; an outcome ->
    outcome (needs refs: the answered claims, as indices into L.claims); a record -> record. ref_time: scalar or per
    claim, the owner's issue time (rows). Values framed by fr (Frames) in the claim's quantity."""
    c = L.claims if c is None else c
    idx = np.arange(len(c), dtype=_I8) if idx is None else np.asarray(idx, _I8)
    n = len(idx)
    X = np.zeros((n, C_FIELDS), dtype)
    if not n:
        return X, np.zeros(0, _I8)
    S = L.sources
    if _HAVE_NUMBA:
        rt_a = np.asarray(ref_time, float)
        ref_scalar = rt_a.ndim == 0
        rt_1d = np.array([float(rt_a)], float) if ref_scalar else np.ascontiguousarray(rt_a, float)
        rf_a = np.ascontiguousarray(c.ref[idx] if refs is None else np.asarray(refs, _I8), _I8)
        C = L.claims
        src_out = np.empty(n, _I8)
        _encode_nb(np.ascontiguousarray(idx, _I8), rf_a, rt_1d, ref_scalar,
                   fr.med, fr.sc, fr.vol, S.is_truth, S.dense, S.numeric, S.derived,
                   c.src, c.kind, c.qty, c.issued, c.a0, c.a1, c.lead, c.lclass, c.loc, c.lo, c.hi,
                   c.err_level, c.err_consensus, c.size, c.direction, c.surprise, c.conf, c.content,
                   c.thread, c.role, c.watch, RC.open_mask(c), c.stats, c.selector, c.span,
                   C.src, C.issued, C.lead, C.loc, C.lo, C.hi, C.size, C.direction, C.surprise, C.conf,
                   C.content, C.thread, C.role, C.watch, RC.open_mask(C), X, src_out)
        return X, src_out
    X64 = np.zeros((n, C_FIELDS), _F8) if dtype != _F8 else X
    src = c.src[idx]
    kind = c.kind[idx]
    qty = c.qty[idx]
    sc = fr.sc[qty]
    ref_time = np.broadcast_to(np.asarray(ref_time, float), (n,))
    st = kind == LG.STATEMENT
    typ = np.where(kind == LG.RECORD, TYPES.index("record"),
                   np.where(kind == LG.OUTCOME, TYPES.index("outcome"),
                            np.where(S.is_truth[src], TYPES.index("truth"),
                                     np.where(S.numeric[src], TYPES.index("forecast"), TYPES.index("text")))))
    X64[np.arange(n), IDX["type_" + TYPES[0]] + typ] = 1.0
    _src_facts(X64, L, src)
    _qty(X64, fr, qty)
    rec = kind == LG.RECORD
    # statements and records: their own fields
    _times(X64, c.issued[idx], np.where(np.isfinite(c.a0[idx]), c.a0[idx], c.issued[idx]),
           np.where(np.isfinite(c.a1[idx]), c.a1[idx], c.issued[idx]), ref_time)
    lead = np.where(rec, np.where(c.lclass[idx] >= 1, c.lclass[idx], np.nan), c.lead[idx])
    _lead(X64, lead, c.lclass[idx])
    for nm in ("loc", "lo", "hi"):
        _put(X64, nm, np.where(st, _framed(getattr(c, nm)[idx], fr, qty), np.nan),
             "has_loc" if nm == "loc" else "has_band")
    _text(X64, c, idx)
    if rec.any():
        r = np.flatnonzero(rec)
        s = c.stats[idx[r]].astype(float)
        sc_r = np.full(len(r), fr.sc[0])
        for j in (1, 2, 4, 6):  # mean, median, last, mean_change
            s[:, j] = s[:, j] / sc_r
        live = s[:, 0] > 0
        s[:, 3] = np.where(live, s[:, 3] - np.log(sc_r), 0.0)
        X64[np.ix_(r, np.arange(_STATS.start, _STATS.stop))] = np.where(np.isfinite(s), s, 0.0)
        sel = c.selector[idx[r]]
        ok = sel >= 0
        X64[r[ok], _SEL0 + sel[ok]] = 1.0
        X64[r, IDX["span_all"]] = c.span[idx[r]] == 1
    out = np.flatnonzero(kind == LG.OUTCOME)
    if len(out):
        if refs is None:
            refs = c.ref[idx]
        rf = np.asarray(refs, _I8)[out]
        C = L.claims
        o = idx[out]
        qo = qty[out]
        Xo = X64[out]
        _times(Xo, C.issued[rf], c.a0[o], c.a1[o], ref_time[out])
        _lead(Xo, C.lead[rf], c.lclass[o])
        fc = np.where(S.numeric[C.src[rf]], C.loc[rf], np.nan)
        _put(Xo, "loc", _framed(fc, fr, qo), "has_loc")
        _put(Xo, "lo", _framed(C.lo[rf], fr, qo), "has_band")
        _put(Xo, "hi", _framed(C.hi[rf], fr, qo), "has_band")
        _put(Xo, "err", (c.loc[o] - fc) / sc[out], "has_err")
        _put(Xo, "err_level", c.err_level[o] / sc[out], "has_err")
        _put(Xo, "err_consensus", c.err_consensus[o] / sc[out], "has_err")
        _text(Xo, C, rf)
        X64[out] = Xo
    return (X64 if dtype == _F8 else X64.astype(dtype)), src.astype(_I8)


def encode_values(values, rows, ref_time, fr, qty, src, typ="truth", L=None, dtype=_F8):
    """Claim rows for truth values of quantity qty at rows `rows` (one-row intervals, issued at row + 1): typ "truth"
    (a row token's value), "last" (a question's last values). A nan value gives a row with no value. ref_time, qty
    and src: scalars or one per value."""
    v = np.asarray(values, float)
    rows = np.asarray(rows, float)
    n = len(v)
    if _HAVE_NUMBA:
        X = np.zeros((n, C_FIELDS), dtype)
        if not n:
            return X
        rt_a = np.asarray(ref_time, float)
        ref_scalar = rt_a.ndim == 0
        rt_1d = np.array([float(rt_a)], float) if ref_scalar else np.ascontiguousarray(rt_a, float)
        q_a = np.asarray(qty, _I8)
        q_scalar = q_a.ndim == 0
        q_1d = np.array([int(q_a)], _I8) if q_scalar else np.ascontiguousarray(q_a, _I8)
        s_a = np.asarray(src, _I8)
        s_scalar = s_a.ndim == 0
        s_1d = np.array([int(s_a)], _I8) if s_scalar else np.ascontiguousarray(s_a, _I8)
        if L is not None:
            S = L.sources
            st, sd, sn, sdr = S.is_truth, S.dense, S.numeric, S.derived
        else:
            st = sd = sn = sdr = np.zeros(0, bool)
        _encode_values_nb(np.ascontiguousarray(v, float), np.ascontiguousarray(rows, float), rt_1d, ref_scalar,
                          fr.med, fr.sc, fr.vol, q_1d, q_scalar, s_1d, s_scalar, L is not None,
                          st, sd, sn, sdr, IDX["type_" + typ], X)
        return X
    qty = np.broadcast_to(np.asarray(qty, _I8), (n,))
    X = _rows(n, typ)
    if L is not None:
        _src_facts(X, L, np.broadcast_to(np.asarray(src, _I8), (n,)))
    _qty(X, fr, qty)
    _times(X, rows + 1, rows, rows + 1, ref_time)
    _put(X, "loc", _framed(v, fr, qty), "has_loc")
    return X if dtype == _F8 else X.astype(dtype)


@_njit
def _count_own_offsets_nb(own, n_bins):
    """Compute exclusive prefix-sum write cursors for counting sort over owners in [0, n_bins)."""
    cnt = np.zeros(n_bins, np.int64)
    for i in range(len(own)):
        cnt[own[i]] += 1
    pos = np.empty(n_bins, np.int64)
    acc = 0
    for b in range(n_bins):
        pos[b] = acc
        acc += cnt[b]
    return pos


@_njit
def _scatter_clamp_f4_nb(X, own, src, tgt, has_remap, remap, pos, has_clamp, cols, lo, hi,
                         out_X, out_own, out_src, out_tgt):
    """Scatter one chunk directly into counting-sort output buckets while clamping float32 columns in one pass."""
    n = X.shape[0]
    nc = len(cols) if has_clamp else 0
    for i in range(n):
        w = remap[own[i]] if has_remap else own[i]
        dst = pos[w]
        pos[w] = dst + 1
        out_own[dst] = w
        out_src[dst] = src[i]
        out_tgt[dst] = tgt[i]
        for k in range(C_FIELDS):
            out_X[dst, k] = X[i, k]
        for m in range(nc):
            j = cols[m]
            v = out_X[dst, j]
            lv = lo[m]
            hv = hi[m]
            if v < lv:
                out_X[dst, j] = lv
            elif v > hv:
                out_X[dst, j] = hv


class _Acc:
    """Claim rows by owner."""

    def __init__(self):
        self.X, self.own, self.src, self.tgt = [], [], [], []

    def add(self, X, owner, src, target=False):
        n = len(X)
        if not n:
            return
        self.X.append(X if X.dtype == _F4 else X.astype(_F4))
        oa = np.asarray(owner, _I8)
        self.own.append(oa if oa.shape == (n,) else np.broadcast_to(oa, (n,)).copy())
        sa = np.asarray(src, _I8)
        self.src.append(sa if sa.shape == (n,) else np.broadcast_to(sa, (n,)).copy())
        ta = np.asarray(target, bool)
        self.tgt.append(ta if ta.shape == (n,) else np.broadcast_to(ta, (n,)).copy())

    def out(self, clamp=None, remap=None):
        if not self.X:
            return np.zeros((0, C_FIELDS), _F4), np.zeros(0, _I8), np.zeros(0, _I8), np.zeros(0, bool)
        single = len(self.X) == 1
        own = self.own[0] if single else np.concatenate(self.own)
        if remap is not None:
            remap_a = np.ascontiguousarray(remap, _I8)
            own = remap_a[own]
        else:
            remap_a = np.zeros(1, _I8)
        need_sort = len(own) >= 2 and bool((own[1:] < own[:-1]).any())
        if need_sort and _HAVE_NUMBA:
            min_o = int(own.min())
            max_o = int(own.max())
            if min_o >= 0 and max_o < 4096:
                pos = _count_own_offsets_nb(np.ascontiguousarray(own, _I8), max_o + 1)
                n_tot = len(own)
                out_X = np.empty((n_tot, C_FIELDS), _F4)
                out_own = np.empty(n_tot, _I8)
                out_src = np.empty(n_tot, _I8)
                out_tgt = np.empty(n_tot, bool)
                if clamp is not None:
                    cols, lo_f4, hi_f4, _, _ = _clamp_prep(clamp)
                    has_clamp = len(cols) > 0
                else:
                    cols = np.zeros(0, _I8)
                    lo_f4 = hi_f4 = np.zeros(0, _F4)
                    has_clamp = False
                has_remap = remap is not None
                for Xk, ok, sk, tk in zip(self.X, self.own, self.src, self.tgt):
                    _scatter_clamp_f4_nb(np.ascontiguousarray(Xk), np.ascontiguousarray(ok, _I8),
                                         np.ascontiguousarray(sk, _I8), np.ascontiguousarray(tk, bool),
                                         has_remap, remap_a, pos, has_clamp, cols, lo_f4, hi_f4,
                                         out_X, out_own, out_src, out_tgt)
                return out_X, out_own, out_src, out_tgt
        X = self.X[0] if single else np.concatenate(self.X)
        src = self.src[0] if single else np.concatenate(self.src)
        tgt = self.tgt[0] if single else np.concatenate(self.tgt)
        if need_sort:
            o = np.argsort(own, kind="stable")  # claims grouped by owner, in the order they were added
            if clamp is not None and _HAVE_NUMBA and X.dtype == _F4:
                cols, lo_f4, hi_f4, _, _ = _clamp_prep(clamp)
                if len(cols):
                    X = _gather_clamp_f4_nb(np.ascontiguousarray(X), np.ascontiguousarray(o, _I8), cols, lo_f4, hi_f4)
                else:
                    X = X[o]
            else:
                X = X[o]
                if clamp is not None:
                    X = _clamp(X, clamp)
            return X, own[o], src[o], tgt[o]
        if clamp is not None:
            if _HAVE_NUMBA and X.dtype == _F4:
                cols, lo_f4, hi_f4, _, _ = _clamp_prep(clamp)
                if len(cols):
                    X = np.array(X, copy=True) if single else np.ascontiguousarray(X)
                    _clamp_f4_nb(X, cols, lo_f4, hi_f4)
            else:
                X = _clamp(X, clamp)
        return X, own, src, tgt


@_njit
def _clamp_f4_nb(X, cols, lo, hi):
    """In-place float32 clamp on only the columns with finite bounds; NaNs compare False and stay NaN (exact)."""
    n = X.shape[0]
    nc = len(cols)
    for i in range(n):
        for m in range(nc):
            j = cols[m]
            v = X[i, j]
            lv = lo[m]
            hv = hi[m]
            if v < lv:
                X[i, j] = lv
            elif v > hv:
                X[i, j] = hv


@_njit
def _gather_clamp_f4_nb(X, o, cols, lo, hi):
    """Fused row gather X[o] + float32 column clamp in one pass (eliminates extra full-matrix copy in _Acc.out)."""
    n = len(o)
    d = X.shape[1]
    nc = len(cols)
    out = np.empty((n, d), np.float32)
    for i in range(n):
        r = o[i]
        for k in range(d):
            out[i, k] = X[r, k]
        for m in range(nc):
            j = cols[m]
            v = out[i, j]
            lv = lo[m]
            hv = hi[m]
            if v < lv:
                out[i, j] = lv
            elif v > hv:
                out[i, j] = hv
    return out


_CLAMP_CACHE = {}


def _clamp_prep(clamp):
    """Cached (cols_i8, lo_f4, hi_f4, lo_f8, hi_f8) for a clamp table, skipping flag and unbounded columns."""
    if isinstance(clamp, np.ndarray):
        cid = id(clamp)
        hit = _CLAMP_CACHE.get(cid)
        if hit is not None and hit[0] is clamp:
            return hit[1]
    if isinstance(clamp, dict):
        B = np.full((2, C_FIELDS), np.nan)
        for k, (lo_, hi_) in clamp.items():
            B[:, IDX[k]] = (lo_, hi_)
    else:
        B = np.asarray(clamp, float).copy()
    flags = [IDX[n] for n in FLAG_FIELDS]
    B[:, flags] = np.nan
    lo = np.where(np.isfinite(B[0]), B[0], -np.inf)
    hi = np.where(np.isfinite(B[1]), B[1], np.inf)
    cols = np.flatnonzero(np.isfinite(lo) | np.isfinite(hi)).astype(_I8)
    lo_f4 = lo[cols].astype(_F4)
    hi_f4 = hi[cols].astype(_F4)
    res = (cols, lo_f4, hi_f4, lo, hi)
    if isinstance(clamp, np.ndarray):
        if len(_CLAMP_CACHE) > 16:
            _CLAMP_CACHE.clear()
        _CLAMP_CACHE[id(clamp)] = (clamp, res)
    return res


def _clamp(X, clamp):
    """cfg["clamp"]: None (no clamp), an array (2, C_FIELDS) of lower and upper bounds (nan: none), or a dict
    {field name: (lo, hi)}. Flag fields are never clamped."""
    if clamp is None:
        return X
    cols, lo_f4, hi_f4, lo, hi = _clamp_prep(clamp)
    if not len(cols):
        return X
    if X.dtype == _F4:
        if _HAVE_NUMBA and X.flags.c_contiguous:
            _clamp_f4_nb(X, cols, lo_f4, hi_f4)
            return X
        np.clip(X, lo.astype(_F4), hi.astype(_F4), out=X)
        return X
    return np.clip(X, lo, hi)


# ================================================================================================ claim set helpers

def _text_mask(L):
    """Text statements (watch declarations included): non-numeric, non-truth, non-derived sources."""
    c, S = L.claims, L.sources
    return (c.kind == LG.STATEMENT) & ~S.numeric[c.src] & ~S.is_truth[c.src] & ~S.derived[c.src]


def _truth_src(L):
    S = L.sources
    out = np.full(L.Q, -1, _I8)
    for i in range(len(S)):
        if S.is_truth[i] and 0 <= S.qty[i] < L.Q and out[S.qty[i]] < 0:
            out[S.qty[i]] = i
    return out


def _keys_shown(L):
    return list(range(1, min(L.Q, MAX_KEYS + 1)))


class Lookup:
    """The latest visible claim per (source, a0, a1): built once over candidate claims, then any number of queries
    (src, a0, a1, t) -> index into L.claims of the candidate with that source and exact interval and the latest
    issue time <= t (ties: the later claim in array order); -1 if none. A selection, never arithmetic, so the answer
    depends only on the candidates issued by t."""

    def __init__(self, L, cand):
        c = L.claims
        self.cand = np.asarray(cand, _I8)
        n = len(self.cand)
        self.n = n
        if not n:
            return
        s, a0, a1 = c.src[cand], c.a0[cand].astype(_I8), c.a1[cand].astype(_I8)
        self.lo = np.array([s.min(), a0.min(), (a1 - a0).min()], _I8)
        self.span = np.array([s.max(), a0.max(), (a1 - a0).max()], _I8) - self.lo + 1
        key = self._key(s, a0, a1)
        self.times = np.unique(c.issued[cand])
        rk = np.searchsorted(self.times, c.issued[cand])
        R = len(self.times) + 1
        comb = key * R + rk
        o = np.lexsort((np.arange(n), comb))
        self.comb, self.key, self.idx, self.R = comb[o], key[o], self.cand[o], R

    def _key(self, s, a0, a1):
        s, a0, a1 = (np.asarray(v, _I8) for v in (s, a0, a1))
        d = a1 - a0
        k = ((s - self.lo[0]) * self.span[1] + (a0 - self.lo[1])) * self.span[2] + (d - self.lo[2])
        bad = (s < self.lo[0]) | (s >= self.lo[0] + self.span[0]) | (a0 < self.lo[1]) | (
            a0 >= self.lo[1] + self.span[1]) | (d < self.lo[2]) | (d >= self.lo[2] + self.span[2])
        return np.where(bad, -1, k)

    def __call__(self, src_q, a0_q, a1_q, t_q):
        m = len(np.atleast_1d(src_q))
        out = np.full(m, -1, _I8)
        if not self.n or not m:
            return out
        n = np.broadcast_to
        a0q = np.floor(n(np.asarray(a0_q, float), (m,))).astype(_I8)
        a1q = np.floor(n(np.asarray(a1_q, float), (m,))).astype(_I8)
        kq = self._key(n(np.asarray(src_q), (m,)), a0q, a1q)
        rq = np.searchsorted(self.times, n(np.asarray(t_q, float), (m,)), "right")  # rank + 1 of the last time <= t
        p = np.searchsorted(self.comb, kq * self.R + rq - 1, "right") - 1
        ok = (kq >= 0) & (rq > 0) & (p >= 0)
        ok[ok] &= self.key[p[ok]] == kq[ok]
        out[ok] = self.idx[p[ok]]
        return out


def _forecast_cands(L):
    c, S = L.claims, L.sources
    return np.flatnonzero((c.kind == LG.STATEMENT) & S.numeric[c.src] & ~S.is_truth[c.src] & ~c.watch
                          & np.isfinite(c.loc))


@_njit
def _seg_nb(vals, starts, lens, lme):
    """Per segment of vals: claims.aggregate over its finite values ("mean", or log of the mean of exp when lme), the
    count of finite values and their population sd (nan where none)."""
    n = len(starts)
    agg = np.full(n, np.nan)
    cnt = np.zeros(n)
    sd = np.full(n, np.nan)
    mx = np.full(n, np.nan)
    for i in range(n):
        s1 = 0.0
        m = 0
        top = -np.inf
        for r in range(starts[i], starts[i] + lens[i]):
            v = vals[r]
            if v == v:
                s1 += v
                m += 1
                top = max(top, v)
        cnt[i] = m
        if m == 0:
            continue
        mean = s1 / m
        s2 = 0.0
        se = 0.0
        for r in range(starts[i], starts[i] + lens[i]):
            v = vals[r]
            if v == v:
                s2 += (v - mean) * (v - mean)
                se += np.exp(v - top)
        sd[i] = np.sqrt(s2 / m)
        mx[i] = top
        agg[i] = top + np.log(se / m) if lme else mean
    return agg, cnt, sd, mx


def _seg_agg(vals, starts, lens, agg, full=False):
    """claims.aggregate over consecutive segments of vals (finite values only; nan for none); with full, also the
    finite count and the sd."""
    out = _seg_nb(np.asarray(vals, float), np.asarray(starts, _I8), np.asarray(lens, _I8), agg == "logmeanexp")
    return out[:3] if full else out[0]


def _code_seed(L):
    if "code_seed" in L.meta:
        return int(L.meta["code_seed"])
    h = hashlib.blake2b(digest_size=8)
    h.update(np.asarray(L.tday[:1], _F8).tobytes())
    h.update(np.asarray(L.truth[0, :16], _F8).tobytes())
    h.update(str(L.step).encode())
    return int.from_bytes(h.digest(), "little") % (2 ** 31)


def _first_use(L):
    """(first issue of a statement about the target per source, {(source, lead class): first issue of a non-watch
    statement about the target}): what records._record_sources and records.lead_classes test, once per claims."""
    cc = getattr(L, "_first_use", None)
    c, S = L.claims, L.sources
    if cc is not None and cc[0] is c and cc[1] == len(c):
        return cc[2], cc[3]
    par = getattr(L, "_parent", None)
    if par is not None:  # a window claim set: the world's first uses that fall by t_end
        f0, fl0 = _first_use(par[0])
        first = np.where(f0 <= par[1], f0, np.inf)
        first_lc = {k: v for k, v in fl0.items() if v <= par[1]}
        L._first_use = (c, len(c), first, first_lc)
        return first, first_lc
    st = (c.kind == LG.STATEMENT) & (c.qty == 0)
    first = np.full(len(S), np.inf)
    np.minimum.at(first, c.src[st], c.issued[st])
    nw = np.flatnonzero(st & ~c.watch)
    first_lc = {}
    if len(nw):
        lmin = int(c.lclass[nw].min())
        span = int(c.lclass[nw].max()) - lmin + 1
        key = c.src[nw] * span + (c.lclass[nw] - lmin)
        m = np.full(len(S) * span, np.inf)
        np.minimum.at(m, key, c.issued[nw])
        for kk in np.flatnonzero(np.isfinite(m)):
            first_lc[(int(kk // span), int(kk % span + lmin))] = float(m[kk])
    L._first_use = (c, len(c), first, first_lc)
    return first, first_lc


def _all_series(L, keys):
    """records._series(L, s, lc) for every (s, lc) in keys at once (one sort of the target outcomes), put in records'
    own cache so later calls return them; the same arrays, in the same order."""
    cc = RC._cache(L)
    need = [k for k in keys if ("ser", int(k[0]), int(k[1])) not in cc]
    if not need:
        return
    par = getattr(L, "_parent", None)
    if par is not None:  # a window claim set: its series are the world's, cut to the outcomes issued by t_end
        P_, t_end = par
        _all_series(P_, need)
        pc = RC._cache(P_)
        for s_, lc in need:
            x = pc[("ser", int(s_), int(lc))]
            m = x["iss"] <= t_end
            cc[("ser", int(s_), int(lc))] = {f: v[m] for f, v in x.items()}
        return
    c, S = L.claims, L.sources
    o = np.flatnonzero((c.kind == LG.OUTCOME) & (c.qty == 0))
    ref = c.ref[o]
    slot = c.a0[o].astype(_I8)
    ok_ = getattr(L, "_okey", None)  # drop_window's claim set: ties in the order of the reduced world's claim array
    tie = ok_[2][o] if ok_ is not None and ok_[0] is c and ok_[1] == len(c) else o
    order = np.lexsort((tie, c.issued[ref], slot, c.lclass[o], c.src[o]))
    o, ref, slot = o[order], ref[order], slot[order]
    src, lcl = c.src[o], c.lclass[o]
    err = np.where(S.numeric[src], c.loc[o] - c.loc[ref], c.err_level[o])
    y = L.truth[0]
    prev = np.where(slot >= 1, y[np.clip(slot - 1, 0, max(L.N - 1, 0))], np.nan) if L.N else np.zeros(len(slot))
    tru = c.loc[o]
    chg = tru - prev
    tu = RC.tie_units(L)
    unit = tu[np.clip(slot, 0, max(L.N - 1, 0))] if L.N else np.zeros(len(slot))
    gk = np.c_[src, lcl] if len(o) else np.zeros((0, 2), _I8)
    brk = np.r_[0, np.flatnonzero((np.diff(src) != 0) | (np.diff(lcl) != 0)) + 1, len(o)] if len(o) else np.r_[0, 0]
    groups = {(int(gk[a, 0]), int(gk[a, 1])): (a, b) for a, b in zip(brk[:-1], brk[1:]) if b > a}
    for s_, lc in need:
        a, b = groups.get((int(s_), int(lc)), (0, 0))
        cc[("ser", int(s_), int(lc))] = dict(slot=slot[a:b], iss=c.issued[o[a:b]], err=err[a:b], tru=tru[a:b],
                                             chg=chg[a:b], lo=c.lo[ref[a:b]], hi=c.hi[ref[a:b]], unit=unit[a:b])


def _at_question(L, q, have, li, lead_first):
    """derived.at_question(L, q) (tested equal) as arrays (src, a0, a1, loc, lead, lclass), with the pass's lead-class
    first uses and last-index computed once."""
    fixed = sorted(lc for lc, t_ in lead_first.items() if lc >= 1 and t_ <= q.issue)
    h = int(q.h)
    lcq = h if h in fixed else min(fixed, key=lambda v: (abs(v - h), v))
    y = L.truth[0]
    u = int(np.clip(math.floor(q.issue), 0, L.N))
    j = li[u]
    e = np.zeros(0, _I8)
    if j < 0:
        return e, e, e, np.zeros(0), np.zeros(0), e
    a0 = int(math.floor(q.a0))
    A0 = np.r_[np.arange(a0, a0 + q.rows), [a0] if q.rows > 1 else []].astype(_I8)
    A1 = np.r_[np.arange(a0 + 1, a0 + q.rows + 1), [a0 + q.rows] if q.rows > 1 else []].astype(_I8)
    out = []
    iss = float(q.issue)
    for nm in ("last", "drift"):
        if nm not in have:
            continue
        if nm == "drift" and not (j >= 1 and np.isfinite(y[j - 1])):
            continue
        v = y[j] if nm == "last" else 2 * y[j] - y[j - 1]
        out.append((np.full(len(A0), have[nm], _I8), A0, A1, np.full(len(A0), v), (A0 + 1) - iss,
                    np.full(len(A0), lcq, _I8)))
    if not out:
        return e, e, e, np.zeros(0), np.zeros(0), e
    return tuple(np.concatenate([o[i] for o in out]) for i in range(6))


def _lead_first(L):
    """{lead class: first issue} of the non-derived numeric target sources' forecasts, with 1 always (from row 0):
    derived.lead_set(L, t) is the classes with first issue <= t."""
    from eventpfn import derived as DV
    c = L.claims
    tg = DV._targets(L)
    m = np.flatnonzero((c.kind == LG.STATEMENT) & np.isin(c.src, tg) & (c.qty == 0) & (c.lclass >= 0))
    out = {1: -np.inf}
    for lc in np.unique(c.lclass[m]):
        k = int(lc)
        out[k] = min(out.get(k, np.inf), float(c.issued[m][c.lclass[m] == lc].min()))
    return out


def _lead_classes(L, t0):
    """Lead classes of the pass: those of numeric non-truth target forecasts issued by t0 (1 when none)."""
    c, S = L.claims, L.sources
    m = (c.kind == LG.STATEMENT) & S.numeric[c.src] & ~S.is_truth[c.src] & (c.qty == 0) & (c.lclass >= 0) & (
        c.issued <= t0)
    u = sorted({int(v) for v in np.unique(c.lclass[m])})
    return u or [1]


def lead_index(lcs, h):
    """Index in lcs of the lead class of a question at horizon h: h itself, else the nearest fixed class (the
    smaller on a tie), else the first class."""
    fixed = [v for v in lcs if v >= 1]
    if not fixed:
        return 0
    v = h if h in fixed else min(fixed, key=lambda x: (abs(x - h), x))
    return lcs.index(v)


# ================================================================================================ statements in force

def _in_force_counts(L, rs, re):
    """{stream: counts per row r in [rs, re)} of its statements about the target in force at r: issued before r + 1
    (floor(issued) <= r), covering r, not superseded in its thread by a statement made by row r (floor of the next
    issue <= r), not of an ending role; the rows text.force_spans applies effects to."""
    c = L.claims
    m = np.flatnonzero(_text_mask(L) & (c.qty == 0) & ~c.watch & (c.issued <= re))
    out = {}
    if not len(m) or re <= rs:
        return out
    iss = c.issued[m]
    sup = RC.superseded(L)[m]  # the next statement of the thread: the rule records' coverage of open claims uses
    live = ~np.isin(c.role[m], ENDING_ROLES)
    # an open-ended statement (a forecast alert that reached its issuer's horizon: a1 = the horizon and extra
    # "open") stays in force past a1 until its thread supersedes it
    a1 = c.a1[m].astype(float)
    op = RC.open_mask(c)[m]
    a1 = np.where(op, np.inf, a1)
    # spec 3.1's clock: a statement issued at time u is made during row floor(u) and governs rows from floor(u) on,
    # until floor of its thread's next issue (text.force_spans' rule); both are known by the row token's issue r + 1
    lo = np.maximum(np.maximum(c.a0[m], np.floor(iss)), rs)
    hi = np.minimum(np.minimum(a1, np.floor(sup)), re)
    ok = live & (hi > lo)
    for s in np.unique(c.src[m][ok]):
        k = ok & (c.src[m] == s)
        d = np.zeros(re - rs + 1)
        np.add.at(d, (lo[k] - rs).astype(_I8), 1)
        np.add.at(d, (hi[k] - rs).astype(_I8), -1)
        out[int(s)] = np.cumsum(d)[:-1]
    return out


# ================================================================================================ memory

def _issue_perm(L):
    """The stable permutation that sorts L's claims by issue time (None when they are in order), cached on L."""
    cached = getattr(L, "_by_issue_perm", None)
    c = L.claims
    if cached is not None and cached[0] is c and cached[1] == len(c):
        return cached[2]
    order = None if len(c) < 2 or (np.diff(c.issued) >= 0).all() else np.argsort(c.issued, kind="stable")
    L._by_issue_perm = (c, len(c), order)
    return order


def _issue_sorted(L, order):
    """L's issue times in issue order, cached on L (window ends are found in it without sorting the claims)."""
    cached = getattr(L, "_by_issue_iss", None)
    c = L.claims
    if cached is not None and cached[0] is c and cached[1] == len(c):
        return cached[2]
    iss = c.issued[order]
    L._by_issue_iss = (c, len(c), iss)
    return iss


def _issue_order(L):
    """(order, claims): L's claims in issue-time order (stable, refs remapped) and the permutation that sorts them
    (None when they are already in order), cached on L. The sorted copy is made only here (drop_window needs the
    permutation alone: _issue_perm)."""
    cached = getattr(L, "_by_issue", None)
    c = L.claims
    if cached is not None and cached[0] is c and cached[1] == len(c):
        return cached[3], cached[2]
    order = _issue_perm(L)
    if order is None:
        out = c
    else:
        pos = np.empty(len(c), _I8)
        pos[order] = np.arange(len(c))
        out = c.take(order)
        has = out.ref >= 0
        out.ref[has] = pos[out.ref[has]]
    L._by_issue = (c, len(c), out, order)
    return order, out


def _by_issue(L):
    """L's claims in issue-time order (stable, refs remapped), cached on L: every window is then a prefix, held as
    views. Ties keep their order, so every rule that breaks ties by array order reads the same claims."""
    return _issue_order(L)[1]


def window_claim_set(L, t_end):
    """The world as the pass ending at t_end can use it: the claims issued at or before t_end (outcomes included:
    they answer claims issued before them, so their refs stay inside) in issue-time order, and the rows before
    t_end. Everything a pass shows comes from it, so its cost does not grow with the world beyond the window. The
    claims are views of the world's claims sorted once by issue time (_by_issue)."""
    t_end = int(t_end)
    c = L.claims
    if L.N <= t_end and (not len(c) or c.issued.max() <= t_end):
        return L
    cached = getattr(L, "_by_issue", None)
    if cached is not None and cached[0] is c and cached[1] == len(c):  # the sorted copy exists: views of it
        cs = cached[2]
        n_c = int(np.searchsorted(cs.issued, t_end, "right"))
        sub = LG.Claims.__new__(LG.Claims)
        for name in LG.FIELDS:
            setattr(sub, name, getattr(cs, name)[:n_c])
        sub.extra = {k: v[:n_c] for k, v in cs.extra.items()}
    else:  # the same claims (that copy's first n_c, refs remapped) taken from the world, not sorting all of it
        order = _issue_perm(L)
        if order is None:
            n_c = int(np.searchsorted(c.issued, t_end, "right"))
            sub = LG.Claims.__new__(LG.Claims)
            for name in LG.FIELDS:
                setattr(sub, name, getattr(c, name)[:n_c])
            sub.extra = {k: v[:n_c] for k, v in c.extra.items()}
        else:
            iss = _issue_sorted(L, order)
            n_c = int(np.searchsorted(iss, t_end, "right"))
            sub = c.take(order[:n_c])
            has = sub.ref >= 0
            if has.any():
                pos = np.empty(len(c), _I8)
                pos[order] = np.arange(len(c))
                sub.ref[has] = pos[sub.ref[has]]
    n = max(0, min(L.N, t_end))
    out = LG.ClaimSet.__new__(LG.ClaimSet)  # a subset of a valid claim set: not validated again
    out.truth, out.claims, out.sources = L.truth[:, :n], sub, L.sources
    out.tday, out.step, out.meta = L.tday[:n], L.step, dict(L.meta)
    out._parent = (L, t_end)  # world-level caches (series, first uses) are reused, cut to t_end
    return out


def build(L, t_end, cfg):
    """The memory keys of the pass ending at t_end (claim set rows; the issue time of the window's last native row).
    cfg: tail, n_native, n_mid, n_far, n_statement (model config keys), clamp (None or a table). Built from
    window_claim_set(L, t_end); the returned dict carries it under "_lw" for questions, which removes it."""
    t_end = int(t_end)
    L = window_claim_set(L, t_end)
    tail = int(cfg["tail"])
    t0 = t_end - tail
    n_native = int(cfg["n_native"])
    N, S = L.N, L.sources
    c = L.claims
    fr = Frames(L, t0)
    L._frame_t0 = (t0, fr)
    clock = day_clock(L)
    ts = _truth_src(L)
    keys = _keys_shown(L)
    acc = _Acc()
    tok_t, tok_about, tok_tier, tok_tail = [], [], [], []  # in rows (about: rows, converted below)
    tok_asof = []

    def token(t, about, tier, asof=None):
        tok_t.append(float(t))
        tok_about.append(float(about))
        tok_tier.append(tier)
        tok_tail.append(t > t0)
        tok_asof.append(float(t if asof is None else asof))
        return len(tok_t) - 1

    # ---------------------------------------------------------------- native rows
    rs = max(0, t_end - n_native)
    re = min(t_end, N)
    rows = np.arange(rs, max(rs, re))
    R = len(rows)
    if R:
        tok_t.extend((rows + 1.0).tolist())
        tok_about.extend((rows + 0.5).tolist())
        tok_tier.extend([0] * R)
        tok_tail.extend((rows + 1 > t0).tolist())
        tok_asof.extend((rows + 1.0).tolist())
        row_tok = np.arange(R, dtype=_I8)
    else:
        row_tok = np.zeros(0, _I8)
    y = L.truth[0]
    if R:
        X = encode_values(y[rows], rows, rows + 1.0, fr, 0, ts[0], "truth", L, dtype=_F4)
        acc.add(X, row_tok, ts[0])
        for q in keys:
            v = L.truth[q, rows]
            f = np.isfinite(v)
            acc.add(encode_values(v[f], rows[f], rows[f] + 1.0, fr, q, ts[q], "truth", L, dtype=_F4), row_tok[f], ts[q])
        # outcomes arriving at the row (issued in (r, r + 1])
        o = np.flatnonzero((c.kind == LG.OUTCOME) & (c.issued > rs) & (c.issued <= re))
        if len(o):
            orow = np.ceil(c.issued[o]).astype(_I8) - 1
            X, sr = encode(L, c, orow + 1.0, fr, o, dtype=_F4)
            acc.add(X, row_tok[orow - rs], sr)
        # the other keys' bases: latest forecast of the row visible at r + 1, with its error
        kb = [s for s in range(len(S)) if S.numeric[s] and not S.is_truth[s] and S.qty[s] in keys]
        cand = _forecast_cands(L)
        cand = cand[(c.a1[cand] - c.a0[cand] == 1)]
        look = Lookup(L, cand[np.isin(c.src[cand], kb)]) if kb else None
        for s in kb:
            j = look(np.full(R, s), rows, rows + 1, rows + 1.0)
            k = j >= 0
            if k.any():
                jj = j[k]
                X, sr = encode(L, c, rows[k] + 1.0, fr, jj, dtype=_F4)
                q = int(S.qty[s])
                X[:, IDX["type_forecast"]] = 0
                X[:, IDX["type_outcome"]] = 1
                err_k = (L.truth[q, rows[k]] - c.loc[jj]) / fr.sc[q]
                ef = np.isfinite(err_k)
                X[:, _I_ERR] = np.where(ef, err_k, 0.0).astype(_F4)
                X[:, _I_HERR] = np.maximum(X[:, _I_HERR], ef.astype(_F4))
                acc.add(X, row_tok[k], sr)
        # derived non-numeric sources (peers): the lead-1 claim issued in (r, r + 1]
        dn = np.flatnonzero((c.kind == LG.STATEMENT) & S.derived[c.src] & ~S.numeric[c.src] & (c.lclass == 1)
                            & (c.issued > rs) & (c.issued <= re))
        if len(dn):
            drow = np.ceil(c.issued[dn]).astype(_I8) - 1
            X, sr = encode(L, c, drow + 1.0, fr, dn, dtype=_F4)
            if "peer_lz" in c.extra:
                lz = np.asarray(c.extra["peer_lz"][dn], float)
                lzn = np.asarray(c.extra.get("peer_lz_n", np.zeros((len(c), 3)))[dn], float)
                pn = np.asarray(c.extra.get("peer_n", np.zeros(len(c)))[dn], float)
                st = np.zeros((len(dn), LG.NSTATS))
                st[:, 0:3] = np.where(np.isfinite(lz), lz, 0)
                st[:, 3:6] = np.log1p(np.where(np.isfinite(lzn), lzn, 0))
                st[:, 6] = np.log1p(np.where(np.isfinite(pn), pn, 0))
                X[:, _STATS] = st.astype(_F4)
            acc.add(X, row_tok[drow - rs], sr)
        # statements in force, per stream
        for s, cnt in _in_force_counts(L, rs, re).items():
            k = cnt > 0
            if k.any():
                X = _rows(int(k.sum()), "count")
                _src_facts(X, L, np.full(int(k.sum()), s))
                _qty(X, fr, np.zeros(int(k.sum()), _I8))
                _times(X, rows[k] + 1.0, rows[k], rows[k] + 1, rows[k] + 1.0)
                X[:, IDX["count"]] = np.log1p(cnt[k])
                acc.add(X, row_tok[k], s)

    # ---------------------------------------------------------------- coarse history before the native window
    k_mid, k_far = ST.tiers(step_name(L))
    spans = []
    b = rs
    for tier, k, n_t in ((1, k_mid, int(cfg.get("n_mid", 0))), (2, k_far, int(cfg.get("n_far", 0)))):
        for _ in range(n_t):
            if b - k < 0:
                break
            spans.append((tier, b - k, b))
            b -= k
        else:
            continue
        break
    if spans:
        sp = np.array([(a, e) for _, a, e in spans], _I8)
        toks = np.array([token(e, (a + e) / 2.0, tier) for tier, a, e in spans], _I8)
        for q in [0] + keys:
            v = L.truth[q]
            agg = S.agg[q]
            vals, cnt, sd = _seg_agg(v, sp[:, 0], sp[:, 1] - sp[:, 0], agg, full=True)
            if q and not np.isfinite(vals).any():
                continue
            X = _rows(len(sp), "truth")
            _src_facts(X, L, np.full(len(sp), ts[q]))
            _qty(X, fr, np.full(len(sp), q))
            _times(X, sp[:, 1].astype(float), sp[:, 0], sp[:, 1], sp[:, 1].astype(float))
            _put(X, "loc", _framed(vals, fr, np.full(len(sp), q)), "has_loc")
            sd = np.where(cnt > 1, sd, np.nan)
            X[:, IDX["stat_log_count"]] = np.log1p(cnt)
            fl = RC.SD_FLOOR * fr.sc[q]  # a constant span (sd 0, or its round-off) reads log 1e-6 in any units
            _put(X, "stat_log_sd", np.where(cnt > 1, np.log(np.maximum(np.where(np.isfinite(sd), sd, 0.0), fl)
                                                            / fr.sc[q]), np.nan))
            keep = np.ones(len(sp), bool) if q == 0 else np.isfinite(vals)
            acc.add(X[keep], toks[keep], ts[q])

    # ---------------------------------------------------------------- phase profiles (rows before t0)
    _profiles(L, t0, fr, acc, token, ts)

    # ---------------------------------------------------------------- statements
    nst = int(cfg.get("n_statement", 256))
    ntail = min(tail, nst)
    npre = nst - ntail
    tm = np.flatnonzero(_text_mask(L) & (c.issued <= t_end))
    pre = tm[c.issued[tm] <= t0]
    pre = pre[np.lexsort((pre, c.issued[pre]))][-npre:] if npre > 0 else pre[:0]
    post = tm[c.issued[tm] > t0]
    post = post[np.lexsort((post, c.issued[post]))][:ntail]
    sts = np.r_[pre, post].astype(_I8)
    if len(sts):
        base_tok = len(tok_t)
        iss_s = c.issued[sts]
        ab_s = 0.5 * (c.a0[sts] + c.a1[sts])
        tok_t.extend(iss_s.tolist())
        tok_about.extend(ab_s.tolist())
        tok_tier.extend([4] * len(sts))
        tok_tail.extend((iss_s > t0).tolist())
        tok_asof.extend(iss_s.tolist())
        stoks = np.arange(base_tok, base_tok + len(sts), dtype=_I8)
        X, sr = encode(L, c, iss_s, fr, sts, dtype=_F4)
        acc.add(X, stoks, sr)

    # ---------------------------------------------------------------- assemble, in issue-time order
    tt = np.array(tok_t)
    tier = np.array(tok_tier, _I8)
    order = np.lexsort((np.arange(len(tt)), tier, tt))
    inv = np.empty(len(order), _I8)
    inv[order] = np.arange(len(order))
    claim, owner, src, _ = acc.out(cfg.get("clamp"), remap=inv)
    about = np.array(tok_about)
    asof = np.array(tok_asof)
    t_issue = clock(tt, tt)[order]
    t_about = np.where(tier == 3, clock(tt, tt), clock(about, asof))[order]
    # err: non-derived numeric target sources' one-row outcome errors by row and lead class
    lcs = _lead_classes(L, t0)
    err = np.full((R, len(S), len(lcs)), np.nan, _F4)
    if R:
        o = np.flatnonzero((c.kind == LG.OUTCOME) & (c.qty == 0) & (c.a1 - c.a0 == 1) & (c.issued > rs)
                           & (c.issued <= re))
        rf = c.ref[o]
        ok = S.numeric[c.src[o]] & ~S.derived[c.src[o]] & np.isin(c.lclass[o], lcs) & np.isfinite(c.loc[rf])
        o, rf = o[ok], rf[ok]
        r = np.ceil(c.issued[o]).astype(_I8) - 1 - rs
        li = np.searchsorted(lcs, c.lclass[o])
        key = (r * len(S) + c.src[o]) * len(lcs) + li
        k = np.lexsort((o, c.issued[rf], key))  # per cell, the latest-issued answered claim's outcome
        if len(k):
            k = k[np.r_[key[k][1:] != key[k][:-1], True]]
        o, rf, r, li = o[k], rf[k], r[k], li[k]
        err[r, c.src[o], li] = (c.loc[o] - c.loc[rf]) / fr.sc[0]
    out = {
        "t_end": float(clock(float(t_end), float(t0))),  # as known at t0: the same for every question's cut
        "t_issue": t_issue.astype(_F8), "t_about": t_about.astype(_F8), "tier": tier[order],
        "is_tail": np.array(tok_tail, bool)[order], "claim": claim, "owner": owner, "src": src,
        "n_src": int(len(S)), "code_seed": _code_seed(L), "err": err, "err_row": inv[row_tok] if R else
        np.zeros(0, _I8), "lclasses": np.array(lcs, _I8),
        "frame_med": fr.med.copy(), "frame_sc": fr.sc.copy(), "_lw": L,
    }
    codes = L.meta.get("codes")
    if isinstance(codes, dict) and all(nm in codes for nm in S.name):
        out["codes"] = np.array([codes[nm] for nm in S.name], _F4)
    return out


def _phase_groups(L, rows, as_of):
    """Profile group of rows: hour of day x day class (sub-daily), weekday (daily)."""
    td = _tday_at(L, rows, as_of)
    wd = np.floor(td + 1e-9).astype(_I8) % 7
    if step_class(L) == "daily":
        return wd, 7
    hour = np.floor((td - np.floor(td + 1e-9)) * 24 + 1e-6).astype(_I8) % 24
    return hour * 2 + (wd >= 5), 48


@_njit
def _qselect_nb(a, n, k):
    """In-place iterative quickselect for the k-th smallest of finite a[:n]; leaves a[:k] <= a[k]."""
    lo = 0
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] < a[lo]:
            a[lo], a[mid] = a[mid], a[lo]
        if a[hi] < a[lo]:
            a[lo], a[hi] = a[hi], a[lo]
        if a[hi] < a[mid]:
            a[mid], a[hi] = a[hi], a[mid]
        piv = a[mid]
        lt = lo
        i = lo
        gt = hi
        while i <= gt:
            v = a[i]
            if v < piv:
                a[lt], a[i] = v, a[lt]
                lt += 1
                i += 1
            elif v > piv:
                a[i], a[gt] = a[gt], v
                gt -= 1
            else:
                i += 1
        if k < lt:
            hi = lt - 1
        elif k > gt:
            lo = gt + 1
        else:
            return piv
    return a[k]


@_njit
def _median_inplace_nb(a, n):
    """Exact median of finite a[:n] in O(n) average with zero heap allocation (mutates a[:n])."""
    if n == 1:
        return a[0]
    if n == 2:
        return 0.5 * (a[0] + a[1])
    mid = n >> 1
    hi_v = _qselect_nb(a, n, mid)
    if n & 1:
        return hi_v
    lo_v = a[0]
    for i in range(1, mid):
        if a[i] > lo_v:
            lo_v = a[i]
    return 0.5 * (lo_v + hi_v)


@_njit
def _gstats_nb(g, v, G):
    n = np.zeros(G)
    s1 = np.zeros(G)
    last = np.full(G, np.nan)
    for i in range(len(v)):
        if v[i] == v[i]:
            n[g[i]] += 1
            s1[g[i]] += v[i]
            last[g[i]] = v[i]
    mean = np.full(G, np.nan)
    for k in range(G):
        if n[k] > 0:
            mean[k] = s1[k] / n[k]
    s2 = np.zeros(G)
    for i in range(len(v)):
        if v[i] == v[i]:
            d = v[i] - mean[g[i]]
            s2[g[i]] += d * d
    off = np.zeros(G + 1, np.int64)
    for k in range(G):
        off[k + 1] = off[k] + int(n[k])
    buf = np.empty(max(off[G], 1))
    pos = off[:G].copy()
    for i in range(len(v)):
        if v[i] == v[i]:
            buf[pos[g[i]]] = v[i]
            pos[g[i]] += 1
    med = np.full(G, np.nan)
    sd = np.zeros(G)
    for k in range(G):
        nk = int(n[k])
        if nk > 0:
            med[k] = _median_inplace_nb(buf[off[k]:off[k + 1]], nk)
            sd[k] = np.sqrt(s2[k] / n[k])
    return n, mean, med, sd, last


def _gstats(g, v, G):
    """Per group: count, mean, median, sd, last (the last finite value in array order: callers pass rows in
    ascending order) of finite v."""
    return _gstats_nb(np.asarray(g, _I8), np.asarray(v, float), int(G))


def _gmax_abs(g, v, G):
    """Per group: max |v| over finite v (0 for none)."""
    out = np.zeros(G)
    f = np.isfinite(v)
    np.maximum.at(out, np.asarray(g, _I8)[f], np.abs(np.asarray(v, float)[f]))
    return out


def _log_sd_framed(n, sd, vmax):
    """A profile's log sd of framed values: log max(sd, records.sd_floor(max |v|, 1)) with two values or more, else
    0. Framed values are in the frame's units, so the unit is 1; without the floor a group of equal values gave 0
    (sd 0) or log of its round-off (1e-16), whichever the units made."""
    fl = RC.SD_FLOOR * np.maximum(vmax, 1.0)
    return np.where(n >= 2, np.log(np.maximum(np.where(np.isfinite(sd), sd, 0.0), fl)), 0.0)


def _profiles(L, t0, fr, acc, token, ts):
    N = L.N
    hi = max(0, min(int(t0), N))
    rows = np.arange(hi)
    g, G = _phase_groups(L, rows, t0) if hi else (np.zeros(0, _I8), 48 if step_class(L) != "daily" else 7)
    # the phase's next occurrence after t0
    rpd = _rpd(L)
    span = 1 if step_class(L) == "daily" else max(1, rpd // 24)
    fut = np.arange(int(t0), int(t0) + 8 * max(rpd, 1) + 8)
    gf, _ = _phase_groups(L, fut, t0)
    nxt = np.full(G, np.nan)
    for j in range(len(fut) - 1, -1, -1):
        nxt[gf[j]] = fut[j]
    toks = np.array([token(t0, t0, 3) for _ in range(G)], _I8)
    # the target's values at the phase
    y = L.truth[0, :hi]
    v = (y - fr.med[0]) / fr.sc[0]
    n, mean, med, sd, last = _gstats(g, v, G)
    ch = np.r_[np.nan, np.diff(v)] if hi else np.zeros(0)
    nc, mc, _, _, _ = _gstats(g, ch, G)
    tot = np.bincount(g, minlength=G).astype(float)
    X = _rows(G, "profile")
    _src_facts(X, L, np.full(G, ts[0]))
    _qty(X, fr, np.zeros(G, _I8))
    _times(X, np.full(G, float(t0)), np.where(np.isfinite(nxt), nxt, t0), np.where(np.isfinite(nxt), nxt + span,
                                                                                   t0 + span), float(t0))
    st = np.zeros((G, LG.NSTATS))
    st[:, 0] = np.log1p(n)
    st[:, 1], st[:, 2] = mean, med
    st[:, 3] = _log_sd_framed(n, sd, _gmax_abs(g, v, G))
    st[:, 4] = last
    st[:, 6] = mc
    st[:, 7] = n / np.maximum(tot, 1)
    X[:, _STATS] = np.where(np.isfinite(st), st, 0.0)
    acc.add(X, toks, ts[0])
    _profiles_sources(L, fr, acc, toks, t0, nxt, span, tot, g, G, hi)


@_njit
def _profile_series_nb(sl, iss, err, lo, hi_b, ins, ra, g, G, t0, hi_row, sc0):
    """Single-pass per-group profile statistics for one (source, lead_class) series with precomputed (inside, ratio)."""
    m_all = len(sl)
    # Pass 1: filter visible finite outcomes, deduplicate consecutive equal slots (keeping last)
    jbuf = np.empty(m_all, np.int64)
    nj = 0
    for i in range(m_all):
        s = sl[i]
        if iss[i] <= t0 and 0 <= s < hi_row and math.isfinite(err[i]):
            if nj > 0 and sl[jbuf[nj - 1]] == s:
                jbuf[nj - 1] = i
            else:
                jbuf[nj] = i
                nj += 1
    n = np.zeros(G, np.float64)
    mean = np.full(G, np.nan)
    med = np.full(G, np.nan)
    sd = np.full(G, np.nan)
    last = np.full(G, np.nan)
    emax = np.zeros(G, np.float64)
    nb = np.zeros(G, np.float64)
    cov = np.zeros(G, np.float64)
    rmed = np.full(G, np.nan)
    if nj == 0:
        return False, n, mean, med, sd, last, emax, nb, cov, rmed
    cnt_e = np.zeros(G, np.int64)
    cnt_r = np.zeros(G, np.int64)
    s_e = np.zeros(G, np.float64)
    cov_s = np.zeros(G, np.float64)
    for t in range(nj):
        idx = jbuf[t]
        k = g[sl[idx]]
        e = err[idx] / sc0
        if e == e:
            cnt_e[k] += 1
            s_e[k] += e
            last[k] = e
            ae = abs(e)
            if ae > emax[k]:
                emax[k] = ae
        lv = lo[idx]
        hv = hi_b[idx]
        if lv == lv and hv == hv and hv >= lv:
            nb[k] += 1.0
            cov_s[k] += ins[idx]
        rv = ra[idx]
        if math.isfinite(rv):
            cnt_r[k] += 1
    off_e = np.zeros(G + 1, np.int64)
    off_r = np.zeros(G + 1, np.int64)
    for k in range(G):
        off_e[k + 1] = off_e[k] + cnt_e[k]
        off_r[k + 1] = off_r[k] + cnt_r[k]
    ebuf = np.empty(max(off_e[G], 1), np.float64)
    rbuf = np.empty(max(off_r[G], 1), np.float64)
    pe = off_e[:G].copy()
    pr = off_r[:G].copy()
    for t in range(nj):
        idx = jbuf[t]
        k = g[sl[idx]]
        e = err[idx] / sc0
        if e == e:
            ebuf[pe[k]] = e
            pe[k] += 1
        rv = ra[idx]
        if math.isfinite(rv):
            rbuf[pr[k]] = rv
            pr[k] += 1
    for k in range(G):
        ce = cnt_e[k]
        if ce > 0:
            n[k] = float(ce)
            mk = s_e[k] / ce
            mean[k] = mk
            a = off_e[k]
            s2 = 0.0
            for p in range(a, a + ce):
                d = ebuf[p] - mk
                s2 += d * d
            sd[k] = math.sqrt(s2 / ce)
            med[k] = _median_inplace_nb(ebuf[a:a + ce], ce)
        if nb[k] > 0.0:
            cov[k] = cov_s[k] / nb[k]
        cr = cnt_r[k]
        if cr > 0:
            ar = off_r[k]
            rmed[k] = _median_inplace_nb(rbuf[ar:ar + cr], cr)
    return True, n, mean, med, sd, last, emax, nb, cov, rmed


_I_TPROF = IDX["type_profile"]
_SD_FLOOR_F = float(RC.SD_FLOOR)


@_njit
def _profiles_pack_nb(n, mean, med, sd, last, emax, nb, cov, rmed, toks, nxt_t0, nxt_end, tot_den,
                      t0, vol0, s_truth, s_dense, s_num, s_der, lc):
    """Pack active profile groups directly into float32 claim rows (eliminates ~50k np.full calls in _profiles)."""
    G = len(n)
    nk = 0
    for k in range(G):
        if n[k] > 0.0:
            nk += 1
    out = np.zeros((nk, C_FIELDS), np.float32)
    out_tok = np.empty(nk, np.int64)
    if nk == 0:
        return out, out_tok
    has_ld = lc >= 1
    ld_v = _slog1(float(lc)) if has_ld else 0.0
    is_blk = lc == _K_BLK
    r = 0
    for k in range(G):
        nv = n[k]
        if nv <= 0.0:
            continue
        out_tok[r] = toks[k]
        out[r, _I_TPROF] = 1.0
        if s_truth:
            out[r, _I_STRUTH] = 1.0
        if s_dense:
            out[r, _I_SDENSE] = 1.0
        if s_num:
            out[r, _I_SNUM] = 1.0
        if s_der:
            out[r, _I_SDER] = 1.0
        out[r, _I_VOL] = vol0
        ta = _slog1(nxt_t0[k] - t0)
        if math.isfinite(ta):
            out[r, _I_TA0] = ta
        tl = math.log1p(nxt_end[k] - nxt_t0[k] if nxt_end[k] > nxt_t0[k] else 0.0)
        if math.isfinite(tl):
            out[r, _I_TLEN] = tl
        if has_ld:
            out[r, _I_LEAD] = ld_v
        if is_blk:
            out[r, _I_BLK] = 1.0
        s0 = math.log1p(nv)
        if math.isfinite(s0):
            out[r, _I_STAT0] = s0
        s1 = mean[k]
        if math.isfinite(s1):
            out[r, _I_STAT0 + 1] = s1
        s2 = med[k]
        if math.isfinite(s2):
            out[r, _I_STAT0 + 2] = s2
        if nv >= 2.0:
            em = emax[k]
            fl = _SD_FLOOR_F * (em if em > 1.0 else 1.0)
            sdv = sd[k]
            if not math.isfinite(sdv):
                sdv = 0.0
            s3 = math.log(sdv if sdv > fl else fl)
            if math.isfinite(s3):
                out[r, _I_STAT0 + 3] = s3
        s4 = last[k]
        if math.isfinite(s4):
            out[r, _I_STAT0 + 4] = s4
        s7 = nv / tot_den[k]
        if math.isfinite(s7):
            out[r, _I_STAT0 + 7] = s7
        if nb[k] > 0.0:
            s8 = cov[k]
            if math.isfinite(s8):
                out[r, _I_STAT0 + 8] = s8
            s9 = rmed[k]
            if math.isfinite(s9):
                out[r, _I_STAT0 + 9] = s9
            out[r, _I_STAT0 + 10] = 1.0
        r += 1
    return out, out_tok


def _profiles_fill(L, fr, acc, toks, t0, nxt_t0, nxt_end, tot_den, G, s, lc, n, mean, med, sd, last, emax, nb, cov, rmed):
    if _HAVE_NUMBA:
        S = L.sources
        X, tk = _profiles_pack_nb(n, mean, med, sd, last, emax, nb, cov, rmed, toks, nxt_t0, nxt_end, tot_den,
                                  float(t0), float(fr.vol[0]), bool(S.is_truth[s]), bool(S.dense[s]),
                                  bool(S.numeric[s]), bool(S.derived[s]), int(lc))
        if len(X):
            acc.add(X, tk, s)
        return
    keep = n > 0
    nk = int(keep.sum())
    if not nk:
        return
    idx = np.flatnonzero(keep)
    X = _rows(nk, "profile")
    _src_facts(X, L, np.full(nk, s, _I8))
    _qty(X, fr, np.zeros(nk, _I8))
    _times(X, np.full(nk, float(t0)), nxt_t0[idx], nxt_end[idx], float(t0))
    _lead(X, np.full(nk, float(lc) if lc >= 1 else np.nan), np.full(nk, lc, _I8))
    nk_v = n[idx]
    nb_k = nb[idx]
    st = np.zeros((nk, LG.NSTATS))
    st[:, 0] = np.log1p(nk_v)
    st[:, 1], st[:, 2] = mean[idx], med[idx]
    st[:, 3] = _log_sd_framed(nk_v, sd[idx], emax[idx])
    st[:, 4] = last[idx]
    st[:, 7] = nk_v / tot_den[idx]
    st[:, 8] = np.where(nb_k > 0, cov[idx], 0.0)
    st[:, 9] = np.where(nb_k > 0, rmed[idx], 0.0)
    st[:, 10] = nb_k > 0
    X[:, _STATS] = np.where(np.isfinite(st), st, 0.0)
    acc.add(X, toks[idx], s)


def _profiles_sources(L, fr, acc, toks, t0, nxt, span, tot, g, G, hi):
    # each numeric source's errors at the phase, per lead class, outcomes issued by t0
    S = L.sources
    if not hi:
        return
    first, first_lc = _first_use(L)
    _all_series(L, list(first_lc))
    cc = RC._cache(L)
    nxt_t0 = np.where(np.isfinite(nxt), nxt, t0)
    nxt_end = np.where(np.isfinite(nxt), nxt + span, t0 + span)
    tot_den = np.maximum(tot, 1)
    g_c = np.ascontiguousarray(g, _I8)
    sc0 = float(fr.sc[0])
    by_s = {}
    for (s2, lc), t_ in first_lc.items():
        if t_ <= t0:
            by_s.setdefault(s2, []).append(int(lc))
    for s in range(len(S)):  # records._record_sources and records.lead_classes as of t0
        if not first[s] <= t0 or S.is_truth[s] or not S.numeric[s] or S.qty[s] != 0:
            continue
        lcs_s = by_s.get(s)
        if not lcs_s:
            continue
        lcs_s.sort()
        for lc in lcs_s:
            ser = RC._series(L, s, lc)
            sx = cc.get(("serx", s, lc))
            if _HAVE_NUMBA and sx is not None:
                ok, n, mean, med, sd, last, emax, nb, cov, rmed = _profile_series_nb(
                    ser["slot"], ser["iss"], ser["err"], ser["lo"], ser["hi"], sx[0], sx[1],
                    g_c, G, float(t0), int(hi), sc0)
                if ok:
                    _profiles_fill(L, fr, acc, toks, t0, nxt_t0, nxt_end, tot_den, G, s, lc,
                                   n, mean, med, sd, last, emax, nb, cov, rmed)
                continue
            sl = ser["slot"]
            vis = (ser["iss"] <= t0) & (sl >= 0) & (sl < hi) & np.isfinite(ser["err"])
            j = np.flatnonzero(vis)
            if len(j) < 1:
                continue
            sj = sl[j]
            j = j[np.r_[sj[1:] != sj[:-1], True]]
            e = ser["err"][j] / sc0
            gg = g[sl[j]]
            n, mean, med, sd, last = _gstats(gg, e, G)
            lo, hh, tru = ser["lo"][j], ser["hi"][j], ser["tru"][j]
            fb = np.isfinite(lo) & np.isfinite(hh) & (hh >= lo)
            nb = np.bincount(gg[fb], minlength=G).astype(float)
            if sx is not None:
                cov = np.bincount(gg[fb], sx[0][j][fb], G) / np.maximum(nb, 1)
                ratio = sx[1][j]
            else:
                un = ser["unit"][j]
                cov = np.bincount(gg[fb], _band_inside(tru, lo, hh, un)[fb], G) / np.maximum(nb, 1)
                hw = 0.5 * (hh - lo)
                ok = fb & RC.band_width_ok(lo, hh, un)
                ratio = np.full(len(j), np.nan)
                ratio[ok] = np.abs(ser["err"][j][ok]) / hw[ok]
            _, _, rmed, _, _ = _gstats(gg, ratio, G)
            _profiles_fill(L, fr, acc, toks, t0, nxt_t0, nxt_end, tot_den, G, s, lc,
                           n, mean, med, sd, last, _gmax_abs(gg, e, G), nb, cov, rmed)


# ================================================================================================ records, batched

@_njit
def _wmed_sorted(vs, ws, n):
    """_wmed_nb's weighted rule on values already in its order (stable by value) with their weights: the same
    operations after its sort."""
    cw = np.cumsum(ws[:n])
    half = 0.5 * cw[n - 1]
    i = np.searchsorted(cw, half)
    if i < n - 1:
        a = cw[i]
        if abs(a - half) <= 1e-12 * max(abs(a), abs(half)):
            return 0.5 * (vs[i] + vs[i + 1])
    return vs[min(i, n - 1)]


@_njit
def _wmed_scan(v, w, n, J, k, gord, g0, g1, val, slot, wd, vs, ws):
    """_wmed_nb(v, w, n) for a direct cell of series k without sorting it: the series' outcomes in (value, row)
    order (gord[g0:g1]) that are the row's visible outcome (J) on a row of the cell (wd > 0: the cell's weights by row)
    are the cell's values in _wmed_nb's stable order (ties by row, the cell's order), so _wmed_sorted gives the same
    number. Equal weights: in-place O(n) median of the cell's values, as _wmed_nb."""
    eq = True
    for i in range(1, n):
        if w[i] != w[0]:
            eq = False
            break
    if eq:
        return _median_inplace_nb(v, n)
    R = J.shape[1]
    m = 0
    for g in range(g0, g1):
        j = gord[g]
        r = slot[j]
        if r < R and wd[r] > 0 and J[k, r] == j:
            vs[m] = val[j]
            ws[m] = wd[r]
            m += 1
    return _wmed_sorted(vs, ws, m)


@_njit
def _wmed_nb(v, w, n):
    """records._wmedian of v[:n] with weights w[:n]: in-place O(n) median when the weights are equal, else the weighted
    rule (stable sort by value, the first cumulative weight >= half, the mean of two values on an exact half)."""
    eq = True
    for i in range(1, n):
        if w[i] != w[0]:
            eq = False
            break
    if eq:
        return _median_inplace_nb(v, n)
    o = np.argsort(v[:n], kind="mergesort")
    vs = v[:n][o]
    cw = np.cumsum(w[:n][o])
    half = 0.5 * cw[n - 1]
    i = np.searchsorted(cw, half)
    if i < n - 1:
        a = cw[i]
        if abs(a - half) <= 1e-12 * max(abs(a), abs(half)):
            return 0.5 * (vs[i] + vs[i + 1])
    return vs[min(i, n - 1)]


@_njit
def _kth2(A, a0, na, Bv, nb, k):
    """The k-th smallest (0-based) of the union of sorted A[a0:a0 + na] and sorted Bv[:nb]."""
    lo = max(0, k + 1 - na)
    hi = min(k + 1, nb)
    for i in range(lo, hi + 1):
        j = k + 1 - i
        if i > 0 and j < na and Bv[i - 1] > A[a0 + j]:
            continue
        if j > 0 and i < nb and A[a0 + j - 1] > Bv[i]:
            continue
        x = -np.inf
        if j > 0:
            x = A[a0 + j - 1]
        if i > 0 and Bv[i - 1] > x:
            x = Bv[i - 1]
        return x
    return np.nan


@_njit
def _prefix_nb(J, err, tru, chg, lo, hi, ratio, combo_k, combo_set, set_off, set_rows, S, e_off, e_buf, r_off, r_buf):
    """Statistics of each (series, row set) combo over its rows (weights 1): counts, sums and Chan moments, the lag-1
    pair moments, the band counts (the sorted errors and band ratios are in e_buf and r_buf, from the caller)."""
    nbuf = 1
    for i in range(len(set_off) - 1):
        nbuf = max(nbuf, set_off[i + 1] - set_off[i])
    er = np.empty(nbuf)
    for c in range(len(combo_k)):
        k = combo_k[c]
        a = set_off[combo_set[c]]
        nr = set_off[combo_set[c] + 1] - a
        o = S[c]
        n = 0
        s1 = 0.0
        emax = 0.0
        for i in range(nr):
            j = J[k, set_rows[a + i]]
            if j >= 0:
                er[i] = err[j]
                s1 += err[j]
                emax = max(emax, abs(err[j]))
                n += 1
            else:
                er[i] = np.nan
        o[0] = n
        o[1] = s1
        o[7] = nr
        o[15] = nr
        o[14] = er[nr - 1] if nr > 0 else np.nan
        o[22] = er[0] if nr > 0 else np.nan
        if n > 0:
            mean = s1 / n
            m2 = 0.0
            for i in range(nr):
                if er[i] == er[i]:
                    d = er[i] - mean
                    m2 += d * d
            o[2] = mean
            o[3] = m2
            o[4] = emax
            for i in range(nr - 1, -1, -1):
                if er[i] == er[i]:
                    o[5] = 1.0
                    o[6] = er[i]
                    break
        npr = 0
        sa = 0.0
        sb = 0.0
        for i in range(nr - 1):
            if er[i] == er[i] and er[i + 1] == er[i + 1]:
                npr += 1
                sa += er[i]
                sb += er[i + 1]
        o[8] = npr
        if npr > 0:
            am = sa / npr
            bm = sb / npr
            cab = 0.0
            maa = 0.0
            mbb = 0.0
            for i in range(nr - 1):
                if er[i] == er[i] and er[i + 1] == er[i + 1]:
                    da = er[i] - am
                    db = er[i + 1] - bm
                    cab += da * db
                    maa += da * da
                    mbb += db * db
            o[9], o[10], o[11], o[12], o[13] = am, bm, cab, maa, mbb
        cw_ = 0.0
        cs = 0.0
        nb = 0
        bin_ = 0.0
        npos = 0
        for i in range(nr):
            j = J[k, set_rows[a + i]]
            if j < 0:
                continue
            if chg[j] == chg[j]:
                cw_ += 1.0
                cs += chg[j]
            if lo[j] == lo[j] and hi[j] == hi[j] and hi[j] >= lo[j]:
                nb += 1
                bin_ += tru[j]
                if ratio[j] == ratio[j]:  # a band with width (records.band_width_ok)
                    npos += 1
        o[16], o[17], o[18], o[19], o[20], o[21] = cw_, cs, nb, nb, bin_, npos


_SD_FLOOR, _SD_FLOOR_ABS = RC.SD_FLOOR, RC.SD_FLOOR_ABS  # numba reads module globals as constants


@_njit
def _sd_floor_nb(emax, unit):
    """records.sd_floor."""
    f = _SD_FLOOR * max(emax, unit)
    return f if f > 0 else _SD_FLOOR_ABS


@_njit
def _cell_direct(J, k, err, tru, chg, lo, hi, ratio, rows, w, a, nr, o, ev, wv, er, bv, bw, unit, scan, ge, ge0, ge1,
                 gr, gr0, gr1, slot, wd, vs, ws):
    """records._stats over the rows rows[a:a + nr] with weights w (all > 0), into o (two passes and the medians);
    unit: records.unit_scale at the question's issue. scan: the weighted medians read the series' sorted orders (ge:
    errors, gr: band ratios; _wmed_scan with wd, the cell's weights by row) instead of sorting the cell."""
    n = 0
    sw = 0.0
    wall = 0.0
    s1 = 0.0
    emax = 0.0
    npr = 0
    sa = 0.0
    sb = 0.0
    cw_ = 0.0
    cs = 0.0
    nb = 0
    bsw = 0.0
    bin_ = 0.0
    npos = 0
    prev = np.nan
    for i in range(nr):
        w_ = w[a + i]
        wall += w_
        j = J[k, rows[a + i]]
        if j >= 0:
            x = err[j]
            ev[n] = x
            wv[n] = w_
            sw += w_
            s1 += w_ * x
            emax = max(emax, abs(x))
            n += 1
            er[i] = x
            if prev == prev:
                npr += 1
                sa += prev
                sb += x
            prev = x
            if chg[j] == chg[j]:
                cw_ += w_
                cs += w_ * chg[j]
            if lo[j] == lo[j] and hi[j] == hi[j] and hi[j] >= lo[j]:
                nb += 1
                bsw += w_
                bin_ += w_ * tru[j]
                if ratio[j] == ratio[j]:  # a band with width (records.band_width_ok)
                    bv[npos] = ratio[j]
                    bw[npos] = w_
                    npos += 1
        else:
            er[i] = np.nan
            prev = np.nan
    if n < 2 or not sw > 1e-12:
        return
    mean = s1 / sw
    s2 = 0.0
    for i in range(n):
        d = ev[i] - mean
        s2 += wv[i] * d * d
    fl = _sd_floor_nb(emax, unit)
    if npr >= 8:
        am = sa / npr
        bm = sb / npr
        sab = 0.0
        saa = 0.0
        sbb = 0.0
        for i in range(nr - 1):
            if er[i] == er[i] and er[i + 1] == er[i + 1]:
                da = er[i] - am
                db = er[i + 1] - bm
                sab += da * db
                saa += da * da
                sbb += db * db
        den = np.sqrt(saa * sbb)
        lim = npr * fl * fl
        o[5] = min(max(sab / den, -0.99), 0.99) if den > 0 and saa > lim and sbb > lim else 0.0
    sd = np.sqrt(max(s2 / sw, 0.0))
    o[0] = np.log1p(sw)
    o[1] = mean
    o[4] = ev[n - 1]
    o[3] = np.log(max(sd, fl))
    o[6] = cs / cw_ if cw_ > 0 else 0.0
    o[7] = sw / wall
    if nb > 0:
        o[8] = bin_ / bsw
        if npos > 0:
            if scan:
                o[9] = _wmed_scan(bv, bw, npos, J, k, gr, gr0, gr1, ratio, slot, wd, vs, ws)
            else:
                o[9] = _wmed_nb(bv, bw, npos)
        o[10] = 1.0
    if scan:
        o[2] = _wmed_scan(ev, wv, n, J, k, ge, ge0, ge1, err, slot, wd, vs, ws)
    else:
        o[2] = _wmed_nb(ev, wv, n)


@_njit
def _pair(er, i, nh, nr, core, first, last):
    """The i-th adjacent pair (i = 1 .. nr + 1) of the sequence head er[:nh], core (first, last), tail er[nh:nr],
    skipping the core's own pairs: (nan, nan) when the slot is not a pair."""
    if i < nh:  # head internal
        return er[i - 1], er[i]
    if i == nh:  # head -> core, or head -> tail without a core
        if nh == 0:
            return np.nan, np.nan
        if core:
            return er[nh - 1], first
        return (er[nh - 1], er[nh]) if nh < nr else (np.nan, np.nan)
    if i == nh + 1:  # core -> tail
        if core and nh < nr:
            return last, er[nh]
        return np.nan, np.nan
    j = i - 1  # tail internal: (er[j - 1], er[j]) for j = nh + 1 .. nr - 1
    if j < nr:
        return er[j - 1], er[j]
    return np.nan, np.nan


@_njit
def _cell_merged(J, k, err, tru, chg, lo, hi, ratio, rows, a, nr, nh, o, ps, e_buf, e0, r_buf, r0, ev, er, bv,
                 unit):
    """records._stats over head rows rows[a:a + nh], then a shared core (its statistics ps, sorted errors
    e_buf[e0:], sorted ratios r_buf[r0:]), then tail rows rows[a + nh:a + nr] (weights 1), into o: fast path when
    nr == 0, single-pass tail scan otherwise."""
    if nr == 0:
        n_p = int(ps[0])
        if n_p < 2:
            return
        sw = float(n_p)
        sd = math.sqrt(max(ps[3] / sw, 0.0))
        fl = _sd_floor_nb(ps[4], unit)
        o[0] = math.log1p(sw)
        o[1] = ps[2]
        o[2] = 0.5 * (e_buf[e0 + ((n_p - 1) >> 1)] + e_buf[e0 + (n_p >> 1)])
        o[3] = math.log(sd if sd > fl else fl)
        if ps[5] > 0.0:
            o[4] = ps[6]
        n1 = int(ps[8])
        if n1 >= 8:
            maa = ps[12]
            mbb = ps[13]
            den = math.sqrt(maa * mbb)
            lim = n1 * fl * fl
            o[5] = min(max(ps[11] / den, -0.99), 0.99) if den > 0.0 and maa > lim and mbb > lim else 0.0
        o[6] = ps[17] / ps[16] if ps[16] > 0.0 else 0.0
        o[7] = sw / ps[7]
        nb = int(ps[18])
        if nb > 0:
            o[8] = ps[20] / nb
            npp = int(ps[21])
            if npp > 0:
                o[9] = 0.5 * (r_buf[r0 + ((npp - 1) >> 1)] + r_buf[r0 + (npp >> 1)])
            o[10] = 1.0
        return
    n_t = 0
    s1 = 0.0
    emax = ps[4]
    cw_ = ps[16]
    cs = ps[17]
    nb = int(ps[18])
    bin_ = ps[20]
    npos = 0
    for i in range(nr):
        j = J[k, rows[a + i]]
        if j >= 0:
            x = err[j]
            ev[n_t] = x
            er[i] = x
            s1 += x
            ax = abs(x)
            if ax > emax:
                emax = ax
            n_t += 1
            if chg[j] == chg[j]:
                cw_ += 1.0
                cs += chg[j]
            if lo[j] == lo[j] and hi[j] == hi[j] and hi[j] >= lo[j]:
                nb += 1
                bin_ += tru[j]
                if ratio[j] == ratio[j]:
                    bv[npos] = ratio[j]
                    npos += 1
        else:
            er[i] = np.nan
    n_p = int(ps[0])
    n = n_p + n_t
    if n < 2:
        return
    sw = float(n)
    if n_t > 0:
        mt = s1 / n_t
        m2t = 0.0
        for i in range(n_t):
            d = ev[i] - mt
            m2t += d * d
    else:
        mt = 0.0
        m2t = 0.0
    if n_p > 0 and n_t > 0:
        delta = mt - ps[2]
        mean = (ps[1] + s1) / n
        m2 = ps[3] + m2t + delta * delta * n_p * n_t / n
    elif n_p > 0:
        mean = ps[2]
        m2 = ps[3]
    else:
        mean = mt
        m2 = m2t
    sd = np.sqrt(max(m2 / sw, 0.0))
    o[0] = np.log1p(sw)
    o[1] = mean
    k1 = (n - 1) >> 1
    k2 = n >> 1
    if n_t == 0:
        o[2] = 0.5 * (e_buf[e0 + k1] + e_buf[e0 + k2])
    elif n_p == 0:
        o[2] = _median_inplace_nb(ev, n_t)
    else:
        if n_t > 1:
            ev[:n_t].sort()
        o[2] = 0.5 * (_kth2(e_buf, e0, n_p, ev, n_t, k1) + _kth2(e_buf, e0, n_p, ev, n_t, k2))
    fl = _sd_floor_nb(emax, unit)
    o[3] = np.log(max(sd, fl))
    found = False  # the last valid row: the tail's, else the core's, else the head's
    for i in range(nr - 1, nh - 1, -1):
        if er[i] == er[i]:
            o[4] = er[i]
            found = True
            break
    if not found and ps[5] > 0:
        o[4] = ps[6]
        found = True
    if not found:
        for i in range(nh - 1, -1, -1):
            if er[i] == er[i]:
                o[4] = er[i]
                break
    # lag-1 pairs in row order: head, core (its own pairs in ps), tail, and the joins between them
    core = ps[15] > 0
    npr = 0
    sa = 0.0
    sb = 0.0
    if nr > 0:
        for i in range(1, nr + 2):
            x, y = _pair(er, i, nh, nr, core, ps[22], ps[14])
            if x == x and y == y:
                npr += 1
                sa += x
                sb += y
    n1 = int(ps[8])
    ntot = n1 + npr
    if ntot >= 8:
        if npr > 0:
            am = sa / npr
            bm = sb / npr
            cab = 0.0
            maa = 0.0
            mbb = 0.0
            for i in range(1, nr + 2):
                x, y = _pair(er, i, nh, nr, core, ps[22], ps[14])
                if x == x and y == y:
                    da = x - am
                    db = y - bm
                    cab += da * db
                    maa += da * da
                    mbb += db * db
        else:
            am = bm = cab = maa = mbb = 0.0
        if n1 > 0 and npr > 0:
            dA = am - ps[9]
            dB = bm - ps[10]
            f = n1 * npr / ntot
            cab = ps[11] + cab + dA * dB * f
            maa = ps[12] + maa + dA * dA * f
            mbb = ps[13] + mbb + dB * dB * f
        elif n1 > 0:
            cab, maa, mbb = ps[11], ps[12], ps[13]
        den = np.sqrt(maa * mbb)
        lim = ntot * fl * fl
        o[5] = min(max(cab / den, -0.99), 0.99) if den > 0 and maa > lim and mbb > lim else 0.0
    o[6] = cs / cw_ if cw_ > 0 else 0.0
    o[7] = sw / (ps[7] + nr)
    if nb > 0:
        o[8] = bin_ / nb
        npp = int(ps[21])
        m = npos + npp
        if m > 0:
            if npos == 0:
                o[9] = 0.5 * (r_buf[r0 + ((m - 1) >> 1)] + r_buf[r0 + (m >> 1)])
            elif npp == 0:
                o[9] = _median_inplace_nb(bv, npos)
            else:
                if npos > 1:
                    bv[:npos].sort()
                o[9] = 0.5 * (_kth2(r_buf, r0, npp, bv, npos, (m - 1) >> 1) + _kth2(r_buf, r0, npp, bv, npos, m >> 1))
        o[10] = 1.0


@_njit
def _build_combos_nb(qk_off, qk, q_set_a, P, K, nsets):
    """Build unique (series k, set id st) combo table in C speed (replaces triple Python loop in Records.batch)."""
    combo_of = np.full((K, max(nsets, 1)), -1, np.int64)
    if nsets <= 0:
        return combo_of, np.empty(0, np.int64), np.empty(0, np.int64)
    cap = K * nsets
    ck = np.empty(cap, np.int64)
    cs = np.empty(cap, np.int64)
    m = 0
    nq = len(qk_off) - 1
    for qi in range(nq):
        base = qi * P
        for kk in range(qk_off[qi], qk_off[qi + 1]):
            k = qk[kk]
            for p in range(P):
                st = q_set_a[base + p]
                if st >= 0 and combo_of[k, st] < 0:
                    combo_of[k, st] = m
                    ck[m] = k
                    cs[m] = st
                    m += 1
    return combo_of, ck[:m], cs[:m]


@_njit
def _b_before_nb(B, TB, nb, val):
    """Number of elements in stably-sorted (B[:nb], TB[:nb] in {0,2}) that strictly precede (val, tag=1)."""
    lo = 0
    hi = nb
    while lo < hi:
        mid = (lo + hi) >> 1
        bv = B[mid]
        if bv < val or (bv == val and TB[mid] == 0):
            lo = mid + 1
        else:
            hi = mid
    return lo


@_njit
def _wmed_sorted_cw_nb(vs, ws, cw, n, all_eq):
    """Weighted median of pre-sorted vs[:n] with weights ws[:n] and cumulative weights cw[:n]."""
    if n <= 0:
        return 0.0
    if all_eq:
        if n & 1:
            return vs[n >> 1]
        return 0.5 * (vs[(n >> 1) - 1] + vs[n >> 1])
    half = 0.5 * cw[n - 1]
    lo = 0
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cw[mid] >= half:
            hi = mid
        else:
            lo = mid + 1
    i = lo
    if i < n - 1:
        a = cw[i]
        if abs(a - half) <= 1e-12 * max(abs(a), abs(half)):
            return 0.5 * (vs[i] + vs[i + 1])
    return vs[i]


@_njit
def _sort_val_w_t_nb(v, w, t, n):
    """In-place stable sort of (v[:n], w[:n], t[:n]) by v (insertion sort for n<=32, mergesort otherwise)."""
    if n <= 32:
        for i in range(1, n):
            vi = v[i]
            wi = w[i]
            ti = t[i]
            j = i - 1
            while j >= 0 and v[j] > vi:
                v[j + 1] = v[j]
                w[j + 1] = w[j]
                t[j + 1] = t[j]
                j -= 1
            v[j + 1] = vi
            w[j + 1] = wi
            t[j + 1] = ti
    else:
        o = np.argsort(v[:n], kind="mergesort")
        vs = v[:n][o]
        ws = w[:n][o]
        ts = t[:n][o]
        for i in range(n):
            v[i] = vs[i]
            w[i] = ws[i]
            t[i] = ts[i]


@_njit
def _wmed_merge2_exact_nb(A, WA, a0, na, B, WB, TB, nb):
    """Exact left-to-right two-pointer weighted median matching np.cumsum(w_merged) summation order bit-for-bit."""
    n = na + nb
    # Pass 1: exact left-to-right total weight (matches np.cumsum(w_merged)[-1])
    ia = 0
    ib = 0
    tot = 0.0
    while ia < na and ib < nb:
        va = A[a0 + ia]
        vb = B[ib]
        if vb < va or (vb == va and TB[ib] == 0):
            tot += WB[ib]
            ib += 1
        else:
            tot += WA[a0 + ia]
            ia += 1
    while ia < na:
        tot += WA[a0 + ia]
        ia += 1
    while ib < nb:
        tot += WB[ib]
        ib += 1
    half = 0.5 * tot
    # Pass 2: find first merged index where left-to-right cumw >= half
    ia = 0
    ib = 0
    cw = 0.0
    for k in range(n):
        if ib < nb and (ia == na or B[ib] < A[a0 + ia] or (B[ib] == A[a0 + ia] and TB[ib] == 0)):
            v0 = B[ib]
            cw += WB[ib]
            ib += 1
        else:
            v0 = A[a0 + ia]
            cw += WA[a0 + ia]
            ia += 1
        if cw >= half:
            if k < n - 1 and abs(cw - half) <= 1e-12 * max(abs(cw), abs(half)):
                if ib < nb and (ia == na or B[ib] < A[a0 + ia] or (B[ib] == A[a0 + ia] and TB[ib] == 0)):
                    v1 = B[ib]
                else:
                    v1 = A[a0 + ia]
                return 0.5 * (v0 + v1)
            return v0
    return A[a0 + na - 1]


@_njit
def _wmed_merge2_nb(A, WA, CA, a0, na, B, WB, TB, nb, cb):
    """Exact weighted median of the stable merge of sorted prefix (A[a0:a0+na], tag=1) and sorted (B[:nb], TB in {0,2})
    in O(log na * log nb) with zero heap allocation; falls back to exact left-to-right cumsum on tiny arrays or
    within 1e-11 of half so even 1-ULP summation boundaries match np.cumsum bit-for-bit."""
    if na + nb <= 32:
        return _wmed_merge2_exact_nb(A, WA, a0, na, B, WB, TB, nb)
    acc = 0.0
    for j in range(nb):
        acc += WB[j]
        cb[j] = acc
    half = 0.5 * (CA[a0 + na - 1] + cb[nb - 1])
    eps = 1e-11 * max(abs(half), 1.0)
    # Binary search smallest i in [0, na] such that cumw up to and including A[a0 + i] >= half
    lo = 0
    hi = na
    while lo < hi:
        mid = (lo + hi) >> 1
        j = _b_before_nb(B, TB, nb, A[a0 + mid])
        cw = CA[a0 + mid] + (cb[j - 1] if j > 0 else 0.0)
        if cw >= half:
            hi = mid
        else:
            lo = mid + 1
    j_start = _b_before_nb(B, TB, nb, A[a0 + lo - 1]) if lo > 0 else 0
    j_end = _b_before_nb(B, TB, nb, A[a0 + lo]) if lo < na else nb
    base_a = CA[a0 + lo - 1] if lo > 0 else 0.0
    # Check if half is already reached inside B[j_start:j_end]
    if j_start < j_end and base_a + cb[j_end - 1] >= half:
        blo = j_start
        bhi = j_end - 1
        while blo < bhi:
            bmid = (blo + bhi) >> 1
            if base_a + cb[bmid] >= half:
                bhi = bmid
            else:
                blo = bmid + 1
        jj = blo
        v0 = B[jj]
        cw = base_a + cb[jj]
        cw_prev = cw - WB[jj]
        if abs(cw - half) <= eps or abs(cw_prev - half) <= eps:
            return _wmed_merge2_exact_nb(A, WA, a0, na, B, WB, TB, nb)
        return v0
    # Otherwise median element is A[a0 + lo]
    v0 = A[a0 + lo]
    cw = CA[a0 + lo] + (cb[j_end - 1] if j_end > 0 else 0.0)
    cw_prev = cw - WA[a0 + lo]
    if abs(cw - half) <= eps or abs(cw_prev - half) <= eps:
        return _wmed_merge2_exact_nb(A, WA, a0, na, B, WB, TB, nb)
    return v0


@_njit
def _extract_all_pref_nb(J, ge, ge_off, gr, gr_off, slot, err, lo, hi, ratio, ck, cs, set_off, set_rows,
                         nsets, R_pref, e_off, e_buf, r_off, r_buf):
    """Extract sorted errors and band ratios for ALL unweighted prefix combos in one Numba pass (grouped by set id),
    using direct gather+sort when set_len is small relative to ge_len (fast for phase/phase_dayclass sets!)."""
    nc = len(ck)
    if nc == 0 or nsets <= 0:
        return
    # Group combo indices by sid via counting sort
    cnt = np.zeros(nsets, np.int64)
    for c in range(nc):
        cnt[cs[c]] += 1
    off = np.zeros(nsets + 1, np.int64)
    for s in range(nsets):
        off[s + 1] = off[s] + cnt[s]
    order = np.empty(nc, np.int64)
    pos = off[:nsets].copy()
    for c in range(nc):
        s = cs[c]
        order[pos[s]] = c
        pos[s] += 1
    stamp = np.zeros(max(R_pref, 1), np.int32)
    for sid in range(nsets):
        c0 = off[sid]
        c1 = off[sid + 1]
        if c0 == c1:
            continue
        sa = set_off[sid]
        sb = set_off[sid + 1]
        slen = sb - sa
        st = sid + 1
        stamped = False
        for ci in range(c0, c1):
            c = order[ci]
            k = ck[c]
            pe0 = e_off[c]
            pe1 = e_off[c + 1]
            if pe1 > pe0:
                glen = ge_off[k + 1] - ge_off[k]
                if slen * 6 < glen:
                    pe = pe0
                    for i in range(sa, sb):
                        r = set_rows[i]
                        if r < R_pref:
                            idx = J[k, r]
                            if idx >= 0:
                                e_buf[pe] = err[idx]
                                pe += 1
                    if pe - pe0 > 1:
                        e_buf[pe0:pe].sort()
                else:
                    if not stamped:
                        for i in range(sa, sb):
                            r = set_rows[i]
                            if r < R_pref:
                                stamp[r] = st
                        stamped = True
                    pe = pe0
                    for i in range(ge_off[k], ge_off[k + 1]):
                        idx = ge[i]
                        r = slot[idx]
                        if r < R_pref and stamp[r] == st and J[k, r] == idx:
                            e_buf[pe] = err[idx]
                            pe += 1
            pr0 = r_off[c]
            pr1 = r_off[c + 1]
            if pr1 > pr0:
                grlen = gr_off[k + 1] - gr_off[k]
                if slen * 6 < grlen:
                    pr = pr0
                    for i in range(sa, sb):
                        r = set_rows[i]
                        if r < R_pref:
                            idx = J[k, r]
                            if idx >= 0 and lo[idx] == lo[idx] and hi[idx] == hi[idx] and hi[idx] >= lo[idx]:
                                rv = ratio[idx]
                                if rv == rv:
                                    r_buf[pr] = rv
                                    pr += 1
                    if pr - pr0 > 1:
                        r_buf[pr0:pr].sort()
                else:
                    if not stamped:
                        for i in range(sa, sb):
                            r = set_rows[i]
                            if r < R_pref:
                                stamp[r] = st
                        stamped = True
                    pr = pr0
                    for i in range(gr_off[k], gr_off[k + 1]):
                        idx = gr[i]
                        r = slot[idx]
                        if r < R_pref and stamp[r] == st and J[k, r] == idx:
                            r_buf[pr] = ratio[idx]
                            pr += 1


@_njit
def _sort_val_w_nb(v, w, a, n):
    """In-place stable sort of (v[a:a+n], w[a:a+n]) by v (insertion sort for n<=32, mergesort otherwise)."""
    if n <= 1:
        return
    if n <= 32:
        for i in range(1, n):
            vi = v[a + i]
            wi = w[a + i]
            j = i - 1
            while j >= 0 and v[a + j] > vi:
                v[a + j + 1] = v[a + j]
                w[a + j + 1] = w[a + j]
                j -= 1
            v[a + j + 1] = vi
            w[a + j + 1] = wi
    else:
        o = np.argsort(v[a:a + n], kind="mergesort")
        vs = v[a:a + n][o]
        ws = w[a:a + n][o]
        for i in range(n):
            v[a + i] = vs[i]
            w[a + i] = ws[i]


@_njit
def _extract_all_wpref_nb(J, ge, ge_off, gr, gr_off, slot, err, lo, hi, ratio, wck, wcs, wset_off, wset_rows, wset_w,
                          nwsets, R_pref, PSW, we_off, we_buf, we_w, we_cw, wr_off, wr_buf, wr_w, wr_cw):
    """Extract sorted weighted errors & ratios for ALL weighted prefix combos in one Numba pass (grouped by wsid),
    using direct gather+stable-sort when wset_len is small relative to ge_len, and populating PSW[:, 23..28]."""
    nc = len(wck)
    if nc == 0 or nwsets <= 0:
        return
    cnt = np.zeros(nwsets, np.int64)
    for c in range(nc):
        cnt[wcs[c]] += 1
    off = np.zeros(nwsets + 1, np.int64)
    for s in range(nwsets):
        off[s + 1] = off[s] + cnt[s]
    order = np.empty(nc, np.int64)
    pos = off[:nwsets].copy()
    for c in range(nc):
        s = wcs[c]
        order[pos[s]] = c
        pos[s] += 1
    stamp = np.zeros(max(R_pref, 1), np.int32)
    w_dense = np.zeros(max(R_pref, 1), np.float64)
    for sid in range(nwsets):
        c0 = off[sid]
        c1 = off[sid + 1]
        if c0 == c1:
            continue
        sa = wset_off[sid]
        sb = wset_off[sid + 1]
        slen = sb - sa
        st = sid + 1
        stamped = False
        for ci in range(c0, c1):
            c = order[ci]
            k = wck[c]
            o = PSW[c]
            # Errors
            e0 = we_off[c]
            e1 = we_off[c + 1]
            ne_ = e1 - e0
            eq_e = True
            w0_e = 0.0
            if ne_ > 0:
                glen = ge_off[k + 1] - ge_off[k]
                if slen * 6 < glen:
                    pe = e0
                    for i in range(sa, sb):
                        r = wset_rows[i]
                        if r < R_pref:
                            idx = J[k, r]
                            if idx >= 0:
                                w_ = wset_w[i]
                                if pe == e0:
                                    w0_e = w_
                                elif w_ != w0_e:
                                    eq_e = False
                                we_buf[pe] = err[idx]
                                we_w[pe] = w_
                                pe += 1
                    _sort_val_w_nb(we_buf, we_w, e0, ne_)
                    acc = 0.0
                    for i in range(e0, e1):
                        acc += we_w[i]
                        we_cw[i] = acc
                else:
                    if not stamped:
                        for i in range(sa, sb):
                            r = wset_rows[i]
                            if r < R_pref:
                                stamp[r] = st
                                w_dense[r] = wset_w[i]
                        stamped = True
                    pe = e0
                    acc = 0.0
                    for i in range(ge_off[k], ge_off[k + 1]):
                        idx = ge[i]
                        r = slot[idx]
                        if r < R_pref and stamp[r] == st and J[k, r] == idx:
                            w_ = w_dense[r]
                            if pe == e0:
                                w0_e = w_
                            elif w_ != w0_e:
                                eq_e = False
                            we_buf[pe] = err[idx]
                            we_w[pe] = w_
                            acc += w_
                            we_cw[pe] = acc
                            pe += 1
                o[27] = _wmed_sorted_cw_nb(we_buf[e0:e1], we_w[e0:e1], we_cw[e0:e1], ne_, eq_e)
            else:
                o[27] = 0.0
            o[23] = 1.0 if eq_e else 0.0
            o[24] = w0_e
            # Ratios
            r0 = wr_off[c]
            r1 = wr_off[c + 1]
            nr_ = r1 - r0
            eq_r = True
            w0_r = 0.0
            if nr_ > 0:
                grlen = gr_off[k + 1] - gr_off[k]
                if slen * 6 < grlen:
                    pr = r0
                    for i in range(sa, sb):
                        r = wset_rows[i]
                        if r < R_pref:
                            idx = J[k, r]
                            if idx >= 0 and lo[idx] == lo[idx] and hi[idx] == hi[idx] and hi[idx] >= lo[idx]:
                                rv = ratio[idx]
                                if rv == rv:
                                    w_ = wset_w[i]
                                    if pr == r0:
                                        w0_r = w_
                                    elif w_ != w0_r:
                                        eq_r = False
                                    wr_buf[pr] = rv
                                    wr_w[pr] = w_
                                    pr += 1
                    _sort_val_w_nb(wr_buf, wr_w, r0, nr_)
                    acc = 0.0
                    for i in range(r0, r1):
                        acc += wr_w[i]
                        wr_cw[i] = acc
                else:
                    if not stamped:
                        for i in range(sa, sb):
                            r = wset_rows[i]
                            if r < R_pref:
                                stamp[r] = st
                                w_dense[r] = wset_w[i]
                        stamped = True
                    pr = r0
                    acc = 0.0
                    for i in range(gr_off[k], gr_off[k + 1]):
                        idx = gr[i]
                        r = slot[idx]
                        if r < R_pref and stamp[r] == st and J[k, r] == idx:
                            w_ = w_dense[r]
                            if pr == r0:
                                w0_r = w_
                            elif w_ != w0_r:
                                eq_r = False
                            wr_buf[pr] = ratio[idx]
                            wr_w[pr] = w_
                            acc += w_
                            wr_cw[pr] = acc
                            pr += 1
                o[28] = _wmed_sorted_cw_nb(wr_buf[r0:r1], wr_w[r0:r1], wr_cw[r0:r1], nr_, eq_r)
            else:
                o[28] = 0.0
            o[25] = 1.0 if eq_r else 0.0
            o[26] = w0_r


@_njit
def _prefix_w_nb(J, err, tru, chg, lo, hi, ratio, wck, wcs, wset_off, wset_rows, wset_w, PSW):
    """Weighted prefix moments & counts for each (series k, weighted row set wsid) combo."""
    nbuf = 1
    for i in range(len(wset_off) - 1):
        nbuf = max(nbuf, wset_off[i + 1] - wset_off[i])
    er = np.empty(nbuf)
    for c in range(len(wck)):
        k = wck[c]
        sid = wcs[c]
        a = wset_off[sid]
        nr = wset_off[sid + 1] - a
        o = PSW[c]
        n = 0
        sw = 0.0
        wall = 0.0
        s1 = 0.0
        emax = 0.0
        cw_ = 0.0
        cs = 0.0
        nb = 0
        bsw = 0.0
        bin_ = 0.0
        npos = 0
        for i in range(nr):
            w_ = wset_w[a + i]
            wall += w_
            j = J[k, wset_rows[a + i]]
            if j >= 0:
                x = err[j]
                er[i] = x
                sw += w_
                s1 += w_ * x
                emax = max(emax, abs(x))
                n += 1
                if chg[j] == chg[j]:
                    cw_ += w_
                    cs += w_ * chg[j]
                if lo[j] == lo[j] and hi[j] == hi[j] and hi[j] >= lo[j]:
                    nb += 1
                    bsw += w_
                    bin_ += w_ * tru[j]
                    if ratio[j] == ratio[j]:
                        npos += 1
            else:
                er[i] = np.nan
        o[0] = n
        o[1] = sw
        o[7] = wall
        o[15] = nr
        o[14] = er[nr - 1] if nr > 0 else np.nan
        o[22] = er[0] if nr > 0 else np.nan
        if n > 0 and sw > 0.0:
            mean = s1 / sw
            s2 = 0.0
            for i in range(nr):
                if er[i] == er[i]:
                    d = er[i] - mean
                    s2 += wset_w[a + i] * d * d
            o[2] = mean
            o[3] = s2
            o[4] = emax
            for i in range(nr - 1, -1, -1):
                if er[i] == er[i]:
                    o[5] = 1.0
                    o[6] = er[i]
                    break
        npr = 0
        sa = 0.0
        sb = 0.0
        for i in range(nr - 1):
            if er[i] == er[i] and er[i + 1] == er[i + 1]:
                npr += 1
                sa += er[i]
                sb += er[i + 1]
        o[8] = npr
        if npr > 0:
            am = sa / npr
            bm = sb / npr
            cab = 0.0
            maa = 0.0
            mbb = 0.0
            for i in range(nr - 1):
                if er[i] == er[i] and er[i + 1] == er[i + 1]:
                    da = er[i] - am
                    db = er[i + 1] - bm
                    cab += da * db
                    maa += da * da
                    mbb += db * db
            o[9], o[10], o[11], o[12], o[13] = am, bm, cab, maa, mbb
        o[16], o[17], o[18], o[19], o[20], o[21] = cw_, cs, nb, bsw, bin_, npos
        o[29] = s1


@_njit
def _cell_merged_w(J, k, err, tru, chg, lo, hi, ratio, rows, w, a, nr, nh, o, ps,
                   we_buf, we_w, we_cw, e0, wr_buf, wr_w, wr_cw, r0,
                   ev, wv, et, er, bv, bw, bt, cb, unit):
    """Exact weighted merge of head rows[a:a+nh], shared weighted core (ps, we_*, wr_*), and tail rows[a+nh:a+nr]."""
    if nr == 0:
        n_p = int(ps[0])
        sw = ps[1]
        if n_p < 2 or not sw > 1e-12:
            return
        sd = math.sqrt(max(ps[3] / sw, 0.0))
        fl = _sd_floor_nb(ps[4], unit)
        o[0] = math.log1p(sw)
        o[1] = ps[2]
        o[2] = ps[27]
        o[3] = math.log(sd if sd > fl else fl)
        if ps[5] > 0.0:
            o[4] = ps[6]
        n1 = int(ps[8])
        if n1 >= 8:
            maa = ps[12]
            mbb = ps[13]
            den = math.sqrt(maa * mbb)
            lim = n1 * fl * fl
            o[5] = min(max(ps[11] / den, -0.99), 0.99) if den > 0.0 and maa > lim and mbb > lim else 0.0
        o[6] = ps[17] / ps[16] if ps[16] > 0.0 else 0.0
        o[7] = sw / ps[7]
        nb = int(ps[18])
        if nb > 0:
            o[8] = ps[20] / ps[19]
            if int(ps[21]) > 0:
                o[9] = ps[28]
            o[10] = 1.0
        return
    n_t = 0
    sw_t = 0.0
    wall_t = 0.0
    s1_t = 0.0
    emax = ps[4]
    cw_ = ps[16]
    cs = ps[17]
    nb = int(ps[18])
    bsw = ps[19]
    bin_ = ps[20]
    npos_t = 0
    eq_e_t = True
    eq_r_t = True
    w0_e_p = ps[24]
    w0_r_p = ps[26]
    for i in range(nr):
        w_ = w[a + i]
        wall_t += w_
        j = J[k, rows[a + i]]
        if j >= 0:
            x = err[j]
            ev[n_t] = x
            wv[n_t] = w_
            et[n_t] = 0 if i < nh else 2
            if w_ != w0_e_p:
                eq_e_t = False
            er[i] = x
            sw_t += w_
            s1_t += w_ * x
            emax = max(emax, abs(x))
            n_t += 1
            if chg[j] == chg[j]:
                cw_ += w_
                cs += w_ * chg[j]
            if lo[j] == lo[j] and hi[j] == hi[j] and hi[j] >= lo[j]:
                nb += 1
                bsw += w_
                bin_ += w_ * tru[j]
                if ratio[j] == ratio[j]:
                    bv[npos_t] = ratio[j]
                    bw[npos_t] = w_
                    bt[npos_t] = 0 if i < nh else 2
                    if w_ != w0_r_p:
                        eq_r_t = False
                    npos_t += 1
        else:
            er[i] = np.nan
    n_p = int(ps[0])
    sw_p = ps[1]
    n = n_p + n_t
    sw = sw_p + sw_t
    if n < 2 or not sw > 1e-12:
        return
    if n_t > 0 and sw_t > 0.0:
        mt = s1_t / sw_t
        s2_t = 0.0
        for i in range(n_t):
            d = ev[i] - mt
            s2_t += wv[i] * d * d
    else:
        mt = 0.0
        s2_t = 0.0
    if n_p > 0 and n_t > 0:
        delta = mt - ps[2]
        mean = (ps[29] + s1_t) / sw
        s2 = ps[3] + s2_t + delta * delta * (sw_p * sw_t / sw)
    elif n_p > 0:
        mean = ps[2]
        s2 = ps[3]
    else:
        mean = mt
        s2 = s2_t
    sd = np.sqrt(max(s2 / sw, 0.0))
    fl = _sd_floor_nb(emax, unit)
    o[0] = np.log1p(sw)
    o[1] = mean
    if n_t == 0:
        o[2] = ps[27]
    elif n_p == 0:
        o[2] = _wmed_nb(ev, wv, n_t)
    else:
        _sort_val_w_t_nb(ev, wv, et, n_t)
        if ps[23] > 0.5 and eq_e_t:
            k1 = (n - 1) >> 1
            k2 = n >> 1
            o[2] = 0.5 * (_kth2(we_buf, e0, n_p, ev, n_t, k1) + _kth2(we_buf, e0, n_p, ev, n_t, k2))
        else:
            o[2] = _wmed_merge2_nb(we_buf, we_w, we_cw, e0, n_p, ev, wv, et, n_t, cb)
    o[3] = np.log(max(sd, fl))
    found = False
    for i in range(nr - 1, nh - 1, -1):
        if er[i] == er[i]:
            o[4] = er[i]
            found = True
            break
    if not found and ps[5] > 0:
        o[4] = ps[6]
        found = True
    if not found:
        for i in range(nh - 1, -1, -1):
            if er[i] == er[i]:
                o[4] = er[i]
                break
    core = ps[15] > 0
    npr = 0
    sa = 0.0
    sb = 0.0
    for i in range(1, nr + 2):
        x, y = _pair(er, i, nh, nr, core, ps[22], ps[14])
        if x == x and y == y:
            npr += 1
            sa += x
            sb += y
    n1 = int(ps[8])
    ntot = n1 + npr
    if ntot >= 8:
        if npr > 0:
            am = sa / npr
            bm = sb / npr
            cab = 0.0
            maa = 0.0
            mbb = 0.0
            for i in range(1, nr + 2):
                x, y = _pair(er, i, nh, nr, core, ps[22], ps[14])
                if x == x and y == y:
                    da = x - am
                    db = y - bm
                    cab += da * db
                    maa += da * da
                    mbb += db * db
        else:
            am = bm = cab = maa = mbb = 0.0
        if n1 > 0 and npr > 0:
            dA = am - ps[9]
            dB = bm - ps[10]
            f = n1 * npr / ntot
            cab = ps[11] + cab + dA * dB * f
            maa = ps[12] + maa + dA * dA * f
            mbb = ps[13] + mbb + dB * dB * f
        elif n1 > 0:
            cab, maa, mbb = ps[11], ps[12], ps[13]
        den = np.sqrt(maa * mbb)
        lim = ntot * fl * fl
        o[5] = min(max(cab / den, -0.99), 0.99) if den > 0 and maa > lim and mbb > lim else 0.0
    o[6] = cs / cw_ if cw_ > 0 else 0.0
    o[7] = sw / (ps[7] + wall_t)
    if nb > 0:
        o[8] = bin_ / bsw
        npp = int(ps[21])
        if npos_t + npp > 0:
            if npos_t == 0:
                o[9] = ps[28]
            elif npp == 0:
                o[9] = _wmed_nb(bv, bw, npos_t)
            else:
                _sort_val_w_t_nb(bv, bw, bt, npos_t)
                if ps[25] > 0.5 and eq_r_t:
                    m = npos_t + npp
                    o[9] = 0.5 * (_kth2(wr_buf, r0, npp, bv, npos_t, (m - 1) >> 1) +
                                  _kth2(wr_buf, r0, npp, bv, npos_t, m >> 1))
                else:
                    o[9] = _wmed_merge2_nb(wr_buf, wr_w, wr_cw, r0, npp, bv, bw, bt, npos_t, cb)
        o[10] = 1.0


@_njit
def _records_nb(J, err, tru, chg, lo, hi, ratio, m_k, m_slot, m_idx, m_iss, q_t, q_hi, qk_off, qk, seg_off, seg_rows,
                seg_w, tl_off, tl_rows, tl_nh, q_set, combo_of, PS, e_off, e_buf, r_off, r_buf,
                wtl_off, wtl_rows, wtl_w, wtl_nh, q_wset, wcombo_of, PSW,
                we_off, we_buf, we_w, we_cw, wr_off, wr_buf, wr_w, wr_cw,
                P, out, q_unit, ge, ge_off, gr, gr_off, slot, scan_on, scan_min, scan_factor):
    """records._stats for every question q, series qk[qk_off[q]:qk_off[q + 1]] and selector pair p, into out (rows in
    that order). Supports three cell paths:
      - q_set >= 0: unweighted shared prefix merge (_cell_merged)
      - q_wset >= 0: weighted shared prefix merge (_cell_merged_w, e.g. while_similar)
      - otherwise: direct scan (_cell_direct) over seg_rows/seg_w."""
    R = J.shape[1]
    WD = np.zeros((P, R if scan_on else 1))
    use = np.zeros(P, np.bool_)
    nbuf = 1
    for i in range(len(seg_off) - 1):
        nbuf = max(nbuf, seg_off[i + 1] - seg_off[i])
    for i in range(len(tl_off) - 1):
        nbuf = max(nbuf, tl_off[i + 1] - tl_off[i])
    for i in range(len(wtl_off) - 1):
        nbuf = max(nbuf, wtl_off[i + 1] - wtl_off[i])
    ev = np.empty(nbuf)
    wv = np.empty(nbuf)
    et = np.empty(nbuf, np.int8)
    er = np.empty(nbuf)
    bv = np.empty(nbuf)
    bw = np.empty(nbuf)
    bt = np.empty(nbuf, np.int8)
    cb = np.empty(nbuf)
    stack_k = np.empty(len(m_k) + 1, np.int64)
    stack_s = np.empty(len(m_k) + 1, np.int64)
    stack_v = np.empty(len(m_k) + 1, np.int64)
    vs = np.empty(max(nbuf, 1))
    ws = np.empty(max(nbuf, 1))
    row = 0
    for q in range(len(q_t)):
        t = q_t[q]
        hq = q_hi[q]
        ns = 0
        if scan_on:
            for p in range(P):
                if p != 8 and p != 9:  # only while_similar has unequal weights; unweighted cells use O(N) quickselect
                    use[p] = False
                    continue
                g = q * P + p
                a = seg_off[g]
                nr = seg_off[g + 1] - a
                use[p] = q_set[g] < 0 and q_wset[g] < 0 and nr >= scan_min
                if use[p]:
                    for i in range(nr):
                        WD[p, seg_rows[a + i]] = seg_w[a + i]
        for i in range(len(m_k)):
            if m_iss[i] > t:
                break
            if m_slot[i] < hq and m_idx[i] > J[m_k[i], m_slot[i]]:
                stack_k[ns] = m_k[i]
                stack_s[ns] = m_slot[i]
                stack_v[ns] = J[m_k[i], m_slot[i]]
                ns += 1
                J[m_k[i], m_slot[i]] = m_idx[i]
        for kk in range(qk_off[q], qk_off[q + 1]):
            k = qk[kk]
            for p in range(P):
                o = out[row]
                row += 1
                g = q * P + p
                st = q_set[g]
                if st >= 0:
                    c = combo_of[k, st]
                    _cell_merged(J, k, err, tru, chg, lo, hi, ratio, tl_rows, tl_off[g], tl_off[g + 1] - tl_off[g],
                                 tl_nh[g], o, PS[c], e_buf, e_off[c], r_buf, r_off[c], ev, er, bv, q_unit[q])
                else:
                    wst = q_wset[g]
                    if wst >= 0:
                        wc = wcombo_of[k, wst]
                        _cell_merged_w(J, k, err, tru, chg, lo, hi, ratio, wtl_rows, wtl_w, wtl_off[g],
                                       wtl_off[g + 1] - wtl_off[g], wtl_nh[g], o, PSW[wc],
                                       we_buf, we_w, we_cw, we_off[wc], wr_buf, wr_w, wr_cw, wr_off[wc],
                                       ev, wv, et, er, bv, bw, bt, cb, q_unit[q])
                    else:
                        a = seg_off[g]
                        nr = seg_off[g + 1] - a
                        if nr:
                            sc = use[p] and scan_factor * nr >= ge_off[k + 1] - ge_off[k]
                            _cell_direct(J, k, err, tru, chg, lo, hi, ratio, seg_rows, seg_w, a, nr, o, ev, wv, er,
                                         bv, bw, q_unit[q], sc, ge, ge_off[k], ge_off[k + 1], gr, gr_off[k],
                                         gr_off[k + 1], slot, WD[p] if sc else WD[0], vs, ws)
        if scan_on:
            for p in range(P):
                if use[p]:
                    g = q * P + p
                    for i in range(seg_off[g], seg_off[g + 1]):
                        WD[p, seg_rows[i]] = 0.0
        for i in range(ns - 1, -1, -1):
            J[stack_k[i], stack_s[i]] = stack_v[i]


def _band_inside(tru, lo, hi, unit=0.0):
    """Band membership of each outcome as records counts it (records.band_inside when records has it: 1/2 on an
    edge; else lo <= truth <= hi)."""
    f = getattr(RC, "band_inside", None)
    with np.errstate(invalid="ignore"):
        if f is not None:
            return np.asarray(f(tru, lo, hi, unit), float)
        return ((np.asarray(tru) >= lo) & (np.asarray(tru) <= hi)).astype(float)


_RECORDS_SCAN = True  # False: every records cell sorts its own values (the kernel before; the tests' oracle)
_SIM_MEMO = True  # a batch's similarities kept by (statements, target statements); False: computed for every question
_SIM_TOP, _SIM_TOP_MIN = True, 200_000  # a batch's similarities from its rows' top pair cosines (_PairTop) when its
# statements x target statements reach this many pairs; False: records._cos_max per question (the same values)


class _PairTop:
    """records._cos_max(content[idx], content[qst]) for the questions of a batch, exactly: each pair cosine depends
    on its two vectors only (records' fixed-order kernel), so one pass of the batch's text statements (rows) against
    all its questions' statements (cols) keeps each row's TOP largest cosines with their columns (records._cos_top_nb).
    A question's similarity of a row is the first kept value whose column is among its statements (none outside the
    kept ones is larger), else the row is computed against the question's statements; clipped as records._cos_max."""
    TOP = 8

    def __init__(self, content, rows, cols):
        self.content, self.rows, self.cols = content, rows, cols
        k = min(self.TOP, len(cols))
        self.tv = np.empty((len(rows), k))
        self.tj = np.empty((len(rows), k), _I8)
        RC._cos_top_nb(np.ascontiguousarray(content[rows]), np.ascontiguousarray(content[cols]), k, self.tv, self.tj)

    def sim(self, idx, qst):
        ra = np.searchsorted(self.rows, idx)
        inq = np.zeros(len(self.cols) + 1, bool)
        inq[np.searchsorted(self.cols, qst)] = True
        hit = inq[self.tj[ra]]  # tj -1 reads the spare False
        has = hit.any(1)
        first = np.argmax(hit, axis=1)
        out = np.empty(len(idx))
        out[has] = np.minimum(np.maximum(self.tv[ra[has], first[has]], -1.0), 1.0) + 0.0
        miss = np.flatnonzero(~has)
        if len(miss):
            out[miss] = RC._cos_max(self.content[idx[miss]], self.content[qst])
        return out
@_njit
def _last_change_nb(y):
    """out[t] = largest j < t such that finite y[j] != next finite value in y[:t] (-1 if all finite in y[:t] equal)."""
    n = len(y)
    out = np.full(n + 1, -1, np.int64)
    prev_idx = -1
    prev_val = 0.0
    last = -1
    for i in range(n):
        v = y[i]
        if math.isfinite(v):
            if prev_idx >= 0 and v != prev_val:
                last = prev_idx
            prev_idx = i
            prev_val = v
        out[i + 1] = last
    return out


@_njit
def _filter_srt_nb(J_k, R, idx_arr, g0, g1, slot, val):
    """Filter pre-sorted outcome indices idx_arr[g0:g1] to those active in J_k[:R], preserving exact (val, slot) order."""
    n = g1 - g0
    ev = np.empty(n)
    er = np.empty(n, np.int64)
    m = 0
    for i in range(g0, g1):
        idx = idx_arr[i]
        r = slot[idx]
        if r < R and J_k[r] == idx:
            ev[m] = val[idx]
            er[m] = r
            m += 1
    return ev[:m], er[:m]


@_njit
def _filter_ord_nb(ord_a, mask, pos_m):
    """Filter a series' pre-sorted index array ord_a by boolean mask and remap through pos_m."""
    n = len(ord_a)
    out = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        idx = ord_a[i]
        if mask[idx]:
            out[m] = pos_m[idx]
            m += 1
    return out[:m]


_SCAN_MIN_ROWS, _SCAN_FACTOR = 64, 8  # a direct cell scans when rows >= min and factor x rows >= its series' outcomes
@_njit
def _encode_records_nb(stats, qka, qk_off, q_t, q_a0, q_a1, q_qty, key_src, key_lc,
                       sel_idx, spn_idx, P, s_truth, s_dense, s_num, s_der, fr_vol, sc0,
                       out, own_out, src_out):
    """Bit-exact fused Records.batch + encode(..., dtype=_F4) skipping intermediate LG.Claims allocation."""
    nS = len(s_truth)
    nQ = len(fr_vol)
    log_sc0 = math.log(sc0)
    rec_col = _T0 + _T_REC
    nq = len(q_t)
    row = 0
    for qi in range(nq):
        t_q = q_t[qi]
        a0 = q_a0[qi]
        if not math.isfinite(a0):
            a0 = t_q
        a1 = q_a1[qi]
        if not math.isfinite(a1):
            a1 = t_q
        ta = _slog1(a0 - t_q)
        ta_ok = math.isfinite(ta)
        tl = math.log1p(a1 - a0 if a1 > a0 else 0.0)
        tl_ok = math.isfinite(tl)
        qty = q_qty[qi]
        oqty = qty != 0
        qc = qty if qty >= 0 else 0
        if qc >= nQ:
            qc = nQ - 1
        vol_v = fr_vol[qc]
        for kk in range(qk_off[qi], qk_off[qi + 1]):
            k = qka[kk]
            s = key_src[k]
            lc = key_lc[k]
            st_ = s >= 0 and nS > 0 and s_truth[s]
            sd_ = s >= 0 and nS > 0 and s_dense[s]
            sn_ = s >= 0 and nS > 0 and s_num[s]
            sdr_ = s >= 0 and nS > 0 and s_der[s]
            has_ld = lc >= 1
            ld_v = _slog1(float(lc)) if has_ld else 0.0
            is_blk = lc == _K_BLK
            for p in range(P):
                own_out[row] = qi
                src_out[row] = s
                out[row, rec_col] = 1.0
                if st_:
                    out[row, _I_STRUTH] = 1.0
                if sd_:
                    out[row, _I_SDENSE] = 1.0
                if sn_:
                    out[row, _I_SNUM] = 1.0
                if sdr_:
                    out[row, _I_SDER] = 1.0
                if oqty:
                    out[row, _I_OQTY] = 1.0
                out[row, _I_VOL] = vol_v
                if ta_ok:
                    out[row, _I_TA0] = ta
                if tl_ok:
                    out[row, _I_TLEN] = tl
                if has_ld:
                    out[row, _I_LEAD] = ld_v
                if is_blk:
                    out[row, _I_BLK] = 1.0
                # Exact float32 cast matches LG.Claims(stats=out) -> _encode_nb
                s0 = np.float64(np.float32(stats[row, 0]))
                live = s0 > 0.0
                if math.isfinite(s0):
                    out[row, _I_STAT0] = s0
                for m in range(1, _NSTAT):
                    sv = np.float64(np.float32(stats[row, m]))
                    if m == 1 or m == 2 or m == 4 or m == 6:
                        sv = sv / sc0
                    elif m == 3:
                        sv = (sv - log_sc0) if live else 0.0
                    if math.isfinite(sv):
                        out[row, _I_STAT0 + m] = sv
                sel = sel_idx[p]
                if sel >= 0:
                    out[row, _I_SEL0_ + sel] = 1.0
                if spn_idx[p] == 1:
                    out[row, _I_SPALL] = 1.0
                row += 1


class Records:
    """records.all for many questions of one claim set (spec 4.3): the same claims in the same order, the statistics
    from one compiled pass over the selected rows of every question (records.py's _row_weights rules and _stats
    statistics; equal to records.all to rounding, tested). A question at issue t reads rows below min(t, N) and
    outcomes issued by t only; its numbers depend on nothing else, so whole and cut worlds give identical bits."""

    PAIRS = [(sel, sp) for sel in RC.SELECTORS for sp in RC.SPANS if not (sp == "all" and sel in RC.WINDOW_ONLY)]
    _SEL_IDX = np.array([RC.SELECTORS.index(a) for a, _ in PAIRS], _I8)
    _SPN_IDX = np.array([RC.SPANS.index(b) for _, b in PAIRS], _I8)

    def __init__(self, L, window=None):
        self.L = L
        self._simmemo = {}
        self._cov_memo = {}
        self._pairtop = None
        c, S = L.claims, L.sources
        self.W = RC._window(L, window)
        self.P1 = RC.periods(L)[0]
        # first issue of a statement about the target per source (records' "has spoken"), and per lead class
        self.first, self.first_lc = _first_use(L)
        self.text = np.flatnonzero(RC._text_mask(L))
        # Pre-split text claims by quantity for O(log n) visibility slices and cover memoisation
        self._tx_by_q = {}
        if len(self.text):
            t_qty = c.qty[self.text]
            op_all = RC.open_mask(c)
            sup_all = RC.superseded(L) if op_all[self.text].any() else None
            for qv in np.unique(t_qty):
                tq = self.text[t_qty == qv]
                iss_q = c.issued[tq]
                is_sorted = bool(len(iss_q) < 2 or not (iss_q[1:] < iss_q[:-1]).any())
                op_q = op_all[tq]
                has_op = bool(op_q.any())
                op_sups = np.sort(sup_all[tq[op_q]]) if has_op else np.zeros(0)
                self._tx_by_q[int(qv)] = (tq, iss_q, is_sorted, has_op, op_sups)
        N = L.N
        wp = getattr(L, "_world_phase", None)
        if wp is not None and wp[0] is L.tday and wp[1] == N:
            self.phase, self.dayc = wp[2], wp[3]
        else:
            self.phase = RC.phase_of(L, np.arange(N)) if N else np.zeros(0, _I8)
            self.dayc = RC.dayclass_of(L, np.arange(N)) if N else np.zeros(0, _I8)
        # Prefix sums for O(1) unit_scale
        y0 = np.asarray(L.truth[0], float) if N else np.zeros(0)
        fin = np.isfinite(y0)
        self._us_y = y0
        self._us_fin = fin
        if N and fin.any():
            sh = float(y0[int(np.argmax(fin))])
            ys = np.where(fin, y0 - sh, 0.0)
            self._us_cn = np.r_[0, np.cumsum(fin)]
            self._us_s1 = np.r_[0.0, np.cumsum(ys)]
            self._us_s2 = np.r_[0.0, np.cumsum(ys * ys)]
            self._us_lchg = _last_change_nb(y0)
        else:
            self._us_cn = np.zeros(N + 1, _I8)
            self._us_s1 = np.zeros(N + 1)
            self._us_s2 = np.zeros(N + 1)
            self._us_lchg = np.full(N + 1, -1, _I8)
        self._us_memo = {}
        self._prow = {}
        # every (source, lead class) series, flattened; only outcomes with a finite error can be read
        self.keys = sorted(self.first_lc)
        self.src_lcs = {}
        for (s_, lc), t_ in sorted(self.first_lc.items()):
            self.src_lcs.setdefault(s_, []).append((lc, t_))
        self.cand_src = [s_ for s_ in range(len(S)) if not S.is_truth[s_] and np.isfinite(self.first[s_])]
        self.kpos = {k: i for i, k in enumerate(self.keys)}
        _all_series(L, self.keys)
        cc = RC._cache(L)
        sers = [RC._series(L, s, lc) for s, lc in self.keys]
        serx = [cc.get(("serx", s, lc)) for s, lc in self.keys]
        lens = np.array([len(x["err"]) for x in sers], _I8)
        self.off = np.r_[0, np.cumsum(lens)].astype(_I8)
        cat = lambda f, dt=float: (np.concatenate([np.asarray(x[f], dt) for x in sers]) if sers
                                   else np.zeros(0, dt))
        self.flat = {f: cat(f) for f in ("err", "tru", "chg", "lo", "hi", "iss", "unit")}
        self.slot = cat("slot", _I8)
        self.kid = np.repeat(np.arange(len(sers)), lens)
        self._pre_ord = [None] * len(sers)
        if sers and all(x is not None for x in serx):
            self.flat["inside"] = np.concatenate([x[0] for x in serx])
            self.flat["ratio"] = np.concatenate([x[1] for x in serx])
            self._pre_ord = [(x[2], x[3]) for x in serx]
        elif sers and any(x is not None for x in serx):
            tot_n = int(self.off[-1])
            ins = np.empty(tot_n)
            rat = np.empty(tot_n)
            for k, (x, sx) in enumerate(zip(sers, serx)):
                a, b = int(self.off[k]), int(self.off[k + 1])
                if sx is not None:
                    ins[a:b] = sx[0]
                    rat[a:b] = sx[1]
                    self._pre_ord[k] = (sx[2], sx[3])
                elif b > a:
                    lo_, hi_, un_ = x["lo"], x["hi"], x["unit"]
                    with np.errstate(all="ignore"):
                        hw = 0.5 * (hi_ - lo_)
                        wide = RC.band_width_ok(lo_, hi_, un_)
                        rat[a:b] = np.where(wide, np.abs(x["err"]) / np.where(wide, hw, 1.0), np.nan)
                        ins[a:b] = _band_inside(x["tru"], lo_, hi_, un_)
            self.flat["inside"] = ins
            self.flat["ratio"] = rat
        else:
            with np.errstate(all="ignore"):
                hw = 0.5 * (self.flat["hi"] - self.flat["lo"])
                wide = RC.band_width_ok(self.flat["lo"], self.flat["hi"], self.flat["unit"])
                self.flat["ratio"] = np.where(wide, np.abs(self.flat["err"]) / np.where(wide, hw, 1.0), np.nan)
                self.flat["inside"] = _band_inside(self.flat["tru"], self.flat["lo"], self.flat["hi"], self.flat["unit"])
        self.ok = np.isfinite(self.flat["err"]) & (self.slot >= 0)

    def _orders(self):
        """Per series, its readable outcomes (flat indices) sorted by (error, row), and those with a band of width
        (finite lo and hi, hi >= lo, a ratio) by (ratio, row): the order in which _wmed_nb's stable sort puts any
        cell's values (a cell reads one outcome per row, rows ascending). Concatenated, with offsets per series."""
        if getattr(self, "_ord", None) is None:
            f, K = self.flat, len(self.keys)
            lo, hi, ra = f["lo"], f["hi"], f["ratio"]
            need_band = any(p is None for p in self._pre_ord)
            if need_band:
                with np.errstate(invalid="ignore"):
                    band = self.ok & (lo == lo) & (hi == hi) & (hi >= lo) & (ra == ra)
            ge, ge_off = [], [0]
            gr, gr_off = [], [0]
            for k in range(K):
                po = self._pre_ord[k]
                a, b = int(self.off[k]), int(self.off[k + 1])
                if po is not None:
                    oe = po[0] + a
                    or_ = po[1] + a
                else:
                    je = np.flatnonzero(self.ok[a:b]) + a
                    oe = je[np.lexsort((self.slot[je], f["err"][je]))] if len(je) else np.zeros(0, _I8)
                    jr = np.flatnonzero(band[a:b]) + a
                    or_ = jr[np.lexsort((self.slot[jr], ra[jr]))] if len(jr) else np.zeros(0, _I8)
                ge.append(oe)
                ge_off.append(ge_off[-1] + len(oe))
                gr.append(or_)
                gr_off.append(gr_off[-1] + len(or_))
            self._ord = (
                np.concatenate(ge).astype(_I8) if ge else np.zeros(0, _I8), np.array(ge_off, _I8),
                np.concatenate(gr).astype(_I8) if gr else np.zeros(0, _I8), np.array(gr_off, _I8),
            )
        return self._ord

    def _phase_rows(self, ph, dc):
        k = (ph, dc)
        if k not in self._prow:
            m = self.phase == ph
            if dc is not None:
                m &= self.dayc == dc
            self._prow[k] = np.flatnonzero(m)
        return self._prow[k]

    def _unit_scale(self, issue_row):
        """O(1) records.unit_scale(L, issue_row, self.W) via shifted prefix sums + last_change."""
        N = self.L.N
        t = max(0, min(int(math.floor(issue_row)), N)) if math.isfinite(issue_row) else N
        v = self._us_memo.get(t)
        if v is not None:
            return v
        res = 0.0
        for lo in (max(0, t - self.W), 0):
            cnt = int(self._us_cn[t] - self._us_cn[lo])
            if cnt >= 2 and self._us_lchg[t] >= lo:
                mu = (self._us_s1[t] - self._us_s1[lo]) / cnt
                var = (self._us_s2[t] - self._us_s2[lo]) / cnt - mu * mu
                if var > 1e-6 * mu * mu:
                    res = math.sqrt(var)
                else:
                    seg = self._us_y[lo:t]
                    res = float(seg[self._us_fin[lo:t]].std())
                break
        self._us_memo[t] = res
        return res

    def _vis_text(self, qty, t):
        """(visible text indices for qty issued <= t, open-superseded state key)."""
        info = self._tx_by_q.get(int(qty))
        if info is None:
            return np.zeros(0, _I8), 0
        tq, iss_q, is_sorted, has_op, op_sups = info
        if is_sorted:
            tx = tq[:int(np.searchsorted(iss_q, t, "right"))]
        else:
            tx = tq[iss_q <= t]
        open_k = int(np.searchsorted(op_sups, t, "right")) if has_op else 0
        return tx, open_k

    def _weights(self, t, q, qst):
        """Per (selector, span) pair: (rows with weight > 0, their weights), rows below hi = min(t, N)."""
        L, c = self.L, self.L.claims
        hi = max(0, min(t, L.N))
        lo_w = max(0, t - self.W)
        out = []
        ph, dc = RC.target_phase(L, q)
        tx, open_k = self._vis_text(q.qty, t)
        any_key = ("any", int(q.qty), len(tx), hi, open_k)
        cov_any = self._cov_memo.get(any_key)
        if cov_any is None:
            cov_any = RC._cover(L, tx, hi, t=t)
            self._cov_memo[any_key] = cov_any
        if len(qst):
            st_u = np.unique(c.src[qst])
            st_tup = tuple(int(x) for x in st_u)
            idx = tx[np.isin(c.src[tx], st_u)]
            st_key = ("st", int(q.qty), st_tup, len(idx), hi, open_k)
            cov_st = self._cov_memo.get(st_key)
            if cov_st is None:
                cov_st = RC._cover(L, idx, hi, t=t)
                self._cov_memo[st_key] = cov_st
            qst_b = qst.tobytes()
            si_key = ("si", int(q.qty), st_tup, len(idx), qst_b, hi, open_k) if _SIM_MEMO else None
            cov_si = self._cov_memo.get(si_key) if si_key is not None else None
            if cov_si is None:
                if not len(idx):
                    sim = np.zeros(0)
                else:  # the same statements against the same target statements: the same similarities (exact)
                    key = (idx.tobytes(), qst_b) if _SIM_MEMO else None
                    sim = self._simmemo.get(key) if key is not None else None
                    if sim is None:
                        sim = (self._pairtop.sim(idx, qst) if self._pairtop is not None
                               else RC._cos_max(c.content[idx], c.content[qst]))
                        if key is not None:
                            self._simmemo[key] = sim
                cov_si = RC._cover(L, idx, hi, RC.sim_weight(sim), t=t)
                if si_key is not None:
                    self._cov_memo[si_key] = cov_si
        for sel, sp in self.PAIRS:
            lo = 0 if sp == "all" else lo_w
            if sel == "last_period":
                r = np.arange(max(0, t - self.P1), hi)
                w = np.ones(len(r))
            elif sel == "window":
                r = np.arange(lo_w, hi)
                w = np.ones(len(r))
            elif sel in ("phase", "phase_dayclass"):
                rr = self._phase_rows(ph, dc if sel == "phase_dayclass" else None)
                r = rr[np.searchsorted(rr, lo):np.searchsorted(rr, hi)]
                w = np.ones(len(r))
            else:
                if sel == "while_any":
                    v = cov_any
                elif not len(qst):
                    v = np.zeros(0)
                else:
                    v = cov_st if sel == "while_stream" else cov_si
                r = np.flatnonzero(v[lo:] > 0) + lo
                w = v[r]
            out.append((r.astype(_I8), w.astype(float)))
        return out, hi

    # pair index -> kind of shared prefix row set (weights 1): the all-span & window coverage sets
    SHARED = {1: "window", 6: "stream_w", 7: "stream", 10: "any_w", 11: "any"}

    def _filter_src(self, tx_idx, st_tup):
        if not len(tx_idx) or not st_tup:
            return np.zeros(0, _I8)
        src_tx = self.L.claims.src[tx_idx]
        if len(st_tup) == 1:
            return tx_idx[src_tx == st_tup[0]]
        sm = np.zeros(len(self.L.sources), bool)
        for s_ in st_tup:
            sm[s_] = True
        return tx_idx[sm[src_tx]]

    def _prefix_set(self, kind, B, Bmax, T0):
        """Rows < B of an unweighted shared row set (window, any, stream, ph, phdc). Returns (set id, rows)."""
        if kind not in self._base:
            L, c = self.L, self.L.claims
            tag = kind[0]
            if tag == "window":
                self._base[kind] = np.arange(self.Lc, Bmax, dtype=_I8)
            elif tag in ("ph", "ph_w"):
                rr = self._phase_rows(kind[1], None)
                r = rr[:rr.searchsorted(Bmax)].astype(_I8)
                self._base[kind] = r[r.searchsorted(self.Lc):] if tag == "ph_w" else r
            elif tag in ("phdc", "phdc_w"):
                rr = self._phase_rows(kind[1], kind[2])
                r = rr[:rr.searchsorted(Bmax)].astype(_I8)
                self._base[kind] = r[r.searchsorted(self.Lc):] if tag == "phdc_w" else r
            else:
                all_k = ("any", kind[1]) if tag in ("any", "any_w") else ("stream", kind[1], kind[2])
                r_all = self._base.get(all_k)
                if r_all is None:
                    tx, _ = self._vis_text(kind[1], T0)
                    if tag in ("stream", "stream_w"):
                        tx = self._filter_src(tx, kind[2])
                    r_all = RC._cover_slice_rows(L, tx, 0, Bmax, t=T0)
                    self._base[all_k] = r_all
                self._base[kind] = r_all[r_all.searchsorted(self.Lc):] if tag.endswith("_w") else r_all
        key = (kind, B)
        if key not in self._sets:
            r = self._base[kind]
            self._sets[key] = (len(self._sets), r[:r.searchsorted(B)])
        return self._sets[key]

    def _wbase_all(self, qty, st_tup, qst, qst_b, Bmax, T0):
        """Base (rows, weights, idx0, sim0, is_sorted0) on [0, Bmax) at T0 for a shared while_similar key."""
        bkey = (qty, st_tup, qst_b)
        got = self._wbase_info.get(bkey)
        if got is not None:
            return got
        L, c = self.L, self.L.claims
        info = self._tx_by_q.get(qty)
        if info is None:
            got = (np.zeros(0, _I8), np.zeros(0), np.zeros(0, _I8), np.zeros(0), True)
            self._wbase_info[bkey] = got
            return got
        tq, iss_q, is_sorted, _, _ = info
        tx0 = tq[:int(iss_q.searchsorted(T0, "right"))] if is_sorted else tq[iss_q <= T0]
        idx0 = self._filter_src(tx0, st_tup) if len(tx0) else tx0
        if not len(idx0):
            sim0 = np.zeros(0)
            r_all, w_all = np.zeros(0, _I8), np.zeros(0)
        else:
            skey = (idx0.tobytes(), qst_b) if _SIM_MEMO else None
            sim0 = self._simmemo.get(skey) if skey is not None else None
            if sim0 is None:
                sim0 = (self._pairtop.sim(idx0, qst) if self._pairtop is not None
                        else RC._cos_max(c.content[idx0], c.content[qst]))
                if skey is not None:
                    self._simmemo[skey] = sim0
            r_all, w_all = RC._cover_weighted_slice(L, idx0, RC.sim_weight(sim0), 0, Bmax, t=T0)
        got = (r_all, w_all, idx0, sim0, is_sorted)
        self._wbase_info[bkey] = got
        return got

    def _wprefix_set(self, wkind, B, Bmax, T0, qst):
        """Rows < B and their weights for a shared weighted while_similar set. Returns (wsid, rows, w)."""
        if wkind not in self._wbase:
            tag, qty, st_tup, qst_b = wkind
            r_all, w_all, _, _, _ = self._wbase_all(qty, st_tup, qst, qst_b, Bmax, T0)
            if tag == "si_w":
                i0 = int(np.searchsorted(r_all, self.Lc))
                self._wbase[wkind] = (r_all[i0:], w_all[i0:])
            else:
                self._wbase[wkind] = (r_all, w_all)
        key = (wkind, B)
        if key not in self._wsets:
            r, w = self._wbase[wkind]
            m = int(np.searchsorted(r, B))
            self._wsets[key] = (len(self._wsets), r[:m], w[:m])
        return self._wsets[key]

    def _sorted(self, J, k, kind):
        """The valid errors and band ratios of series k over the base rows of a shared set, sorted (stably) by
        value, with their rows: filtered from _orders() (already in exact (val, slot) order) without re-sorting;
        filtering again by row < B gives each prefix."""
        if k not in self._srt_k:
            R = J.shape[1] if self._Bmax > J.shape[1] else self._Bmax
            ge, ge_off, gr, gr_off = self._orders()
            if _HAVE_NUMBA:
                ev, er = _filter_srt_nb(J[k], R, ge, int(ge_off[k]), int(ge_off[k + 1]), self.slot, self.flat["err"])
                rv, rra = _filter_srt_nb(J[k], R, gr, int(gr_off[k]), int(gr_off[k + 1]), self.slot, self.flat["ratio"])
                self._srt_k[k] = (ev, er, rv, rra)
            else:
                j = J[k, :R]
                rr = np.flatnonzero(j >= 0)
                jj = j[rr]
                e = self.flat["err"][jj]
                o = np.argsort(e, kind="stable")
                lo, hi = self.flat["lo"][jj], self.flat["hi"][jj]
                with np.errstate(invalid="ignore"):
                    ps = np.isfinite(lo) & np.isfinite(hi) & (hi >= lo) & np.isfinite(self.flat["ratio"][jj])
                if ps.any():
                    ra, rra = self.flat["ratio"][jj][ps], rr[ps]
                    o2 = np.argsort(ra, kind="stable")
                    ra, rra = ra[o2], rra[o2]
                else:
                    ra, rra = np.zeros(0), np.zeros(0, _I8)
                self._srt_k[k] = (e[o], rr[o], ra, rra)
        key = (k, kind)
        if key not in self._srt:
            e, re_, ra, rra = self._srt_k[k]
            inb = self._base_mask.get(kind)
            if inb is None:
                inb = np.zeros(max(self._Bmax, 1), bool)
                inb[self._base[kind]] = True
                self._base_mask[kind] = inb
            me = inb[re_] if len(re_) else np.zeros(0, bool)
            mr = inb[rra] if len(rra) else np.zeros(0, bool)
            self._srt[key] = (e[me], re_[me], ra[mr], rra[mr])
        return self._srt[key]

    def _batch_stats(self, items):
        """Compute record stats matrix for all (t, q) in items. Shared by batch() and batch_encode()."""
        L = self.L
        S = L.sources
        c = L.claims
        tx = self.text
        P = len(self.PAIRS)
        if not items:
            return None
        T0 = min(float(t) for t, _ in items)
        Tmax = max(float(t) for t, _ in items)
        B = max(0, min(int(math.floor(T0)), L.N))
        f = self.flat
        late_all = np.flatnonzero(self.ok & (f["iss"] > T0) & (f["iss"] <= Tmax))
        late_all = late_all[np.argsort(f["iss"][late_all], kind="stable")]
        late_iss = f["iss"][late_all]
        tx_late = tx[c.issued[tx] > T0]
        tx_late = tx_late[np.argsort(c.issued[tx_late], kind="stable")]
        tx_late_iss = c.issued[tx_late]
        cm_o = np.minimum.accumulate(self.slot[late_all]) if len(late_all) else np.zeros(0, _I8)
        cm_t = np.minimum.accumulate(np.maximum(c.a0[tx_late], 0)) if len(tx_late) else np.zeros(0)
        Bmax = B
        self._sets, self._base, self._base_mask, self._srt, self._srt_k, self._Bmax = {}, {}, {}, {}, {}, Bmax
        self._wsets, self._wbase, self._wbase_info = {}, {}, {}
        self.Lc = max(0, int(math.floor(Tmax)) - self.W)  # the window spans' shared start
        qsts = []
        phs = []
        streams_list = []
        qst_bytes_list = []
        ph_cnt = {}
        phdc_cnt = {}
        si_cnt = {}
        sl_list = []
        for t, q in items:
            t_f = float(t)
            sl = [(s, lc) for s in self.cand_src if self.first[s] <= t_f for lc, t_ in self.src_lcs.get(s, ()) if t_ <= t_f]
            sl_list.append(sl)
            tq, _ = self._vis_text(q.qty, t_f)
            if len(tq):
                qst = tq[c.a0[tq] < q.a1]
                if len(qst):
                    info_qv = self._tx_by_q.get(int(q.qty))
                    ve = RC.cover_end(L, qst, t_f) if (info_qv is not None and info_qv[3]) else c.a1[qst]
                    qst = qst[ve > q.a0]
            else:
                qst = tq
            qsts.append(qst)
            ph, dc = RC.target_phase(L, q)
            phs.append((ph, dc))
            nqst = len(qst)
            if nqst == 1:
                st_tup = (int(c.src[qst[0]]),)
                qb = qst.tobytes()
            elif nqst > 1:
                st_u = np.unique(c.src[qst])
                st_tup = tuple(int(x) for x in st_u)
                qb = qst.tobytes()
            else:
                st_tup = ()
                qb = b""
            streams_list.append(st_tup)
            qst_bytes_list.append(qb)
            if sl:
                ph_cnt[ph] = ph_cnt.get(ph, 0) + 1
                phdc_cnt[(ph, dc)] = phdc_cnt.get((ph, dc), 0) + 1
                if nqst:
                    sk = (int(q.qty), st_tup, qb)
                    si_cnt[sk] = si_cnt.get(sk, 0) + 1
        self._simmemo = {}
        self._cov_memo = {}
        self._pairtop = None
        if _SIM_TOP and any(len(x) for x in qsts):
            rows = tx[np.isin(c.qty[tx], np.array(sorted({q.qty for _, q in items}), _I8)) & (c.issued[tx] <= Tmax)]
            cols = np.unique(np.concatenate(qsts))
            if len(rows) * len(cols) >= _SIM_TOP_MIN:
                self._pairtop = _PairTop(c.content, rows, cols)
        _empty_i = np.zeros(0, _I8)
        _empty_f = np.zeros(0)
        nq_it = len(items)
        n_cells = nq_it * P
        q_t = np.empty(nq_it, float)
        q_hi = np.zeros(nq_it, _I8)
        qk, qk_off, meta = [], [0], []
        q_set_a = np.full(n_cells, -1, _I8)
        q_wset_a = np.full(n_cells, -1, _I8)
        tl_nh = np.zeros(n_cells, _I8)
        wtl_nh = np.zeros(n_cells, _I8)
        seg_r_list = [_empty_i] * n_cells
        seg_w_list = [_empty_f] * n_cells
        tails = [_empty_i] * n_cells
        wtails_r = [_empty_i] * n_cells
        wtails_w = [_empty_f] * n_cells
        for qi, (t, q) in enumerate(items):
            t_f = float(t)
            ti = int(math.floor(t_f))
            sl = sl_list[qi]
            qst = qsts[qi]
            st_tup = streams_list[qi]
            qb = qst_bytes_list[qi]
            ph, dc = phs[qi]
            q_t[qi] = t_f
            if not sl:
                qk_off.append(len(qk))
                meta.append((qi, t_f, q, sl))
                continue
            hi = max(0, min(ti, L.N))
            lo_w = max(0, ti - self.W)
            Bq = Bmax
            if len(late_iss):
                n_o = int(late_iss.searchsorted(t_f, "right"))
                if n_o:
                    Bq = min(Bq, int(cm_o[n_o - 1]))
            if len(tx_late_iss):
                n_t = int(tx_late_iss.searchsorted(t_f, "right"))
                if n_t:
                    Bq = min(Bq, int(math.floor(cm_t[n_t - 1])))
            Bq = max(Bq, 0)
            qty_i = int(q.qty)
            tx_q = None
            idx_st = None
            base_g = qi * P
            # Per-pair dispatch: write only the active fields for cell g = base_g + p
            # p == 0: last_period (window)
            r0 = np.arange(max(0, ti - self.P1), hi, dtype=_I8)
            if len(r0):
                seg_r_list[base_g] = r0
                seg_w_list[base_g] = np.ones(len(r0))
            # p == 1: window (always unweighted shared)
            Bk = max(Bq, self.Lc)
            q_set_a[base_g + 1] = self._prefix_set(("window",), Bk, Bmax, T0)[0]
            h_end = min(self.Lc, hi)
            head = np.arange(lo_w, h_end, dtype=_I8) if lo_w < h_end else _empty_i
            t_lo = max(Bk, lo_w)
            tail = np.arange(t_lo, hi, dtype=_I8) if t_lo < hi else _empty_i
            if len(head) and len(tail):
                tails[base_g + 1] = np.concatenate((head, tail))
                tl_nh[base_g + 1] = len(head)
            elif len(head):
                tails[base_g + 1] = head
                tl_nh[base_g + 1] = len(head)
            elif len(tail):
                tails[base_g + 1] = tail
            # p in (2, 3, 4, 5): phase / phase_dayclass (window & all)
            ph_thresh = 2 if _HAVE_NUMBA else 5
            for p in (2, 3, 4, 5):
                g = base_g + p
                is_dc = p >= 4
                wspan = (p == 2 or p == 4)
                shared_ok = (phdc_cnt.get((ph, dc), 0) >= ph_thresh) if is_dc else (ph_cnt.get(ph, 0) >= ph_thresh)
                rr = self._phase_rows(ph, dc if is_dc else None)
                if shared_ok:
                    key = (("phdc_w" if wspan else "phdc"), ph, dc) if is_dc else (("ph_w" if wspan else "ph"), ph)
                    Bk = max(Bq, self.Lc) if wspan else Bq
                    q_set_a[g] = self._prefix_set(key, Bk, Bmax, T0)[0]
                    if wspan:
                        head = rr[rr.searchsorted(lo_w):rr.searchsorted(h_end)] if lo_w < h_end else _empty_i
                        t_lo = max(Bk, lo_w)
                    else:
                        head = _empty_i
                        t_lo = Bk
                    tail = rr[rr.searchsorted(t_lo):rr.searchsorted(hi)] if t_lo < hi else _empty_i
                    if len(head) and len(tail):
                        tails[g] = np.concatenate((head, tail))
                        tl_nh[g] = len(head)
                    elif len(head):
                        tails[g] = head
                        tl_nh[g] = len(head)
                    elif len(tail):
                        tails[g] = tail
                else:
                    lo = lo_w if wspan else 0
                    r = rr[rr.searchsorted(lo):rr.searchsorted(hi)].astype(_I8)
                    if len(r):
                        seg_r_list[g] = r
                        seg_w_list[g] = np.ones(len(r))
            # p in (6, 7): while_stream (window & all)
            if len(qst):
                for p in (6, 7):
                    g = base_g + p
                    wspan = (p == 6)
                    key = ("stream_w" if wspan else "stream", qty_i, st_tup)
                    Bk = max(Bq, self.Lc) if wspan else Bq
                    q_set_a[g] = self._prefix_set(key, Bk, Bmax, T0)[0]
                    all_base = self._base[("stream", qty_i, st_tup)]
                    if wspan:
                        if lo_w < h_end:
                            if h_end <= Bq:
                                head = all_base[all_base.searchsorted(lo_w):all_base.searchsorted(h_end)]
                            else:
                                if tx_q is None:
                                    tx_q, _ = self._vis_text(qty_i, ti)
                                if idx_st is None:
                                    idx_st = self._filter_src(tx_q, st_tup)
                                head = RC._cover_slice_rows(L, idx_st, lo_w, h_end, t=ti)
                        else:
                            head = _empty_i
                        t_lo = max(Bk, lo_w)
                    else:
                        head = _empty_i
                        t_lo = Bk
                    if t_lo < hi:
                        if tx_q is None:
                            tx_q, _ = self._vis_text(qty_i, ti)
                        if idx_st is None:
                            idx_st = self._filter_src(tx_q, st_tup)
                        tail = RC._cover_slice_rows(L, idx_st, t_lo, hi, t=ti)
                    else:
                        tail = _empty_i
                    if len(head) and len(tail):
                        tails[g] = np.concatenate((head, tail))
                        tl_nh[g] = len(head)
                    elif len(head):
                        tails[g] = head
                        tl_nh[g] = len(head)
                    elif len(tail):
                        tails[g] = tail
                # p in (8, 9): while_similar (window & all)
                sk = (qty_i, st_tup, qb)
                si_shared = si_cnt.get(sk, 0) >= 2 and _HAVE_NUMBA
                for p in (8, 9):
                    g = base_g + p
                    wspan = (p == 8)
                    if si_shared:
                        wkind = ("si_w" if wspan else "si", qty_i, st_tup, qb)
                        Bk = max(Bq, self.Lc) if wspan else Bq
                        q_wset_a[g] = self._wprefix_set(wkind, Bk, Bmax, T0, qst)[0]
                        r_all0, w_all0, idx0, sim0, is_s0 = self._wbase_info[sk]

                        def _si_slice(slo, shi):
                            nonlocal tx_q, idx_st
                            if slo >= shi:
                                return _empty_i, _empty_f
                            if shi <= Bq:
                                ia = int(r_all0.searchsorted(slo))
                                ib = int(r_all0.searchsorted(shi))
                                return r_all0[ia:ib], w_all0[ia:ib]
                            if tx_q is None:
                                tx_q, _ = self._vis_text(qty_i, ti)
                            if idx_st is None:
                                idx_st = self._filter_src(tx_q, st_tup)
                            if not len(idx_st):
                                return _empty_i, _empty_f
                            if is_s0 and len(idx_st) >= len(idx0) and (not len(idx0) or idx_st[len(idx0) - 1] == idx0[-1]):
                                if len(idx_st) == len(idx0):
                                    sim = sim0
                                else:
                                    extra_idx = idx_st[len(idx0):]
                                    sim_ex = (self._pairtop.sim(extra_idx, qst) if self._pairtop is not None
                                              else RC._cos_max(c.content[extra_idx], c.content[qst]))
                                    sim = np.concatenate([sim0, sim_ex]) if len(sim0) else sim_ex
                            else:
                                mkey = (idx_st.tobytes(), qb) if _SIM_MEMO else None
                                sim = self._simmemo.get(mkey) if mkey is not None else None
                                if sim is None:
                                    sim = (self._pairtop.sim(idx_st, qst) if self._pairtop is not None
                                           else RC._cos_max(c.content[idx_st], c.content[qst]))
                                    if mkey is not None:
                                        self._simmemo[mkey] = sim
                            return RC._cover_weighted_slice(L, idx_st, RC.sim_weight(sim), slo, shi, t=ti)

                        if wspan:
                            hr, hw = _si_slice(lo_w, h_end)
                            t_lo = max(Bk, lo_w)
                        else:
                            hr, hw = _empty_i, _empty_f
                            t_lo = Bk
                        tr, tw = _si_slice(t_lo, hi)
                        if len(hr) and len(tr):
                            wtails_r[g] = np.concatenate((hr, tr))
                            wtails_w[g] = np.concatenate((hw, tw))
                            wtl_nh[g] = len(hr)
                        elif len(hr):
                            wtails_r[g] = hr; wtails_w[g] = hw
                            wtl_nh[g] = len(hr)
                        elif len(tr):
                            wtails_r[g] = tr; wtails_w[g] = tw
                    else:
                        if tx_q is None:
                            tx_q, _ = self._vis_text(qty_i, ti)
                        if idx_st is None:
                            idx_st = self._filter_src(tx_q, st_tup)
                        if len(idx_st):
                            mkey = (idx_st.tobytes(), qb) if _SIM_MEMO else None
                            sim = self._simmemo.get(mkey) if mkey is not None else None
                            if sim is None:
                                sim = (self._pairtop.sim(idx_st, qst) if self._pairtop is not None
                                       else RC._cos_max(c.content[idx_st], c.content[qst]))
                                if mkey is not None:
                                    self._simmemo[mkey] = sim
                            slo = lo_w if wspan else 0
                            r, wv = RC._cover_weighted_slice(L, idx_st, RC.sim_weight(sim), slo, hi, t=ti)
                            if len(r):
                                seg_r_list[g] = r
                                seg_w_list[g] = wv
            # p in (10, 11): while_any (window & all)
            for p in (10, 11):
                g = base_g + p
                wspan = (p == 10)
                key = ("any_w" if wspan else "any", qty_i)
                Bk = max(Bq, self.Lc) if wspan else Bq
                q_set_a[g] = self._prefix_set(key, Bk, Bmax, T0)[0]
                all_base = self._base[("any", qty_i)]
                if wspan:
                    if lo_w < h_end:
                        if h_end <= Bq:
                            head = all_base[all_base.searchsorted(lo_w):all_base.searchsorted(h_end)]
                        else:
                            if tx_q is None:
                                tx_q, _ = self._vis_text(qty_i, ti)
                            head = RC._cover_slice_rows(L, tx_q, lo_w, h_end, t=ti)
                    else:
                        head = _empty_i
                    t_lo = max(Bk, lo_w)
                else:
                    head = _empty_i
                    t_lo = Bk
                if t_lo < hi:
                    if tx_q is None:
                        tx_q, _ = self._vis_text(qty_i, ti)
                    tail = RC._cover_slice_rows(L, tx_q, t_lo, hi, t=ti)
                else:
                    tail = _empty_i
                if len(head) and len(tail):
                    tails[g] = np.concatenate((head, tail))
                    tl_nh[g] = len(head)
                elif len(head):
                    tails[g] = head
                    tl_nh[g] = len(head)
                elif len(tail):
                    tails[g] = tail
            q_hi[qi] = hi
            qk += [self.kpos[x] for x in sl]
            qk_off.append(len(qk))
            meta.append((qi, t_f, q, sl))
        n_out = (qk_off[-1]) * P
        if not n_out:
            return None
        R0 = int(q_hi.max())
        K = len(self.keys)
        # J as of the first issue: per series and row, the latest outcome in series order (flattened index)
        J = np.full((K, max(R0, 1)), -1, _I8)
        base = np.flatnonzero(self.ok & (f["iss"] <= T0) & (self.slot < R0))
        if len(base):  # the series are sorted by row, then claim order: keep the last per (series, row)
            key_b = self.kid[base] * (R0 + 1) + self.slot[base]
            base = base[np.r_[key_b[1:] != key_b[:-1], True]]
            J[self.kid[base], self.slot[base]] = base
        late = late_all[self.slot[late_all] < R0]
        qk_off_a = np.array(qk_off, _I8)
        qka = np.array(qk, _I8)
        # Unweighted shared prefixes (single-pass Numba extraction — zero _sorted() / e_parts Python loops!)
        ge, ge_off, gr, gr_off = self._orders()
        R_pref = min(Bmax, J.shape[1])
        nsets = len(self._sets)
        if _HAVE_NUMBA:
            combo_of, ck_a, cs_a = _build_combos_nb(qk_off_a, qka, q_set_a, P, K, nsets)
        else:
            combo_of = np.full((K, max(nsets, 1)), -1, _I8)
            ck_l, cs_l = [], []
            for qi in range(len(items)):
                for kk in range(qk_off[qi], qk_off[qi + 1]):
                    k = qk[kk]
                    for p in range(P):
                        st = int(q_set_a[qi * P + p])
                        if st >= 0 and combo_of[k, st] < 0:
                            combo_of[k, st] = len(ck_l)
                            ck_l.append(k); cs_l.append(st)
            ck_a, cs_a = np.array(ck_l, _I8), np.array(cs_l, _I8)
        sets = sorted(self._sets.values())
        set_len = np.array([len(r) for _, r in sets], _I8)
        set_off = np.empty(len(set_len) + 1, _I8)
        set_off[0] = 0
        if len(set_len):
            np.cumsum(set_len, out=set_off[1:])
        set_rows = np.concatenate([r for _, r in sets]).astype(_I8) if int(set_off[-1]) else _empty_i
        PS = np.zeros((max(len(ck_a), 1), 23))
        if len(ck_a):
            if _HAVE_NUMBA:
                _prefix_nb(J, f["err"], f["inside"], f["chg"], f["lo"], f["hi"], f["ratio"], ck_a,
                           cs_a, set_off, set_rows, PS, _empty_i, _empty_f, _empty_i, _empty_f)
                e_off = np.empty(len(ck_a) + 1, _I8); e_off[0] = 0
                np.cumsum(PS[:len(ck_a), 0].astype(_I8), out=e_off[1:])
                r_off = np.empty(len(ck_a) + 1, _I8); r_off[0] = 0
                np.cumsum(PS[:len(ck_a), 21].astype(_I8), out=r_off[1:])
                e_buf = np.empty(int(e_off[-1]) + 1); r_buf = np.empty(int(r_off[-1]) + 1)
                e_buf[-1] = r_buf[-1] = 0.0
                _extract_all_pref_nb(J, ge, ge_off, gr, gr_off, self.slot, f["err"], f["lo"], f["hi"], f["ratio"],
                                     ck_a, cs_a, set_off, set_rows, nsets, R_pref, e_off, e_buf, r_off, r_buf)
            else:
                set_kind = {sid: key[0] for key, (sid, _) in self._sets.items()}
                set_B = {sid: key[1] for key, (sid, _) in self._sets.items()}
                e_parts, r_parts = [], []
                for k, sid in zip(ck_a.tolist(), cs_a.tolist()):
                    ev_, er_, rv_, rr_ = self._sorted(J, k, set_kind[sid])
                    Bs = set_B[sid]
                    e_parts.append(ev_[er_ < Bs])
                    r_parts.append(rv_[rr_ < Bs])
                e_off = np.r_[0, np.cumsum([len(x) for x in e_parts])].astype(_I8)
                r_off = np.r_[0, np.cumsum([len(x) for x in r_parts])].astype(_I8)
                e_buf, r_buf = np.empty(int(e_off[-1]) + 1), np.empty(int(r_off[-1]) + 1)
                e_buf[-1] = r_buf[-1] = 0.0
                if e_parts:
                    np.concatenate(e_parts, out=e_buf[:-1])
                    np.concatenate(r_parts, out=r_buf[:-1])
                _prefix_nb(J, f["err"], f["inside"], f["chg"], f["lo"], f["hi"], f["ratio"], ck_a,
                           cs_a, set_off, set_rows, PS, e_off, e_buf, r_off, r_buf)
        else:
            e_off = np.zeros(1, _I8); r_off = np.zeros(1, _I8)
            e_buf = np.zeros(1); r_buf = np.zeros(1)
        # Weighted shared prefixes (while_similar) — single-pass Numba extraction!
        nwsets = len(self._wsets)
        if nwsets and _HAVE_NUMBA:
            wcombo_of, wck_a, wcs_a = _build_combos_nb(qk_off_a, qka, q_wset_a, P, K, nwsets)
        else:
            wcombo_of = np.full((K, 1), -1, _I8)
            wck_a = _empty_i
            wcs_a = _empty_i
        if len(wck_a):
            wsets_sorted = sorted(self._wsets.values(), key=lambda x: x[0])
            wset_len = np.array([len(r) for _, r, _ in wsets_sorted], _I8)
            wset_off = np.empty(len(wset_len) + 1, _I8); wset_off[0] = 0
            np.cumsum(wset_len, out=wset_off[1:])
            wset_rows = np.concatenate([r for _, r, _ in wsets_sorted]).astype(_I8) if int(wset_off[-1]) else _empty_i
            wset_w = np.concatenate([w for _, _, w in wsets_sorted]).astype(float) if int(wset_off[-1]) else _empty_f
            PSW = np.zeros((len(wck_a), 30))
            _prefix_w_nb(J, f["err"], f["inside"], f["chg"], f["lo"], f["hi"], f["ratio"],
                         wck_a, wcs_a, wset_off, wset_rows, wset_w, PSW)
            we_off = np.empty(len(wck_a) + 1, _I8); we_off[0] = 0
            np.cumsum(PSW[:, 0].astype(_I8), out=we_off[1:])
            wr_off = np.empty(len(wck_a) + 1, _I8); wr_off[0] = 0
            np.cumsum(PSW[:, 21].astype(_I8), out=wr_off[1:])
            ne_tot = int(we_off[-1]); nr_tot = int(wr_off[-1])
            we_buf = np.empty(ne_tot + 1); we_w = np.empty(ne_tot + 1); we_cw = np.empty(ne_tot + 1)
            wr_buf = np.empty(nr_tot + 1); wr_w = np.empty(nr_tot + 1); wr_cw = np.empty(nr_tot + 1)
            we_buf[-1] = we_w[-1] = we_cw[-1] = wr_buf[-1] = wr_w[-1] = wr_cw[-1] = 0.0
            _extract_all_wpref_nb(J, ge, ge_off, gr, gr_off, self.slot, f["err"], f["lo"], f["hi"], f["ratio"],
                                  wck_a, wcs_a, wset_off, wset_rows, wset_w, nwsets, R_pref, PSW,
                                  we_off, we_buf, we_w, we_cw, wr_off, wr_buf, wr_w, wr_cw)
        else:
            PSW = np.zeros((1, 30))
            we_off = np.zeros(2, _I8); wr_off = np.zeros(2, _I8)
            we_buf = np.zeros(1); we_w = np.zeros(1); we_cw = np.zeros(1)
            wr_buf = np.zeros(1); wr_w = np.zeros(1); wr_cw = np.zeros(1)
        seg_off = np.empty(len(seg_r_list) + 1, _I8); seg_off[0] = 0
        np.cumsum([len(r) for r in seg_r_list], out=seg_off[1:])
        seg_rows = np.concatenate(seg_r_list).astype(_I8) if int(seg_off[-1]) else _empty_i
        seg_w = np.concatenate(seg_w_list).astype(float) if int(seg_off[-1]) else _empty_f
        tl_off = np.empty(len(tails) + 1, _I8); tl_off[0] = 0
        np.cumsum([len(r) for r in tails], out=tl_off[1:])
        tl_rows = np.concatenate(tails).astype(_I8) if int(tl_off[-1]) else _empty_i
        wtl_off = np.empty(len(wtails_r) + 1, _I8); wtl_off[0] = 0
        np.cumsum([len(r) for r in wtails_r], out=wtl_off[1:])
        wtl_rows = np.concatenate(wtails_r).astype(_I8) if int(wtl_off[-1]) else _empty_i
        wtl_w = np.concatenate(wtails_w).astype(float) if int(wtl_off[-1]) else _empty_f
        out = np.zeros((n_out, LG.NSTATS))
        _records_nb(J, f["err"], f["inside"], f["chg"], f["lo"], f["hi"], f["ratio"], self.kid[late], self.slot[late],
                    late.astype(_I8), f["iss"][late], q_t, q_hi,
                    qk_off_a, qka, seg_off, seg_rows, seg_w, tl_off, tl_rows,
                    tl_nh, q_set_a, combo_of, PS, e_off, e_buf, r_off, r_buf,
                    wtl_off, wtl_rows, wtl_w, wtl_nh, q_wset_a, wcombo_of, PSW,
                    we_off, we_buf, we_w, we_cw, wr_off, wr_buf, wr_w, wr_cw,
                    P, out, np.array([self._unit_scale(t) for t in q_t], float), ge, ge_off, gr, gr_off, self.slot,
                    _RECORDS_SCAN, _SCAN_MIN_ROWS, _SCAN_FACTOR)
        return out, qka, qk_off_a, meta, n_out

    def batch(self, items):
        """records.all(L, t, q) for each (t, q) in items: one Claims holding them all in order, and the index of the
        item each claim belongs to."""
        res = self._batch_stats(items)
        if res is None:
            return LG.Claims(0), np.zeros(0, _I8)
        out, qka, qk_off_a, meta, n_out = res
        P = len(self.PAIRS)
        keys_ = np.array(self.keys, _I8).reshape(-1, 2)
        nk = np.diff(qk_off_a)
        per_q = np.array([[t, float(q.a0), float(q.a1), q.qty] for _, t, q, _ in meta], float)
        own = np.repeat(np.repeat(np.arange(len(meta)), nk), P)
        sel = np.tile(self._SEL_IDX, n_out // P)
        spn = np.tile(self._SPN_IDX, n_out // P)
        tdq = np.array([np.nan if q.tday is None else float(q.tday) for _, _, q, _ in meta], float)
        cl = LG.Claims(n_out, extra={"tday": tdq[own]}, src=np.repeat(keys_[qka, 0], P), issued=per_q[own, 0], a0=per_q[own, 1],
                       a1=per_q[own, 2], qty=per_q[own, 3].astype(_I8), kind=LG.RECORD,
                       lclass=np.repeat(keys_[qka, 1], P), selector=sel, span=spn, stats=out)
        return cl, own.astype(_I8)

    def batch_encode(self, items, fr):
        """Fused Records.batch + encode(..., dtype=_F4) for questions(): skips allocating LG.Claims(n_out) and
        encodes directly from float64 stats into float32 claim matrix (bit-exact with batch + encode)."""
        if not _HAVE_NUMBA:
            rec, own = self.batch(items)
            if not len(rec):
                return np.zeros((0, C_FIELDS), _F4), np.zeros(0, _I8), np.zeros(0, _I8)
            X, sr = encode(self.L, rec, rec.issued, fr, dtype=_F4)
            return X, own, sr
        res = self._batch_stats(items)
        if res is None:
            return np.zeros((0, C_FIELDS), _F4), np.zeros(0, _I8), np.zeros(0, _I8)
        out, qka, qk_off_a, meta, n_out = res
        P = len(self.PAIRS)
        keys_ = np.array(self.keys, _I8).reshape(-1, 2)
        key_src = np.ascontiguousarray(keys_[:, 0], _I8)
        key_lc = np.ascontiguousarray(keys_[:, 1], _I8)
        nq = len(meta)
        q_t = np.array([t for _, t, _, _ in meta], float)
        q_a0 = np.array([float(q.a0) for _, _, q, _ in meta], float)
        q_a1 = np.array([float(q.a1) for _, _, q, _ in meta], float)
        q_qty = np.array([int(q.qty) for _, _, q, _ in meta], _I8)
        S = self.L.sources
        X = np.zeros((n_out, C_FIELDS), _F4)
        own = np.empty(n_out, _I8)
        src_out = np.empty(n_out, _I8)
        _encode_records_nb(out, qka, qk_off_a, q_t, q_a0, q_a1, q_qty, key_src, key_lc,
                           self._SEL_IDX, self._SPN_IDX, P, S.is_truth, S.dense, S.numeric, S.derived,
                           fr.vol, float(fr.sc[0]), X, own, src_out)
        return X, own, src_out

    def all(self, t, q):
        """records.all(L, t, q)."""
        return self.batch([(t, q)])[0]


_ORIG_RECORDS_BATCH = Records.batch


# ================================================================================================ questions

def _p(m, key, cls):
    v = m["params"][key]
    return v[cls] if isinstance(v, dict) else v


def draw_h(rng, m, cls, issue, L):
    """Horizon in rows (spec 6) and whether it is a block issue: world.draw_h, the one law (Task 14 fix round 1: a
    block draw past horizon_max is resampled among the next day's rows within it, not capped). cls is unused (the
    step decides it)."""
    from eventpfn import world as WD
    return WD.draw_h(rng, m, step_name(L), _tday_at(L, issue, issue))


def draw_question(rng, m, L, issue, step_class_=None):
    """A claims.Question at issue time `issue` (rows): horizon from draw_h, interval one row with probability
    interval_one[class], else the rest of the hour (sub-hourly), a day block (sub-daily) or 2-168 rows log-uniform,
    one of those applicable at random; the target with probability quantity_target, else a key shown row by row.
    Uses only the clock as known at the issue time; the Question carries its target row's day (tday)."""
    cls = step_class_ or step_class(L)
    h, block = draw_h(rng, m, cls, issue, L)
    rows = 1
    if rng.random() >= _p(m, "interval_one", cls):
        kinds = ["long"] + (["day"] if cls != "daily" else []) + (["hour"] if cls == "subhourly" else [])
        kind = kinds[int(rng.integers(len(kinds)))]
        first = issue + h - 1
        rpd = _rpd(L)
        if kind == "long":
            lo, hi = m["params"]["interval_long_rows"]
            rows = int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))
        elif kind == "hour":
            rph = max(1, rpd // 24)
            td = _tday_at(L, first, issue)
            pos = int(math.floor((td * 24 - math.floor(td * 24 + 1e-9)) * rph + 1e-6)) % rph
            rows = rph - pos
        else:
            td = _tday_at(L, first, issue)
            pos = int(math.floor((td - math.floor(td + 1e-9)) * rpd + 1e-6)) % rpd
            h += (rpd - pos) % rpd
            rows = rpd
    qty = 0
    ks = _keys_shown(L)
    if ks and rng.random() >= m["params"]["quantity_target"]:
        qty = int(ks[int(rng.integers(len(ks)))])
    a0 = int(issue) + int(h) - 1  # the target's own time, from the clock as known at the issue (the real calendar
    tday = _tday_at(L, a0, issue)  # replaces it at scoring, where it is known in advance)
    return LG.Question(int(issue), int(h), int(rows), qty, tday), block


def _interval_fc(L, look, srcs, a0, a1, t, agg, look1=None):
    """Per source: the latest visible (issued <= t) exact-interval forecast of [a0, a1), else (several rows) the
    aggregate of its latest visible one-row forecasts when they cover every row; nan when none."""
    n = len(srcs)
    out = np.full(n, np.nan)
    if not n:
        return out
    c = L.claims
    j = look(srcs, np.full(n, a0), np.full(n, a1), np.full(n, float(t)))
    out[j >= 0] = c.loc[j[j >= 0]]
    if a1 - a0 > 1:
        rr = np.arange(a0, a1)
        for i in np.flatnonzero(j < 0):
            jj = (look1 or look)(np.full(len(rr), srcs[i]), rr, rr + 1, np.full(len(rr), float(t)))
            if (jj >= 0).all():
                out[i] = LG.aggregate(c.loc[jj], agg)
    return out


def _spans(a, b, k):
    """At most CAP_SPANS consecutive spans covering rows [a, b), each about k rows."""
    n = b - a
    if n <= 0:
        return np.zeros((0, 2), _I8)
    ns = min(CAP_SPANS, max(1, -(-n // k)))
    e = np.unique(np.round(np.linspace(a, b, ns + 1)).astype(_I8))
    return np.column_stack([e[:-1], e[1:]])


def _at(a, j):
    """a[j] where j >= 0, nan where j < 0 (no claim found). A window with no claims at all (a pass ending before a
    real-series world's first issue) has only j < 0, and a[0] would not exist."""
    if not len(a):
        return np.full(np.shape(j), np.nan)
    return np.where(j >= 0, a[np.maximum(j, 0)], np.nan)


def _coarse_claims(L, cand, srcs, a, b, t, fr, qty, acc, q, target, k):
    """Per source and span of [a, b): the aggregate of its latest visible one-row forecasts there."""
    c = L.claims
    sp = _spans(a, b, k)
    if not len(sp) or not len(srcs):
        return
    rows = np.arange(a, b)
    agg = L.sources.agg[qty]
    ns, nr = len(srcs), len(rows)
    j = cand(np.repeat(srcs, nr), np.tile(rows, ns), np.tile(rows + 1, ns), float(t))
    loc, iss = _at(c.loc, j), _at(c.issued, j)
    st = (np.arange(ns)[:, None] * nr + (sp[:, 0] - a)[None, :]).ravel()
    ln = np.tile(sp[:, 1] - sp[:, 0], ns)
    vals = _seg_agg(loc, st, ln, agg)
    _, _, _, last_iss = _seg_nb(iss, st, ln, False)
    keep = np.isfinite(vals)
    if not keep.any():
        return
    n = int(keep.sum())
    s_ = np.repeat(srcs, len(sp))[keep]
    a0 = np.tile(sp[:, 0], ns)[keep]
    a1 = np.tile(sp[:, 1], ns)[keep]
    li = last_iss[keep]
    X = _rows(n, "forecast")
    _src_facts(X, L, s_)
    _qty(X, fr, np.full(n, qty))
    _times(X, li, a0, a1, float(t))
    _lead(X, (a0 + 1) - li, np.full(n, -1))
    _put(X, "loc", _framed(vals[keep], fr, np.full(n, qty)), "has_loc")
    acc.add(X, q, s_, target)


@_njit
def _expand_q1_nb(s_pool, s_off, r0_a, r1_a, t_a, qi_a, tg_a, total):
    """Expand batched one-row query specs (srcs x [r0, r1)) into flat arrays for Lookup.one in one pass."""
    os = np.empty(total, np.int64)
    oa0 = np.empty(total, np.int64)
    oa1 = np.empty(total, np.int64)
    ot = np.empty(total, np.float64)
    oown = np.empty(total, np.int64)
    otg = np.empty(total, np.bool_)
    p = 0
    for k in range(len(r0_a)):
        a = s_off[k]
        b = s_off[k + 1]
        r0 = r0_a[k]
        r1 = r1_a[k]
        tk = t_a[k]
        qk = qi_a[k]
        tgk = tg_a[k]
        for i in range(a, b):
            sv = s_pool[i]
            for r in range(r0, r1):
                os[p] = sv
                oa0[p] = r
                oa1[p] = r + 1
                ot[p] = tk
                oown[p] = qk
                otg[p] = tgk
                p += 1
    return os, oa0, oa1, ot, oown, otg


@_njit
def _expand_iv_nb(s_pool, s_off, a0_a, a1_a, t_a, qi_a, tg_a, total):
    """Expand batched exact-interval query specs (srcs, a0, a1) into flat arrays in one pass."""
    os = np.empty(total, np.int64)
    oa0 = np.empty(total, np.int64)
    oa1 = np.empty(total, np.int64)
    ot = np.empty(total, np.float64)
    oown = np.empty(total, np.int64)
    otg = np.empty(total, np.bool_)
    p = 0
    for k in range(len(a0_a)):
        a = s_off[k]
        b = s_off[k + 1]
        v0 = a0_a[k]
        v1 = a1_a[k]
        tk = t_a[k]
        qk = qi_a[k]
        tgk = tg_a[k]
        for i in range(a, b):
            os[p] = s_pool[i]
            oa0[p] = v0
            oa1[p] = v1
            ot[p] = tk
            oown[p] = qk
            otg[p] = tgk
            p += 1
    return os, oa0, oa1, ot, oown, otg


def _expand_q1(reqs):
    if not reqs:
        return None
    if _HAVE_NUMBA:
        s_pool = np.concatenate([r[0] for r in reqs]).astype(_I8)
        s_off = np.empty(len(reqs) + 1, _I8)
        s_off[0] = 0
        np.cumsum([len(r[0]) for r in reqs], out=s_off[1:])
        r0_a = np.array([r[1] for r in reqs], _I8)
        r1_a = np.array([r[2] for r in reqs], _I8)
        t_a = np.array([r[3] for r in reqs], float)
        qi_a = np.array([r[4] for r in reqs], _I8)
        tg_a = np.array([r[5] for r in reqs], bool)
        total = int(np.sum((s_off[1:] - s_off[:-1]) * (r1_a - r0_a)))
        return _expand_q1_nb(s_pool, s_off, r0_a, r1_a, t_a, qi_a, tg_a, total)
    s_l, a0_l, a1_l, t_l, o_l, tg_l = [], [], [], [], [], []
    for srcs, r0, r1, t, qi, tg in reqs:
        rr = np.arange(r0, r1, dtype=_I8)
        ns, nr = len(srcs), len(rr)
        s_l.append(np.repeat(srcs, nr))
        a0_l.append(np.tile(rr, ns))
        a1_l.append(np.tile(rr + 1, ns))
        t_l.append(np.full(ns * nr, float(t)))
        o_l.append(np.full(ns * nr, qi, _I8))
        tg_l.append(np.full(ns * nr, tg, bool))
    return (np.concatenate(s_l), np.concatenate(a0_l), np.concatenate(a1_l),
            np.concatenate(t_l), np.concatenate(o_l), np.concatenate(tg_l))


def _expand_iv(reqs):
    if not reqs:
        return None
    if _HAVE_NUMBA:
        s_pool = np.concatenate([r[0] for r in reqs]).astype(_I8)
        s_off = np.empty(len(reqs) + 1, _I8)
        s_off[0] = 0
        np.cumsum([len(r[0]) for r in reqs], out=s_off[1:])
        a0_a = np.array([r[1] for r in reqs], _I8)
        a1_a = np.array([r[2] for r in reqs], _I8)
        t_a = np.array([r[3] for r in reqs], float)
        qi_a = np.array([r[4] for r in reqs], _I8)
        tg_a = np.array([r[5] for r in reqs], bool)
        return _expand_iv_nb(s_pool, s_off, a0_a, a1_a, t_a, qi_a, tg_a, int(s_off[-1]))
    s_l, a0_l, a1_l, t_l, o_l, tg_l = [], [], [], [], [], []
    for srcs, a0, a1, t, qi, tg in reqs:
        n = len(srcs)
        s_l.append(srcs)
        a0_l.append(np.full(n, a0, _I8))
        a1_l.append(np.full(n, a1, _I8))
        t_l.append(np.full(n, float(t)))
        o_l.append(np.full(n, qi, _I8))
        tg_l.append(np.full(n, tg, bool))
    return (np.concatenate(s_l), np.concatenate(a0_l), np.concatenate(a1_l),
            np.concatenate(t_l), np.concatenate(o_l), np.concatenate(tg_l))


def questions(rng, m, L, t_end, cfg, passmem=None, given=None, truth=None, world=None):
    """The question keys of the pass ending at t_end (module doc and PASS_CONTRACT.md). passmem: the dict from
    build(L, t_end, cfg) (its lead classes; recomputed when not given). given: a list of (claims.Question, is a
    block issue) to use instead of drawing them (tests, scoring). truth: the world's truth for the targets (default
    L.truth; make_pass passes the world's when L is already a window). world: the whole world claim set, for the noise
    target q_err_corr (default L's own parent world when L is a window claim set, else L)."""
    from eventpfn import derived as DV
    if cfg.get("rerun"):
        raise NotImplementedError("re-run targets need Task 16 (rerun.targets)")
    t_end = int(t_end)
    L0 = L  # targets come from the whole world; every input from the claims issued by t_end (window_claim_set)
    Y = L.truth if truth is None else np.asarray(truth, float).reshape(-1, np.shape(truth)[-1])
    L = passmem.pop("_lw", None) if passmem is not None else None
    if L is None:
        L = window_claim_set(L0, t_end)
    tail = int(cfg["tail"])
    t0 = t_end - tail
    nq = int(cfg["n_questions"])
    S, c = L.sources, L.claims
    fc = getattr(L, "_frame_t0", None)
    fr = fc[1] if fc is not None and fc[0] == t0 else Frames(L, t0)
    L._frame_t0 = (t0, fr)
    clock = day_clock(L)
    lcs = list(passmem["lclasses"]) if passmem is not None else _lead_classes(L, t0)
    ts = _truth_src(L)
    cls = step_class(L)
    # issue rows: the last one always, the rest drawn from the other tail rows
    if given is None:
        cand_t = np.arange(max(t0 + 1, 1), t_end)
        k = min(nq - 1, len(cand_t))
        pick = np.sort(rng.choice(cand_t, size=k, replace=False)) if k > 0 else np.zeros(0, _I8)
        issues = np.r_[pick, t_end].astype(_I8)
        qs = [draw_question(rng, m, L, int(t), cls) for t in issues]
    else:  # a question without its target time gets the clock as known at its issue
        qs = [(q if q.tday is not None else dataclasses.replace(q, tday=float(_tday_at(L, [q.a0], q.issue)[0])),
               bool(b)) for q, b in given]
    Q = len(qs)
    recs = Records(L, window=int(cfg["n_native"]))
    fc_cand = _forecast_cands(L)
    fc_cand = fc_cand[c.a0[fc_cand] > t0]  # questions read forecasts of rows after t0 only
    look_all = Lookup(L, fc_cand)
    one = Lookup(L, fc_cand[(c.a1[fc_cand] - c.a0[fc_cand]) == 1])
    sd = _sd(L)
    rec_items, ldq = [], []
    lead_first = _lead_first(L)
    last_idx = np.r_[-1, np.maximum.accumulate(np.where(np.isfinite(L.truth[0]), np.arange(L.N), -1))] if L.N else \
        np.array([-1])
    tx = np.flatnonzero(_text_mask(L))
    P1 = RC.periods(L)[0]
    k_mid = ST.tiers(step_name(L))[0]
    have = {nm: i for i, nm in enumerate(S.name)}
    ld = {have[n] for n in ("last", "drift") if n in have}
    acc = _Acc()
    q_issue, q_about, q_lead = np.zeros(Q), np.zeros(Q), np.zeros(Q, _I8)
    q_fc = np.full((Q, len(S)), np.nan, _F4)
    z = np.full((Q, 1), np.nan, _F4)
    led = {"idx": [], "own": [], "t": [], "tg": []}  # claim set claims, encoded together
    extra = {"cl": [], "own": [], "t": [], "tg": []}  # claims made here (records, last and drift)
    lastv = {"v": [], "r": [], "t": [], "q": [], "own": []}

    def put(idx, qi, t, tg):
        if len(idx):
            led["idx"].append(idx)
            led["own"].append(np.full(len(idx), qi))
            led["t"].append(np.full(len(idx), float(t)))
            led["tg"].append(np.full(len(idx), tg))

    def put_c(cl, qi, t, tg):
        if len(cl):
            extra["cl"].append(cl)
            extra["own"].append(np.full(len(cl), qi))
            extra["t"].append(np.full(len(cl), float(t)))
            extra["tg"].append(np.full(len(cl), tg))

    q1_reqs = []  # one-row lookups: (srcs, r0, r1, t, qi, tg)
    qa_reqs = []  # exact-interval lookups: (srcs, a0, a1, t, qi, tg)
    qfc_reqs = []  # q_fc lookups: (nd, a0, a1, t, qi, False)
    coarse_reqs = []  # batched coarse claims (runs one Lookup + _seg_agg per agg kind instead of 1 per question)

    srcs_q, nd_q = {}, {}
    for qty in {qq.qty for qq, _ in qs}:
        srcs_q[qty] = np.array([s for s in range(len(S)) if S.numeric[s] and not S.is_truth[s] and S.qty[s] == qty
                                and s not in ld], _I8)
        nd_q[qty] = np.array([s for s in srcs_q[qty] if not S.derived[s]], _I8)
    # Pre-split all text claims (including watch) by quantity for O(log n) visibility slices
    tx_qmap = {}
    if len(tx):
        tx_qty = c.qty[tx]
        op_all_q = RC.open_mask(c)
        for qv in {qq.qty for qq, _ in qs}:
            tq = tx[tx_qty == qv]
            if len(tq):
                iq = c.issued[tq]
                tx_qmap[qv] = (tq, iq, bool(len(iq) < 2 or not (iq[1:] < iq[:-1]).any()), bool(op_all_q[tq].any()))
    _empty_tx = np.zeros(0, _I8)
    # Pre-sort lead_first and extract last/drift ids once per pass (replaces 64 calls to _at_question)
    lf_items = sorted((lc, t_) for lc, t_ in lead_first.items() if lc >= 1)
    ld_s_id = have.get("last", -1)
    dr_s_id = have.get("drift", -1)
    y0_truth = L.truth[0]
    N_L = L.N
    ldq_s, ldq_a0, ldq_a1, ldq_loc, ldq_lead, ldq_lc, ldq_t, ldq_own = [], [], [], [], [], [], [], []
    for qi, (qq, block) in enumerate(qs):
        t = int(qq.issue)
        a0, a1, qty = int(qq.a0), int(qq.a1), qq.qty
        q_issue[qi] = clock(float(t), float(t))
        q_about[qi] = qq.tday + 0.5 * (a1 - a0) * sd  # the target's midpoint on its own clock
        q_lead[qi] = lead_index(lcs, qq.h)
        srcs, nd = srcs_q[qty], nd_q[qty]
        # target rows (each source's latest visible forecast of each row), coarse beyond CAP_ROWS; exact intervals
        r_hi = min(a1, a0 + CAP_ROWS)
        if len(srcs) and r_hi > a0:
            q1_reqs.append((srcs, a0, r_hi, float(t), qi, True))
        if a1 - a0 > CAP_ROWS and len(srcs):
            coarse_reqs.append((srcs, a0 + CAP_ROWS, a1, t, qty, qi, True))
        if a1 - a0 > 1 and len(srcs):
            qa_reqs.append((srcs, a0, a1, float(t), qi, True))
        # last and drift at the question's horizon (fast inline equivalent of _at_question + k_ filter)
        if qty == 0 and ld:
            u_ld = 0 if t < 0 else (N_L if t > N_L else t)
            j_ld = int(last_idx[u_ld])
            if j_ld >= 0:
                h_ld = int(qq.h)
                lcq = -1
                best_d = 1 << 60
                for lc_v, t_v in lf_items:
                    if t_v <= t:
                        if lc_v == h_ld:
                            lcq = lc_v
                            break
                        d_v = abs(lc_v - h_ld)
                        if d_v < best_d:
                            best_d = d_v
                            lcq = lc_v
                n_r = min(int(qq.rows), CAP_ROWS)
                has_iv = int(qq.rows) > 1
                a0_list = list(range(a0, a0 + n_r))
                a1_list = list(range(a0 + 1, a0 + n_r + 1))
                if has_iv:
                    a0_list.append(a0)
                    a1_list.append(a0 + int(qq.rows))
                n_em = len(a0_list)
                tf_ld = float(t)
                if ld_s_id >= 0:
                    v_l = float(y0_truth[j_ld])
                    ldq_s.extend([ld_s_id] * n_em)
                    ldq_a0.extend(a0_list)
                    ldq_a1.extend(a1_list)
                    ldq_loc.extend([v_l] * n_em)
                    ldq_lead.extend([x + 1 - tf_ld for x in a0_list])
                    ldq_lc.extend([lcq] * n_em)
                    ldq_t.extend([tf_ld] * n_em)
                    ldq_own.extend([qi] * n_em)
                if dr_s_id >= 0 and j_ld >= 1 and math.isfinite(float(y0_truth[j_ld - 1])):
                    v_d = 2.0 * float(y0_truth[j_ld]) - float(y0_truth[j_ld - 1])
                    ldq_s.extend([dr_s_id] * n_em)
                    ldq_a0.extend(a0_list)
                    ldq_a1.extend(a1_list)
                    ldq_loc.extend([v_d] * n_em)
                    ldq_lead.extend([x + 1 - tf_ld for x in a0_list])
                    ldq_lc.extend([lcq] * n_em)
                    ldq_t.extend([tf_ld] * n_em)
                    ldq_own.extend([qi] * n_em)
        # the path: rows the question's issue does not yet know, before the target
        pa0 = max(t, a0 - CAP_ROWS)
        if len(srcs) and a0 > pa0:
            q1_reqs.append((srcs, pa0, a0, float(t), qi, False))
        if a0 - CAP_ROWS > t and len(srcs):
            coarse_reqs.append((srcs, t, a0 - CAP_ROWS, t, qty, qi, False))
        # statements about the target and about one short period after it
        txi = tx_qmap.get(qty)
        if txi is not None:
            tq_v, iq_v, is_s_v, has_op_v = txi
            v = tq_v[:int(iq_v.searchsorted(t, "right"))] if is_s_v else tq_v[iq_v <= t]
        else:
            v = _empty_tx
            has_op_v = False
        if len(v):
            ve = RC.cover_end(L, v, t) if has_op_v else c.a1[v]  # open alert: in force until thread supersedes it
            ov = (c.a0[v] < a1) & (ve > a0)
            for idx, tg in ((v[ov], True), (v[~ov & (c.a0[v] < a1 + P1) & (ve > a1)], False)):
                if len(idx):
                    put(idx[np.lexsort((idx, c.issued[idx]))][-CAP_STATEMENTS:], qi, t, tg)
        rec_items.append((t, qq))
        # the last 8 values
        lr0 = max(0, t - N_LAST)
        lr1 = min(t, N_L)
        if lr1 > lr0:
            n_lr = lr1 - lr0
            lastv["v"].append(L.truth[qty, lr0:lr1])
            lastv["r"].extend(range(lr0, lr1))
            lastv["t"].extend([float(t)] * n_lr)
            lastv["q"].extend([qty] * n_lr)
            lastv["own"].extend([qi] * n_lr)
        # q_fc (after the loop) and the target
        agg = S.agg[qty]
        if len(nd):
            qfc_reqs.append((nd, a0, a1, float(t), qi, False))
        if a1 <= Y.shape[1]:
            val = LG.aggregate(Y[qty, a0:a1], agg)
            if cfg.get("frame", "level") == "question" and qty == 0:
                cen, scl = question_frame(L, qq, t0, look_all=look_all, one=one, lcs=lcs, window=int(cfg["n_native"]))
            else:
                cen, scl = fr.med[qty], fr.sc[qty]
            z[qi, 0] = (val - cen) / scl
    # the lookups of every question at once (a selection: each answer depends on its own query only)
    for reqs, exp_fn, look in ((q1_reqs, _expand_q1, one), (qa_reqs, _expand_iv, look_all)):
        if reqs:
            s_, a0_, a1_, t_, own_, tg_ = exp_fn(reqs)
            j = look(s_, a0_, a1_, t_)
            ok = j >= 0
            led["idx"].append(j[ok])
            led["own"].append(own_[ok])
            led["t"].append(t_[ok])
            led["tg"].append(tg_[ok])
    if qfc_reqs:
        s_, a0_, a1_, t_, own, _ = _expand_iv(qfc_reqs)
        j = look_all(s_, a0_, a1_, t_)
        val = _at(c.loc, j)
        miss = np.flatnonzero((j < 0) & (a1_ - a0_ > 1))
        if len(miss):  # several rows and no exact claim: the aggregate of one-row forecasts covering every row
            ln = (a1_ - a0_)[miss].astype(_I8)
            rr = np.repeat(a0_[miss], ln) + (np.arange(ln.sum()) - np.repeat(np.r_[0, np.cumsum(ln)[:-1]], ln))
            jj = one(np.repeat(s_[miss], ln), rr, rr + 1, np.repeat(t_[miss], ln))
            lv = _at(c.loc, jj)
            st = np.r_[0, np.cumsum(ln)[:-1]].astype(_I8)
            for qty in np.unique([qs[o][0].qty for o in own[miss]]):
                m_ = np.array([qs[o][0].qty == qty for o in own[miss]])
                ag, cnt, _ = _seg_agg(lv, st[m_], ln[m_], S.agg[qty], full=True)
                val[miss[m_]] = np.where(cnt == ln[m_], ag, np.nan)
        qq_ = np.array([qs[o][0].qty for o in own], _I8)
        q_fc[own, s_] = _framed(val, fr, qq_)
    # Batched coarse claims: one Lookup + _seg_agg per agg kind instead of 1 per question (exact same claim order)
    if coarse_reqs:
        c_s, c_r, c_t = [], [], []
        seg_st, seg_ln, seg_s, seg_a0, seg_a1, seg_t, seg_qty, seg_q, seg_tg, seg_agg = [], [], [], [], [], [], [], [], [], []
        off_c = 0
        for srcs_c, a_c, b_c, t_c, qty_c, qi_c, tg_c in coarse_reqs:
            sp = _spans(a_c, b_c, k_mid)
            if not len(sp):
                continue
            rows_c = np.arange(a_c, b_c, dtype=_I8)
            ns_c, nr_c, nsp_c = len(srcs_c), len(rows_c), len(sp)
            c_s.append(np.repeat(srcs_c, nr_c))
            c_r.append(np.tile(rows_c, ns_c))
            c_t.append(np.full(ns_c * nr_c, float(t_c)))
            st_c = off_c + (np.arange(ns_c, dtype=_I8)[:, None] * nr_c + (sp[:, 0] - a_c)[None, :]).ravel()
            ln_c = np.tile(sp[:, 1] - sp[:, 0], ns_c)
            n_seg = ns_c * nsp_c
            seg_st.append(st_c)
            seg_ln.append(ln_c)
            seg_s.append(np.repeat(srcs_c, nsp_c))
            seg_a0.append(np.tile(sp[:, 0], ns_c))
            seg_a1.append(np.tile(sp[:, 1], ns_c))
            seg_t.append(np.full(n_seg, float(t_c)))
            seg_qty.append(np.full(n_seg, qty_c, _I8))
            seg_q.append(np.full(n_seg, qi_c, _I8))
            seg_tg.append(np.full(n_seg, tg_c, bool))
            seg_agg.extend([S.agg[qty_c]] * n_seg)
            off_c += ns_c * nr_c
        if c_s:
            cs_a = np.concatenate(c_s)
            cr_a = np.concatenate(c_r)
            ct_a = np.concatenate(c_t)
            jj_c = one(cs_a, cr_a, cr_a + 1, ct_a)
            loc_c, iss_c = _at(c.loc, jj_c), _at(c.issued, jj_c)
            st_a = np.concatenate(seg_st).astype(_I8)
            ln_a = np.concatenate(seg_ln).astype(_I8)
            uniq_agg = sorted(set(seg_agg))
            if len(uniq_agg) == 1:
                vals_c = _seg_agg(loc_c, st_a, ln_a, uniq_agg[0])
            else:
                agg_a = np.array(seg_agg, dtype=object)
                vals_c = np.full(len(st_a), np.nan)
                for ag_v in uniq_agg:
                    m_ag = agg_a == ag_v
                    vals_c[m_ag] = _seg_agg(loc_c, st_a[m_ag], ln_a[m_ag], ag_v)
            _, _, _, last_iss_c = _seg_nb(iss_c, st_a, ln_a, False)
            keep_c = np.isfinite(vals_c)
            if keep_c.any():
                n_k = int(keep_c.sum())
                s_k = np.concatenate(seg_s)[keep_c]
                a0_k = np.concatenate(seg_a0)[keep_c]
                a1_k = np.concatenate(seg_a1)[keep_c]
                t_k = np.concatenate(seg_t)[keep_c]
                qty_k = np.concatenate(seg_qty)[keep_c]
                q_k = np.concatenate(seg_q)[keep_c]
                tg_k = np.concatenate(seg_tg)[keep_c]
                li_k = last_iss_c[keep_c]
                Xc = _rows(n_k, "forecast")
                _src_facts(Xc, L, s_k)
                _qty(Xc, fr, qty_k)
                _times(Xc, li_k, a0_k, a1_k, t_k)
                _lead(Xc, (a0_k + 1) - li_k, np.full(n_k, -1, _I8))
                _put(Xc, "loc", _framed(vals_c[keep_c], fr, qty_k), "has_loc")
                acc.add(Xc, q_k, s_k, tg_k)
    # the target spec, one claim per question
    qa = np.array([[qq.issue, qq.a0, qq.a1, qq.h, qq.qty, b] for qq, b in qs], float)
    X = _rows(Q, "target")
    _qty(X, fr, qa[:, 4].astype(_I8))
    _times(X, qa[:, 0], qa[:, 1], qa[:, 2], qa[:, 0])
    _lead(X, qa[:, 3], np.where(qa[:, 5] > 0, LG.BLOCK, qa[:, 3]).astype(_I8))
    acc.add(X, np.arange(Q), -1, False)
    if led["idx"]:
        idx = np.concatenate(led["idx"])
        X, sr = encode(L, c, np.concatenate(led["t"]), fr, idx, dtype=_F4)
        acc.add(X, np.concatenate(led["own"]), sr, np.concatenate(led["tg"]))
    if ldq_s:  # last and drift, encoded as forecasts at the question's issue
        s_ = np.array(ldq_s, _I8)
        a0_ = np.array(ldq_a0, _I8)
        a1_ = np.array(ldq_a1, _I8)
        loc_ = np.array(ldq_loc, float)
        lead_ = np.array(ldq_lead, float)
        lc_ = np.array(ldq_lc, _I8)
        t_ = np.array(ldq_t, float)
        own = np.array(ldq_own, _I8)
        n = len(s_)
        X = _rows(n, "forecast")
        _src_facts(X, L, s_)
        _qty(X, fr, np.zeros(n, _I8))
        _times(X, t_, a0_, a1_, t_)
        _lead(X, lead_, lc_)
        _put(X, "loc", _framed(loc_, fr, np.zeros(n, _I8)), "has_loc")
        acc.add(X, own, s_, True)
    if extra["cl"]:
        X, sr = encode(L, LG.Claims.concat(extra["cl"]), np.concatenate(extra["t"]), fr, dtype=_F4)
        acc.add(X, np.concatenate(extra["own"]), sr, np.concatenate(extra["tg"]))
    if rec_items:  # records, all questions at once (fused batch + encode skips intermediate LG.Claims unless patched)
        if _HAVE_NUMBA and type(recs).batch is _ORIG_RECORDS_BATCH and "batch" not in recs.__dict__:
            X, own, sr = recs.batch_encode(rec_items, fr)
            if len(X):
                acc.add(X, own, sr, False)
        else:
            rec, own = recs.batch(rec_items)
            if len(rec):
                X, sr = encode(L, rec, rec.issued, fr, dtype=_F4)
                acc.add(X, own, sr, False)
    if lastv["v"]:
        qv = np.array(lastv["q"], _I8)
        X = encode_values(np.concatenate(lastv["v"]), np.array(lastv["r"], _I8), np.array(lastv["t"], float), fr,
                          qv, ts[qv], "last", L, dtype=_F4)
        acc.add(X, np.array(lastv["own"], _I8), ts[qv], False)
    claim, owner, src, tgt = acc.out(cfg.get("clamp"))
    out = {"q_issue": q_issue, "q_about": q_about, "q_claim": claim, "q_owner": owner, "q_src": src,
           "q_target": tgt, "q_lead": q_lead, "q_fc": q_fc, "z": z, "zmask": np.isfinite(z),
           "q_question": [qq for qq, _ in qs]}
    if _need_err_corr(cfg):
        W0 = world if world is not None else getattr(L0, "_parent", (L0,))[0]
        ec = _q_err_corr(W0, L, [qq for qq, _ in qs], q_lead, lcs)
        if ec is not None:
            out["q_err_corr"] = ec
    return out


def _need_err_corr(cfg):
    """Whether the pass needs q_err_corr: skipped when a training config disables both noise loss and evidence."""
    if cfg.get("evidence", "off") != "off":
        return True
    loss = cfg.get("loss")
    if loss is None:
        return True
    return float(loss.get("noise", 0.0)) > 0.0


def _q_err_corr(L0, L, qs, q_lead, lcs):
    """q_err_corr (Q, S, S): the noise target per question (Task 14 fix round 1), world.err_corr_q on the whole
    world L0 at each question's lead class, over L's sources by name; None when L0.meta has no err_corr (real data
    at scoring)."""
    if not L0.meta.get("err_corr"):
        return None
    from eventpfn import world as WD
    return WD.err_corr_q(L0, qs, [lcs[int(i)] for i in q_lead], names=list(L.sources.name))


def _err_corr(L, lcs):
    """err_corr (S, S, Lc) from L.meta["err_corr"] = {"src": names, "lclass": classes, "corr": (n, n, l)} (Task 14's
    world.labels), mapped by source name and lead class; None when the world has none (real data)."""
    e = L.meta.get("err_corr")
    if not isinstance(e, dict):
        return None
    names = list(e["src"])
    lc = list(e["lclass"])
    corr = np.asarray(e["corr"], float)
    S = L.sources
    out = np.full((len(S), len(S), len(lcs)), np.nan, _F4)
    pos = [names.index(nm) if nm in names else -1 for nm in S.name]
    for li, l in enumerate(lcs):
        if l not in lc:
            continue
        k = lc.index(l)
        for i, pi in enumerate(pos):
            for j, pj in enumerate(pos):
                if pi >= 0 and pj >= 0:
                    out[i, j, li] = corr[pi, pj, k]
    return out


def question_frame(L, question, t0=None, look_all=None, one=None, lcs=None, window=None):
    """(centre, scale), spec 5.7's candidate: the median of the non-derived numeric sources' most recent visible
    forecasts of the target interval, and 1.4826 x the median |visible outcome error of that consensus| over the
    window's rows (one per row, the latest-issued claim's) at the question's lead class, floored at 0.001 of the
    window scale; the window frame (frame(L, t0)) without such a forecast or with fewer than 16 such outcomes.
    look_all, one, lcs: the pass's Lookups and lead classes (questions passes them; built here when not given).
    window: the records window (the native window, cfg["n_native"])."""
    t = float(question.issue)
    t0 = int(math.floor(t)) if t0 is None else int(t0)
    med, sc = frame(L, t0, question.qty)
    if question.qty != 0:
        return med, sc
    S, c = L.sources, L.claims
    nd = np.array([s for s in range(len(S)) if S.numeric[s] and not S.derived[s] and not S.is_truth[s]
                   and S.qty[s] == 0], _I8)
    if not len(nd):
        return med, sc
    if look_all is None or one is None:
        fc = _forecast_cands(L)
        look_all, one = Lookup(L, fc), Lookup(L, fc[(c.a1[fc] - c.a0[fc]) == 1])
    f = _interval_fc(L, look_all, nd, int(question.a0), int(question.a1), t, S.agg[0], one)
    f = f[np.isfinite(f)]
    if not len(f):
        return med, sc
    cen = float(np.median(f))
    lcs = list(lcs) if lcs is not None else _lead_classes(L, t0)
    lc = lcs[lead_index(lcs, question.h)]
    W = RC._window(L, window)
    u = int(math.floor(t))
    oc = getattr(L, "_qf_outcomes", None)
    if oc is None or oc[0] is not c or oc[1] != len(c):
        oc = (c, len(c), np.flatnonzero((c.kind == LG.OUTCOME) & (c.qty == 0) & np.isfinite(c.err_consensus)
                                     & (c.a1 - c.a0 == 1)))
        L._qf_outcomes = oc
    o = oc[2]
    o = o[(c.issued[o] <= t) & (c.lclass[o] == lc) & (c.a0[o] >= u - W)]
    if not len(o):
        return med, sc
    o = o[np.lexsort((o, c.issued[c.ref[o]], c.a0[o]))]
    r = c.a0[o]
    o = o[np.r_[r[1:] != r[:-1], True]]
    if len(o) < 16:
        return med, sc
    scl = 1.4826 * float(np.median(np.abs(c.err_consensus[o])))
    return cen, max(scl, 1e-3 * sc)


# ================================================================================================ dropout on the window

_ERR_FIELDS = ("kind", "qty", "a0", "a1", "loc", "src", "lclass", "issued")  # what world.errors reads


class _WorldView:
    """The parts of a world _WorldDrop reads besides claims and sources (truth, tday, step, meta), without a reference
    to the world."""

    def __init__(self, L):
        self.truth, self.tday, self.step, self.meta = L.truth, L.tday, L.step, L.meta

    @property
    def N(self):
        return self.truth.shape[1]

    @property
    def Q(self):
        return self.truth.shape[0]


class _LazyWorld:
    """Lazy stand-in for the reduced world as world.err_corr_q reads it: builds claims (and full-world bg if
    truncated) only when .claims is accessed."""

    def __init__(self, Lview, wd, Sp, src_map, gone_m, ls, meta, bg, bg_full_fn):
        self.truth, self.sources, self.tday, self.step, self.meta = Lview.truth, Sp, Lview.tday, Lview.step, meta
        self._args = (wd, src_map, gone_m, ls, bg, bg_full_fn)
        self._claims = None

    @property
    def N(self):
        return self.truth.shape[1]

    @property
    def claims(self):
        if self._claims is None:
            wd, src_map, gone_m, ls, bg, bg_full_fn = self._args
            self._args = None
            ec = LG.Claims.__new__(LG.Claims)
            ec.extra = {}
            if self.meta.get("err_corr"):
                if bg_full_fn is not None:
                    bg = bg_full_fn()
                nbg = len(bg)
                E = wd.err_claims()
                em = ~gone_m[E["src"]]
                if ls is not None:
                    S = wd.S
                    em &= ~(S.derived[E["src"]] & (E["lclass"] >= 0) & ~np.isin(E["lclass"], ls))
                for f in _ERR_FIELDS:
                    a = E[f][em]
                    if f == "src":
                        a = src_map[a]
                    setattr(ec, f, np.concatenate([a, getattr(bg, f)]) if nbg else a)
            else:
                for f in _ERR_FIELDS:
                    setattr(ec, f, np.zeros(0, LG.FIELDS[f][0]))
            self._claims = ec
        return self._claims


class _WorldDrop:
    """What drop_window keeps of one world across its passes (cached on the world, keyed on its claims like the
    other world caches): the issue order, the lead classes of each target source, the consensus matrix of every
    answered claim (claims.consensus_matrix, one row per claim), the members' one-row statements (bg's inputs),
    world-level phase/dayclass/first_use/series caches, and the claims world.errors reads."""

    def __init__(self, L):
        c, S = L.claims, L.sources
        # what is read of the world besides its claims and sources, not the world itself: the world holds this cache,
        # so a reference back would make a cycle that keeps a finished world alive until the cyclic GC runs
        self.c, self.S, self.L = c, S, _WorldView(L)
        self.NL = len(c)
        order = _issue_perm(L)  # the permutation only: the drop path never reads the sorted copy
        self.order = np.arange(self.NL, dtype=_I8) if order is None else order
        self.iss_sorted = c.issued[self.order]
        self.nonout = c.kind != LG.OUTCOME
        # what drop_window does not cover: records (derived.add rebuilds them) and references from non-outcomes
        self.unsupported = bool((c.kind == LG.RECORD).any() or (c.ref[self.nonout] >= 0).any())
        self.stmt = c.kind == LG.STATEMENT
        self.targets = [s for s in range(len(S)) if S.numeric[s] and not S.derived[s] and not S.is_truth[s]
                        and S.qty[s] == 0]
        m = self.stmt & (c.qty == 0) & (c.lclass >= 0)
        tl = {s: set() for s in self.targets}
        if self.targets and m.any():
            tmask = np.zeros(len(S), bool)
            tmask[self.targets] = True
            mt = m & tmask[c.src]
            if mt.any():
                ss, ll = c.src[mt], c.lclass[mt]
                lmax = int(ll.max()) + 1
                grid = np.zeros((len(S), lmax), bool)
                grid[ss, ll] = True
                for s_ in self.targets:
                    tl[s_] = set(np.flatnonzero(grid[s_]).tolist())
        self.target_lcs = tl  # derived.lead_set's classes, per target source
        no = self.nonout
        self.all_fill_c = set()
        for name_, (dt_, w_, fill_) in LG.FIELDS.items():
            if name_ in ("src", "issued", "a0", "a1", "loc", "lead", "lclass", "content"):
                continue
            arr_ = getattr(c, name_)
            sub_ = arr_[no] if len(arr_) else arr_
            if dt_ == bool:
                if not sub_.any():
                    self.all_fill_c.add(name_)
            elif dt_ == _I8:
                if not (sub_ != fill_).any():
                    self.all_fill_c.add(name_)
            else:
                if not (~np.isnan(sub_)).any():
                    self.all_fill_c.add(name_)
        self.has_content = (~np.isnan(c.content)).any(1)
        self.t_max = None
        self.one_rows = None
        self._ms = None
        self._err = None
        # Reuse consensus_matrix computed in derived.add when present
        cc = getattr(L, "_cons_cache", None)
        self._pre_cons = cc[2:] if (cc is not None and cc[0] is c and cc[1] == len(c)) else None
        self._phase_dayc = None
        self._fu = None
        self._ser = None
        self._serx = None
        self._ser_ord = {}
        self._ser_tmax = -1
        self._tie = None

    def phase_dayc(self):
        if self._phase_dayc is None:
            N = self.L.N
            rows = np.arange(N, dtype=_I8)
            self._phase_dayc = ((RC.phase_of(self.L, rows), RC.dayclass_of(self.L, rows))
                                if N else (np.zeros(0, _I8), np.zeros(0, _I8)))
        return self._phase_dayc

    def tie_units(self):
        if self._tie is None:
            Ltmp = LG.ClaimSet.__new__(LG.ClaimSet)
            Ltmp.truth, Ltmp.claims, Ltmp.sources = self.L.truth, self.c, self.S
            Ltmp.tday, Ltmp.step, Ltmp.meta = self.L.tday, self.L.step, self.L.meta
            self._tie = RC.tie_units(Ltmp)
        return self._tie

    def first_use(self):
        if self._fu is None:
            c, S = self.c, self.S
            st = (c.kind == LG.STATEMENT) & (c.qty == 0)
            first = np.full(len(S), np.inf)
            np.minimum.at(first, c.src[st], c.issued[st])
            nw = np.flatnonzero(st & ~c.watch)
            by_src = {}
            if len(nw):
                lmin = int(c.lclass[nw].min())
                span = int(c.lclass[nw].max()) - lmin + 1
                key = c.src[nw] * span + (c.lclass[nw] - lmin)
                m = np.full(len(S) * span, np.inf)
                np.minimum.at(m, key, c.issued[nw])
                for kk in np.flatnonzero(np.isfinite(m)):
                    s_ = int(kk // span)
                    lc = int(kk % span + lmin)
                    by_src.setdefault(s_, []).append((lc, float(m[kk])))
            self._fu = (first, by_src)
        return self._fu

    def series(self):
        """All world target outcome series up to self.t_max, built from self.answers' float64 val/level in
        drop_window's tie order (world ref index), once per world. Also precomputes (inside, ratio) per series."""
        if self._ser is None or self._ser_tmax < self.t_max:
            c, S, L = self.c, self.S, self.L
            ref = self.a_idx
            if not len(ref):
                self._ser = {}
                self._serx = {}
                self._ser_ord = {}
                self._ser_tmax = self.t_max
                return self._ser
            slot = self.a0
            lcl = self.lc
            src = c.src[ref]
            iss = np.maximum(self.a1.astype(float), self.iss)
            order = np.lexsort((ref, self.iss, slot, lcl, src))
            ref, slot, lcl, src, iss = ref[order], slot[order], lcl[order], src[order], iss[order]
            val = self.val[order]
            lev = self.level[order]
            err = np.where(S.numeric[src], val - c.loc[ref], val - lev)
            y = L.truth[0]
            N = L.N
            prev = np.where(slot >= 1, y[np.clip(slot - 1, 0, max(N - 1, 0))], np.nan) if N else np.zeros(len(slot))
            chg = val - prev
            tu = self.tie_units()
            unit = tu[np.clip(slot, 0, max(N - 1, 0))] if N else np.zeros(len(slot))
            lo, hi = c.lo[ref], c.hi[ref]
            with np.errstate(all="ignore"):
                hw = 0.5 * (hi - lo)
                wide = RC.band_width_ok(lo, hi, unit)
                ratio = np.where(wide, np.abs(err) / np.where(wide, hw, 1.0), np.nan)
                inside = _band_inside(val, lo, hi, unit)
            brk = np.r_[0, np.flatnonzero((np.diff(src) != 0) | (np.diff(lcl) != 0)) + 1, len(ref)]
            ser = {}
            serx = {}
            for a, b in zip(brk[:-1], brk[1:]):
                if b > a:
                    key = (int(src[a]), int(lcl[a]))
                    ser[key] = dict(
                        slot=slot[a:b], iss=iss[a:b], err=err[a:b], tru=val[a:b],
                        chg=chg[a:b], lo=lo[a:b], hi=hi[a:b], unit=unit[a:b])
                    serx[key] = (inside[a:b], ratio[a:b])
            self._ser = ser
            self._serx = serx
            self._ser_ord = {}
            self._ser_tmax = self.t_max
        return self._ser

    def series_ord(self, key):
        """Lazily computed (ord_e, ord_r) local sorted indices for one (s_old, lc) series, cached across passes."""
        got = self._ser_ord.get(key)
        if got is not None:
            return got
        x = self._ser[key]
        ins, ra = self._serx[key]
        sl = x["slot"]
        err = x["err"]
        lo, hi = x["lo"], x["hi"]
        ok = np.isfinite(err) & (sl >= 0)
        je = np.flatnonzero(ok)
        oe = je[np.lexsort((sl[je], err[je]))] if len(je) else np.zeros(0, _I8)
        with np.errstate(invalid="ignore"):
            band = ok & (lo == lo) & (hi == hi) & (hi >= lo) & (ra == ra)
        jr = np.flatnonzero(band)
        or_ = jr[np.lexsort((sl[jr], ra[jr]))] if len(jr) else np.zeros(0, _I8)
        got = (oe, or_)
        self._ser_ord[key] = got
        return got

    def answers(self, t_max):
        """The answered claims (claims.outcomes' rule) with a1 and issue time at or before t_max: their positions,
        truth values, levels, keys and consensus matrix over every consensus source of the world."""
        if self.t_max is not None and self.t_max >= t_max:
            return
        c, S, L = self.c, self.S, self.L
        if self._pre_cons is not None:
            cons_src, cands, ans, a0, a1, val, level, F, cons_all, bN = self._pre_cons
            self._pre_cons = None
            self.cons_src, self.cands = cons_src, cands
            self.a_idx, self.a0, self.a1, self.val, self.level = ans, a0, a1, val, level
            self.iss, self.lc = c.issued[ans], c.lclass[ans]
            self.F = F
            self.cons_all = cons_all
            self.pos = np.full(self.NL, -1, _I8)
            self.pos[ans] = np.arange(len(ans))
            one = np.flatnonzero(a1 - a0 == 1)
            lcs = self.lc[one]
            self.lmin = int(lcs.min()) if len(one) else 0
            self.lspan = int(lcs.max()) - self.lmin + 1 if len(one) else 1
            key = (a0[one] * self.lspan + (lcs - self.lmin)).astype(float) + 1j * self.iss[one]
            o = np.argsort(key, kind="stable")
            self.key_sorted, self.key_row = key[o], one[o]
            self.t_max = max(int(bN), int(t_max))
            return
        y = L.truth[0]
        agg = S.agg[0]
        ans = np.flatnonzero(self.stmt & (c.qty == 0) & ~S.is_truth[c.src] & (c.a1 <= min(L.N, t_max)) & (c.a0 >= 0)
                             & (c.issued <= t_max))
        ans, a0, a1, val, level = LG._answers(c, y, agg, ans)
        self.cons_src = LG.consensus_sources(S)
        self.cands = LG.consensus_cands(c, self.cons_src)
        self.a_idx, self.a0, self.a1, self.val, self.level = ans, a0, a1, val, level
        self.iss, self.lc = c.issued[ans], c.lclass[ans]
        self.F = LG.consensus_matrix(c, self.cands, a0, a1, self.lc, self.iss, agg)
        self.cons_all = None
        self.pos = np.full(self.NL, -1, _I8)
        self.pos[ans] = np.arange(len(ans))
        # one-row answered claims by (row, lead class, issue time): a claim's consensus row depends on these only
        one = np.flatnonzero(a1 - a0 == 1)
        lcs = self.lc[one]
        self.lmin = int(lcs.min()) if len(one) else 0
        self.lspan = int(lcs.max()) - self.lmin + 1 if len(one) else 1
        key = (a0[one] * self.lspan + (lcs - self.lmin)).astype(float) + 1j * self.iss[one]
        o = np.argsort(key, kind="stable")
        self.key_sorted, self.key_row = key[o], one[o]
        self.t_max = t_max

    def consensus_rows(self, a0, a1, lc, iss, cols):
        """Consensus matrix rows (columns `cols`) of one-row intervals: a world row with the same (row, lead class,
        issue time) where there is one, claims.consensus_matrix on the world's candidates otherwise."""
        F = np.full((len(a0), len(cols)), np.nan)
        hit = np.zeros(len(a0), bool)
        ok = (a1 - a0 == 1) & (lc >= self.lmin) & (lc < self.lmin + self.lspan)
        if ok.any() and len(self.key_sorted):
            q = np.flatnonzero(ok)
            key = (a0[q] * self.lspan + (lc[q] - self.lmin)).astype(float) + 1j * iss[q]
            p = np.minimum(np.searchsorted(self.key_sorted, key), len(self.key_sorted) - 1)
            f = self.key_sorted[p] == key
            F[q[f]] = self.F[self.key_row[p[f]]][:, cols]
            hit[q[f]] = True
        miss = np.flatnonzero(~hit)
        if len(miss):
            F[miss] = LG.consensus_matrix(self.c, [self.cands[j] for j in cols], a0[miss], a1[miss], lc[miss],
                                          iss[miss], self.S.agg[0])
        return F

    def members(self):
        """bg's inputs as a claim set: every one-row visible statement about the target of a possible member (the
        targets, last and drift), in world order and numbering (derived._one_row reads the same claims)."""
        if self._ms is None:
            c, S, L = self.c, self.S, self.L
            pm = list(self.targets) + [i for i, n in enumerate(S.name) if n in ("last", "drift")]
            k = np.flatnonzero(self.stmt & (c.qty == 0) & ~c.watch & (c.a1 - c.a0 == 1) & np.isfinite(c.loc)
                               & (c.a0 >= 0) & np.isin(c.src, pm))
            M = LG.ClaimSet.__new__(LG.ClaimSet)
            M.truth, M.claims, M.sources, M.tday, M.step, M.meta = L.truth, c.take(k), S, L.tday, L.step, dict(L.meta)
            self._ms = M
        return self._ms

    def err_claims(self):
        """The fields world.errors reads, of the claims it reads: one-row statements about the target with a value,
        of numeric non-truth sources about the target."""
        if self._err is None:
            c, S = self.c, self.S
            k = np.flatnonzero(self.stmt & (c.qty == 0) & (c.a1 - c.a0 == 1) & np.isfinite(c.loc) & S.numeric[c.src]
                               & ~S.is_truth[c.src] & (S.qty[c.src] == 0))
            self._err = {f: getattr(c, f)[k] for f in _ERR_FIELDS}
        return self._err


def _world_drop(L):
    cc = getattr(L, "_drop_cache", None)
    if cc is not None and cc[0] is L.claims and cc[1] == len(L.claims):
        return cc[2]
    wd = _WorldDrop(L)
    L._drop_cache = (L.claims, len(L.claims), wd)
    return wd


def _gone(S, drop):
    """claims.without's removed sources: the dropped ones and every derived source with a parent removed."""
    gone = {int(s) for s in drop}
    changed = True
    while changed:
        changed = False
        for i in range(len(S)):
            if i not in gone and S.derived[i] and any(p in gone for p in S.parents[i]):
                gone.add(i)
                changed = True
    return gone


def _rebuild_bg(L, wd, Sp, keep_s, meta, t_end=None):
    """derived.add on the reduced world, where it only rebuilds bg: (sources with the new bg sources added, the lead
    classes of the targets that remain (derived.lead_set), the new bg claims in derived.add's order); meta gets add's
    "window" and "derived_made". t_end: when set, only combinations issued at or before t_end are computed. None when
    add would make anything else."""
    from types import SimpleNamespace
    from eventpfn import derived as DV
    W = RC._window(SimpleNamespace(meta=meta), None)
    cfg = DV._bg_cfg(None)
    made = set(meta.get("derived_made", ()))
    off = set(meta.get("derived_off", ()))
    S1 = Sp.copy()
    have = {n: i for i, n in enumerate(S1.name)}
    truth0 = next((i for i in range(len(S1)) if S1.is_truth[i] and S1.qty[i] == 0), None)

    def want(name, multi):
        if name in have or name in off:
            return False
        return multi or name not in made

    tg = [s for s in range(len(S1)) if S1.numeric[s] and not S1.derived[s] and not S1.is_truth[s] and S1.qty[s] == 0]
    if any(want(f"ar({S1.name[b]})", False) for b in tg):
        return None
    if truth0 is not None and any(want(nm, False) for nm in ("snaive", "phase_mean", "last", "drift")):
        return None
    if L.Q > 1 and want("peers", True):
        return None
    ls = sorted({1}.union(*[wd.target_lcs[keep_s[b]] for b in tg]))
    members = tg + [have[n] for n in ("last", "drift") if n in have]
    members_w = [keep_s[i] for i in members]
    M = wd.members()
    if wd.one_rows is None:  # the members' one-row forecasts, memoised across the world's passes (M never changes)
        wd.one_rows = DV._OneRows(M)
    one_rows = wd.one_rows
    parts, new = [], []
    for st in cfg["settings"]:
        nm = DV.BG_NAME(st)
        if not want(nm, True):
            continue
        s = S1.add(nm, dense=True, numeric=True, derived=True, parents=tuple(members), qty=0)
        new.append(nm)
        for lc in ls:
            mem = [m_ for m_ in members_w if len(one_rows(m_, lc)[0])]
            if len(mem) < cfg["min_sources"]:
                continue
            cl, _ = DV.combine(M, mem, lc, st["halflife_rows"], st["shrinkage"], min_outcomes=cfg["min_outcomes"],
                               min_sources=cfg["min_sources"], src=s, one_rows=one_rows, t_end=t_end)
            parts.append(cl)
    meta["window"] = W
    meta["derived_made"] = sorted(made | set(new))
    return S1, ls, (LG.Claims.concat(parts) if parts else LG.Claims(0))


@_njit
def _take3_1d(order, na, nb, ia, a, ac, ib, b, bc, o, oc, out):
    """out[j] = the order[j]-th entry of the virtual concatenation [a[ia], b[ib], o] (a part flagged constant gives its
    single value): one pass, no concatenation made."""
    for j in range(len(order)):
        s = order[j]
        if s < na:
            out[j] = a[0] if ac else a[ia[s]]
        elif s < na + nb:
            out[j] = b[0] if bc else b[ib[s - na]]
        else:
            out[j] = o[0] if oc else o[s - na - nb]


@_njit
def _take3_2d(order, na, nb, ia, a, ac, ib, b, bc, o, oc, out):
    for j in range(len(order)):
        s = order[j]
        if s < na:
            src, r = (a, 0) if ac else (a, ia[s])
        elif s < na + nb:
            src, r = (b, 0) if bc else (b, ib[s - na])
        else:
            src, r = (o, 0) if oc else (o, s - na - nb)
        for k in range(out.shape[1]):
            out[j, k] = src[r, k]


@_njit
def _take3_sparse2d(order, na, ia, a, has_a, out):
    """Gather a 2D field whose non-zero rows only come from group 0 where has_a[ia[s]] is True (out zero-initialized)."""
    w = out.shape[1]
    for j in range(len(order)):
        s = order[j]
        if s < na:
            r = ia[s]
            if has_a[r]:
                for k in range(w):
                    out[j, k] = a[r, k]


@_njit
def _consensus_rows_nb(F, pa, cols):
    """Bit-exact claims.consensus(F[pa][:, cols]) without copying the 2D slice (for len(cols) < 600)."""
    n = len(pa)
    nc = len(cols)
    out = np.empty(n)
    buf = np.empty(max(nc, 1))
    for i in range(n):
        row = pa[i]
        m = 0
        for j in range(nc):
            v = F[row, cols[j]]
            if v == v:
                # insertion sort
                p = m
                while p > 0 and buf[p - 1] > v:
                    buf[p] = buf[p - 1]
                    p -= 1
                buf[p] = v
                m += 1
        if m == 0:
            out[i] = np.nan
        else:
            h = m >> 1
            if m & 1:
                out[i] = (buf[h] + buf[h]) / 2.0
            else:
                out[i] = (buf[h - 1] + buf[h]) / 2.0
    return out


@_njit
def _merge3_order_nb(iss0, k0, iss1, k1, ob, iss2, k2, oo):
    """3-way linear merge of 3 already-sorted groups by (iss, key), producing (order, pos) in one O(N) pass."""
    na = len(iss0)
    nb = len(iss1)
    no = len(iss2)
    ntot = na + nb + no
    order = np.empty(ntot, np.int64)
    pos = np.empty(ntot, np.int64)
    i0 = 0
    i1 = 0
    i2 = 0
    for j in range(ntot):
        best = -1
        b_iss = 0.0
        b_k = 0
        if i0 < na:
            best = 0
            b_iss = iss0[i0]
            b_k = k0[i0]
        if i1 < nb:
            t1 = iss1[i1]
            kk1 = k1[i1]
            if best < 0 or t1 < b_iss or (t1 == b_iss and kk1 < b_k):
                best = 1
                b_iss = t1
                b_k = kk1
        if i2 < no:
            t2 = iss2[i2]
            kk2 = k2[i2]
            if best < 0 or t2 < b_iss or (t2 == b_iss and kk2 < b_k):
                best = 2
        if best == 0:
            g = i0
            i0 += 1
        elif best == 1:
            g = na + ob[i1]
            i1 += 1
        else:
            g = na + nb + oo[i2]
            i2 += 1
        order[j] = g
        pos[g] = j
    return order, pos


@_njit
def _prefix_le_nb(iss, t_end):
    """Check if (iss <= t_end) is a contiguous prefix [0:k). Returns (k, is_prefix)."""
    n = len(iss)
    k = 0
    while k < n and iss[k] <= t_end:
        k += 1
    for i in range(k, n):
        if iss[i] <= t_end:
            return k, False
    return k, True


@_njit
def _filter_lt_nb(ord_a, k):
    """Filter pre-sorted index array ord_a to entries < k (identity remap for contiguous prefix [0:k))."""
    n = len(ord_a)
    out = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        idx = ord_a[i]
        if idx < k:
            out[m] = idx
            m += 1
    return out[:m]


@_njit
def _take3_f8_4_nb(order, na, nb, ia, ib, a0, a1, a2, a3, b0, b1, b2, b3, o0, o1, o2, o3, r0, r1, r2, r3):
    """Fused 4-field float64 gather for (issued, a0, a1, loc) in one pass over order/ia/ib."""
    nab = na + nb
    for j in range(len(order)):
        s = order[j]
        if s < na:
            r = ia[s]
            r0[j] = a0[r]
            r1[j] = a1[r]
            r2[j] = a2[r]
            r3[j] = a3[r]
        elif s < nab:
            r = ib[s - na]
            r0[j] = b0[r]
            r1[j] = b1[r]
            r2[j] = b2[r]
            r3[j] = b3[r]
        else:
            r = s - nab
            r0[j] = o0[r]
            r1[j] = o1[r]
            r2[j] = o2[r]
            r3[j] = o3[r]


@_njit
def _take3_f8_3_nan_nb(order, na, nb, ia, ib, a0, a1, a2, b0, b1, b2, r0, r1, r2):
    """Fused 3-field float64 gather for (lo, hi, lead) where outcomes are NaN, in one pass over order/ia/ib."""
    nab = na + nb
    for j in range(len(order)):
        s = order[j]
        if s < na:
            r = ia[s]
            r0[j] = a0[r]
            r1[j] = a1[r]
            r2[j] = a2[r]
        elif s < nab:
            r = ib[s - na]
            r0[j] = b0[r]
            r1[j] = b1[r]
            r2[j] = b2[r]
        else:
            r0[j] = np.nan
            r1[j] = np.nan
            r2[j] = np.nan


@_njit
def _take3_src_lclass_nb(order, na, nb, ia, ib, c_src, src_map, has_map, b_src, o_src, c_lc, b_lc, o_lc,
                         out_src, out_lc):
    """Fused int64 gather for (src with inline src_map, lclass) in one pass over order/ia/ib."""
    nab = na + nb
    for j in range(len(order)):
        s = order[j]
        if s < na:
            r = ia[s]
            sv = c_src[r]
            out_src[j] = src_map[sv] if has_map else sv
            out_lc[j] = c_lc[r]
        elif s < nab:
            r = ib[s - na]
            out_src[j] = b_src[r]
            out_lc[j] = b_lc[r]
        else:
            r = s - nab
            out_src[j] = o_src[r]
            out_lc[j] = o_lc[r]


@_njit
def _take3_out4_nb(order, nab, o_kind_v, o_ref, o_errl, o_errc, out_kind, out_ref, out_errl, out_errc):
    """Fused gather for (kind, ref, err_level, err_consensus) when c[ia] and bg[ib] are all at default fill."""
    for j in range(len(order)):
        s = order[j]
        if s < nab:
            out_kind[j] = 0
            out_ref[j] = -1
            out_errl[j] = np.nan
            out_errc[j] = np.nan
        else:
            r = s - nab
            out_kind[j] = o_kind_v
            out_ref[j] = o_ref[r]
            out_errl[j] = o_errl[r]
            out_errc[j] = o_errc[r]


def _gather3(c, ia, bg, ib, ofields, no, order, all_fill_c=None, has_content=None, src_map=None):
    """Claims.concat([c.take(ia), bg.take(ib), outcomes]).take(order) with fused multi-field Numba passes,
    skipping all-fill fields completely and applying src_map inline when provided."""
    out = LG.Claims.__new__(LG.Claims)
    n = len(order)
    order = np.ascontiguousarray(order, _I8)
    ia, ib = np.ascontiguousarray(ia, _I8), np.ascontiguousarray(ib, _I8)
    has_bg = len(ib) > 0
    done = set()

    def put(a, ac, b, bc, o, oc, dt, shape):
        if dt == object or len(shape) > 1:  # the former path (concatenate, then take)
            parts = [np.broadcast_to(a[:1], (len(ia),) + shape) if ac else a[ia],
                     np.broadcast_to(b[:1], (len(ib),) + shape) if bc else b[ib],
                     np.broadcast_to(o[:1], (no,) + shape) if oc else o]
            return np.concatenate(parts)[order]
        res = np.empty((n,) + shape, dt)
        a, b, o = (np.ascontiguousarray(x, dt) for x in (a, b, o))
        (_take3_2d if shape else _take3_1d)(order, len(ia), len(ib), ia, a, ac, ib, b, bc, o, oc, res)
        return res

    def _is_all_fill(arr, dt, fill):
        if dt == bool:
            return not bool(arr.any())
        if dt == _I8:
            return not bool((arr != fill).any())
        return not bool((~np.isnan(arr)).any())

    if _HAVE_NUMBA:
        na, nb = len(ia), len(ib)
        # Fused pass 1: issued, a0, a1, loc
        if all(k in ofields and np.ndim(ofields[k]) > 0 for k in ("issued", "a0", "a1", "loc")):
            r_iss = np.empty(n, _F8); r_a0 = np.empty(n, _F8); r_a1 = np.empty(n, _F8); r_loc = np.empty(n, _F8)
            _take3_f8_4_nb(order, na, nb, ia, ib,
                           np.ascontiguousarray(c.issued, _F8), np.ascontiguousarray(c.a0, _F8),
                           np.ascontiguousarray(c.a1, _F8), np.ascontiguousarray(c.loc, _F8),
                           np.ascontiguousarray(bg.issued, _F8), np.ascontiguousarray(bg.a0, _F8),
                           np.ascontiguousarray(bg.a1, _F8), np.ascontiguousarray(bg.loc, _F8),
                           np.ascontiguousarray(ofields["issued"], _F8), np.ascontiguousarray(ofields["a0"], _F8),
                           np.ascontiguousarray(ofields["a1"], _F8), np.ascontiguousarray(ofields["loc"], _F8),
                           r_iss, r_a0, r_a1, r_loc)
            out.issued, out.a0, out.a1, out.loc = r_iss, r_a0, r_a1, r_loc
            done.update(("issued", "a0", "a1", "loc"))
        # Fused pass 2: src (with optional inline src_map) + lclass
        if ("src" in ofields and np.ndim(ofields["src"]) > 0
                and "lclass" in ofields and np.ndim(ofields["lclass"]) > 0):
            r_src = np.empty(n, _I8); r_lc = np.empty(n, _I8)
            sm_a = np.ascontiguousarray(src_map, _I8) if src_map is not None else np.zeros(1, _I8)
            _take3_src_lclass_nb(order, na, nb, ia, ib,
                                 np.ascontiguousarray(c.src, _I8), sm_a, src_map is not None,
                                 np.ascontiguousarray(bg.src, _I8), np.ascontiguousarray(ofields["src"], _I8),
                                 np.ascontiguousarray(c.lclass, _I8), np.ascontiguousarray(bg.lclass, _I8),
                                 np.ascontiguousarray(ofields["lclass"], _I8), r_src, r_lc)
            out.src, out.lclass = r_src, r_lc
            done.update(("src", "lclass"))
        # Fused pass 3: lo, hi, lead (when not in ofields and not all-fill)
        if (all(k not in ofields for k in ("lo", "hi", "lead"))
                and (all_fill_c is None or not any(k in all_fill_c for k in ("lo", "hi", "lead")))):
            r_lo = np.empty(n, _F8); r_hi = np.empty(n, _F8); r_ld = np.empty(n, _F8)
            _take3_f8_3_nan_nb(order, na, nb, ia, ib,
                               np.ascontiguousarray(c.lo, _F8), np.ascontiguousarray(c.hi, _F8),
                               np.ascontiguousarray(c.lead, _F8),
                               np.ascontiguousarray(bg.lo, _F8), np.ascontiguousarray(bg.hi, _F8),
                               np.ascontiguousarray(bg.lead, _F8), r_lo, r_hi, r_ld)
            out.lo, out.hi, out.lead = r_lo, r_hi, r_ld
            done.update(("lo", "hi", "lead"))
        # Fused pass 4: kind, ref, err_level, err_consensus when all-fill in c and bg
        if (all_fill_c is not None
                and all(k in all_fill_c for k in ("kind", "ref", "err_level", "err_consensus"))
                and "kind" in ofields and np.ndim(ofields["kind"]) == 0
                and all(k in ofields and np.ndim(ofields[k]) > 0 for k in ("ref", "err_level", "err_consensus"))
                and (not has_bg or (not (bg.kind[ib] != 0).any() and not (bg.ref[ib] != -1).any()
                                    and not (~np.isnan(bg.err_level[ib])).any()
                                    and not (~np.isnan(bg.err_consensus[ib])).any()))):
            r_k = np.empty(n, _I8); r_rf = np.empty(n, _I8); r_el = np.empty(n, _F8); r_ec = np.empty(n, _F8)
            _take3_out4_nb(order, na + nb, int(ofields["kind"]),
                           np.ascontiguousarray(ofields["ref"], _I8),
                           np.ascontiguousarray(ofields["err_level"], _F8),
                           np.ascontiguousarray(ofields["err_consensus"], _F8),
                           r_k, r_rf, r_el, r_ec)
            out.kind, out.ref, out.err_level, out.err_consensus = r_k, r_rf, r_el, r_ec
            done.update(("kind", "ref", "err_level", "err_consensus"))

    bg_no_cnt = (not has_bg) or not bool((~np.isnan(bg.content[ib])).any())
    for name, (dt, w, fill) in LG.FIELDS.items():
        if name in done:
            continue
        shape = (w,) if w else ()
        if name == "content" and has_content is not None and bg_no_cnt and "content" not in ofields and _HAVE_NUMBA:
            res = np.full((n,) + shape, fill, dt)
            _take3_sparse2d(order, len(ia), ia, np.ascontiguousarray(c.content, dt), has_content, res)
            setattr(out, name, res)
            continue
        c_const = (all_fill_c is not None) and (name in all_fill_c)
        bg_const = (not has_bg) or (c_const and _is_all_fill(getattr(bg, name)[ib], dt, fill))
        v = ofields.get(name)
        if v is None:
            o_const, o_is_fill = True, True
        elif np.ndim(v) == 0:
            o_const = True
            o_is_fill = (bool(np.isnan(fill)) and bool(np.isnan(v))) if dt in (_F4, _F8) else (v == fill)
        else:
            o_const, o_is_fill = False, False
        if c_const and bg_const and o_is_fill:
            setattr(out, name, np.full((n,) + shape, fill, dt))
            continue
        a_raw = getattr(c, name)
        adt = a_raw.dtype
        fill1 = np.full((1,) + shape, fill, adt) if (c_const or bg_const or (v is None)) else None
        a, ac = (fill1, True) if c_const else (a_raw, False)
        b, bc = (fill1, True) if bg_const else (getattr(bg, name), False)
        if v is None:
            o, oc = fill1, True
        elif o_const:
            o, oc = np.full((1,) + shape, v, adt), True
        else:
            o, oc = np.asarray(v, adt), False
        res = put(a, ac, b, bc, o, oc, adt, shape)
        if name == "src" and src_map is not None:
            # Fallback if fused pass 2 didn't run
            pk_f = np.flatnonzero(order < len(ia))
            res[pk_f] = src_map[res[pk_f]]
        setattr(out, name, res)
    keys = list(c.extra) + [k for k in bg.extra if k not in c.extra]
    out.extra = {}
    for k in keys:
        proto = c.extra[k] if k in c.extra else bg.extra[k]
        shape = proto.shape[1:]
        fill1 = LG._fill_like(proto, 1)
        a, ac = (c.extra[k], False) if k in c.extra else (fill1, True)
        b, bc = (bg.extra[k], False) if k in bg.extra else (fill1, True)
        out.extra[k] = put(a, ac, b, bc, fill1, True, proto.dtype, shape)
    return out


def drop_window(L, t_end, drop, t_max=None):
    """Source dropout for one pass, done on the window: (window, world), where window is
    window_claim_set(claims.without(L, drop, keep_dropped=True), t_end) built without making the reduced world (the
    same claims, in the same order, with the same sources and meta; the record series that window_claim_set takes from
    its parent world are made on the window with that world's claim order for ties), and world stands in for the
    reduced world where memory.questions reads it (world.err_corr_q's realised errors: the claims world.errors reads,
    bg rebuilt over the whole world). derived.add's rebuild of bg runs on the members' one-row statements; the
    outcomes come from a consensus matrix kept per world (the median is taken again over the consensus sources that
    remain). t_max: the last window end of the world's passes (the matrix covers claims answered by then).
    None when the world holds what this does not cover (RECORD claims, references from claims that are not
    outcomes, a rebuild that would make a source other than bg): the caller drops on the world then."""
    t_end = int(t_end)
    wd = _world_drop(L)
    if wd.unsupported:
        return None
    c, S = L.claims, L.sources
    NL = wd.NL
    gone = _gone(S, drop)
    keep_s = [i for i in range(len(S)) if i not in gone]
    src_map = np.full(len(S), -1, _I8)
    src_map[keep_s] = np.arange(len(keep_s))
    gone_m = np.zeros(len(S), bool)
    gone_m[sorted(gone)] = True
    meta = dict(L.meta)
    off = set(meta.get("derived_off", ())) | {S.name[int(s)] for s in drop if S.derived[int(s)]}
    if off:
        meta["derived_off"] = sorted(off)
    Sp = S.take(keep_s)
    ls, bg, bg_full_fn = None, LG.Claims(0), None
    if any(S.derived[i] and len(S.parents[i]) > 1 for i in gone):  # claims.without calls derived.add
        bg_cut = None if t_end >= L.N else t_end
        Sp_orig = Sp
        meta_orig = dict(meta)
        r = _rebuild_bg(wd.L, wd, Sp_orig, keep_s, meta, t_end=bg_cut)
        if r is None:
            return None
        Sp, ls, bg = r
        if bg_cut is not None:
            bg_full_fn = (lambda _Lv=wd.L, _wd=wd, _Sp=Sp_orig, _ks=keep_s, _mo=meta_orig:
                          _rebuild_bg(_Lv, _wd, _Sp, _ks, dict(_mo), t_end=None)[2])
    nbg = len(bg)

    def pruned(src, lclass):  # derived.add's _prune_lead_classes: derived statements at classes no longer used
        return S.derived[src] & (lclass >= 0) & ~np.isin(lclass, ls)

    # the claims of the reduced world issued by t_end: kept statements (and records-free others), new bg, outcomes
    n = max(0, min(L.N, t_end))
    nc = int(np.searchsorted(wd.iss_sorted, t_end, "right"))
    idx = wd.order[:nc]
    km = wd.nonout[idx] & ~gone_m[c.src[idx]]
    if ls is not None:
        km &= ~(wd.stmt[idx] & pruned(c.src[idx], c.lclass[idx]))
    kidx = idx[km]
    bgw = np.flatnonzero(bg.issued <= t_end) if nbg else np.zeros(0, _I8)
    # outcomes (claims.outcomes on the reduced world, issued by t_end: answered claims with a1 <= t_end)
    wd.answers(max(t_end, int(t_max) if t_max is not None else t_end))
    pa = wd.pos[kidx]
    ka = np.flatnonzero(pa >= 0)
    pa = pa[ka]
    k_ = wd.a1[pa] <= t_end
    ka, pa = ka[k_], pa[k_]
    cols = [j for j, s in enumerate(wd.cons_src) if not gone_m[s]]
    if len(cols) == len(wd.cons_src):
        if wd.cons_all is None:
            if _HAVE_NUMBA and wd.F.shape[1] < 600:
                wd.cons_all = _consensus_rows_nb(wd.F, np.arange(len(wd.F), dtype=_I8),
                                                 np.arange(wd.F.shape[1], dtype=_I8))
            else:
                wd.cons_all = LG.consensus(wd.F)
        cons = wd.cons_all[pa]
    elif not cols:
        cons = np.full(len(pa), np.nan)
    elif _HAVE_NUMBA and len(cols) < 600:
        cons = _consensus_rows_nb(wd.F, np.ascontiguousarray(pa, _I8), np.array(cols, _I8))
    else:
        cons = LG.consensus(wd.F[pa][:, cols])
    o_src, o_ref = [src_map[c.src[kidx[ka]]]], [ka]
    o_a0, o_a1, o_iss, o_lc = [wd.a0[pa]], [wd.a1[pa]], [wd.iss[pa]], [wd.lc[pa]]
    o_val, o_lev, o_cons = [wd.val[pa]], [wd.level[pa]], [cons]
    o_key = [kidx[ka]]
    bg_out_info = None
    if len(bgw):
        b = bgw[(bg.kind[bgw] == LG.STATEMENT) & (bg.qty[bgw] == 0) & ~Sp.is_truth[bg.src[bgw]] & (bg.a1[bgw] <= n)
                & (bg.a0[bgw] >= 0)]
        b, b0, b1, bval, blev = LG._answers(bg, L.truth[0], S.agg[0], b)
        if len(b):
            biss, blc = bg.issued[b], bg.lclass[b]
            o_src.append(bg.src[b])
            o_ref.append(len(kidx) + np.searchsorted(bgw, b))
            o_a0.append(b0), o_a1.append(b1), o_iss.append(biss), o_lc.append(blc)
            o_val.append(bval), o_lev.append(blev)
            Fb = wd.consensus_rows(b0, b1, blc, biss, cols)
            if _HAVE_NUMBA and Fb.shape[1] < 600:
                o_cons.append(_consensus_rows_nb(Fb, np.arange(len(Fb), dtype=_I8), np.arange(Fb.shape[1], dtype=_I8)))
            else:
                o_cons.append(LG.consensus(Fb))
            o_key.append(NL + b)
            bg_out_info = (b, b0, b1, bval, biss, blc)
    cat = np.concatenate
    o_a1_, o_val_ = cat(o_a1), cat(o_val)
    O = dict(src=cat(o_src), issued=np.maximum(o_a1_.astype(float), cat(o_iss)), a0=cat(o_a0), a1=o_a1_, qty=0,
             loc=o_val_, kind=LG.OUTCOME, ref=cat(o_ref), lclass=cat(o_lc), err_level=o_val_ - cat(o_lev),
             err_consensus=o_val_ - cat(o_cons))  # claims.outcome_claims's fields; the rest at their fill
    # claim set order: kept claims (world order), the new bg, the outcomes (in the order of the claims they answer); a
    # window is its stable sort by issue time, unless window_claim_set would return the reduced world itself
    o_key_cat = cat(o_key)
    K = cat([kidx, NL + bgw, NL + nbg + o_key_cat])
    whole = False
    if t_end >= L.N and len(bgw) == nbg:
        allk = wd.nonout & ~gone_m[c.src]
        if ls is not None:
            allk &= ~(wd.stmt & pruned(c.src, c.lclass))
        whole = int(allk.sum()) == len(kidx)
    if whole:
        order = np.argsort(K, kind="stable")
        pos = np.empty(len(order), _I8)
        pos[order] = np.arange(len(order))
    elif _HAVE_NUMBA:
        iss0 = np.ascontiguousarray(c.issued[kidx], float)
        k0 = np.ascontiguousarray(kidx, _I8)
        if len(bgw):
            bg_iss = bg.issued[bgw]
            ob = np.lexsort((bgw, bg_iss)).astype(_I8)
            iss1 = np.ascontiguousarray(bg_iss[ob], float)
            k1 = np.ascontiguousarray(NL + bgw[ob], _I8)
        else:
            ob = np.zeros(0, _I8)
            iss1 = np.zeros(0, float)
            k1 = np.zeros(0, _I8)
        o_iss_all = O["issued"]
        if len(o_iss_all):
            oo = np.lexsort((o_key_cat, o_iss_all)).astype(_I8)
            iss2 = np.ascontiguousarray(o_iss_all[oo], float)
            k2 = np.ascontiguousarray(NL + nbg + o_key_cat[oo], _I8)
        else:
            oo = np.zeros(0, _I8)
            iss2 = np.zeros(0, float)
            k2 = np.zeros(0, _I8)
        order, pos = _merge3_order_nb(iss0, k0, iss1, k1, ob, iss2, k2, oo)
    else:
        iss_all = cat([c.issued[kidx], bg.issued[bgw], O["issued"]])
        order = np.lexsort((K, iss_all))
        pos = np.empty(len(order), _I8)
        pos[order] = np.arange(len(order))
    O["ref"] = pos[O["ref"]]
    cl = _gather3(c, kidx, bg, bgw, O, len(O["src"]), order,
                  all_fill_c=wd.all_fill_c, has_content=wd.has_content,
                  src_map=(src_map if len(gone) else None))  # the kept claims straight from the world
    out = LG.ClaimSet.__new__(LG.ClaimSet)
    out.truth, out.claims, out.sources = (L.truth if whole else L.truth[:, :n]), cl, Sp
    out.tday, out.step, out.meta = (L.tday if whole else L.tday[:n]), L.step, (meta if whole else dict(meta))
    out._okey = (cl, len(cl), K[order])
    # Pre-populate phase/dayclass, first_use, and records series on `out` from world-level caches (P3)
    ph_w, dc_w = wd.phase_dayc()
    out._world_phase = (out.tday, out.N, ph_w[:out.N], dc_w[:out.N])
    f0, fl_by_src = wd.first_use()
    first_o = np.full(len(Sp), np.inf)
    first_lc_o = {}
    ls_set = set(ls) if ls is not None else None
    for s_new, s_old in enumerate(keep_s):
        if ls_set is not None and S.derived[s_old]:
            for lc_, t_ in fl_by_src.get(s_old, ()):
                if t_ <= t_end and (lc_ < 0 or lc_ in ls_set):
                    first_lc_o[(s_new, lc_)] = t_
                    if t_ < first_o[s_new]:
                        first_o[s_new] = t_
        else:
            if f0[s_old] <= t_end:
                first_o[s_new] = f0[s_old]
            for lc_, t_ in fl_by_src.get(s_old, ()):
                if t_ <= t_end:
                    first_lc_o[(s_new, lc_)] = t_
    if len(bgw):
        bg_s = bg.src[bgw]
        bg_i = bg.issued[bgw]
        bg_lc = bg.lclass[bgw]
        bg_st = (bg.kind[bgw] == LG.STATEMENT) & (bg.qty[bgw] == 0)
        if bg_st.any():
            np.minimum.at(first_o, bg_s[bg_st], bg_i[bg_st])
            nw_b = np.flatnonzero(bg_st & ~bg.watch[bgw])
            for ii in nw_b:
                key_b = (int(bg_s[ii]), int(bg_lc[ii]))
                ti = float(bg_i[ii])
                if ti < first_lc_o.get(key_b, np.inf):
                    first_lc_o[key_b] = ti
    out._first_use = (cl, len(cl), first_o, first_lc_o)
    wser = wd.series()
    wserx = wd._serx
    cc = RC._cache(out)
    empty_ser = dict(slot=np.zeros(0, _I8), iss=np.zeros(0), err=np.zeros(0), tru=np.zeros(0),
                     chg=np.zeros(0), lo=np.zeros(0), hi=np.zeros(0), unit=np.zeros(0))
    empty_serx = (np.zeros(0), np.zeros(0), np.zeros(0, _I8), np.zeros(0, _I8))
    n_keep = len(keep_s)
    for (s_new, lc_) in first_lc_o:
        if s_new < n_keep:
            s_old = keep_s[s_new]
            k_old = (s_old, lc_)
            x = wser.get(k_old)
            if x is None:
                cc[("ser", s_new, lc_)] = empty_ser
                cc[("serx", s_new, lc_)] = empty_serx
            else:
                ins_w, ra_w = wserx[k_old]
                oe_w, or_w = wd.series_ord(k_old)
                iss_x = x["iss"]
                if _HAVE_NUMBA:
                    k_p, is_pref = _prefix_le_nb(iss_x, float(t_end))
                    if is_pref:
                        if k_p == len(iss_x):
                            cc[("ser", s_new, lc_)] = x
                            cc[("serx", s_new, lc_)] = (ins_w, ra_w, oe_w, or_w)
                        else:
                            cc[("ser", s_new, lc_)] = {f_: v_[:k_p] for f_, v_ in x.items()}
                            cc[("serx", s_new, lc_)] = (ins_w[:k_p], ra_w[:k_p],
                                                        _filter_lt_nb(oe_w, k_p), _filter_lt_nb(or_w, k_p))
                        continue
                m_ = iss_x <= t_end
                if m_.all():
                    cc[("ser", s_new, lc_)] = x
                    cc[("serx", s_new, lc_)] = (ins_w, ra_w, oe_w, or_w)
                else:
                    cc[("ser", s_new, lc_)] = {f_: v_[m_] for f_, v_ in x.items()}
                    pos_m = np.empty(len(m_), _I8)
                    pos_m[m_] = np.arange(int(m_.sum()), dtype=_I8)
                    oe_s = _filter_ord_nb(oe_w, m_, pos_m) if _HAVE_NUMBA else pos_m[oe_w[m_[oe_w]]]
                    or_s = _filter_ord_nb(or_w, m_, pos_m) if _HAVE_NUMBA else pos_m[or_w[m_[or_w]]]
                    cc[("serx", s_new, lc_)] = (ins_w[m_], ra_w[m_], oe_s, or_s)
        else:
            cc[("ser", s_new, lc_)] = empty_ser
    if bg_out_info is not None:
        b, b0, b1, bval, biss, blc = bg_out_info
        bsrc = bg.src[b]
        bo_iss = np.maximum(b1.astype(float), biss)
        ord_b = np.lexsort((NL + b, biss, b0, blc, bsrc))
        b, b0, bval, bo_iss, blc, bsrc = b[ord_b], b0[ord_b], bval[ord_b], bo_iss[ord_b], blc[ord_b], bsrc[ord_b]
        berr = bval - bg.loc[b]
        y0 = out.truth[0]
        prev_b = np.where(b0 >= 1, y0[np.clip(b0 - 1, 0, max(out.N - 1, 0))], np.nan) if out.N else np.zeros(len(b0))
        bchg = bval - prev_b
        tu_w = wd.tie_units()
        bunit = tu_w[np.clip(b0, 0, max(out.N - 1, 0))] if out.N else np.zeros(len(b0))
        blo, bhi = bg.lo[b], bg.hi[b]
        brk_b = np.r_[0, np.flatnonzero((np.diff(bsrc) != 0) | (np.diff(blc) != 0)) + 1, len(b)]
        for aa, bb in zip(brk_b[:-1], brk_b[1:]):
            if bb > aa:
                cc[("ser", int(bsrc[aa]), int(blc[aa]))] = dict(
                    slot=b0[aa:bb], iss=bo_iss[aa:bb], err=berr[aa:bb], tru=bval[aa:bb],
                    chg=bchg[aa:bb], lo=blo[aa:bb], hi=bhi[aa:bb], unit=bunit[aa:bb])
    # Lazy stand-in for the reduced world as world.err_corr_q reads it (P1)
    Wd = _LazyWorld(wd.L, wd, Sp, src_map, gone_m, ls, meta, bg, bg_full_fn)
    return out, Wd


# ================================================================================================ passes

def drop(rng, L, m=None):
    """Each non-truth source dropped with probability drop_source (manifest), by claims.without before the memory is
    built (spec 5.9): (claim set, names dropped)."""
    p = (m or RC.manifest())["params"]["drop_source"]
    S = L.sources
    cand = [s for s in range(len(S)) if not S.is_truth[s]]
    d = [s for s in cand if rng.random() < p]
    if not d:
        return L, []
    return LG.without(L, d), [S.name[s] for s in d]


def windows(rng, L, cfg, n=4):
    """Up to n window ends (claim set rows) at least `tail` rows apart, drawn uniformly from the ends that leave
    `tail` + 16 rows of history (the frame and the first question need some)."""
    tail = int(cfg["tail"])
    N = L.N
    lo = min(N, tail + 16)
    cands = rng.permutation(np.arange(lo, N + 1))
    out = []
    for e in cands:
        if all(abs(int(e) - x) >= tail for x in out):
            out.append(int(e))
            if len(out) == n:
                break
    return sorted(out)


def make_pass(rng, m, L, t_end, cfg, dropout=True):
    """One pass: the window claim set, source dropout on it (claims.without on the window: the same claims, outcomes
    and derived sources as dropping from the world and then cutting, up to the order of claims within a token, at a
    fraction of the cost), build and questions, merged into the contract's dict. Targets come from the world's
    truth."""
    Lw = window_claim_set(L, t_end)
    if dropout:
        Lw, _ = drop(rng, Lw, m)
    p = build(Lw, t_end, cfg)
    p.update(questions(rng, m, Lw, t_end, cfg, passmem=p, truth=L.truth, world=L))
    p.pop("_lw", None)
    return p
