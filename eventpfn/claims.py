"""The claim claim set (spec 4): one representation for every input of v9.

A world is a set of sources and their claims. Everything is on the clock of spec 3.1, in rows as floats: row r spans
[r, r + 1); a claim about rows a .. b has a0 = a, a1 = b + 1; row r's truth claim is issued at r + 1; a claim is
visible to a question issued at t when issued <= t; an outcome is issued at its claim's a1; a numeric forecast's lead
is (a0 + 1) - issued. A statement stamped at minute 37 of hourly row r is issued at r + 37/60.

Public interface (Tasks 14, 15, 16, 17, 18, 23, 25 and 40 build on it):

  Claims(n, extra=None, **fields)    struct of equal-length arrays, one per FIELDS entry; unused fields nan / -1
  Claims.concat(parts), .take(idx), len(claims)
  Sources(agg=[...]).add(name, is_truth, dense, numeric, derived, parents, qty) -> source index
  ClaimSet(claims, sources, tday, step, truth, meta=None)
  Question(issue, h, rows, qty)      first target row issue + h - 1; target interval [a0, a1)
  visible(L, t) -> bool mask         issued <= t
  aggregate(values, agg) -> float    "mean" or "logmeanexp" (log of the mean of exp), finite values only
  outcomes(L) -> Claims              one outcome per statement about the target whose interval has ended in the data
  with_outcomes(L) -> ClaimSet         L with its outcomes replaced by outcomes(L)
  without(L, srcs, rederive=None, keep_dropped=True) -> ClaimSet
  truth_claims(y, src, qty) -> Claims
  from_series(ser, issued=None, lclass=None, agg="mean") -> ClaimSet   (v8 series dict -> claim set, outcomes added)
  to_series(L, rng=None) -> dict     (claim set -> v8 series dict that eventpfn8.tokens reads)

Choices made here where the spec leaves one open (recorded in task-13-report.md):
  * `lclass`, a field beyond the brief's list: a forecast's lead class, the fixed lead in rows (>= 1) or BLOCK (0)
    for a block issue whose lead varies; -1 when the claim is not a numeric forecast. Outcomes copy it from the claim
    they answer, since records are kept per lead class.
  * Outcomes answer every non-truth statement (kind 0) about quantity 0 whose interval lies inside the truth array
    (a1 <= N) and whose truth aggregate is finite. `loc` is the truth aggregated over [a0, a1) (finite rows only);
    err_level = loc - the last finite target value visible at the claim's issue; err_consensus = loc - the median,
    over non-derived numeric non-truth sources, of each source's most recent forecast of the interval visible at the
    claim's issue at its lead class (any lead class for a claim with lclass -1). A source's forecast of a several-row
    interval is its exact-interval claim if it has one, else the aggregate of its per-row forecasts when it covers
    every row.
  * v8 occurrences: one statement per occurrence (one `ev`), covering its run: issued at its first occurrence row
    (where v8 first shows it), a0 = the most common idx - h of its rows, a1 = last row + 1 (at least a0 + 1). The
    exact rows go in extra["v8_occ"] so the round trip is exact; to_series expands other statements natively.
"""
import math
from dataclasses import dataclass

import numpy as np

NCONTENT = 16
NSTATS = 11
STATEMENT, OUTCOME, RECORD = 0, 1, 2
BLOCK = 0  # lead class of a block issue
AGGS = ("mean", "logmeanexp")
_NAN, _F8, _F4, _I8 = np.nan, np.float64, np.float32, np.int64

# name: (dtype, width (0 = a vector), fill)
FIELDS = {
    "src": (_I8, 0, -1), "issued": (_F8, 0, _NAN), "a0": (_F8, 0, _NAN), "a1": (_F8, 0, _NAN), "qty": (_I8, 0, 0),
    "loc": (_F8, 0, _NAN), "lo": (_F8, 0, _NAN), "hi": (_F8, 0, _NAN), "conf": (_F8, 0, _NAN),
    "content": (_F4, NCONTENT, _NAN), "thread": (_I8, 0, -1), "role": (_I8, 0, -1), "watch": (bool, 0, False),
    "kind": (_I8, 0, STATEMENT), "lead": (_F8, 0, _NAN), "lclass": (_I8, 0, -1), "size": (_F8, 0, _NAN),
    "direction": (_F8, 0, _NAN), "surprise": (_F8, 0, _NAN), "ref": (_I8, 0, -1), "err_level": (_F8, 0, _NAN),
    "err_consensus": (_F8, 0, _NAN), "stats": (_F4, NSTATS, _NAN), "selector": (_I8, 0, -1), "span": (_I8, 0, -1),
}
_VALUE_FIELDS = ("loc", "lo", "hi", "size", "direction", "surprise", "conf", "lead")


def _fill_like(a, n):
    """n fill values for an extra array shaped like a (nan, -1, False or None by dtype)."""
    a = np.asarray(a)
    shape = (n,) + a.shape[1:]
    if a.dtype.kind == "f":
        return np.full(shape, np.nan, a.dtype)
    if a.dtype.kind in "iu":
        return np.full(shape, -1, a.dtype)
    if a.dtype.kind == "b":
        return np.zeros(shape, bool)
    out = np.empty(shape, object)
    out[...] = None
    return out


class Claims:
    """Struct of equal-length arrays, one per name in FIELDS (content n x 16, stats n x 11), plus `extra`, a dict of
    per-claim arrays carried through take / concat unchanged (v8's hint, qable, lead_h, sev, k, and v8_occ, the
    exact occurrence rows behind a bridged statement). Scalars broadcast. `ref` holds indices into the claim array of
    the claim set the claims belong to; take and concat do not remap it (ClaimSet-level helpers do)."""

    def __init__(self, n=0, extra=None, **fields):
        n = int(n)
        bad = set(fields) - set(FIELDS)
        if bad:
            raise KeyError(f"unknown claim fields {sorted(bad)}")
        for name, (dt, w, fill) in FIELDS.items():
            shape = (n, w) if w else (n,)
            if name in fields:
                v = np.asarray(fields[name])
                v = np.broadcast_to(v, shape) if v.ndim < len(shape) or v.shape != shape else v
                a = np.array(v, dtype=dt, copy=True)
            else:
                a = np.full(shape, fill, dt)
            setattr(self, name, a)
        self.extra = {}
        for k, v in (extra or {}).items():
            v = np.asarray(v) if not isinstance(v, np.ndarray) else v
            if len(v) != n:
                raise ValueError(f"extra[{k!r}] has length {len(v)}, not {n}")
            self.extra[k] = v

    def __len__(self):
        return len(self.src)

    def take(self, idx):
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        c = Claims.__new__(Claims)
        for name in FIELDS:
            setattr(c, name, getattr(self, name)[idx])
        c.extra = {k: v[idx] for k, v in self.extra.items()}
        return c

    def copy(self):
        return self.take(np.arange(len(self)))

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if p is not None]
        if not parts:
            return Claims(0)
        c = Claims.__new__(Claims)
        for name in FIELDS:
            setattr(c, name, np.concatenate([getattr(p, name) for p in parts]))
        keys = []
        for p in parts:
            keys += [k for k in p.extra if k not in keys]
        c.extra = {}
        for k in keys:
            proto = next(p.extra[k] for p in parts if k in p.extra)
            c.extra[k] = np.concatenate([p.extra[k] if k in p.extra else _fill_like(proto, len(p)) for p in parts])
        return c


class Sources:
    """Per source: name, is_truth (the series itself), dense (speaks on every row), numeric (gives numbers in the
    quantity's units), derived, parents (a tuple of source indices for a derived source), qty (the quantity it speaks
    about, -1 for several). Per quantity: agg ("mean" or "logmeanexp")."""

    def __init__(self, agg=("mean",)):
        self.agg = list(agg)
        for a in self.agg:
            if a not in AGGS:
                raise ValueError(f"unknown aggregation {a!r}")
        self.name, self.parents = [], []
        self.is_truth = np.zeros(0, bool)
        self.dense = np.zeros(0, bool)
        self.numeric = np.zeros(0, bool)
        self.derived = np.zeros(0, bool)
        self.qty = np.zeros(0, _I8)

    def __len__(self):
        return len(self.name)

    def add(self, name, is_truth=False, dense=False, numeric=False, derived=False, parents=(), qty=0):
        parents = tuple(int(p) for p in parents)
        self.name.append(str(name))
        self.parents.append(parents)
        self.is_truth = np.r_[self.is_truth, bool(is_truth)]
        self.dense = np.r_[self.dense, bool(dense)]
        self.numeric = np.r_[self.numeric, bool(numeric)]
        self.derived = np.r_[self.derived, bool(derived)]
        self.qty = np.r_[self.qty, int(qty)].astype(_I8)
        return len(self.name) - 1

    def copy(self):
        return self.take(np.arange(len(self)))

    def take(self, keep):
        """The sources at indices `keep` (in that order), parents remapped; parents not kept are dropped."""
        keep = [int(k) for k in keep]
        new = {o: i for i, o in enumerate(keep)}
        s = Sources(self.agg)
        for o in keep:
            s.add(self.name[o], self.is_truth[o], self.dense[o], self.numeric[o], self.derived[o], (), self.qty[o])
            s.parents[-1] = tuple(new[p] for p in self.parents[o] if p in new)
        return s


def _step_days(step):
    if isinstance(step, str):
        from eventpfn.steps import STEPS
        return STEPS[step]
    return float(step)


class ClaimSet:
    """claims (Claims), sources (Sources), tday (days per row, N), step (a steps.STEPS name or days per row), truth
    (Q x N, native units, nan missing; row 0 the target; a 1-d array is the target alone), meta (dict: what a v8
    series held that the claim set does not express, for to_series). Validated on construction."""

    def __init__(self, claims, sources, tday, step, truth, meta=None):
        truth = np.asarray(truth, float)
        self.truth = truth[None] if truth.ndim == 1 else truth
        self.claims, self.sources = claims, sources
        self.tday = np.asarray(tday, float)
        self.step = step
        self.meta = dict(meta or {})
        self._check()

    @property
    def N(self):
        return self.truth.shape[1]

    @property
    def Q(self):
        return self.truth.shape[0]

    def _check(self):
        c, n = self.claims, len(self.claims)
        for name in FIELDS:
            if len(getattr(c, name)) != n:
                raise ValueError(f"claim field {name} has the wrong length")
        if len(self.tday) != self.N:
            raise ValueError("tday must have one value per row")
        if len(self.sources.agg) < self.Q:
            raise ValueError("every quantity needs an aggregation")
        if n == 0:
            return
        if c.src.min() < 0 or c.src.max() >= len(self.sources):
            raise ValueError("claim source out of range")
        if not np.isin(c.kind, (STATEMENT, OUTCOME, RECORD)).all():
            raise ValueError("unknown claim kind")
        if not np.isfinite(c.issued).all():
            raise ValueError("every claim needs an issue time")
        w = c.watch
        if w.any():
            for f in _VALUE_FIELDS:
                if np.isfinite(getattr(c, f)[w]).any():
                    raise ValueError(f"a watch declaration carries no value ({f})")
        so = c.kind != RECORD
        a0, a1 = c.a0[so], c.a1[so]
        if not (np.isfinite(a0).all() and np.isfinite(a1).all() and (a1 > a0).all()):
            raise ValueError("statements and outcomes need an interval a0 < a1")
        if not (np.array_equal(a0, np.round(a0)) and np.array_equal(a1, np.round(a1))):
            raise ValueError("intervals are in whole rows")
        o = np.flatnonzero(c.kind == OUTCOME)
        if len(o) and ((c.ref[o] < 0) | (c.ref[o] >= n)).any():
            raise ValueError("an outcome must reference the claim it answers")
        if len(o) and (c.issued[o] < c.issued[c.ref[o]]).any():
            raise ValueError("an outcome cannot be issued before the claim it answers")
        f = np.isfinite(c.lead)
        if f.any() and not np.array_equal(c.lead[f], (c.a0[f] + 1) - c.issued[f]):
            raise ValueError("lead must be (a0 + 1) - issued")


# statement roles (Tasks 9, 10, 23): the role field is an index into ROLES; a statement of an ending role closes its
# thread (Task 23's statements in force)
ROLES = ("opens", "repeats", "confirms", "pauses", "reverses", "schedules", "releases", "extends", "cancels")
ENDING_ROLES = tuple(ROLES.index(r) for r in ("pauses", "reverses", "cancels"))


@dataclass(frozen=True)
class Question:
    """A question issued at `issue` with horizon h about `rows` target rows of quantity qty: rows issue + h - 1 ..
    issue + h - 2 + rows, the interval [a0, a1). tday: the day of the first target row (Task 23 fix round 1: the
    clock as known at the issue in pretraining, the real calendar at scoring); None means extrapolate from the
    claim set's last row, as before."""
    issue: float
    h: int
    rows: int = 1
    qty: int = 0
    tday: float = None

    @property
    def first(self):
        v = self.issue + self.h - 1
        return int(v) if float(v).is_integer() else v

    @property
    def a0(self):
        return self.first

    @property
    def a1(self):
        return self.first + self.rows


def visible(L, issue_row):
    """Claims visible to a question issued at issue_row (spec 4.6): issued at or before it."""
    return L.claims.issued <= issue_row


def aggregate(values, agg):
    """A quantity's value over an interval from its rows, in native units, over the finite rows (nan if none):
    "mean", or "logmeanexp" = log(mean(exp(v))) for natural-log variance."""
    if agg not in AGGS:
        raise ValueError(f"unknown aggregation {agg!r}")
    v = np.asarray(values, float).ravel()
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan
    if agg == "mean":
        return float(v.mean())
    m = v.max()
    return float(m + math.log(np.mean(np.exp(v - m))))


def truth_claims(y, src, qty=0):
    """One claim per finite row r of y: issued at r + 1 about [r, r + 1), exact (loc; no band: the source's
    is_truth says it is exact)."""
    y = np.asarray(y, float)
    r = np.flatnonzero(np.isfinite(y))
    return Claims(len(r), src=src, issued=r + 1.0, a0=r, a1=r + 1, qty=qty, loc=y[r])


# ================================================================ outcomes

def _latest(gid_c, iss_c, val_c, gid_q, iss_q):
    """For each query (group, time): val of the claim in that group with the largest issue time <= the query's time
    (ties: the later claim in array order); nan if none."""
    out = np.full(len(gid_q), np.nan)
    if not len(gid_c) or not len(gid_q):
        return out
    times, inv = np.unique(np.r_[iss_c, iss_q], return_inverse=True)
    rc, rq = inv[:len(iss_c)], inv[len(iss_c):]
    R = len(times) + 1
    kc = gid_c.astype(_I8) * R + rc
    kq = gid_q.astype(_I8) * R + rq
    o = np.argsort(kc, kind="stable")
    ks, gs, vs = kc[o], gid_c[o], val_c[o]
    p = np.searchsorted(ks, kq, "right") - 1
    ok = p >= 0
    ok[ok] &= gs[p[ok]] == gid_q[ok]
    out[ok] = vs[p[ok]]
    return out


def _gids(cols_c, cols_q):
    """Integer group ids for rows of key columns, shared between claims and queries."""
    A = np.vstack([np.column_stack(cols_c), np.column_stack(cols_q)]).astype(_I8) if len(cols_c[0]) or len(
        cols_q[0]) else np.zeros((0, len(cols_c)), _I8)
    if not len(A):
        return np.zeros(0, _I8), np.zeros(0, _I8)
    lo, span = A.min(0), A.max(0) - A.min(0) + 1
    if np.prod(span.astype(float)) < 2.0 ** 62:  # one mixed-radix key per row: a 1-d unique (same groups, faster)
        key = np.zeros(len(A), _I8)
        for j in range(A.shape[1]):
            key = key * span[j] + (A[:, j] - lo[j])
        _, inv = np.unique(key, return_inverse=True)
    else:
        _, inv = np.unique(A, axis=0, return_inverse=True)
    inv = inv.ravel()
    return inv[:len(cols_c[0])], inv[len(cols_c[0]):]


def _forecasts_ref(c, cand, q_a0, q_a1, q_lc, q_iss):
    """_forecasts by group ids and time ranks (np.unique): the reference the tests compare _forecasts with."""
    out = np.full(len(q_a0), np.nan)
    for anylc in (False, True):
        qm = (q_lc == -1) if anylc else (q_lc != -1)
        if not qm.any() or not len(cand):
            continue
        cc = [c.a0[cand], c.a1[cand]] + ([] if anylc else [c.lclass[cand]])
        qq = [q_a0[qm], q_a1[qm]] + ([] if anylc else [q_lc[qm]])
        gc, gq = _gids(cc, qq)
        out[qm] = _latest(gc, c.issued[cand], c.loc[cand], gq, q_iss[qm])
    return out


def _keys(cols_c, cols_q):
    """One mixed-radix integer key per row of the key columns (claims, queries), or None when the keys would not be
    exact in float64 (the product of the columns' spans reaches 2**52)."""
    n_c = len(cols_c[0])
    A = np.vstack([np.column_stack(cols_c), np.column_stack(cols_q)]).astype(_I8)
    lo, span = A.min(0), A.max(0) - A.min(0) + 1
    if not np.prod(span.astype(float)) < 2.0 ** 52:
        return None
    key = np.zeros(len(A), _I8)
    for j in range(A.shape[1]):
        key = key * span[j] + (A[:, j] - lo[j])
    return key[:n_c], key[n_c:]


def _forecasts(c, cand, q_a0, q_a1, q_lc, q_iss):
    """Per query: the candidate claim's loc with the same interval (and lead class, unless the query's is -1) and the
    latest issue time <= the query's (ties: the later claim in array order). The candidates are sorted once by
    (group key, issue time) as complex numbers (numpy orders them by real, then imaginary part; the keys are exact
    integers in float64) and each query is a binary search: the same selection as _forecasts_ref."""
    out = np.full(len(q_a0), np.nan)
    for anylc in (False, True):
        qm = (q_lc == -1) if anylc else (q_lc != -1)
        if not qm.any() or not len(cand):
            continue
        cc = [c.a0[cand], c.a1[cand]] + ([] if anylc else [c.lclass[cand]])
        qq = [q_a0[qm], q_a1[qm]] + ([] if anylc else [q_lc[qm]])
        k = _keys(cc, qq)
        if k is None:
            gc, gq = _gids(cc, qq)
            out[qm] = _latest(gc, c.issued[cand], c.loc[cand], gq, q_iss[qm])
            continue
        kc, kq = k
        ck = kc.astype(float) + 1j * c.issued[cand]
        o = np.argsort(ck, kind="stable")
        cs = ck[o]
        p = np.searchsorted(cs, kq.astype(float) + 1j * q_iss[qm], "right") - 1
        ok = p >= 0
        ok[ok] &= cs.real[p[ok]] == kq[ok]
        v = np.full(len(kq), np.nan)
        v[ok] = c.loc[cand][o][p[ok]]
        out[qm] = v
    return out


def outcomes(L):
    """Outcome claims (kind 1) for every non-truth statement about the target (quantity 0) whose interval [a0, a1)
    ends inside the truth array, issued at max(a1, the claim's issue time) (a report made after its interval is
    answered when it is made, never before), with loc = the truth aggregated over rows a0 .. a1 - 1, err_level =
    loc - the last finite target value visible at the claim's issue, err_consensus = loc - the median of the
    non-derived numeric sources' latest visible forecasts of the interval at the claim's lead class (module doc).
    src, a0, a1, qty and lclass are the answered claim's; ref is its index."""
    c, S = L.claims, L.sources
    y = L.truth[0]
    N = L.N
    agg = S.agg[0]
    ans = np.flatnonzero((c.kind == STATEMENT) & (c.qty == 0) & ~S.is_truth[c.src] & (c.a1 <= N) & (c.a0 >= 0))
    if not len(ans):
        return Claims(0)
    ans, a0, a1, val, level = _answers(c, y, agg, ans)
    iss, lc = c.issued[ans], c.lclass[ans]
    cons_src = consensus_sources(S)
    F = consensus_matrix(c, consensus_cands(c, cons_src), a0, a1, lc, iss, agg)
    return outcome_claims(c.src[ans], ans, a0, a1, iss, lc, val, level, consensus(F))


# The pieces of outcomes(), shared with memory's window drop (memory.drop_window), which keeps one consensus matrix
# per world and recomputes only the median over the sources that a pass keeps. Every value is computed per answered
# claim (a selection, then the same float operations), so a claim's outcome does not depend on which other claims
# are answered with it.

def consensus_sources(S):
    """The consensus sources: non-derived numeric non-truth sources (their order is the matrix's column order)."""
    return np.flatnonzero(S.numeric & ~S.derived & ~S.is_truth)


def consensus_cands(c, cons_src):
    """Per consensus source, the indices of its visible-value statements about the target (forecast candidates)."""
    base_m = (c.kind == STATEMENT) & (c.qty == 0) & ~c.watch & np.isfinite(c.loc)
    return [np.flatnonzero(base_m & (c.src == s)) for s in cons_src]


def _answers(c, y, agg, ans):
    """The answered claims among `ans` (indices into c) whose truth over [a0, a1) is finite: (ans, a0, a1, val,
    level), val the truth aggregated over the interval, level the last finite target value visible at the claim's
    issue (the last finite row r with r + 1 <= issued)."""
    N = len(y)
    a0, a1 = c.a0[ans].astype(_I8), c.a1[ans].astype(_I8)
    one = a1 - a0 == 1
    val = np.full(len(ans), np.nan)
    val[one] = y[a0[one]]
    for i in np.flatnonzero(~one):
        val[i] = aggregate(y[a0[i]:a1[i]], agg)
    keep = np.isfinite(val)
    ans, a0, a1, val = ans[keep], a0[keep], a1[keep], val[keep]
    iss = c.issued[ans]
    fin = np.isfinite(y)
    last = np.maximum.accumulate(np.where(fin, np.arange(N), -1))
    r = np.clip(np.floor(iss).astype(_I8) - 1, -1, N - 1)
    li = np.where(r >= 0, last[np.maximum(r, 0)], -1)
    level = np.where(li >= 0, y[np.maximum(li, 0)], np.nan)
    return ans, a0, a1, val, level


def consensus_matrix(c, cands, a0, a1, lc, iss, agg):
    """F (n, len(cands)): per answered interval [a0, a1) at lead class lc issued at iss, each consensus source's
    latest visible forecast of the interval (cands: consensus_cands), or for an interval of several rows with no such
    claim the aggregate of its one-row forecasts when every row has one; nan otherwise."""
    one = a1 - a0 == 1
    F = np.full((len(a0), len(cands)), np.nan)
    multi = np.flatnonzero(~one)
    if len(multi):
        L_rows = (a1[multi] - a0[multi]).astype(_I8)
        qi = np.repeat(np.arange(len(multi)), L_rows)
        start = np.repeat(a0[multi] - np.r_[0, np.cumsum(L_rows)[:-1]], L_rows)
        rows = start + np.arange(L_rows.sum())
        bounds = np.r_[0, np.cumsum(L_rows)]
    for j, cand in enumerate(cands):
        if not len(cand):
            continue
        F[:, j] = _forecasts(c, cand, a0, a1, lc, iss)
        if len(multi):
            pr = _forecasts(c, cand, rows, rows + 1, lc[multi][qi], iss[multi][qi])
            for k, m in enumerate(multi):
                if np.isnan(F[m, j]):
                    seg = pr[bounds[k]:bounds[k + 1]]
                    if np.isfinite(seg).all():
                        F[m, j] = aggregate(seg, agg)
    return F


def consensus(F):
    """The median of each row's finite values (nan for a row with none)."""
    cons = np.full(len(F), np.nan)
    has = np.isfinite(F).any(1)
    if has.any():
        cons[has] = _nanmedian_rows(F[has])
    return cons


def _nanmedian_rows(F):
    """np.nanmedian(F, axis=1) for a 2-d F whose rows each hold a non-nan value, without masked arrays: numpy's
    route for fewer than 600 columns (np.ma.median of F masked at its nans) step for step. Its sort is ndarray.sort
    when F has no nan at all, else an argsort of F with nans filled by inf; the median is (low + high) / 2 of the
    sorted row's middle pair summed as numpy sums it (the same element twice for an odd count). Both sorts give the same values; only the
    order of -0.0 and 0.0 can differ between them, which is why the route is followed exactly."""
    if F.ndim != 2 or F.shape[1] >= 600:
        return np.nanmedian(F, axis=1)
    nan = np.isnan(F)
    if not nan.any():
        s = np.sort(F, axis=1)
    else:
        filled = np.where(nan, np.inf, F)
        s = np.take_along_axis(filled, filled.argsort(axis=1), axis=1)
    n = F.shape[1] - nan.sum(1)
    h = n // 2
    lo = np.where(n % 2 == 1, h, h - 1)
    out = np.take_along_axis(s, np.c_[lo, h], axis=1).sum(1)  # numpy's reduction of the pair (from +0.0)
    np.true_divide(out, 2.0, out=out)
    return out


def outcome_fields(src, ref, a0, a1, iss, lc, val, level, cons):
    """The fields outcome claims set ({name: array or scalar}; every other field is at its FIELDS fill)."""
    return dict(src=src, issued=np.maximum(a1.astype(float), iss), a0=a0, a1=a1, qty=0, loc=val, kind=OUTCOME,
                ref=ref, lclass=lc, err_level=val - level, err_consensus=val - cons)


def outcome_claims(src, ref, a0, a1, iss, lc, val, level, cons):
    """The outcome claims of answered claims (outcomes()'s fields)."""
    return Claims(len(ref), **outcome_fields(src, ref, a0, a1, iss, lc, val, level, cons))


def _outcome_fields(L):
    """(n, fields) of outcomes(L), without making its Claims."""
    c, S = L.claims, L.sources
    y = L.truth[0]
    N = L.N
    agg = S.agg[0]
    ans = np.flatnonzero((c.kind == STATEMENT) & (c.qty == 0) & ~S.is_truth[c.src] & (c.a1 <= N) & (c.a0 >= 0))
    if not len(ans):
        return 0, {}
    ans, a0, a1, val, level = _answers(c, y, agg, ans)
    iss, lc = c.issued[ans], c.lclass[ans]
    cons_src = consensus_sources(S)
    F = consensus_matrix(c, consensus_cands(c, cons_src), a0, a1, lc, iss, agg)
    return len(ans), outcome_fields(c.src[ans], ans, a0, a1, iss, lc, val, level, consensus(F))


def _append_fields(base, n, fields):
    """Claims.concat([base, Claims(n, **fields)]) with each field written once: the base rows, then the given values
    (cast as Claims casts them) or the field's fill; extras as concat fills them."""
    nb = len(base)
    out = Claims.__new__(Claims)
    for name, (dt, w, fill) in FIELDS.items():
        a = getattr(base, name)
        r = np.empty((nb + n,) + a.shape[1:], np.result_type(a.dtype, dt))
        r[:nb] = a
        v = fields.get(name)
        r[nb:] = fill if v is None else np.asarray(v, dt)
        setattr(out, name, r)
    out.extra = {k: np.concatenate([v, _fill_like(v, n)]) for k, v in base.extra.items()}
    return out


def with_outcomes(L):
    """L with its outcome claims replaced by outcomes(L) (appended after the other claims; refs stay valid). The
    claims are written once (_append_fields); a claim set without outcome claims is not copied first."""
    out = L.claims.kind == OUTCOME
    base = _subset(L, np.flatnonzero(~out)) if out.any() else L
    n, fields = _outcome_fields(base)
    return ClaimSet(_append_fields(base.claims, n, fields), base.sources, base.tday, base.step, base.truth, base.meta)


def _subset(L, keep, sources=None, src_map=None):
    """ClaimSet with the claims at `keep` (refs remapped; outcomes or records whose claim is dropped keep ref -1 only
    if they are not outcomes: outcomes of dropped claims are dropped)."""
    keep = np.asarray(keep, _I8)
    c = L.claims
    pos = np.full(len(c), -1, _I8)
    pos[keep] = np.arange(len(keep))
    sub = c.take(keep)
    has = sub.ref >= 0
    sub.ref[has] = pos[sub.ref[has]]
    drop = (sub.kind == OUTCOME) & (sub.ref < 0)
    if drop.any():
        return _subset(ClaimSet(sub, L.sources, L.tday, L.step, L.truth, L.meta), np.flatnonzero(~drop), sources,
                       src_map)
    if src_map is not None:
        sub.src = src_map[sub.src]
    return ClaimSet(sub, sources if sources is not None else L.sources, L.tday, L.step, L.truth, L.meta)


def cut(L, t):
    """The world as it stood at time t: the non-outcome claims issued at or before t, truth rows r with r + 1 <= t
    (tday likewise), outcomes recomputed. What is visible at t is the same as in L (tested)."""
    n = max(0, min(L.N, int(math.floor(t))))
    keep = np.flatnonzero((L.claims.kind != OUTCOME) & (L.claims.issued <= t))
    sub = _subset(L, keep)
    return with_outcomes(ClaimSet(sub.claims, L.sources, L.tday[:n], L.step, L.truth[:, :n], L.meta))


def without(L, srcs, rederive=None, keep_dropped=True):
    """L without the sources `srcs` and their claims. A derived source goes when any of its parents goes (repeated
    through chains); the removed derived sources with several parents are rebuilt from what remains by `rederive`
    (default: Task 15's derived.add, called as derived.add(L) -> ClaimSet on a claim set holding the remaining sources and
    their outcomes; it returns a claim set with outcomes and must rebuild the removed several-parent derived sources'
    claims, records (RECORD claims) included; if that module does not exist yet, they are only removed). rederive
    is also called when L holds RECORD claims, so records are rebuilt without the removed sources. keep_dropped:
    the names of the derived sources listed in `srcs` go into meta["derived_off"], so rederive does not make them
    again (a dropped bg stays dropped). Sources are reindexed (parents remapped); outcomes are recomputed."""
    S = L.sources
    gone = {int(s) for s in srcs}
    changed = True
    while changed:  # derived chains in any order (a child may come before its parent)
        changed = False
        for i in range(len(S)):
            if i not in gone and S.derived[i] and any(p in gone for p in S.parents[i]):
                gone.add(i)
                changed = True
    keep_s = [i for i in range(len(S)) if i not in gone]
    src_map = np.full(len(S), -1, _I8)
    src_map[keep_s] = np.arange(len(keep_s))
    keep_c = np.flatnonzero(~np.isin(L.claims.src, list(gone)) & (L.claims.kind != OUTCOME))
    out = _subset(L, keep_c, S.take(keep_s), src_map)
    if keep_dropped:
        off = set(out.meta.get("derived_off", ())) | {S.name[int(s)] for s in srcs if S.derived[int(s)]}
        if off:
            out.meta["derived_off"] = sorted(off)
    add = None
    try:
        from eventpfn import derived as _der
        add = _der.add
    except ImportError:
        pass
    if rederive is None:
        rederive = add
    multi = any(S.derived[i] and len(S.parents[i]) > 1 for i in gone)
    if rederive is not None and (multi or (out.claims.kind == RECORD).any()):
        # derived.add recomputes the outcomes at its end and reads none before (its lead-class pruning only removes
        # outcomes of what it removes), so it is given the reduced claim set without them; any other rederive gets
        # them, as before
        return rederive(out) if rederive is add else rederive(with_outcomes(out))
    return with_outcomes(out)


# ================================================================ the bridge from v8 series

_V8 = None


def _v8():
    global _V8
    if _V8 is None:
        raise RuntimeError("Legacy v8 series bridge is not included in the standalone EventPFN package")
        _V8 = E8
    return _V8


_OCC_STD = ("idx", "k", "h", "ev", "lead_h", "hint", "qable")
_REBUILT = {"y", "tday", "step", "occ", "S", "evrow", "fin", "mloc", "sloc", "lz", "base", "be", "spread", "base2",
            "sibs"}


def _kind_embedding(S):
    """Content vectors (K x NCONTENT) whose dot products approximate the kind similarity S (top eigenpairs)."""
    S = np.asarray(S, float)
    K = len(S)
    w, V = np.linalg.eigh((S + S.T) / 2)
    o = np.argsort(-w)[:NCONTENT]
    E = np.zeros((K, NCONTENT))
    E[:, :len(o)] = V[:, o] * np.sqrt(np.maximum(w[o], 0))
    return E


def _forecast_claims(b, sp, src, qty, issued, lclass):
    b = np.asarray(b, float)
    N = len(b)
    fin = np.isfinite(b)
    if sp is not None:
        fin |= np.isfinite(sp).any(1)
    r = np.flatnonzero(fin)
    iss = np.arange(N, dtype=float) if issued is None else np.asarray(issued, float)
    iss = np.where(np.isfinite(iss), iss, np.arange(N))[r]
    lead = (r + 1) - iss
    if lclass is None:
        if issued is None:
            lc = np.ones(len(r), _I8)
        else:
            ul = np.unique(lead)
            lc = np.full(len(r), int(round(ul[0])) if len(ul) == 1 else BLOCK, _I8)
    else:
        lc = np.broadcast_to(np.asarray(lclass, _I8), (N,))[r] if np.ndim(lclass) else np.full(len(r), lclass, _I8)
    lo = sp[r, 0] if sp is not None else np.nan
    hi = sp[r, 1] if sp is not None else np.nan
    return Claims(len(r), src=src, issued=iss, a0=r, a1=r + 1, qty=qty, loc=b[r], lo=lo, hi=hi, lead=lead,
                  lclass=lc)


def _occ_claims(occ, src, qty, emb):
    """One statement per occurrence (ev) covering its run; the exact rows in extra['v8_occ']."""
    n = len(occ["idx"])
    if not n:
        return None
    ev = occ["ev"]
    u, first, inv = np.unique(ev, return_index=True, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
    E = len(u)
    iss, a0, a1 = np.zeros(E), np.zeros(E, _I8), np.zeros(E, _I8)
    head = np.zeros(E, _I8)
    rows = np.empty(E, object)
    for g in range(E):
        P = order[bounds[g]:bounds[g + 1]]  # positions, in table order
        idx, h = occ["idx"][P], occ["h"][P]
        iss[g] = idx.min()
        st, cnt = np.unique(idx - h, return_counts=True)
        a0[g] = st[np.argmax(cnt)]
        a1[g] = max(idx.max() + 1, a0[g] + 1)
        head[g] = P[0]
        rows[g] = {"pos": P, **{f: occ[f][P] for f in occ}}
    hint = occ["hint"][head]
    k = occ["k"][head]
    extra = {"hint": hint, "qable": occ["qable"][head], "lead_h": occ["lead_h"][head], "k": k, "v8_occ": rows}
    if "sev" in occ:
        extra["sev"] = occ["sev"][head]
    content = emb[np.clip(k, 0, len(emb) - 1)] if len(emb) else np.nan
    return Claims(E, extra=extra, src=src, issued=iss, a0=a0, a1=a1, qty=qty, conf=hint[:, 0], direction=hint[:, 1],
                  size=hint[:, 2], content=content)


def _occ_spec(occ):
    return [(f, np.asarray(occ[f]).dtype.str, np.asarray(occ[f]).shape[1:]) for f in occ]


def from_series(ser, issued=None, lclass=None, agg="mean"):
    """A claim set from a v8 series dict (y, base, spread, base2, occ, S, sibs). Sources: 0 the series (truth), then
    base 1 (if the series has one), base 2 (if any), one text source (if any key has occurrences), then per other key
    its truth source and its base. Truth row r is issued at r + 1; base[t] at issued[t] (default t: lead 1, lead class
    1). `issued` is an array for base 1, or a pair / dict {"base": ..., "base2": ...}; nan entries default to t.
    `lclass` likewise (default: the constant lead if the leads are constant, else BLOCK). Outcomes are added."""
    y = np.asarray(ser["y"], float)
    N = len(y)
    sibs = ser.get("sibs") or []
    if isinstance(issued, dict):
        iss1, iss2 = issued.get("base"), issued.get("base2")
    elif isinstance(issued, (list, tuple)):
        iss1, iss2 = issued
    else:
        iss1 = iss2 = issued
    if isinstance(lclass, dict):
        lc1, lc2 = lclass.get("base"), lclass.get("base2")
    elif isinstance(lclass, (list, tuple)):
        lc1, lc2 = lclass
    else:
        lc1 = lc2 = lclass
    S_ = Sources(agg=[agg] * (1 + len(sibs)))
    parts = [truth_claims(y, S_.add("truth", is_truth=True, dense=True, numeric=True, qty=0), 0)]
    has_base = ser.get("base") is not None
    if has_base:
        s = S_.add("base1", dense=True, numeric=True, qty=0)
        parts.append(_forecast_claims(ser["base"], ser.get("spread"), s, 0, iss1, lc1))
    if ser.get("base2") is not None:
        s = S_.add("base2", dense=True, numeric=True, qty=0)
        parts.append(_forecast_claims(ser["base2"], None, s, 0, iss2, lc2))
    S_mat = np.asarray(ser.get("S", np.ones((1, 1))), float)
    emb = _kind_embedding(S_mat)
    occs = [ser["occ"]] + [sb.get("occ") for sb in sibs]
    tx = S_.add("text", qty=0) if any(o is not None and len(o["idx"]) for o in occs) else None
    if tx is not None:
        parts.append(_occ_claims(ser["occ"], tx, 0, emb))
    sib_meta = []
    for q, sb in enumerate(sibs, start=1):
        parts.append(truth_claims(sb["y"], S_.add(f"truth:{q}", is_truth=True, dense=True, numeric=True, qty=q), q))
        if sb.get("b") is not None:
            parts.append(_forecast_claims(sb["b"], None, S_.add(f"base:{q}", dense=True, numeric=True, qty=q), q,
                                          None, None))
        o = sb.get("occ")
        if tx is not None and o is not None:
            parts.append(_occ_claims(o, tx, q, emb))
        sib_meta.append(dict(has_base=sb.get("b") is not None, occ=_occ_spec(o if o is not None else _v8().D.empty_occ())))
    truth = np.vstack([y] + [np.asarray(sb["y"], float) for sb in sibs]) if sibs else y[None]
    meta = dict(v8=dict(has_base=has_base, has_spread=ser.get("spread") is not None, occ=_occ_spec(ser["occ"]),
                        sibs=sib_meta, has_sibs="sibs" in ser),
                S=S_mat, other={k: v for k, v in ser.items() if k not in _REBUILT})
    L = ClaimSet(Claims.concat(parts), S_, ser["tday"], ser["step"], truth, meta)
    return with_outcomes(L)


# ================================================================ the bridge back to v8 series

def _base_array(c, s, N, want_band):
    """Source s's most recently issued one-row forecast of each row t visible at t (any lead class); and its band."""
    m = np.flatnonzero((c.src == s) & (c.kind == STATEMENT) & (c.a1 - c.a0 == 1) & (c.issued <= c.a0) & (c.a0 >= 0)
                       & (c.a0 < N) & ~c.watch)
    b = np.full(N, np.nan)
    sp = np.full((N, 2), np.nan)
    if len(m):
        o = m[np.lexsort((np.arange(len(m)), c.issued[m], c.a0[m]))]
        r = c.a0[o].astype(_I8)
        lastm = np.r_[r[1:] != r[:-1], True]
        o, r = o[lastm], r[lastm]
        b[r] = c.loc[o]
        sp[r, 0], sp[r, 1] = c.lo[o], c.hi[o]
    has_band = np.isfinite(sp).any() if want_band is None else want_band
    return b, (sp if has_band else None)


def _empty_occ(spec):
    return {f: np.zeros((0,) + tuple(sh), np.dtype(dt)) for f, dt, sh in spec}


def _occ_table(L, qty, spec, step_days, kind_of):
    """The v8 occurrence table of quantity qty from the claim set's text statements: bridged ones from their exact rows,
    native ones expanded (rows from ceil(issued) to a1 - 1, or the issue row alone for a report after its run;
    h = row - a0; lead_h = (a0 - issued) in hours when issued <= a0, else nan; hint = (conf, direction, size,
    a1 - a0); qable True)."""
    c, S = L.claims, L.sources
    N = L.N
    st = np.flatnonzero((c.kind == STATEMENT) & (c.qty == qty) & ~c.watch & ~S.numeric[c.src] & ~S.is_truth[c.src]
                        & ~S.derived[c.src])  # derived peers claims are not text
    vo = c.extra.get("v8_occ")
    chunks, big = [], np.iinfo(_I8).max // 4
    names = [f for f, _, _ in spec]
    for i in st:
        e = vo[i] if vo is not None else None
        if e is not None:
            chunks.append({f: e[f] for f in names} | {"pos": e["pos"]})
            continue
        iss, a0, a1 = c.issued[i], int(c.a0[i]), int(c.a1[i])
        first = int(math.ceil(iss - 1e-9))
        rows = np.arange(first, max(a1, first + 1))
        rows = rows[(rows >= 0) & (rows < N)]
        n = len(rows)
        if not n:
            continue
        lead = (a0 - iss) * step_days * 24 if iss <= a0 else np.nan
        hint = np.array([c.conf[i], c.direction[i], c.size[i], a1 - a0], float)
        ch = {"idx": rows.astype(_I8), "k": np.full(n, kind_of(i), _I8), "h": (rows - a0).astype(_I8),
              "ev": np.full(n, 10 ** 9 + i, _I8), "lead_h": np.full(n, lead), "hint": np.tile(hint, (n, 1)),
              "qable": np.ones(n, bool), "pos": np.full(n, big + i, _I8)}
        for f, dt, sh in spec:
            if f not in ch:
                ch[f] = _fill_like(np.zeros((1,) + tuple(sh), np.dtype(dt)), n)
        chunks.append(ch)
    if not chunks:
        return _empty_occ(spec)
    out = {f: np.concatenate([ch[f] for ch in chunks]).astype(np.dtype(dt)) for f, dt, _ in spec}
    pos = np.concatenate([ch["pos"] for ch in chunks])
    o = np.lexsort((pos, out["idx"]))
    return {f: v[o] for f, v in out.items()}


def to_series(L, rng=None):
    """A v8 series dict from a claim set (eventpfn8.tokens reads it). For claim sets built by from_series the arrays are
    the original ones. Otherwise: base[t] is base 1's most recently issued forecast of row t visible at t, from any
    lead class (base 1 = the first non-derived numeric non-truth source about the target); base2 the same for one
    further base, drawn uniformly (rng, default seed 0) when there are more than two; spread = base 1's band if it
    has one; occ from the text statements (module doc; sev left out); other keys from quantities 1.. with their first
    base; S from the claim set's meta, else from the statements' mean content per kind; sloc, step, tday through
    eventpfn_direct.make_series and binfo as eventpfn8.sample_world fills it."""
    E8 = _v8()
    D = E8.D
    c, S = L.claims, L.sources
    N = L.N
    v8 = L.meta.get("v8")
    step_days = _step_days(L.step)
    std_spec = _occ_spec(D.empty_occ())

    def bases(q):
        return [s for s in range(len(S)) if S.qty[s] == q and S.numeric[s] and not S.derived[s]
                and not S.is_truth[s]]

    # kinds and similarity
    kmap = {}
    S_meta = L.meta.get("S")
    k_extra = c.extra.get("k")
    K0 = len(S_meta) if S_meta is not None else 0

    def kind_of(i):
        if k_extra is not None and k_extra[i] >= 0:
            return int(k_extra[i])
        s = int(c.src[i])
        if s not in kmap:
            kmap[s] = K0 + len(kmap)
        return kmap[s]

    occ_spec = v8["occ"] if v8 else std_spec
    occ = _occ_table(L, 0, occ_spec, step_days, kind_of)
    sib_occ = []
    for q in range(1, L.Q):
        sp_q = v8["sibs"][q - 1]["occ"] if v8 and q - 1 < len(v8["sibs"]) else std_spec
        sib_occ.append(_occ_table(L, q, sp_q, step_days, kind_of))
    kmax = max([int(o["k"].max()) + 1 for o in [occ] + sib_occ if len(o["k"])] + [1])
    if S_meta is not None and len(S_meta) >= kmax:
        Smat = np.asarray(S_meta, float)
    else:
        Smat = np.eye(kmax)
        if S_meta is not None:
            Smat[:K0, :K0] = S_meta
        st = np.flatnonzero((c.kind == STATEMENT) & ~c.watch & ~S.numeric[c.src] & ~S.derived[c.src])
        means = {}
        for i in st:
            k = kind_of(i)
            if K0 <= k < kmax and np.isfinite(c.content[i]).all():  # a kind with no occurrence row has none
                means.setdefault(k, []).append(c.content[i].astype(float))
        ks = sorted(means)
        M = {k: np.mean(means[k], 0) for k in ks}
        for a in ks:
            for b in ks:
                na, nb = np.linalg.norm(M[a]), np.linalg.norm(M[b])
                if a != b and na > 0 and nb > 0:
                    Smat[a, b] = np.clip(M[a] @ M[b] / (na * nb), 0, 1)
    ser = D.make_series(L.truth[0].copy(), L.tday.copy(), step_days, occ, Smat)
    # bases
    b0 = bases(0)
    if v8 and not v8["has_base"]:
        pass
    else:
        if b0:
            want = v8["has_spread"] if v8 else None
            base, spread = _base_array(c, b0[0], N, want)
        else:
            base, spread = np.full(N, np.nan), None
        base2 = None
        if len(b0) > 1:
            if len(b0) == 2:
                s2 = b0[1]
            else:
                rng = np.random.default_rng(0) if rng is None else rng
                s2 = b0[1 + int(rng.integers(len(b0) - 1))]
            base2, _ = _base_array(c, s2, N, False)
        E8.attach_base(ser, base, spread, base2)
    # other keys
    sibs = []
    for q in range(1, L.Q):
        bq = bases(q)
        sb_has = v8["sibs"][q - 1]["has_base"] if v8 and q - 1 < len(v8["sibs"]) else bool(bq)
        b = _base_array(c, bq[0], N, False)[0] if (sb_has and bq) else (np.full(N, np.nan) if sb_has else None)
        sibs.append(dict(y=L.truth[q].copy(), base=b, occ=sib_occ[q - 1]))
    if not v8 or v8.get("has_sibs", True):
        E8.attach_panel(ser, sibs)
    ser["binfo"] = dict(regime="v9", w=np.nan, p=np.nan, cp=-1, oracle=False, real=False, state_kinds=None)
    for k, v in L.meta.get("other", {}).items():
        ser[k] = v
    return ser


# ================================================================ wire format (AWS -> vast.ai; controller ruling 20 Nov)
#
# One record = MAGIC (4 bytes) + uint16 WIRE_VERSION + uint8 codec (1 zlib level 9, 2 zstd) + the compressed payload.
# The payload is uint32 header length + a JSON header (the tree of the claim set, each array a reference to a blob) +
# the blobs, columnar. Precision:
#   exact:   every integer field (src, qty, thread, role, watch, kind, lclass, ref, selector, span; extra ints and
#            bools; occurrence idx, k, h, ev, qable), stored in the narrowest integer type, delta-encoded when that is
#            no wider; every time field (issued, a0, a1, lead, tday, extra and occurrence lead_h), stored as integers
#            (whole rows, or minutes of a row: x * 1440) when that is bit-exact, else as float64; lead is not stored
#            when it equals (a0 + 1) - issued, as the claim set requires.
#   float32: every value field (truth, loc, lo, hi, conf, size, direction, surprise, err_level, err_consensus,
#            content, stats, extra hint and sev, meta arrays such as S and loc_eff). The spec states no resolution
#            that would allow float16, so none is float16.
# A column holding one value throughout (often all nan) is stored as that value.
import json as _json
import struct as _struct
import zlib as _zlib

MAGIC, SHARD_MAGIC, WIRE_VERSION = b"V9LG", b"V9LS", 1
_TIME_FIELDS = {"issued", "a0", "a1", "lead", "tday", "lead_h"}
_EXACT_FLOAT_KEYS = _TIME_FIELDS
try:  # zstandard is not in the Mac venv (20 Nov); zlib level 9 is used then
    import zstandard as _zstd
except ImportError:
    _zstd = None
CODEC = 2 if _zstd is not None else 1


def _compress(b):
    if CODEC == 2:
        return _zstd.ZstdCompressor(level=19).compress(b)
    return _zlib.compress(b, 9)


def _decompress(b, codec):
    if codec == 1:
        return _zlib.decompress(b)
    if codec == 2:
        if _zstd is None:
            raise RuntimeError("this record is zstd-compressed and zstandard is not installed")
        return _zstd.ZstdDecompressor().decompress(b)
    raise ValueError(f"unknown codec {codec}")


def _narrow(a):
    a = np.asarray(a, _I8)
    if not len(a):
        return a.astype(np.int8)
    lo, hi = int(a.min()), int(a.max())
    for dt in (np.int8, np.int16, np.int32, np.int64):
        ii = np.iinfo(dt)
        if ii.min <= lo and hi <= ii.max:
            return a.astype(dt)


class _W:
    """Collects blobs while the header tree is built."""

    def __init__(self):
        self.blobs, self.off = [], 0

    def blob(self, a):
        a = np.ascontiguousarray(a)
        b = a.tobytes()
        ref = [a.dtype.str, list(a.shape), self.off, len(b)]
        self.blobs.append(b)
        self.off += len(b)
        return ref

    def ints(self, a):
        a = np.asarray(a)
        shape = list(a.shape)
        flat = a.reshape(-1).astype(_I8)
        if len(flat) and (flat == flat[0]).all():
            return {"c": "const", "v": int(flat[0]), "shape": shape, "dt": a.dtype.str}
        raw = _narrow(flat)
        d = _narrow(np.diff(flat, prepend=0)) if len(flat) else raw
        if d.itemsize <= raw.itemsize:
            return {"c": "delta", "b": self.blob(d), "shape": shape, "dt": a.dtype.str}
        return {"c": "int", "b": self.blob(raw), "shape": shape, "dt": a.dtype.str}

    def bools(self, a):
        a = np.asarray(a, bool)
        return {"c": "bits", "b": self.blob(np.packbits(a.reshape(-1))), "shape": list(a.shape)}

    def floats(self, a, exact):
        a = np.asarray(a)
        shape, dt = list(a.shape), a.dtype.str
        flat = a.reshape(-1)
        fin = np.isfinite(flat)
        if len(flat) and ((flat == flat[0]).all() or (~fin).all() and np.isnan(flat).all()):
            v = flat[0].item()
            return {"c": "const", "v": None if math.isnan(v) else v, "shape": shape, "dt": dt}
        if not exact:
            if a.ndim and len(a) and np.isnan(a).mean() >= 0.25:  # sparse: rows that are all nan are not stored
                rows = ~np.isnan(a.reshape(len(a), -1)).all(1)
                return {"c": "sparse", "m": self.bools(rows), "b": self.blob(a[rows].astype(np.float32)),
                        "shape": shape, "dt": dt}
            return {"c": "f32", "b": self.blob(flat.astype(np.float32)), "shape": shape, "dt": dt}
        isn = np.isnan(flat)
        nanmask = None if not isn.any() else self.bools(isn)
        v = flat[~isn].astype(np.float64)
        for scale in (1, 1440) if np.isfinite(v).all() else ():
            q = np.round(v * scale)
            if np.abs(q).max(initial=0) < 2 ** 52 and np.array_equal(q / scale, v):
                return {"c": "q", "scale": scale, "nan": nanmask, "v": self.ints(q.astype(_I8)), "shape": shape,
                        "dt": dt}
        return {"c": "f64", "b": self.blob(flat.astype(np.float64)), "shape": shape, "dt": dt}

    def array(self, a, key=""):
        a = np.asarray(a)
        if a.dtype.kind == "b":
            return self.bools(a) | {"dt": "|b1"}
        if a.dtype.kind in "iu":
            return self.ints(a)
        if a.dtype.kind == "f":
            return self.floats(a, key in _EXACT_FLOAT_KEYS)
        if a.dtype.kind == "U":
            return {"c": "str", "v": a.tolist(), "shape": list(a.shape)}
        raise TypeError(f"cannot encode array of dtype {a.dtype}")

    def tree(self, x, key=""):
        if isinstance(x, np.ndarray) and x.dtype != object:
            return {"__a": self.array(x, key)}
        if isinstance(x, np.ndarray):
            return {"__o": [self.tree(v, key) for v in x.reshape(-1)], "shape": list(x.shape)}
        if isinstance(x, dict):
            return {"__d": [[k, self.tree(v, k if isinstance(k, str) else key)] for k, v in x.items()]}
        if isinstance(x, (list, tuple)):
            return {"__l" if isinstance(x, list) else "__t": [self.tree(v, key) for v in x]}
        if isinstance(x, np.generic):
            return {"__s": x.item(), "dt": x.dtype.str}
        if x is None or isinstance(x, (bool, int, str)):
            return x
        if isinstance(x, float):
            return {"__f": None if math.isnan(x) else x}
        raise TypeError(f"cannot encode {type(x)}")


class _R:
    def __init__(self, data):
        self.data = data

    def blob(self, ref):
        dt, shape, off, n = ref
        return np.frombuffer(self.data, np.dtype(dt), count=n // np.dtype(dt).itemsize, offset=off).reshape(shape)

    def array(self, h):
        c, shape = h["c"], tuple(h["shape"])
        n = int(np.prod(shape)) if shape else 1
        if c == "bits":
            return np.unpackbits(self.blob(h["b"]), count=n).astype(bool).reshape(shape)
        if c == "str":
            return np.array(h["v"]).reshape(shape)
        dt = np.dtype(h["dt"])
        if c == "const":
            return np.full(shape, np.nan if h["v"] is None else h["v"], dt)
        if c == "delta":
            return np.cumsum(self.blob(h["b"]).astype(_I8)).astype(dt).reshape(shape)
        if c == "int":
            return self.blob(h["b"]).astype(dt).reshape(shape)
        if c == "sparse":
            m = self.array(h["m"])
            out = np.full(shape, np.nan, dt)
            out[m] = self.blob(h["b"]).astype(dt)
            return out
        if c == "f32" or c == "f64":
            return self.blob(h["b"]).astype(dt).reshape(shape)
        if c == "q":
            q = self.array(h["v"]).astype(np.float64) / h["scale"]
            out = np.full(n, np.nan, dt)
            fin = ~self.array(h["nan"]) if h["nan"] is not None else np.ones(n, bool)
            out[fin] = q
            return out.reshape(shape)
        raise ValueError(f"unknown column code {c}")

    def tree(self, x):
        if not isinstance(x, dict):
            return x
        if "__a" in x:
            return self.array(x["__a"])
        if "__o" in x:
            out = np.empty(len(x["__o"]), object)
            for i, v in enumerate(x["__o"]):
                out[i] = self.tree(v)
            return out.reshape(x["shape"])
        if "__d" in x:
            return {k: self.tree(v) for k, v in x["__d"]}
        if "__l" in x:
            return [self.tree(v) for v in x["__l"]]
        if "__t" in x:
            return tuple(self.tree(v) for v in x["__t"])
        if "__s" in x:
            return np.dtype(x["dt"]).type(x["__s"])
        if "__f" in x:
            return float("nan") if x["__f"] is None else float(x["__f"])
        raise ValueError("bad tree node")


def _loc_is_truth(L):
    c = L.claims
    m = (c.kind != RECORD) & (c.a1 - c.a0 == 1) & (c.qty >= 0) & (c.qty < L.Q) & (c.a0 >= 0) & (c.a0 < L.N)
    i = np.flatnonzero(m)
    t = L.truth[c.qty[i], c.a0[i].astype(_I8)]
    ok = np.isfinite(t) & (t == c.loc[i])
    out = np.zeros(len(c), bool)
    out[i[ok]] = True
    return out


def _occ_wire(w, vo):
    """extra['v8_occ'] (per claim None or a dict of occurrence rows) as columnar tables, one per field set."""
    groups = {}
    for i, e in enumerate(vo):
        if e is not None:
            groups.setdefault(tuple(e), []).append(i)
    out = []
    for fields, idx in groups.items():
        cnt = [len(vo[i]["pos"]) for i in idx]
        cols = {f: w.array(np.concatenate([vo[i][f] for i in idx]), f) for f in fields}
        out.append({"fields": list(fields), "claims": w.ints(np.array(idx)), "counts": w.ints(np.array(cnt)),
                    "cols": cols})
    return {"n": len(vo), "groups": out}


def _occ_unwire(r, h):
    vo = np.empty(h["n"], object)
    for g in h["groups"]:
        idx, cnt = r.array(g["claims"]), r.array(g["counts"])
        cols = {f: r.array(g["cols"][f]) for f in g["fields"]}
        b = np.r_[0, np.cumsum(cnt)]
        for j, i in enumerate(idx):
            vo[i] = {f: cols[f][b[j]:b[j + 1]].copy() for f in g["fields"]}
    return vo


def to_bytes(L):
    """One claim set as a compact record (module section "wire format")."""
    w = _W()
    c = L.claims
    cols = {}
    for name in FIELDS:
        a = getattr(c, name)
        if name == "lead":
            f = np.isfinite(a)
            if np.array_equal(a[f], (c.a0[f] + 1) - c.issued[f]):
                cols[name] = {"c": "lead", "m": w.bools(f)}
                continue
        if name == "loc":  # a one-row claim whose loc is its truth row's value: stored once, in truth
            m = _loc_is_truth(L)
            if m.any():
                a = np.where(m, np.nan, a)
                cols["loc_truth"] = w.bools(m)
        cols[name] = w.array(a, name)
    extra = {}
    for k, v in c.extra.items():
        extra[k] = {"occ": _occ_wire(w, v)} if k == "v8_occ" else w.tree(v, k)
    S = L.sources
    src = dict(name=S.name, parents=[list(p) for p in S.parents], agg=S.agg, is_truth=S.is_truth.tolist(),
               dense=S.dense.tolist(), numeric=S.numeric.tolist(), derived=S.derived.tolist(), qty=S.qty.tolist())
    head = dict(n=len(c), cols=cols, extra=extra, sources=src, tday=w.array(L.tday, "tday"),
                step=L.step if isinstance(L.step, str) else float(L.step), truth=w.array(L.truth, "truth"),
                meta=w.tree(L.meta))
    hb = _json.dumps(head, separators=(",", ":")).encode()
    payload = _struct.pack("<I", len(hb)) + hb + b"".join(w.blobs)
    return MAGIC + _struct.pack("<HB", WIRE_VERSION, CODEC) + _compress(payload)


def from_bytes(b):
    """The claim set in a record made by to_bytes."""
    b = bytes(b)
    if b[:4] != MAGIC:
        raise ValueError("not a v9 claim set record")
    ver, codec = _struct.unpack("<HB", b[4:7])
    if ver != WIRE_VERSION:
        raise ValueError(f"wire version {ver}, this code reads {WIRE_VERSION}")
    p = _decompress(b[7:], codec)
    (hl,) = _struct.unpack("<I", p[:4])
    head = _json.loads(p[4:4 + hl])
    r = _R(memoryview(p)[4 + hl:])
    n = head["n"]
    fields = {}
    for name, h in head["cols"].items():
        if h.get("c") == "lead" or name == "loc_truth":
            continue
        fields[name] = r.array(h)
    truth = r.array(head["truth"])
    truth = truth[None] if truth.ndim == 1 else truth
    if "loc_truth" in head["cols"]:
        m = r.array(head["cols"]["loc_truth"])
        fields["loc"][m] = truth[fields["qty"][m], fields["a0"][m].astype(_I8)]
    if "lead" in head["cols"] and head["cols"]["lead"].get("c") == "lead":
        m = r.array(head["cols"]["lead"]["m"])
        lead = np.full(n, np.nan)
        lead[m] = (fields["a0"][m] + 1) - fields["issued"][m]
        fields["lead"] = lead
    extra = {k: (_occ_unwire(r, v["occ"]) if k == "v8_occ" else r.tree(v)) for k, v in head["extra"].items()}
    c = Claims(n, extra=extra, **fields)
    s = head["sources"]
    S = Sources(s["agg"])
    for i in range(len(s["name"])):
        S.add(s["name"][i], s["is_truth"][i], s["dense"][i], s["numeric"][i], s["derived"][i], s["parents"][i],
              s["qty"][i])
    return ClaimSet(c, S, r.array(head["tday"]), head["step"], truth, r.tree(head["meta"]))


def write_shard(path, claim_sets):
    """Packs claim sets into one shard file: SHARD_MAGIC, uint16 WIRE_VERSION, then per claim set a uint64 length and its
    to_bytes record. Returns the number of claim sets written."""
    n = 0
    with open(path, "wb") as f:
        f.write(SHARD_MAGIC + _struct.pack("<H", WIRE_VERSION))
        for L in claim_sets:
            rec = to_bytes(L)
            f.write(_struct.pack("<Q", len(rec)))
            f.write(rec)
            n += 1
    return n


def read_shard(path):
    """Iterates over the claim sets of a shard file written by write_shard."""
    with open(path, "rb") as f:
        head = f.read(6)
        if len(head) != 6 or head[:4] != SHARD_MAGIC:
            raise ValueError("not a v9 claim set shard")
        (ver,) = _struct.unpack("<H", head[4:])
        if ver != WIRE_VERSION:
            raise ValueError(f"shard wire version {ver}, this code reads {WIRE_VERSION}")
        while True:
            lb = f.read(8)
            if not lb:
                return
            if len(lb) != 8:
                raise ValueError("truncated shard (length prefix)")
            (n,) = _struct.unpack("<Q", lb)
            rec = f.read(n)
            if len(rec) != n:
                raise ValueError(f"truncated shard (record of {n} bytes, {len(rec)} read)")
            yield from_bytes(rec)
