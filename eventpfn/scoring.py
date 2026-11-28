"""Probabilistic forecast scoring: 99-quantile export, fine-grid CRPS, coverage, IS90, PIT KS, and weekly bootstrap."""
import numpy as np
import torch

from eventpfn import model as Mo

LEVELS99 = np.round(np.arange(1, 100) / 100.0, 2)
N_U = 2000


def bar_quantiles(P, edges, levels=LEVELS99):
    """Quantiles of binned predictive distributions P (n, K) on `edges` (K + 1) via piecewise-linear CDF."""
    P = np.asarray(P, np.float64)
    c = np.cumsum(P, 1)
    c /= np.maximum(c[:, -1:], 1e-300)
    K = P.shape[1]
    out = np.empty((len(P), len(levels)))
    for i, a in enumerate(levels):
        j = np.clip((c < a).sum(1), 0, K - 1)
        lo = np.where(j > 0, np.take_along_axis(c, np.maximum(j - 1, 0)[:, None], 1)[:, 0], 0.0)
        pj = np.take_along_axis(P, j[:, None], 1)[:, 0] / np.maximum(c[:, -1], 1e-300)
        out[:, i] = edges[j] + np.clip((a - lo) / np.maximum(pj, 1e-300), 0, 1) * (edges[j + 1] - edges[j])
    return out


def bar_point(P, edges, cen, scl, agg="mean"):
    """Point forecast in native units (mean, or log E[exp(y)] over 1%-99% for logmeanexp targets)."""
    P = np.asarray(P, np.float64)
    a, b = edges[None, :-1], edges[None, 1:]
    if agg != "logmeanexp":
        return cen + scl * (P * (a + b) / 2).sum(1)
    zq = bar_quantiles(P, edges, (0.01, 0.99))
    u = np.clip(a, zq[:, :1], zq[:, 1:])
    v = np.clip(b, zq[:, :1], zq[:, 1:])
    frac = np.where(b - a > 0, (v - u) / (b - a), 0.0)
    mass = (P * frac).sum(1)
    s = np.asarray(scl, float)[:, None]
    top = s * zq[:, 1:]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        w = s * (v - u)
        seg = np.where(
            w > 1e-12,
            (np.exp(s * v - top) - np.exp(s * u - top)) / np.maximum(w, 1e-300),
            np.exp(s * u - top),
        )
        m = (P * frac * seg).sum(1) / np.maximum(mass, 1e-300)
    return cen + top[:, 0] + np.log(m)


def bar_scores(P, edges, z, scl):
    """Exact (crps, log_score) of binned predictives at target `z` (frame units), returned in native units."""
    z = np.asarray(z, float)
    ok = np.isfinite(z)
    crps = np.full(len(z), np.nan)
    logs = np.full(len(z), np.nan)
    if ok.any():
        e = torch.as_tensor(edges, dtype=torch.float64)
        crps[ok] = Mo.crps_bars(
            torch.as_tensor(P[ok], dtype=torch.float64),
            e,
            torch.as_tensor(z[ok], dtype=torch.float64),
        ).numpy() * scl[ok]
        j = np.clip(np.searchsorted(edges, z[ok], "right") - 1, 0, P.shape[1] - 1)
        dens = P[ok][np.arange(ok.sum()), j] / (edges[j + 1] - edges[j])
        logs[ok] = -np.log(np.maximum(dens, 1e-300)) + np.log(scl[ok])
    return crps, logs


def crps_fine(y, q, levels=LEVELS99, n=N_U, chunk=4000):
    """Fine-grid CRPS (Eq. 5 of the paper): M=2,000 midpoint rule over piecewise-linear quantile function
    through the 99 exported levels with linearly extrapolated outer tails."""
    y = np.asarray(y, float)
    lv = np.asarray(levels, float)
    q = np.sort(np.asarray(q, float), 1)
    u = (np.arange(n) + 0.5) / n
    ext = np.r_[0.0, lv, 1.0]
    Q = np.c_[
        q[:, 0] - (q[:, 1] - q[:, 0]) / (lv[1] - lv[0]) * lv[0],
        q,
        q[:, -1] + (q[:, -1] - q[:, -2]) / (lv[-1] - lv[-2]) * (1 - lv[-1]),
    ]
    idx = np.clip(np.searchsorted(ext, u) - 1, 0, len(ext) - 2)
    w = (u - ext[idx]) / (ext[idx + 1] - ext[idx])
    out = np.full(len(y), np.nan)
    for s in range(0, len(y), chunk):
        Qs = Q[s:s + chunk]
        Qu = Qs[:, idx] * (1 - w) + Qs[:, idx + 1] * w
        ys = y[s:s + chunk, None]
        out[s:s + chunk] = 2.0 * (((ys < Qu) - u[None]) * (Qu - ys)).mean(1)
    return out


def cov90(y, q, levels=LEVELS99):
    """Central 90% empirical interval coverage (between the 5% and 95% quantiles)."""
    lv = np.asarray(levels, float)
    i05 = int(np.argmin(np.abs(lv - 0.05)))
    i95 = int(np.argmin(np.abs(lv - 0.95)))
    y = np.asarray(y, float)
    lo, hi = np.asarray(q[:, i05], float), np.asarray(q[:, i95], float)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok]))) if ok.any() else float("nan")


def is90(y, q, levels=LEVELS99):
    """Mean central 90% Winkler / interval score (alpha = 0.10)."""
    lv = np.asarray(levels, float)
    i05 = int(np.argmin(np.abs(lv - 0.05)))
    i95 = int(np.argmin(np.abs(lv - 0.95)))
    y = np.asarray(y, float)
    lo, hi = np.asarray(q[:, i05], float), np.asarray(q[:, i95], float)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return float("nan")
    yy, l, h = y[ok], lo[ok], hi[ok]
    score = (h - l) + (2.0 / 0.10) * (np.maximum(l - yy, 0.0) + np.maximum(yy - h, 0.0))
    return float(np.mean(score))


def pit_ks(y, q, levels=LEVELS99):
    """Probability-integral-transform (PIT) Kolmogorov-Smirnov statistic against Uniform(0, 1)."""
    lv = np.asarray(levels, float)
    y = np.asarray(y, float)
    q = np.sort(np.asarray(q, float), 1)
    ok = np.isfinite(y) & np.isfinite(q).all(1)
    if not ok.any():
        return float("nan")
    yy, qq = y[ok], q[ok]
    ext = np.r_[0.0, lv, 1.0]
    Q = np.c_[
        qq[:, 0] - (qq[:, 1] - qq[:, 0]) / (lv[1] - lv[0]) * lv[0],
        qq,
        qq[:, -1] + (qq[:, -1] - qq[:, -2]) / (lv[-1] - lv[-2]) * (1 - lv[-1]),
    ]
    pit = np.empty(len(yy), float)
    for i in range(len(yy)):
        pit[i] = float(np.interp(yy[i], Q[i], ext))
    pit.sort()
    n = len(pit)
    ecdf_hi = np.arange(1, n + 1) / n
    ecdf_lo = np.arange(0, n) / n
    return float(max(np.max(np.abs(ecdf_hi - pit)), np.max(np.abs(pit - ecdf_lo))))


def weekly_bootstrap(crps_a, crps_b, tday, n_boot=2000, seed=0):
    """Synchronised calendar-week block bootstrap for the summed CRPS ratio rho = sum(A)/sum(B).
    tday: days since epoch (int(floor(tday / 7)) defines calendar weeks shared across all series)."""
    a = np.asarray(crps_a, float)
    b = np.asarray(crps_b, float)
    t = np.asarray(tday, float)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(t)
    a, b, t = a[ok], b[ok], t[ok]
    weeks = np.floor(t / 7.0).astype(np.int64)
    uniq, inv = np.unique(weeks, return_inverse=True)
    sa = np.bincount(inv, weights=a, minlength=len(uniq))
    sb = np.bincount(inv, weights=b, minlength=len(uniq))
    ratio = float(sa.sum() / sb.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(int(n_boot), len(uniq)))
    ra = sa[idx].sum(1)
    rb = sb[idx].sum(1)
    ratios = ra / np.maximum(rb, 1e-300)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    diff = ra - rb
    p_val = float(2.0 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
    return dict(ratio=ratio, ci95=[float(lo), float(hi)], p_value=min(1.0, p_val), n_rows=int(len(a)), n_weeks=int(len(uniq)))


def summarize_predictions(y, q, levels=LEVELS99):
    """Compute core probabilistic evaluation metrics from 99 exported quantiles."""
    cf = crps_fine(y, q, levels=levels)
    ok = np.isfinite(cf)
    return dict(
        n=int(ok.sum()),
        crps_fine=float(np.mean(cf[ok])) if ok.any() else float("nan"),
        cov90=cov90(y, q, levels=levels),
        is90=is90(y, q, levels=levels),
        pit_ks=pit_ks(y, q, levels=levels),
    )
