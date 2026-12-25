"""
structuraldecompose — Python port of the R package StructuralDecompose.

Decomposes a level-shifted time series into trend, seasonality and remainder.
Breakpoints first, then cleaning (median / mean / level-length), anomaly
clipping, piecewise smoothing, and STL on the detrended series.

Dependencies: numpy, ruptures, statsmodels (matplotlib only for plot=True).

Break convention (same as the R package): breaks are segment boundaries
including 0 and n. Segment i is  y[breaks[i]:breaks[i+1]]  in Python, which is
exactly  y[(breaks[i]+1):breaks[i+1]]  in R, so break values match R 1:1.
ruptures returns segment ends including n, i.e. the same convention minus 0.

Breakpoint algorithms (all via ruptures):
  * 'strucchange'  -> rpt.Dynp, exact least-squares segmentation (Bai-Perron),
                      number of breaks chosen by BIC as in strucchange.
  * 'changepoint'  -> rpt.Binseg with an MBIC-style penalty. The series is
                      scaled by a robust noise estimate first; R's cpt.mean
                      assumes unit variance.
  * 'pelt'         -> rpt.Pelt, exact penalised search; fast on long series.
  * 'segmented'    -> rpt.Dynp with the continuous piecewise-linear cost
                      ('clinear'), one break, as segmented's default npsi = 1.
Other difference from R:
  * 'loess' smoothing -> direct local quadratic fit (R interpolates a kd-tree).
  * If break_level is too small for the series, a segment size of 2 is used
    with a warning. R warns and returns no breaks.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import ruptures as rpt
from statsmodels.nonparametric.smoothers_lowess import lowess as _sm_lowess
from statsmodels.tsa.seasonal import STL

__all__ = [
    "BreakPoints", "SeasonalBreaks", "MedianCleaning", "MeanCleaning",
    "LevelCheck", "AnomalyDetection", "Smoothing", "StructuralDecompose",
]

BREAK_ALGORITHMS = ("strucchange", "changepoint", "pelt", "segmented")


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


# ---------------------------------------------------------------------------
# Breakpoint algorithms (ruptures)
# ---------------------------------------------------------------------------

def _robust_sd(y: np.ndarray) -> float:
    """Noise sd from first differences (MAD / sqrt 2); robust to level shifts."""
    d = np.diff(y)
    sd = np.median(np.abs(d - np.median(d))) * 1.4826 / math.sqrt(2)
    return sd if sd > 0 else (np.std(y) or 1.0)


def _strip_end(bkps, n: int) -> list[int]:
    return [int(b) for b in bkps if 0 < b < n]


def _dynp_bic(y: np.ndarray, h: int, max_breaks: int, model: str) -> list[int]:
    """strucchange::breakpoints(y ~ 1): exact segmentation for each m, pick m by BIC.

    BIC uses strucchange's parameter count (k + 1) * (m + 1) with k = 1.
    """
    n = len(y)
    m_max = min(max_breaks, n // h - 1)
    if m_max < 1:
        return []
    algo = rpt.Dynp(model=model, min_size=h, jump=1).fit(y)

    best_bic, best = n * math.log(max(np.sum((y - y.mean()) ** 2), 1e-300) / n) + math.log(n) * 2, []
    for m in range(1, m_max + 1):
        try:
            bkps = algo.predict(n_bkps=m)
        except rpt.exceptions.BadSegmentationParameters:
            break
        rss = max(algo.cost.sum_of_costs(bkps), 1e-300)
        bic = n * math.log(rss / n) + math.log(n) * 2 * (m + 1)
        if bic < best_bic:
            best_bic, best = bic, bkps
    return _strip_end(best, n)


def _penalised(y: np.ndarray, method: str, model: str, min_size: int,
               penalty: float | None, max_breaks: int | None) -> list[int]:
    """Binseg / Pelt on the robustly scaled series with an MBIC-style penalty 3·log(n)."""
    n = len(y)
    z = (y - np.median(y)) / _robust_sd(y)
    pen = 3.0 * math.log(n) if penalty is None else penalty
    Algo = rpt.Binseg if method == "binseg" else rpt.Pelt
    bkps = _strip_end(Algo(model=model, min_size=min_size, jump=1).fit(z).predict(pen=pen), n)
    if max_breaks is not None and len(bkps) > max_breaks and method == "binseg":
        bkps = _strip_end(rpt.Binseg(model=model, min_size=min_size, jump=1)
                          .fit(z).predict(n_bkps=max_breaks), n)
    return bkps


def BreakPoints(timeseries, frequency: int = 52, break_algorithm: str = "strucchange",
                break_level: float = 0.05, max_breaks: int | None = None,
                model: str = "l2", penalty: float | None = None) -> np.ndarray:
    """Generate breakpoints. Returns sorted boundaries always including 0 and n.

    break_level : minimal segment size h, a fraction of n if < 1 else a count
                  (used by every ruptures algorithm as min_size).
    max_breaks  : cap on the number of breaks. For 'strucchange' None means 15
                  (R searches up to n // h - 1, which is slow and rarely needed);
                  for 'changepoint' None means 5, R's default Q.
    model       : ruptures cost for 'strucchange' / 'changepoint' / 'pelt':
                  'l2' (mean shifts, as R), 'normal' (mean + variance),
                  'rbf' (distribution), 'ar' (autoregressive), ...
    penalty     : penalty for 'changepoint' / 'pelt' on the scaled series
                  (default 3·log n).
    """
    if break_algorithm not in BREAK_ALGORITHMS:
        raise ValueError(f"Unknown break_algorithm. Use one of {BREAK_ALGORITHMS}.")
    y = _as_array(timeseries)
    n = len(y)
    h = int(math.floor(n * break_level)) if break_level < 1 else int(break_level)
    if h <= 1:
        # strucchange stops when h <= number of regressors (1 here); the R
        # package then warns and returns no breaks.
        warnings.warn(f"minimal segment size h={h} is too small for n={n}; using h=2. "
                      "For a short series, try a larger break_level "
                      "(the R package returns no breaks here)")
        h = 2

    if break_algorithm == "strucchange":
        bp = _dynp_bic(y, h, 15 if max_breaks is None else max_breaks, model)
    elif break_algorithm == "changepoint":
        bp = _penalised(y, "binseg", model, h, penalty, 5 if max_breaks is None else max_breaks)
    elif break_algorithm == "pelt":
        bp = _penalised(y, "pelt", model, h, penalty, max_breaks)
    else:
        bp = _strip_end(rpt.Dynp(model="clinear", min_size=max(h, 3), jump=1)
                        .fit(y).predict(n_bkps=1), n)

    if not bp and break_algorithm != "strucchange":
        warnings.warn("No breakpoints found; consider adjusting break_level or penalty")
    return np.array(sorted(set([0, *bp, n])), dtype=int)


# ---------------------------------------------------------------------------
# Cleaning steps
# ---------------------------------------------------------------------------
def SeasonalBreaks(breaks, frequency: float, tolerance: float = 0.10,
                   min_repetitions: int = 3) -> np.ndarray:
    """Drop interior breaks that recur at roughly the seasonal spacing (seasonal artefacts)."""
    brks = np.unique(_as_array(breaks)).astype(int)
    if len(brks) <= 2:
        return brks
    bounds = brks[[0, -1]]
    interior = brks[1:-1]
    m = len(interior)
    if m < min_repetitions:
        return brks

    lo, hi = frequency * (1 - tolerance), frequency * (1 + tolerance)
    diff = np.abs(interior[:, None] - interior[None, :])
    adj = (diff >= lo) & (diff <= hi)
    np.fill_diagonal(adj, False)

    visited = np.zeros(m, dtype=bool)
    to_remove = np.zeros(m, dtype=bool)
    for i in range(m):                              # connected components
        if visited[i]:
            continue
        stack, comp = [i], []
        while stack:
            node = stack.pop(0)
            if not visited[node]:
                visited[node] = True
                comp.append(node)
                stack += [nb for nb in np.flatnonzero(adj[node]) if not visited[nb]]
        if len(comp) >= min_repetitions:
            to_remove[comp] = True

    return np.unique(np.concatenate([bounds, interior[~to_remove]])).astype(int)


def MedianCleaning(timeseries, breaks, median_level: float = 0.1, frequency: int = 52,
                   max_iter: int = 10000) -> np.ndarray:
    """Merge adjacent levels whose medians are within median_level (relative)."""
    y = _as_array(timeseries)
    b = _as_array(breaks)
    brks = np.array([0, len(y)], dtype=float) if np.isnan(b).any() else np.unique(b)
    if frequency != 1:
        brks = SeasonalBreaks(brks, frequency=frequency, tolerance=0.10, min_repetitions=3)
    brks = [int(v) for v in brks]

    for _ in range(max_iter):
        if len(brks) <= 2:
            break
        merged = False
        for i in range(len(brks) - 2):
            L, Lr, R = brks[i], brks[i + 1], brks[i + 2]
            if Lr <= L or R <= Lr:
                continue
            seg1, seg2 = y[L:Lr], y[Lr:R]
            if len(seg1) == 0 or len(seg2) == 0:
                continue
            m1, m2 = np.nanmedian(seg1), np.nanmedian(seg2)
            dist = abs(m1 - m2) / max(abs(m1), abs(m2), 1e-7)
            if dist < median_level:                 # left merge
                del brks[i + 1]
                merged = True
                break
        if not merged:
            break
    else:
        raise RuntimeError("Max iterations reached; possible infinite loop")
    return np.array(brks, dtype=int)


def MeanCleaning(timeseries, breaks, mean_level: float = 0.25, window: int = 4) -> np.ndarray:
    """Keep a break only if local means on either side differ by more than mean_level."""
    y = _as_array(timeseries)
    n = len(y)
    breaks = [int(v) for v in breaks]
    if len(breaks) <= 2:
        return np.array(breaks, dtype=int)

    kept = [0]
    for b in breaks[1:-1]:
        # R: before = y[max(1, b-w) : max(1, b-1)], after = y[min(n, b+1) : min(n, b+w)]
        before = y[max(1, b - window) - 1: max(1, b - 1)]
        after = y[min(n, b + 1) - 1: min(n, b + window)]
        m1, m2 = np.nanmean(before), np.nanmean(after)
        dist = abs(m1 - m2) / max(abs(m1), abs(m2), 1e-7)
        if dist > mean_level:
            kept.append(b)
    kept.append(n)
    return np.unique(np.array(kept, dtype=int))


def LevelCheck(timeseries, breaks, level_length: int = 10, max_iter: int = 100000) -> np.ndarray:
    """Merge any level shorter than level_length into its neighbour."""
    n = len(_as_array(timeseries))
    brks = sorted(set([0, *[int(v) for v in breaks], n]))
    for _ in range(max_iter):
        seg_len = np.diff(brks)
        short = np.flatnonzero(seg_len < level_length)
        if len(short) == 0:
            break
        k = int(short[0])                           # leftmost short segment (0-based)
        drop = k if k == len(seg_len) - 1 else k + 1  # merge right, or left if last
        if drop <= 0 or drop >= len(brks) - 1:
            break
        del brks[drop]
    else:
        raise RuntimeError("Max iterations reached; possible infinite loop")
    return np.array(brks, dtype=int)


# ---------------------------------------------------------------------------
# Anomalies and smoothing
# ---------------------------------------------------------------------------
def AnomalyDetection(timeseries, breaks, frequency: int = 52, conf_level: float = 1.5,
                     window_len: int = 14) -> dict:
    """Clip residuals from a per-segment windowed-median baseline at median ± conf_level·MAD."""
    y = _as_array(timeseries)
    n = len(y)
    brks = sorted(set([0, *[int(v) for v in breaks], n]))

    y_med = np.zeros(n)
    for a, b in zip(brks[:-1], brks[1:]):
        for w0 in range(a, b, window_len):
            w1 = min(w0 + window_len, b)
            y_med[w0:w1] = np.nanmedian(y[w0:w1])

    resid = y - y_med
    anomalies: list[int] = []
    for a, b in zip(brks[:-1], brks[1:]):
        seg = resid[a:b]
        med = np.nanmedian(seg)
        mad = np.nanmedian(np.abs(seg - med)) * 1.4826
        upper, lower = med + conf_level * mad, med - conf_level * mad
        out = np.flatnonzero((seg > upper) | (seg < lower))
        if len(out):
            resid[a + out] = np.clip(seg[out], lower, upper)
            anomalies += [int(v) for v in a + out + 1]  # 1-based positions, as in R

    return {"DeAnomalized_series": resid + y_med, "Anomalies": sorted(set(anomalies))}


def _loess(y: np.ndarray, span: float, degree: int = 2) -> np.ndarray:
    """Direct local polynomial regression with tricube weights (R loess, gaussian family)."""
    n = len(y)
    x = np.arange(1, n + 1, dtype=float)
    q = max(int(math.floor(n * span)), degree + 1)
    q = min(q, n)
    out = np.empty(n)
    for i in range(n):
        d = np.abs(x - x[i])
        dmax = np.sort(d)[q - 1]
        if span > 1:
            dmax *= span ** 0.5
        w = np.clip(1 - (d / max(dmax, 1e-12)) ** 3, 0, None) ** 3
        X = np.vander(x - x[i], degree + 1, increasing=True)
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        out[i] = coef[0]
    return out


def Smoothing(timeseries, breaks, frequency: int = 52, smoothing_algorithm: str = "lowess",
              span: float = 0.3) -> np.ndarray:
    """Smooth each level separately and stitch the pieces into one trend line."""
    y = _as_array(timeseries)
    n = len(y)
    brks = sorted(set([0, *[int(v) for v in breaks], n]))
    alg = smoothing_algorithm.lower()
    if alg not in ("lowess", "sma", "loess"):
        raise ValueError("Unknown smoothing algorithm. Use 'lowess', 'SMA', or 'loess'.")

    pieces = []
    for a, b in zip(brks[:-1], brks[1:]):
        seg = y[a:b]
        L = len(seg)
        if L < 3:
            sm = np.full(L, np.nanmean(seg))
        elif alg == "lowess":
            x = np.arange(1, L + 1, dtype=float)
            sm = _sm_lowess(seg, x, frac=span, it=3, delta=0.01 * (L - 1),
                            return_sorted=False)
        elif alg == "sma":
            k = max(2, L // 5)                      # TTR::SMA: trailing mean, NA edge -> raw
            sm = seg.copy()
            c = np.cumsum(np.insert(seg, 0, 0.0))
            sm[k - 1:] = (c[k:] - c[:-k]) / k
        else:
            sm = _loess(seg, span)
        pieces.append(sm)
    return np.concatenate(pieces) if pieces else np.array([])


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def StructuralDecompose(Data, frequency: int = 12, break_algorithm: str = "strucchange",
                        smoothening_algorithm: str = "lowess", break_level: float = 0.05,
                        median_level: float = 0.1, mean_level: float = 0.25,
                        level_length: int = 12, conf_level: float = 2, window_len: int = 12,
                        plot: bool = False, max_breaks: int | None = None,
                        model: str = "l2", penalty: float | None = None) -> dict:
    """Full pipeline. Returns the same fields as the R list."""
    y = _as_array(Data)
    if not np.issubdtype(y.dtype, np.number):
        raise TypeError("Data needs to be numeric")
    if not isinstance(plot, bool):
        raise TypeError("plot needs to be boolean")

    brks = BreakPoints(y, frequency, break_algorithm, break_level, max_breaks=max_breaks,
                       model=model, penalty=penalty)
    brks = MedianCleaning(y, brks, median_level=median_level, frequency=frequency)
    brks = MeanCleaning(y, brks, mean_level=mean_level)
    brks = LevelCheck(y, brks, level_length=level_length)

    anom = AnomalyDetection(y, brks, frequency=frequency, conf_level=conf_level,
                            window_len=window_len)
    clean, anomalies = anom["DeAnomalized_series"], anom["Anomalies"]

    trend_line = Smoothing(clean, brks, frequency=frequency,
                           smoothing_algorithm=smoothening_algorithm)
    detrended = y - trend_line

    n = len(y)
    seasonal = np.zeros(n)
    trend = np.full(n, np.nan)
    remainder = np.full(n, np.nan)
    deseasonalized = detrended.copy()

    if frequency > 1 and n >= 2 * frequency:
        try:
            # R stl(s.window = "periodic"): s.window = 10n + 1, s.degree = 0,
            # then seasonal replaced by its cycle-position means.
            res = STL(detrended, period=int(frequency), seasonal=10 * n + 1,
                      seasonal_deg=0, robust=False).fit()
            cyc = np.arange(n) % int(frequency)
            means = np.array([res.seasonal[cyc == c].mean() for c in range(int(frequency))])
            seasonal = means[cyc]
            trend = np.asarray(res.trend)
            remainder = detrended - seasonal - trend
            deseasonalized = detrended - seasonal
        except Exception:
            warnings.warn("STL decomposition failed; using raw detrended data as deseasonalized series.")
    else:
        warnings.warn("Frequency <= 1 or series too short; skipping STL decomposition.")

    if plot:
        import matplotlib.pyplot as plt
        x = np.arange(1, n + 1)
        plt.figure(figsize=(10, 4))
        plt.plot(x, y, color="0.4", lw=1, label="Series")
        plt.plot(x, trend_line, color="tab:blue", lw=2, label="Trend")
        for b in brks[1:-1]:
            plt.axvline(b, color="red", ls="--", lw=1)
        if anomalies:
            plt.scatter(anomalies, y[np.array(anomalies) - 1], color="darkorange", zorder=3,
                        label="Anomalies")
        plt.title("StructuralDecompose")
        plt.legend(frameon=False, fontsize=8)
        plt.tight_layout()
        plt.show()

    return {
        "anomalies": anomalies,
        "trend_line": trend_line,
        "Deseasonalized_Series": deseasonalized,
        "breakpoints": brks,
        "trend": trend,
        "seasonality": seasonal,
        "remainder": remainder,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    t = np.arange(208)
    y = 100 + 15 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 4, 208)
    y[150:] += 30                                    # level shift at index 150
    out = StructuralDecompose(y, frequency=52, break_level=0.1)
    print("breakpoints:", out["breakpoints"], "(true shift at 150)")
    print("anomalies:", out["anomalies"])
