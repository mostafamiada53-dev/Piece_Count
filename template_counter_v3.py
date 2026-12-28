#!/usr/bin/env python3
"""
template_counter.py - few-shot / template-based piece counting from motor-current data.
 
Idea: a new process is "enrolled" from 5-6 hand-labelled pieces. Labels are only used as
"a piece happened around here"; the real cycle boundaries are snapped to the active segment
in the current signal. Bad labels are rejected automatically (with a reason). A day of
current data is then segmented into active runs and each run is matched to the template (DTW).
 
Commands
    python template_counter.py selftest
    python template_counter.py enroll --machine <id> --process <id> --from 2026-12-21T11:47:30 --to 2026-12-21T11:48:50
    python template_counter.py count  --machine <id> --process <id> --from 2026-12-21T00:00:00 --to 2026-12-22T00:00:00
 
Environment variables (or edit the defaults below)
    MONGO_URI, MONGO_DB (sensor packets), PACKETS_COLLECTION,
    LABELS_DB (defaults to MONGO_DB), LABELS_COLLECTION
 
All timestamps are naive UTC (same as what pymongo returns).
pip install pymongo numpy pandas scipy matplotlib   (numba is optional, makes DTW ~50x faster)
"""
from __future__ import annotations
 
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict, replace
from datetime import datetime, timedelta, timezone
 
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample
 
FS = 10.0  # samples per second (sampleRateHz in the packets)
 
 
# --------------------------------------------------------------------------- config
@dataclass
class Cfg:
    smooth_s: float = 0.1        # smoothing for activity detection (kept tiny: spikes matter)
    min_gap_s: float = 0.8       # active runs closer than this are merged into one
    min_active_s: float = 0.5    # ignore active runs shorter than this
    pad_s: float = 3.0           # extra signal loaded around the labels
    norm_len: int = 100          # every cycle is resampled to this many points
    band: int = 15               # DTW band (Sakoe-Chiba), in resampled points
    min_cycles: int = 3          # fewest accepted cycles needed to build a template
    min_accept_ratio: float = 0.7  # accepted/total labels needed for status OK
    outlier_mad: float = 3.5     # shape-outlier cut (robust z-score)
    dur_tolerance: float = 0.5   # cycle duration must be within +-50% of the median
    thr_margin: float = 2.0      # threshold = margin * worst leave-one-out score
    thr_floor: float = 0.20      # never let the threshold go below this (z-norm units)
    dur_lo: float = 0.6          # counting accepts durations from dur_lo * shortest enrolled
    dur_hi: float = 1.5          # ... up to dur_hi * longest enrolled
    max_nan_frac: float = 0.10   # reject cycles with more missing samples than this
    min_cycle_s: float = 0.0     # factory-provided shortest realistic cycle (0 = unknown)
    min_label_s: float = 1.5     # labels shorter than this are accidental presses and are ignored
    auto_gap: bool = True        # learn min_gap_s from the labels (separates pieces from bursts inside a piece)
    gap_max_s: float = 10.0      # largest gap tried by auto_gap
 
 
# --------------------------------------------------------------------------- DTW
def _dtw_core(a, b, band):
    n, m = len(a), len(b)
    INF = 1e18
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - band)
        hi = min(m, i + band)
        for j in range(lo, hi + 1):
            c = (a[i - 1] - b[j - 1]) ** 2
            best = D[i - 1, j - 1]
            if D[i - 1, j] < best:
                best = D[i - 1, j]
            if D[i, j - 1] < best:
                best = D[i, j - 1]
            D[i, j] = c + best
    return math.sqrt(D[n, m] / n)
 
 
try:  # optional speed-up
    from numba import njit
    _dtw_core = njit(cache=True)(_dtw_core)
except Exception:
    pass
 
 
def dtw(a, b, band=15):
    """Per-point DTW distance between two z-normalised, equal-length cycles (~0.1-0.3 = good match)."""
    return float(_dtw_core(np.asarray(a, float), np.asarray(b, float), int(band)))
 
 
def pairwise(cycles, band):
    n = len(cycles)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = dtw(cycles[i], cycles[j], band)
    return D
 
 
def knn_score(dists, k=2):
    d = np.sort(np.asarray(dists, float))[:k]
    return float(np.mean(d))
 
 
# --------------------------------------------------------------------------- signal helpers
def to_regular(ts, vals):
    """Put irregular packet samples on a clean 100 ms grid; short gaps (<=1 s) are interpolated."""
    s = pd.Series(np.asarray(vals, float), index=pd.DatetimeIndex(ts).round("100ms"))
    s = s[~s.index.duplicated(keep="first")].sort_index()
    grid = pd.date_range(s.index[0], s.index[-1], freq="100ms")
    s = s.reindex(grid)
    return s.interpolate(limit=10, limit_area="inside")
 
 
def smooth(x, win):
    return uniform_filter1d(np.nan_to_num(np.asarray(x, float), nan=0.0), size=max(1, int(win)))
 
 
def otsu(x, bins=64):
    """Automatic idle/active split of the current level."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    hist, edges = np.histogram(x, bins=bins)
    p = hist / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    mu = np.cumsum(p * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb = np.nan_to_num(sb)
    return float(centers[int(np.argmax(sb))])
 
 
def baseline_thr(x, factor=3.0):
    """
    Idle level = the low floor of the signal (10th percentile); activity = well above it.
    Works for spiky signals (baseline + bursts), where Otsu lands inside the spikes.
    """
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    base = float(np.percentile(x, 10))
    low = x[x <= np.median(x)]
    sig = 1.4826 * float(np.median(np.abs(low - np.median(low)))) if len(low) else 0.0
    return max(factor * base, base + 8 * sig, 0.05)
 
 
def active_segments(x, thr, cfg: Cfg, gap_s=None):
    """Return [(start_idx, end_idx_exclusive)] of runs where the current is above thr."""
    x = np.asarray(x, float)
    xs = smooth(x, cfg.smooth_s * FS)
    on = (xs > thr) & ~np.isnan(x)
    d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    merged, gap = [], int((cfg.min_gap_s if gap_s is None else gap_s) * FS)
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] < gap:
            merged[-1][1] = e
        else:
            merged.append([int(s), int(e)])
    return [(s, e) for s, e in merged if (e - s) / FS >= cfg.min_active_s]
 
 
def shape_of(x, cfg: Cfg):
    """Smoothed, length-normalised, z-scored copy of a cycle."""
    x = pd.Series(np.asarray(x, float)).interpolate().bfill().ffill().values
    x = smooth(x, max(1, int(0.3 * FS)))
    x = resample(x, cfg.norm_len)
    return (x - x.mean()) / (x.std() + 1e-9)
 
 
def _seg_times(series, segs):
    return [(series.index[s], series.index[min(e, len(series)) - 1]) for s, e in segs]
 
 
def _snap(segs_t, labels):
    out = []
    for a, b in labels:
        best, best_ov = None, 0.0
        for idx, (ts, te) in enumerate(segs_t):
            ov = (min(te, b) - max(ts, a)).total_seconds()
            if ov > best_ov:
                best, best_ov = idx, ov
        out.append(best)
    return out
 
 
def choose_gap(series, thr, labels, cfg: Cfg):
    """
    Learn how long an idle pause must be to separate two pieces. For every candidate gap each label is
    snapped to one active run; a gap is good when that run covers (almost) all the activity inside the
    label and does not swallow the neighbouring piece (it may stick out <=3.5 s before / <=2.5 s after
    the label, since labels start late and end late). Works even when some pieces have no label.
    Returns (gap_s or None, score 0..1).
    """
    x = series.values
    on = (smooth(x, cfg.smooth_s * FS) > thr) & ~np.isnan(x)
    idx = series.index
    lab_ix = [(int(idx.searchsorted(a)), int(idx.searchsorted(b))) for a, b in labels]
    cands = np.arange(0.5, cfg.gap_max_s + 1e-9, 0.25)
    scores = []
    for g in cands:
        segs = active_segments(x, thr, cfg, g)
        st = _seg_times(series, segs)
        claims = _snap(st, labels)
        used = [c for c in claims if c is not None]
        if len(used) != len(labels) or len(set(used)) != len(used):
            scores.append(-1.0)
            continue
        cov, bad = [], False
        for (a, b), (ia, ib), c in zip(labels, lab_ix, claims):
            s0, s1 = segs[c]
            tot = int(on[ia:ib].sum())
            cov.append(int(on[max(ia, s0):max(min(ib, s1), max(ia, s0))].sum()) / tot if tot else 0.0)
            ts, te = st[c]
            if (a - ts).total_seconds() > 3.5 or (te - b).total_seconds() > 2.5:
                bad = True
        scores.append(-1.0 if bad else float(np.mean(cov)))
    sc = np.array(scores)
    best = float(sc.max())
    if best < 0.6:
        return None, best
    good = sc >= best - 0.05
    run, top = None, (0, 0)
    for i, f in enumerate(list(good) + [False]):
        if f and run is None:
            run = i
        if not f and run is not None:
            if i - run > top[1] - top[0]:
                top = (run, i)
            run = None
    return float(cands[(top[0] + top[1] - 1) // 2]), best
 
 
# --------------------------------------------------------------------------- enrollment
def _enroll_single(series: pd.Series, labels, cfg: Cfg, idle_thr=None):
    """
    series : regular 10 Hz current series covering the labels
    labels : list of (start, end) datetimes (rough, hand-pressed)
    Returns (template_or_None, report_rows, status, diag)
    status: OK | NEEDS_REVIEW | NEEDS_MORE_ENROLLMENT
    """
    x = series.values
    short = [(b - a).total_seconds() < cfg.min_label_s for a, b in labels]
    labels_ok = [l for l, sh in zip(labels, short) if not sh]
    warnings = []
    if idle_thr is not None:
        thr, factors = float(idle_thr), [None]
    else:
        thr, factors = baseline_thr(x), [3.0, 2.0, 4.0, 6.0]
    gap_note, gap_ok = "manual", True
    if cfg.auto_gap and labels_ok:
        best = (None, -1.0, thr)
        for f in factors:
            t_f = thr if f is None else baseline_thr(x, f)
            g, sc = choose_gap(series, t_f, labels_ok, cfg)
            if g is not None and sc > best[1] + 1e-9:
                best = (g, sc, t_f)
        if best[0] is not None:
            thr, cfg = best[2], replace(cfg, min_gap_s=best[0])
            gap_note = f"auto, label coverage {best[1]:.2f}"
        else:
            gap_note, gap_ok = "auto FAILED, default used", False
            warnings.append("could not find a threshold/gap that separates the labelled pieces: "
                            "check the plot and pass --idle-thr and --min-gap-s by hand")
    segs = active_segments(x, thr, cfg)
    seg_t = _seg_times(series, segs)
    diag = dict(thr=thr, gap=cfg.min_gap_s, gap_note=gap_note, segs_t=seg_t, warnings=warnings)
 
    rows = [dict(label=k + 1, start=a, end=b, label_dur=(b - a).total_seconds(),
                 status="?", reason="", seg=None, cycle_dur=None) for k, (a, b) in enumerate(labels)]
 
    for r, sh in zip(rows, short):
        if sh:
            r.update(status="rejected", reason=f"label only {r['label_dur']:.1f}s long (accidental press)")
 
    # 1) snap every label to the active segment with the largest overlap
    claims = {}
    for r, (a, b) in zip(rows, labels):
        if r["status"] == "rejected":
            continue
        best, best_ov = None, 0.0
        for idx, (ts, te) in enumerate(seg_t):
            ov = (min(te, b) - max(ts, a)).total_seconds()
            if ov > best_ov:
                best, best_ov = idx, ov
        if best is None:
            r.update(status="rejected", reason="no sensor activity inside the label (missing data or idle)")
        else:
            r["seg"] = best
            claims.setdefault(best, []).append(r)
    for idx, rs in claims.items():
        if len(rs) > 1:
            for r in rs:
                r.update(status="rejected", reason="several labels fall in one unbroken active run "
                                                    "(pieces not separated by idle)")
 
    # 2) per-cycle sanity checks
    info = []
    for r in rows:
        if r["status"] == "rejected":
            continue
        s, e = segs[r["seg"]]
        seg = x[s:e]
        dur = (e - s) / FS
        r["cycle_dur"] = dur
        if cfg.min_cycle_s and dur < cfg.min_cycle_s:
            r.update(status="rejected", reason=f"cycle {dur:.1f}s is shorter than the factory minimum {cfg.min_cycle_s}s")
        elif np.isnan(seg).mean() > cfg.max_nan_frac:
            r.update(status="rejected", reason="too many missing samples")
        else:
            info.append(dict(row=r, shape=shape_of(seg, cfg), dur=dur))
 
    # 3) robust outlier removal (duration, then shape)
    if info:
        med = float(np.median([c["dur"] for c in info]))
        keep = []
        for c in info:
            if abs(c["dur"] - med) > cfg.dur_tolerance * med:
                c["row"].update(status="rejected", reason=f"duration {c['dur']:.1f}s far from median {med:.1f}s")
            else:
                keep.append(c)
        info = keep
    if len(info) >= 4:
        D = pairwise([c["shape"] for c in info], cfg.band)
        sc = np.array([np.median(np.delete(D[i], i)) for i in range(len(info))])
        m = float(np.median(sc))
        mad = 1.4826 * float(np.median(np.abs(sc - m))) + 1e-6
        keep = []
        for c, s_ in zip(info, sc):
            if s_ > m + cfg.outlier_mad * mad and s_ > 1.3 * m:
                c["row"].update(status="rejected", reason=f"shape differs from the other cycles (score {s_:.2f} vs {m:.2f})")
            else:
                keep.append(c)
        info = keep
 
    for c in info:
        c["row"].update(status="accepted", reason="")
 
    n_acc, n_all = len(info), max(len(labels_ok), 1)
    if n_acc < cfg.min_cycles:
        return None, rows, "NEEDS_MORE_ENROLLMENT", diag
 
    shapes = [c["shape"] for c in info]
    D = pairwise(shapes, cfg.band)
    loo = [knn_score(np.delete(D[i], i), 2) for i in range(n_acc)]
    thr_match = max(max(loo) * cfg.thr_margin, cfg.thr_floor)
    durs = [c["dur"] for c in info]
    tpl = dict(
        idle_thr=thr, thr=thr_match, loo=[round(v, 3) for v in loo],
        dur_min=min(durs), dur_max=max(durs), dur_median=float(np.median(durs)),
        n_enrolled=n_acc, n_labels=n_all, cycles=[s.tolist() for s in shapes], durs=durs,
        cfg=asdict(cfg), created_at=pd.Timestamp.now("UTC").isoformat(),
    )
    status = "OK" if n_acc / n_all >= cfg.min_accept_ratio else "NEEDS_REVIEW"
    lab_med = float(np.median([r["label_dur"] for r in rows if r["status"] == "accepted"]))
    if tpl["dur_median"] < 0.35 * lab_med:
        warnings.append(f"detected cycles ({tpl['dur_median']:.1f}s) are much shorter than the labels "
                        f"({lab_med:.1f}s): the pieces are probably cut into fragments")
    if not gap_ok:
        pass
    if warnings:
        status = "NEEDS_REVIEW"
    return tpl, rows, status, diag
 
 
def _enroll_multi(series, labels, cfg: Cfg, idle_thr=None):
    """
    Fallback when a label holds SEVERAL repetitions of the signature. Every active run inside a label is one
    cycle. The threshold is searched between the signal floor and its peaks, so a signal with a high resting
    current (e.g. 2.2) works too. How many signatures make one piece is NOT known from the labels: it must be
    calibrated against real production (ops per piece).
    """
    x = series.values
    v = x[~np.isnan(x)]
    if not len(v):
        return None
    base, top = float(np.percentile(v, 10)), float(np.percentile(v, 99.5))
    thrs = [float(idle_thr)] if idle_thr is not None else [base + f * (top - base) for f in
                                                           (0.08, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)]
    gaps = [cfg.min_gap_s] if not cfg.auto_gap else [0.8, 1.5, 2.5]
    usable = [(a, b) for a, b in labels if (b - a).total_seconds() >= cfg.min_label_s]
    if not usable:
        return None
    best = None
    for thr in thrs:
        for gap in gaps:
            segs = active_segments(x, thr, cfg, gap)
            st = _seg_times(series, segs)
            runs, per = [], []
            for a, b in usable:
                inside = [(s, e) for (s, e), (ts, te) in zip(segs, st)
                          if (min(te, b) - max(ts, a)).total_seconds() >= 0.6 * (e - s) / FS
                          and np.isnan(x[s:e]).mean() <= cfg.max_nan_frac]
                per.append(len(inside))
                runs += inside
            runs = sorted(set(runs))
            k = float(np.median(per))
            if k < 1 or len(runs) < cfg.min_cycles:
                continue
            durs = np.array([(e - s) / FS for s, e in runs])
            med = float(np.median(durs))
            keep = [i for i in range(len(runs)) if abs(durs[i] - med) <= cfg.dur_tolerance * med]
            if len(keep) < max(cfg.min_cycles, 0.7 * len(runs)):
                continue
            pick = keep if len(keep) <= 16 else [keep[int(i)] for i in np.linspace(0, len(keep) - 1, 16)]
            shapes = [shape_of(x[runs[i][0]:runs[i][1]], cfg) for i in pick]
            D = pairwise(shapes, cfg.band)
            dist = float(np.median([np.median(np.delete(D[i], i)) for i in range(len(pick))]))
            even = float(np.mean([abs(n - k) <= 1 for n in per]))
            cv = float(np.std(durs[keep]) / med)
            score = even * (len(keep) / len(runs)) * max(0.0, 1 - cv) / (1 + dist)
            if even >= 0.7 and (best is None or score > best["score"] + 0.02):
                best = dict(score=score, thr=thr, gap=gap, k=k, shapes=shapes, durs=[float(durs[i]) for i in pick],
                            segs_t=st, per=per)
    if best is None or best["score"] < 0.35:
        return None
    cfg = replace(cfg, min_gap_s=best["gap"], auto_gap=False)
    shapes, durs = best["shapes"], best["durs"]
    D = pairwise(shapes, cfg.band)
    loo = [knn_score(np.delete(D[i], i), 2) for i in range(len(shapes))]
    tpl = dict(idle_thr=best["thr"], thr=max(float(np.percentile(loo, 90)) * cfg.thr_margin, cfg.thr_floor),
               loo=[round(v_, 3) for v_ in loo], dur_min=min(durs), dur_max=max(durs),
               dur_median=float(np.median(durs)), n_enrolled=len(shapes), n_labels=len(usable),
               cycles=[c.tolist() for c in shapes], durs=durs, cfg=asdict(cfg), runs_per_label=best["k"],
               created_at=pd.Timestamp.now("UTC").isoformat())
    rows, it = [], iter(best["per"])
    for i, (a, b) in enumerate(labels):
        d = (b - a).total_seconds()
        n = next(it) if d >= cfg.min_label_s else 0
        rows.append(dict(label=i + 1, start=a, end=b, label_dur=d, status="accepted" if n else "rejected",
                         reason=f"{n} runs inside" if n else "no run inside / too short", seg=None, cycle_dur=None))
    diag = dict(thr=best["thr"], gap=best["gap"], segs_t=best["segs_t"], warnings=[],
                gap_note=f"multi-repetition mode: ~{best['k']:g} signatures per label")
    return tpl, rows, "OK", diag


def enroll(series: pd.Series, labels, cfg: Cfg, idle_thr=None):
    """One signature per label first; if that fails, several signatures per label."""
    res = _enroll_single(series, labels, cfg, idle_thr)
    if res[2] == "OK":
        return res
    return _enroll_multi(series, labels, cfg, idle_thr) or res


def append_variant(series, labels, tpl, max_new=8):
    """
    Add a second 'variant' of the same process (another speed / operator / order) to an existing template.
    Every active run that lies inside a label window is a candidate piece (labels may span several pieces);
    runs whose shape is inconsistent with the others are dropped. Returns (new_template_or_None, info).
    """
    cfg = Cfg(**tpl["cfg"])
    x = series.values
    segs = active_segments(x, tpl["idle_thr"], cfg)
    st = _seg_times(series, segs)
    cand = []
    for (s0, e0), (ts, te) in zip(segs, st):
        dur = (e0 - s0) / FS
        seg = x[s0:e0]
        if dur < cfg.min_active_s or np.isnan(seg).mean() > cfg.max_nan_frac:
            continue
        if any((min(te, b) - max(ts, a)).total_seconds() >= 0.8 * dur for a, b in labels):
            cand.append((shape_of(seg, cfg), dur))
    info = dict(candidates=len(cand), kept=0)
    if len(cand) < 4:
        return None, info
    shapes = [c[0] for c in cand]
    D = pairwise(shapes, cfg.band)
    sc = np.array([np.median(np.delete(D[i], i)) for i in range(len(cand))])
    m = float(np.median(sc))
    mad = 1.4826 * float(np.median(np.abs(sc - m))) + 1e-6
    keep = [i for i in range(len(cand)) if not (sc[i] > m + cfg.outlier_mad * mad and sc[i] > 1.3 * m)]
    if len(keep) < 4:
        return None, info
    if len(keep) > max_new:
        keep = [keep[int(i)] for i in np.linspace(0, len(keep) - 1, max_new)]
    new_shapes = [shapes[i] for i in keep]
    new_durs = [cand[i][1] for i in keep]
    allc = [np.asarray(c) for c in tpl["cycles"]] + new_shapes
    Dall = pairwise(allc, cfg.band)
    loo = [knn_score(np.delete(Dall[i], i), 2) for i in range(len(allc))]
    durs = list(tpl.get("durs") or [tpl["dur_min"], tpl["dur_median"], tpl["dur_max"]]) + new_durs
    t2 = dict(tpl)
    t2.update(cycles=[c.tolist() for c in allc], durs=durs, dur_min=min(durs), dur_max=max(durs),
              dur_median=float(np.median(durs)), n_enrolled=len(allc), loo=[round(v, 3) for v in loo],
              thr=max(max(loo) * cfg.thr_margin, cfg.thr_floor))
    info.update(kept=len(keep), thr_old=tpl["thr"], thr_new=t2["thr"],
                new_dur_range=(round(min(new_durs), 1), round(max(new_durs), 1)))
    return t2, info
 
 
# --------------------------------------------------------------------------- counting
def count(series: pd.Series, tpl: dict, cfg: Cfg | None = None):
    """
    Returns (summary dict, DataFrame of every active run with its status).
    Runs that are much longer than one cycle are NOT silently counted as one piece:
    they are reported as 'ambiguous' with an estimated number of pieces.
    """
    cfg = cfg or Cfg(**tpl["cfg"])
    x = series.values
    segs = active_segments(x, tpl["idle_thr"], cfg)
    cycles = [np.asarray(c) for c in tpl["cycles"]]
    lo, hi = tpl["dur_min"] * cfg.dur_lo, tpl["dur_max"] * cfg.dur_hi
    med = tpl["dur_median"]
    out = []
    for s, e in segs:
        dur = (e - s) / FS
        row = dict(start=series.index[s], end=series.index[min(e, len(series)) - 1],
                   dur=round(dur, 2), score=None, est_pieces=0, status="")
        seg = x[s:e]
        if np.isnan(seg).mean() > cfg.max_nan_frac:
            row["status"] = "bad_data"
        elif dur < lo:
            row["status"] = "too_short"
        elif dur <= hi:
            sc = knn_score([dtw(shape_of(seg, cfg), c, cfg.band) for c in cycles], 2)
            row["score"] = round(sc, 3)
            if sc <= tpl["thr"]:
                row["status"], row["est_pieces"] = "match", 1
            else:
                row["status"] = "no_match"
        else:
            n_est = int(round(dur / med))
            if n_est >= 2:
                row["status"], row["est_pieces"] = "ambiguous", n_est
            else:
                row["status"] = "no_match"
        out.append(row)
    df = pd.DataFrame(out, columns=["start", "end", "dur", "score", "est_pieces", "status"])
    confident = int((df.status == "match").sum())
    ambiguous = int(df.loc[df.status == "ambiguous", "est_pieces"].sum())
    summary = dict(confident=confident, ambiguous_estimate=ambiguous,
                   total_estimate=confident + ambiguous,
                   ambiguous_runs=int((df.status == "ambiguous").sum()),
                   rejected_runs=int(df.status.isin(["no_match", "too_short", "bad_data"]).sum()))
    return summary, df
 
 
def compare_with_labels(df, labels, t0=None, t1=None):
    """
    Piece-by-piece comparison with recorded labels (labels are noisy, so 'overlap in time' is used):
      labels_hit             : labels that overlap at least one detected piece (match/ambiguous)
      detected_without_label : detected pieces that overlap no label
      detected_per_label     : how many detected pieces fall inside one label (min / median / max)
      label_coverage         : share of the time window that is covered by labels (~1.0 = labels tile the timeline)
      chance_hit_rate        : hit rate expected if labels were placed at random (dense detections inflate 'hit')
    """
    ok = list(df[df.status.isin(["match", "ambiguous"])].itertuples())
 
    def ov(a, b, r):
        return (min(b, r.end) - max(a, r.start)).total_seconds() > 0
 
    per = [sum(ov(a, b, r) for r in ok) for a, b in labels]
    hit = sum(1 for n in per if n > 0)
    extra = sum(not any(ov(a, b, r) for a, b in labels) for r in ok)
    out = dict(labels=len(labels), labels_hit=hit, labels_missed=len(labels) - hit,
               detected_without_label=extra,
               detected_per_label=dict(min=int(min(per)), median=float(np.median(per)), max=int(max(per))))
    if t0 is not None and t1 is not None and labels:
        iv = sorted((max(a, t0), min(b, t1)) for a, b in labels if b > t0 and a < t1)
        covered, cur_s, cur_e = 0.0, None, None
        for a, b in iv:
            if cur_e is None or a > cur_e:
                if cur_e is not None:
                    covered += (cur_e - cur_s).total_seconds()
                cur_s, cur_e = a, b
            else:
                cur_e = max(cur_e, b)
        if cur_e is not None:
            covered += (cur_e - cur_s).total_seconds()
        out["label_coverage"] = round(covered / (t1 - t0).total_seconds(), 2)
    if ok and t0 is not None and t1 is not None:
        span = (t1 - t0).total_seconds()
        spacing = span / len(ok)
        mean_label = float(np.mean([(b - a).total_seconds() for a, b in labels]))
        mean_det = float(np.mean([(r.end - r.start).total_seconds() for r in ok]))
        out["chance_hit_rate"] = round(min(1.0, (mean_label + mean_det) / spacing), 2)
    return out
 
 
def explain_missed(df, labels):
    """For every label with no detected piece, say what the signal did there (why was it missed?)."""
    ok = df[df.status.isin(["match", "ambiguous"])]
    out = []
    for a, b in labels:
        def ov(r):
            return (min(b, r.end) - max(a, r.start)).total_seconds() > 0
        if any(ov(r) for r in ok.itertuples()):
            continue
        near = [r for r in df.itertuples() if ov(r)]
        if not near:
            why = "no active run (signal idle or data missing)"
        else:
            why = "; ".join(f"{r.status} dur={r.dur}s score={r.score}" for r in near)
        out.append((a, b, why))
    return out
 
 
# --------------------------------------------------------------------------- MongoDB I/O
_CLIENT = None
 
 
def _client():
    """One shared client with patient timeouts (long reads over a remote link must not be cancelled)."""
    global _CLIENT
    if _CLIENT is None:
        from pymongo import MongoClient
        _CLIENT = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"),
                              connectTimeoutMS=60000, socketTimeoutMS=300000,
                              serverSelectionTimeoutMS=60000, heartbeatFrequencyMS=60000)
    return _CLIENT
 
 
def get_db(name=None):
    return _client()[name or os.environ.get("MONGO_DB", "YOUR_DB")]
 
 
def get_labels_db():
    """Labels may live in a different database (LABELS_DB) than the sensor packets (MONGO_DB)."""
    return get_db(os.environ.get("LABELS_DB") or None)
 
 
def load_series(db, machine, t0, t1, standard_process_id=None, cache=True):
    """
    Read the current for [t0, t1) in one-hour chunks (each retried on network errors) and put it on a 10 Hz grid.
    Finished periods (ended more than 2 h ago) are cached in ./cache, so repeated experiments are instant.
    """
    from bson import ObjectId
    from pymongo.errors import AutoReconnect
    key = None
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if cache and t1 < now - timedelta(hours=2):
        os.makedirs("cache", exist_ok=True)
        key = f"cache/{machine}_{standard_process_id or 'all'}_{t0:%Y%m%d%H%M%S}_{t1:%Y%m%d%H%M%S}.pkl"
        if os.path.exists(key):
            return pd.read_pickle(key)
    col = db[os.environ.get("PACKETS_COLLECTION", "YOUR_PACKETS_COLLECTION")]
    proj = {"timestamp": 1, "samples": 1, "sampleIntervalMs": 1, "qualityFlags": 1}
    ts, vals = [], []
    cur = t0
    while cur < t1:
        nxt = min(cur + timedelta(hours=1), t1)
        q = {"metadata.machineId": ObjectId(machine), "timestamp": {"$gte": cur, "$lt": nxt}}
        if standard_process_id:  # count only while this process is assigned to the machine
            q["context.assignments.standardProcessIds"] = ObjectId(standard_process_id)
        for attempt in range(5):
            try:
                chunk = list(col.find(q, proj).sort("timestamp", 1).batch_size(5000))
                break
            except AutoReconnect as e:
                if attempt == 4:
                    raise
                print(f"  network hiccup ({type(e).__name__}), retrying...", file=sys.stderr)
                time.sleep(2 * (attempt + 1))
        for d in chunk:
            qf = d.get("qualityFlags") or {}
            if qf.get("invalidSampleCount") or qf.get("impossibleValue"):
                continue  # becomes a gap
            dt = d.get("sampleIntervalMs", 100)
            for i, v in enumerate(d["samples"]):
                ts.append(d["timestamp"] + timedelta(milliseconds=i * dt))
                vals.append(float(v))
        cur = nxt
    if not ts:
        raise SystemExit("No sensor packets found for this machine/time range"
                         + (" (try --no-scope: the process may not be in context.assignments)" if standard_process_id else ""))
    series = to_regular(ts, vals)
    if key:
        series.to_pickle(key)
    return series
 
 
def load_labels(db, machine, process, t0, t1):
    from bson import ObjectId
    col = db[os.environ.get("LABELS_COLLECTION", "process_piece_records")]
    q = {"machine": ObjectId(machine), "process": ObjectId(process),
         "startTimestamp": {"$gte": t0, "$lt": t1}}
    return [(d["startTimestamp"], d["endTimestamp"]) for d in col.find(q).sort("startTimestamp", 1)]
 
 
# --------------------------------------------------------------------------- plots
def plot_enrollment(series, rows, tpl, path, diag=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(14, 7))
    ax[0].plot(series.index, series.values, lw=0.8)
    thr_line = tpl["idle_thr"] if tpl else (diag["thr"] if diag else baseline_thr(series.values))
    ax[0].axhline(thr_line, color="gray", ls="--", label="idle threshold")
    if diag:
        for ts, te in diag["segs_t"]:
            ax[0].plot([ts, te], [-0.25, -0.25], color="k", lw=5, solid_capstyle="butt")
        ax[0].plot([], [], color="k", lw=5, label="detected active run (= one piece)")
    colors = {"accepted": "green", "rejected": "red"}
    for r in rows:
        ax[0].axvspan(r["start"], r["end"], color=colors.get(r["status"], "orange"), alpha=0.15)
        ax[0].text(r["start"], ax[0].get_ylim()[1], str(r["label"]), va="top")
    ax[0].set_title("signal with labels (green = accepted, red = rejected)")
    ax[0].legend()
    if tpl:
        for c in tpl["cycles"]:
            ax[1].plot(c, alpha=0.6)
        ax[1].set_title(f"accepted cycles (z-norm), threshold={tpl['thr']:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
 
 
def plot_day(series, df, tpl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(series.index, series.values, lw=0.6)
    ax.axhline(tpl["idle_thr"], color="gray", ls="--")
    cmap = {"match": "green", "ambiguous": "orange", "no_match": "red", "too_short": "gray", "bad_data": "black"}
    for _, r in df.iterrows():
        ax.axvspan(r.start, r.end, color=cmap.get(r.status, "gray"), alpha=0.25)
    ax.set_title("green = counted, orange = ambiguous, red/gray = rejected")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
 
 
# --------------------------------------------------------------------------- CLI
def parse_dt(s):
    return datetime.fromisoformat(s)
 
 
def print_report(rows, status, tpl, diag=None):
    print(f"\nEnrollment status: {status}")
    if diag:
        print(f"idle threshold = {diag['thr']:.3f} | merge gap = {diag['gap']:.2f}s ({diag['gap_note']}) | "
              f"active runs found = {len(diag['segs_t'])}")
    for r in rows:
        extra = f" cycle={r['cycle_dur']:.1f}s" if r["cycle_dur"] else ""
        print(f"  label {r['label']:>2}  {r['label_dur']:5.1f}s  {r['status']:<9}{extra}  {r['reason']}")
    for w in (diag or {}).get("warnings", []):
        print(f"WARNING: {w}")
    if tpl:
        print(f"\nTemplate: {tpl['n_enrolled']}/{tpl['n_labels']} cycles, duration "
              f"{tpl['dur_min']:.1f}-{tpl['dur_max']:.1f}s, idle_thr={tpl['idle_thr']:.3f}, match_thr={tpl['thr']:.2f}")
    if status == "NEEDS_MORE_ENROLLMENT":
        print("\n-> Not enough clean cycles. Record 5-6 consecutive pieces in a normal rhythm and try again.")
    elif status == "NEEDS_REVIEW":
        print("\n-> Many labels were rejected. Look at the plot before trusting this template (use --force to save).")
 
 
def load_tpl(a):
    """Load the template; apply its saved calibration unless --thr-scale / --ops-per-piece are given."""
    with open(f"templates/{a.machine}_{a.process}.json") as f:
        tpl = json.load(f)
    cal = tpl.get("calibration") or {}
    scale = getattr(a, "thr_scale", None)
    ops = getattr(a, "ops_per_piece", None)
    src = "command line"
    if scale is None:
        scale, src = cal.get("thr_scale", 1.0), ("saved calibration" if cal else "default")
    if ops is None:
        ops = cal.get("ops_per_piece", 1.0)
    if scale != 1.0:
        tpl["thr"] = tpl["thr"] * scale
    tpl["_ops_per_piece"] = float(ops)
    if scale != 1.0 or ops != 1.0:
        print(f"(settings from {src}: match threshold x{scale:g} = {tpl['thr']:.2f}, signatures per piece = {ops:g})")
    return tpl
 
 
def cmd_enroll(a):
    cfg = Cfg(min_cycle_s=a.min_cycle_s)
    if a.min_gap_s is not None:
        cfg = replace(cfg, min_gap_s=a.min_gap_s, auto_gap=False)
    db = get_db()
    t0, t1 = parse_dt(a.t_from), parse_dt(a.t_to)
    labels = load_labels(get_labels_db(), a.machine, a.process, t0, t1)
    if not labels:
        raise SystemExit("No labels found in that range")
    series = load_series(db, a.machine, min(l[0] for l in labels) - timedelta(seconds=cfg.pad_s),
                         max(l[1] for l in labels) + timedelta(seconds=cfg.pad_s))
    tpl, rows, status, diag = enroll(series, labels, cfg, a.idle_thr)
    print_report(rows, status, tpl, diag)
    os.makedirs("templates", exist_ok=True)
    tag = f"templates/{a.machine}_{a.process}"
    plot_enrollment(series, rows, tpl, tag + "_enroll.png", diag)
    print(f"plot: {tag}_enroll.png")
    if tpl and (status == "OK" or a.force):
        tpl.update(machine=a.machine, process=a.process)
        with open(tag + ".json", "w") as f:
            json.dump(tpl, f)
        print(f"saved: {tag}.json")
 
 
def cmd_labels(a):
    """List the (machine, process, day) combinations with the most recorded labels - candidates for validation."""
    col = get_labels_db()[os.environ.get("LABELS_COLLECTION", "process_piece_records")]
    match = {}
    if a.t_from and a.t_to:
        match["startTimestamp"] = {"$gte": parse_dt(a.t_from), "$lt": parse_dt(a.t_to)}
    pipe = [{"$match": match},
            {"$group": {"_id": {"machine": "$machine", "process": "$process",
                                "day": {"$dateToString": {"format": "%Y-%m-%d", "date": "$startTimestamp"}}},
                        "n": {"$sum": 1}, "first": {"$min": "$startTimestamp"}, "last": {"$max": "$endTimestamp"}}},
            {"$sort": {"n": -1}}, {"$limit": a.top}]
    print(f"{'labels':>6}  {'day':<10}  {'machine':<24}  {'process':<24}  first -> last (UTC)")
    for d in col.aggregate(pipe):
        k = d["_id"]
        print(f"{d['n']:>6}  {k['day']:<10}  {k['machine']!s:<24}  {k['process']!s:<24}  "
              f"{d['first']:%H:%M:%S} -> {d['last']:%H:%M:%S}")
 
 
def cmd_zoom(a):
    """Plot a short window of raw current with the runs the template sees (to inspect a missed label)."""
    db = get_db()
    tpl = load_tpl(a)
    t0, t1 = parse_dt(a.t_from), parse_dt(a.t_to)
    series = load_series(db, a.machine, t0, t1, None)
    summary, df = count(series, tpl)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    out = f"templates/{a.machine}_{a.process}_zoom_{t0:%Y%m%d_%H%M%S}.png"
    plot_day(series, df, tpl, out)
    print("plot:", out)
 
 
def cmd_append(a):
    """Add another variant of the same process (e.g. a faster session) to the saved template."""
    import shutil
    db = get_db()
    path = f"templates/{a.machine}_{a.process}.json"
    with open(path) as f:
        tpl = json.load(f)
    t0, t1 = parse_dt(a.t_from), parse_dt(a.t_to)
    labels = load_labels(get_labels_db(), a.machine, a.process, t0, t1)
    if not labels:
        raise SystemExit("No labels in that range")
    series = load_series(db, a.machine, min(l[0] for l in labels) - timedelta(seconds=3),
                         max(l[1] for l in labels) + timedelta(seconds=3))
    t2, info = append_variant(series, labels, tpl)
    print(f"labels in range: {len(labels)} | candidate runs inside labels: {info['candidates']} | kept: {info['kept']}")
    if t2 is None:
        raise SystemExit("Not enough consistent runs (need >= 4). Template unchanged.")
    print(f"new runs last {info['new_dur_range'][0]}-{info['new_dur_range'][1]}s | "
          f"match threshold {info['thr_old']:.2f} -> {info['thr_new']:.2f} | cycles in template: {t2['n_enrolled']}")
    shutil.copy(path, path + ".bak")
    with open(path, "w") as f:
        json.dump(t2, f)
    print(f"saved: {path} (previous version: {path}.bak)")
 
 
def load_truth(path):
    """Read the factory CSV (comma or tab separated): machineId, standardProcessId, day, hour, pieces."""
    df = pd.read_csv(path, sep=None, engine="python", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    miss = {"machineId", "standardProcessId", "day", "hour", "pieces"} - set(df.columns)
    if miss:
        raise SystemExit(f"{path}: missing columns {sorted(miss)} (found {list(df.columns)})")
    df["day"] = pd.to_datetime(df["day"], dayfirst=False).dt.strftime("%Y-%m-%d")
    df["hour"] = df["hour"].astype(int)
    df["pieces"] = pd.to_numeric(df["pieces"])
    df["machineId"] = df["machineId"].fillna("").str.strip()
    df["standardProcessId"] = df["standardProcessId"].fillna("").str.strip()
    return df
 
 
WORK_START, WORK_END = 7, 19     # local working hours used for the data-quality flags (07:00-19:00)
MIN_COVERAGE = 85.0              # an hour counts as "covered" when at least this % of its samples exist
 
 
def run_pieces(df, thr):
    """Pieces represented by each run at a given match threshold (1 per matching run + estimate for merged runs)."""
    if len(df) == 0:
        return np.zeros(0)
    one = ((df.status == "match") & (df.score <= thr)).to_numpy().astype(float)
    amb = np.where(df.status == "ambiguous", df.est_pieces, 0).astype(float)
    return one + amb
 
 
def find_gaps(series, t0, t1, min_s=300):
    """Stretches of at least min_s seconds without sensor samples inside [t0, t1)."""
    idx = series.index
    gaps = []
    if idx[0] > t0 + timedelta(seconds=min_s):
        gaps.append((t0, idx[0]))
    inv = ~series.notna().to_numpy()
    if inv.any():
        d = np.diff(np.concatenate([[0], inv.astype(int), [0]]))
        for s_, e_ in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if (e_ - s_) / FS >= min_s:
                gaps.append((idx[s_], idx[min(e_, len(idx) - 1)]))
    if idx[-1] < t1 - timedelta(seconds=min_s):
        gaps.append((idx[-1], t1))
    return gaps
 
 
def day_data(db, a, d, tz, tpl):
    """Runs (with scores at an infinite threshold), covered hours and data-quality flags for one local day."""
    ds = d.strftime("%Y-%m-%d")
    t0 = d.to_pydatetime() - tz
    t1 = t0 + timedelta(days=1)
    dd = dict(day=ds, df=None, in_cov=None, covered=set(), note="", series_len=0,
              flags=[(h, 0.0, "NO_DATA") for h in range(WORK_START, WORK_END)])
    try:
        series = load_series(db, a.machine, t0, t1, None if a.no_scope else a.process)
    except SystemExit:
        dd["note"] = "no sensor packets found" + ("" if a.no_scope else " (scoped to the process: try --no-scope)")
        return dd
    _, df = count(series, dict(tpl, thr=1e9))
    loc = series.index + tz
    cnt = series.notna().groupby([loc.date, loc.hour]).sum()
    pct = {h: 100.0 * c / 36000.0 for (dt_, h), c in cnt.items() if dt_ == d.date()}
    dd["covered"] = {h for h, p in pct.items() if p >= MIN_COVERAGE}
    if getattr(a, "skip_first_hour", False):
        # scans are registered after the pieces are sewn, so the first hour after a sensor gap also contains
        # pieces sewn while the sensor was off: leave that hour out of the comparison
        dd["covered"] = {h for h in dd["covered"] if (h - 1) in dd["covered"]}
    dd["flags"] = [(h, round(pct.get(h, 0.0), 1),
                    "OK" if pct.get(h, 0.0) >= MIN_COVERAGE else ("NO_DATA" if pct.get(h, 0.0) < 5 else "PARTIAL"))
                   for h in range(WORK_START, WORK_END)]
    if len(df):
        ls = df.start + tz
        dd["in_cov"] = np.array([(x.date() == d.date() and x.hour in dd["covered"]) for x in ls], dtype=bool)
    else:
        dd["in_cov"] = np.zeros(0, dtype=bool)
        dd["note"] = f"data present ({len(series) // 10} s) but no active run above the idle threshold"
    dd["df"], dd["series_len"] = df, len(series)
    return dd
 
 
def predict(dd, thr, k):
    """(whole-day pieces, covered-hours pieces, rejected runs) for a threshold and signatures-per-piece k."""
    df = dd["df"]
    n = run_pieces(df, thr)
    rejected = int((((df.status == "match") & (df.score > thr)) | (df.status == "no_match")).sum()) if len(df) else 0
    return n.sum() / k, (n[dd["in_cov"]].sum() / k if len(n) else 0.0), rejected
 
 
def accuracy_summary(rel):
    """Headline numbers on days with enough evidence (rel has pred_cov / truth_cov / err_cov_pct)."""
    acc = (100 - rel.err_cov_pct.abs()).clip(lower=0)
    agg = 100 - abs(100 * (rel.pred_cov.astype(float).sum() / rel.truth_cov.astype(float).sum() - 1))
    return dict(days=len(rel), mean_acc=float(acc.mean()), agg_acc=float(agg), days_ok=int((acc >= 90).sum()),
                pred=int(rel.pred_cov.astype(float).sum()), truth=int(rel.truth_cov.astype(float).sum()))
 
 
def cmd_truth(a):
    """Compare the sensor count with the factory's real production count (only hours that have sensor data)."""
    truth = load_truth(a.csv)
    mt = truth[truth.machineId == a.machine]
    if mt.empty:
        raise SystemExit("this machine does not appear in the CSV")
    tpl = load_tpl(a)
    thr, k = tpl["thr"], tpl["_ops_per_piece"]
    db = get_db()
    tz = timedelta(hours=a.tz_offset)
    out, flag_rows = [], []
    for d in pd.date_range(a.from_day, a.to_day, freq="D"):
        ds = d.strftime("%Y-%m-%d")
        print(f"loading {ds} ...", file=sys.stderr, flush=True)
        day_rows = mt[mt.day == ds]
        proc = day_rows[day_rows.standardProcessId == a.process]
        real = int(proc.pieces.sum())
        other = int(day_rows[day_rows.standardProcessId != a.process].pieces.sum())
        dd = day_data(db, a, d, tz, tpl)
        gap_h = sum(1 for _, _, f in dd["flags"] if f != "OK")
        row = dict(day=ds, hrs=len(dd["covered"]), gap_h=gap_h, pred_cov=None, truth_cov=None, err_cov_pct=None,
                   acc_cov_pct=None, predicted=None, truth=real, error_pct=None, no_match_runs=None,
                   other_pieces=other, note=dd["note"])
        for h, p, f in dd["flags"]:
            flag_rows.append(dict(machineId=a.machine, day=ds, hour_local=h, coverage_pct=p, flag=f))
        if dd["df"] is not None:
            pday, pcov, nm = predict(dd, thr, k)
            tcov = int(proc[proc.hour.isin(dd["covered"])].pieces.sum())
            row.update(predicted=int(round(pday)), pred_cov=int(round(pcov)), truth_cov=tcov, no_match_runs=nm)
            if real > 0:
                row["error_pct"] = round(100 * (round(pday) - real) / real, 1)
            if tcov > 0:
                row["err_cov_pct"] = round(100 * (round(pcov) - tcov) / tcov, 1)
                row["acc_cov_pct"] = round(max(0.0, 100 - abs(row["err_cov_pct"])), 1)
            if not row["note"]:
                if not dd["covered"]:
                    row["note"] = "sensor data too patchy: no hour has >= 85% of its samples"
                elif gap_h:
                    row["note"] = f"SENSOR FLAG: {gap_h} of {WORK_END - WORK_START} working hours have no/partial data"
        elif not row["note"]:
            row["note"] = "SENSOR FLAG: no data"
        out.append(row)
    res = pd.DataFrame(out)
    for c in ("pred_cov", "truth_cov", "predicted", "no_match_runs"):
        res[c] = res[c].astype("Int64")
    pd.set_option("display.width", 260)
    show = ["day", "hrs", "gap_h", "pred_cov", "truth_cov", "err_cov_pct", "acc_cov_pct", "predicted", "truth",
            "error_pct", "no_match_runs", "other_pieces", "note"]
    print(res[show].to_string(index=False))
    print("\nhrs = hours with sensor data | gap_h = working hours (07-19) with missing/partial data (flagged) | "
          "*_cov = comparison on the hours that have data only.")
    print("predicted / truth / error_pct = whole day (misleading when the sensor was offline for part of the day).")
    rel = res[(res.truth_cov.astype(float) >= a.min_truth) & (res.hrs >= a.min_hours)].dropna(subset=["err_cov_pct"])
    if len(rel):
        sm = accuracy_summary(rel)
        print(f"\n=== ACCURACY on covered hours, {sm['days']} days with enough data "
              f"(>= {a.min_hours} h and >= {a.min_truth} real pieces) ===")
        print(f"sensor {sm['pred']} vs real {sm['truth']} | overall accuracy {sm['agg_acc']:.1f}% | "
              f"mean daily accuracy {sm['mean_acc']:.1f}% | days >= 90%: {sm['days_ok']}/{sm['days']}")
        print(f"doctor's target (>= 90%): {'MET' if sm['mean_acc'] >= 90 else 'NOT MET'} (mean daily accuracy)")
        skipped = len(res.dropna(subset=['err_cov_pct'])) - len(rel)
        if skipped:
            print(f"({skipped} more day(s) had too little data to judge and are not counted.)")
    else:
        print("\nNo day has enough covered hours + real pieces to judge accuracy.")
    flags = pd.DataFrame(flag_rows)
    bad = flags[flags.flag != "OK"]
    print(f"\nSENSOR FLAGS: {len(bad)} of {len(flags)} working hours have no or partial sensor data "
          f"({100 * len(bad) / max(len(flags), 1):.0f}%) - those hours are excluded from the accuracy above.")
    os.makedirs("templates", exist_ok=True)
    path = f"templates/truth_{a.machine}_{a.process}.csv"
    res.to_csv(path, index=False)
    fpath = f"templates/flags_{a.machine}.csv"
    flags.to_csv(fpath, index=False)
    print("saved:", path, "and", fpath)
 
 
def _retry(fn, tries=4):
    from pymongo.errors import AutoReconnect
    for i in range(tries):
        try:
            return fn()
        except AutoReconnect:
            time.sleep(2 * (i + 1))
    return fn()
 
 
def cmd_orders(a):
    """Signatures per piece, per order: sensor signatures vs real pieces, hour by hour, grouped by the order
    that was assigned to the machine during that hour."""
    from bson import ObjectId
    truth = load_truth(a.csv)
    mt = truth[truth.machineId == a.machine]
    tpl = load_tpl(a)
    thr = tpl["thr"]
    db = get_db()
    col = db[os.environ.get("PACKETS_COLLECTION", "YOUR_PACKETS_COLLECTION")]
    tz = timedelta(hours=a.tz_offset)
    off = abs(a.tz_offset)
    tzs = f"{'+' if a.tz_offset >= 0 else '-'}{int(off):02d}:{int(round((off % 1) * 60)):02d}"
    rows = []
    for d in pd.date_range(a.from_day, a.to_day, freq="D"):
        ds = d.strftime("%Y-%m-%d")
        print(f"loading {ds} ...", file=sys.stderr, flush=True)
        dd = day_data(db, a, d, tz, tpl)
        if dd["df"] is None or not dd["covered"]:
            continue
        proc = mt[(mt.day == ds) & (mt.standardProcessId == a.process)]
        t0 = d.to_pydatetime() - tz
        q = {"metadata.machineId": ObjectId(a.machine), "timestamp": {"$gte": t0, "$lt": t0 + timedelta(days=1)}}
        pipe = [{"$match": q}, {"$unwind": "$context.assignments"}]
        if not a.no_scope:
            pipe.append({"$match": {"context.assignments.standardProcessIds": ObjectId(a.process)}})
        pipe.append({"$group": {"_id": {"h": {"$hour": {"date": "$timestamp", "timezone": tzs}},
                                        "o": "$context.assignments.orderId"}, "n": {"$sum": 1}}})
        res = _retry(lambda: list(col.aggregate(pipe, allowDiskUse=True)))
        by_hour = {}
        for r in res:
            by_hour.setdefault(r["_id"]["h"], {})[str(r["_id"]["o"])[-6:]] = r["n"]
        df = dd["df"]
        n = run_pieces(df, thr)
        ls = df.start + tz
        lh = np.array([x.hour if x.date() == d.date() else -1 for x in ls])
        for h in sorted(dd["covered"]):
            sig = int(round(float(n[lh == h].sum()))) if len(n) else 0
            real = int(proc[proc.hour == h].pieces.sum())
            ords = by_hour.get(h, {})
            tot = sum(ords.values())
            if tot:
                top, c = max(ords.items(), key=lambda kv: kv[1])
                dom = top if c / tot >= 0.9 else "mixed"
            else:
                dom = "?"
            rows.append(dict(day=ds, hour=h, order=dom, signatures=sig, real=real))
    if not rows:
        raise SystemExit("no covered hours found in that range")
    r = pd.DataFrame(rows)
    if a.hourly:
        print(r.to_string(index=False))
    g = r.groupby("order").agg(hours=("hour", "count"), days=("day", "nunique"), signatures=("signatures", "sum"),
                               real=("real", "sum")).reset_index()
    g["signatures_per_piece"] = (g.signatures / g.real.where(g.real > 0)).round(2)
    g = g.sort_values("hours", ascending=False)
    pd.set_option("display.width", 200)
    print("\nper order (hours with sensor data and one dominant order):")
    print(g.to_string(index=False))
    print("\nIf signatures_per_piece clusters near whole numbers (1.0 / 2.0), the number of signatures per piece "
          "depends on the order. Orders with few hours are noisy (scans arrive in batches of ~40 pieces).")
    os.makedirs("templates", exist_ok=True)
    r.to_csv(f"templates/orders_{a.machine}_{a.process}.csv", index=False)
    print(f"saved: templates/orders_{a.machine}_{a.process}.csv")
 
 
def _label_table(a):
    """All labels as a DataFrame, with has_sensor = packets exist inside the label window (cached)."""
    from bson import ObjectId
    lab_col = get_labels_db()[os.environ.get("LABELS_COLLECTION", "process_piece_records")]
    q = {}
    if a.t_from and a.t_to:
        q["startTimestamp"] = {"$gte": parse_dt(a.t_from), "$lt": parse_dt(a.t_to)}
    docs = _retry(lambda: list(lab_col.find(q, {"machine": 1, "process": 1, "startTimestamp": 1, "endTimestamp": 1})
                               .sort("startTimestamp", 1)))
    if not docs:
        raise SystemExit("no labels found")
    df = pd.DataFrame([dict(id=str(d["_id"]), machine=str(d["machine"]), process=str(d["process"]),
                            start=d["startTimestamp"], end=d["endTimestamp"]) for d in docs])
    df["dur"] = (df.end - df.start).dt.total_seconds()
    print(f"{len(df)} labels from {df.start.min():%Y-%m-%d} to {df.start.max():%Y-%m-%d} | "
          f"{df.machine.nunique()} machines | {df.process.nunique()} processes")
 
    # sensor availability: one cheap lookup per label window (day-level check first), cached on disk
    col = get_db()[os.environ.get("PACKETS_COLLECTION", "YOUR_PACKETS_COLLECTION")]
    os.makedirs("cache", exist_ok=True)
    cpath = "cache/audit_sensor.csv"
    known = {}
    if os.path.exists(cpath):
        k = pd.read_csv(cpath, dtype={"id": str})
        known = dict(zip(k.id, k.has_sensor))
    has = []
    done = 0
    df["day"] = df.start.dt.normalize()
    for (m, day), g in df.groupby(["machine", "day"]):
        todo = [r for r in g.itertuples() if r.id not in known]
        if todo:
            t0 = day.to_pydatetime()
            day_q = {"metadata.machineId": ObjectId(m), "timestamp": {"$gte": t0, "$lt": t0 + timedelta(days=1)}}
            day_ok = _retry(lambda: col.find_one(day_q, {"_id": 1})) is not None
            for r in todo:
                if not day_ok:
                    known[r.id] = False
                else:
                    wq = {"metadata.machineId": ObjectId(m),
                          "timestamp": {"$gte": r.start.to_pydatetime(), "$lte": r.end.to_pydatetime() + timedelta(seconds=2)}}
                    known[r.id] = _retry(lambda: col.find_one(wq, {"_id": 1})) is not None
            done += len(todo)
            if done % 200 < len(todo):
                print(f"  checked {done} labels ...", file=sys.stderr, flush=True)
                pd.DataFrame(dict(id=list(known), has_sensor=list(known.values()))).to_csv(cpath, index=False)
    pd.DataFrame(dict(id=list(known), has_sensor=list(known.values()))).to_csv(cpath, index=False)
    df["has_sensor"] = df.id.map(known).astype(bool)
 
    return df
 
 
def cmd_audit(a):
    """Quality and sensor availability of ALL recorded labels, per machine / process."""
    df = _label_table(a)
 
    names_m, names_p = {}, {}
    if a.csv:
        tr = load_truth(a.csv)
        raw = pd.read_csv(a.csv, sep=None, engine="python", dtype=str)
        raw.columns = [c.strip() for c in raw.columns]
        if "machine" in raw.columns:
            names_m = dict(zip(raw.machineId.str.strip(), raw.machine))
        if "process" in raw.columns:
            names_p = {r.standardProcessId.strip(): r.process for r in raw.itertuples() if isinstance(r.standardProcessId, str) and r.standardProcessId.strip()}
 
    bins = [0, 3, 30, 120, 600, 1e9]
    names = ["< 3 s", "3-30 s", "30 s-2 min", "2-10 min", "> 10 min"]
    df["bucket"] = pd.cut(df.dur, bins=bins, labels=names, right=False)
    print("\nlabel duration (what does one label cover?):")
    t = df.groupby("bucket", observed=False).agg(labels=("id", "count"), with_sensor=("has_sensor", "sum"))
    print(t.to_string())
    print(f"\nlabels with sensor data: {int(df.has_sensor.sum())} of {len(df)} ({100 * df.has_sensor.mean():.0f}%)")
    df["month"] = df.start.dt.strftime("%Y-%m")
    print("\nby month:")
    print(df.groupby("month").agg(labels=("id", "count"), with_sensor=("has_sensor", "sum")).to_string())
 
    g = df.groupby(["machine", "process"]).agg(
        labels=("id", "count"), with_sensor=("has_sensor", "sum"), first=("start", "min"), last=("start", "max"),
        dur_median=("dur", "median"), dur_p10=("dur", lambda x: x.quantile(0.1)), dur_p90=("dur", lambda x: x.quantile(0.9)),
        under_3s=("dur", lambda x: int((x < 3).sum()))).reset_index()
    g["machine_name"] = g.machine.map(names_m).fillna("")
    g["process_name"] = g.process.map(names_p).fillna("")
    g["first"] = g["first"].dt.strftime("%m-%d")
    g["last"] = g["last"].dt.strftime("%m-%d")
    for c in ("dur_median", "dur_p10", "dur_p90"):
        g[c] = g[c].round(1)
    g = g.sort_values("with_sensor", ascending=False)
    pd.set_option("display.width", 250)
    print(f"\nper machine / process (top {a.top} by labels that have sensor data):")
    show = ["machine_name", "process_name", "machine", "process", "labels", "with_sensor", "first", "last",
            "dur_median", "dur_p10", "dur_p90", "under_3s"]
    g2 = g.copy()
    g2["machine"] = g2.machine.str[-6:]
    g2["process"] = g2.process.str[-6:]
    print(g2[show].head(a.top).to_string(index=False))
    df.drop(columns=["day", "bucket"]).to_csv("templates/audit_label_rows.csv", index=False)
    g.to_csv("templates/audit_groups.csv", index=False)
    print("\nsaved: templates/audit_groups.csv and templates/audit_label_rows.csv")
 
 
def _names_from_csv(path):
    raw = pd.read_csv(path, sep=None, engine="python", dtype=str)
    raw.columns = [c.strip() for c in raw.columns]
    nm = dict(zip(raw.machineId.str.strip(), raw.machine)) if "machine" in raw.columns else {}
    npc = {}
    if "process" in raw.columns:
        npc = {r.standardProcessId.strip(): r.process for r in raw.itertuples()
               if isinstance(r.standardProcessId, str) and r.standardProcessId.strip()}
    return nm, npc
 
 
def fit_settings(days, thr0, grid=(1.0, 1.5, 2.0, 3.0)):
    """(threshold scale, signatures per piece) that fit real production on the given days."""
    res = []
    for sc in grid:
        pairs = [(float(run_pieces(dd["df"], thr0 * sc)[dd["in_cov"]].sum()), dd["truth_cov"]) for dd in days]
        k = float(np.median([p / t for p, t in pairs]))
        if round(k) >= 1 and abs(k - round(k)) <= 0.25:
            k = float(round(k))
        k = max(k, 0.5)
        res.append((float(np.mean([abs(p / k - t) / t for p, t in pairs])), sc, k))
    best = min(r[0] for r in res)
    return next(r for r in res if r[0] <= best + 0.01)[1:]
 
 
def day_accuracy(dd, thr, k):
    pcov = run_pieces(dd["df"], thr)[dd["in_cov"]].sum() / k
    return max(0.0, 100 - abs(100 * (pcov - dd["truth_cov"]) / dd["truth_cov"]))
 
 
def cmd_batch(a):
    """Every machine / process that has labels with sensor data: enroll from the first few labels, measure the
    accuracy against real production (few-shot, no production data used), then again after calibrating on the
    first half of the judged days (tested on the second half)."""
    truth = load_truth(a.csv)
    names_m, names_p = _names_from_csv(a.csv)
    lab = _label_table(a)
    good = lab[lab.has_sensor & (lab.dur >= 1.5)].sort_values("start")
    db = get_db()
    tz = timedelta(hours=a.tz_offset)
    cfg = Cfg()
    out = []
    groups = sorted(good.groupby(["machine", "process"]), key=lambda kv: -len(kv[1]))
    print(f"\n{len(groups)} machine/process groups have labels with sensor data", file=sys.stderr)
    for gi, ((m, p), g) in enumerate(groups, 1):
        row = dict(machine=names_m.get(m, m[-6:]), process=names_p.get(p, p[-6:]), labels=len(g), enrolled="no",
                   judged_days=0, fewshot_acc=None, calibrated_acc=None, ops=None, note="",
                   labels_from=g.start.min().strftime("%m-%d"), labels_to=g.start.max().strftime("%m-%d"),
                   machine_id=m, process_id=p, session_from="", session_to="")
        out.append(row)
        print(f"[{gi}/{len(groups)}] {row['machine']} / {row['process']} ({len(g)} labels)", file=sys.stderr, flush=True)
        tr = truth[(truth.machineId == m) & (truth.standardProcessId == p)]
        if len(g) < a.min_labels:
            row["note"] = f"fewer than {a.min_labels} labels with sensor data"
            continue
        if tr.empty:
            mach_rows = truth[truth.machineId == m]
            tmin = truth.day.min()
            if mach_rows.empty and g.start.max() < pd.Timestamp(tmin):
                row["note"] = (f"all its labels are older than the factory CSV (starts {tmin}): "
                               f"re-run truth.js with FROM = {g.start.min():%Y-%m-%d}")
            elif mach_rows.empty:
                row["note"] = ("this machine does not appear in the factory CSV although its labels are inside the CSV "
                               "period: device not sensor-enabled, or no scans")
            elif (mach_rows.standardProcessId == "").any():
                row["note"] = "factory CSV has this machine but its process is 'unmapped' (not linked to a standard process)"
            else:
                row["note"] = "no production rows for this process in the factory CSV"
            continue
        # sessions = labels recorded back to back
        gs = g.reset_index(drop=True)
        sess_id = (gs.start - gs.end.shift(1)).dt.total_seconds().fillna(1e9).gt(120).cumsum()
        sessions = [x for _, x in gs.groupby(sess_id) if len(x) >= a.min_labels]
        if not sessions:
            row["note"] = f"no session of {a.min_labels}+ consecutive labels"
            continue
        def sess_score(x):
            d = x.head(a.enroll_labels).dur
            cv = float(d.std() / d.mean()) if len(d) > 1 and d.mean() > 0 else 1.0
            return abs(float(np.log(max(float(d.median()), 0.5) / 8.0))) + cv       # typical single piece ~ 8 s, steady
        sessions.sort(key=sess_score)
        tpl, why, weak, last_try = None, "", False, None
        for sess in sessions[:a.try_sessions]:
            sub = sess.head(a.enroll_labels)
            if sub.dur.median() > 60:
                why = f"labels are long (median {sub.dur.median():.0f} s): they look like batch-level labels"
                continue
            labels = list(zip(sub.start.dt.to_pydatetime(), sub.end.dt.to_pydatetime()))
            try:
                series = load_series(db, m, labels[0][0] - timedelta(seconds=3), labels[-1][1] + timedelta(seconds=3), None)
            except SystemExit:
                why = "no sensor packets around the enrollment labels"
                continue
            t_, rows_, status, diag = enroll(series, labels, cfg)
            last_try = (series, rows_, t_, diag)
            row["session_from"], row["session_to"] = f"{labels[0][0]:%Y-%m-%dT%H:%M:%S}", f"{labels[-1][1]:%Y-%m-%dT%H:%M:%S}"
            if t_ is not None and status == "OK":
                tpl, weak = t_, False
                break
            if t_ is not None and not diag.get("warnings") and tpl is None:
                tpl, weak = t_, True                     # only the accepted-label ratio was low: keep as a fallback
            why = f"enrollment {status}" + (": " + diag["warnings"][0] if diag.get("warnings") else "")
        if tpl is None:
            row["note"] = why or "enrollment failed"
            if last_try is not None:
                os.makedirs("templates", exist_ok=True)
                pic = f"templates/batch_fail_{row['machine']}_{row['process']}_{m[-4:]}.png"
                try:
                    plot_enrollment(last_try[0], last_try[1], last_try[2], pic, last_try[3])
                    row["note"] += f" [picture: {pic}]"
                except Exception:
                    pass
            continue
        row["enrolled"] = f"yes ({tpl['n_enrolled']}/{a.enroll_labels})" + (" weak" if weak else "")
        # days: local days with real production for this process. Days on which labels were recorded are known
        # to have sensor data, so they come first; the rest is filled in evenly.
        all_days = sorted(tr.day.unique())
        label_days = set((g.start + tz).dt.strftime("%Y-%m-%d"))
        cand = [d_ for d_ in all_days if d_ in label_days]
        rest = [d_ for d_ in all_days if d_ not in label_days]
        if len(cand) >= a.max_days:
            days = [cand[int(i)] for i in np.linspace(0, len(cand) - 1, a.max_days)]
        else:
            need = a.max_days - len(cand)
            rest_s = [rest[int(i)] for i in np.linspace(0, len(rest) - 1, min(need, len(rest)))] if rest else []
            days = sorted(set(cand + rest_s))
        ga = argparse.Namespace(machine=m, process=p, no_scope=a.no_scope, skip_first_hour=a.skip_first_hour)
        judged, n_data, best = [], 0, (0, 0)
        for ds in days:
            d = pd.Timestamp(ds)
            dd = day_data(db, ga, d, tz, tpl)
            if dd["df"] is None or not dd["covered"]:
                continue
            n_data += 1
            dd["truth_cov"] = int(tr[(tr.day == ds) & (tr.hour.isin(dd["covered"]))].pieces.sum())
            best = max(best, (len(dd["covered"]), dd["truth_cov"]))
            if len(dd["covered"]) >= a.min_hours and dd["truth_cov"] >= a.min_truth:
                dd["day"] = ds
                judged.append(dd)
        row["judged_days"] = len(judged)
        if not judged:
            row["note"] = (f"no day with >= {a.min_hours} h of sensor data and >= {a.min_truth} real pieces "
                           f"(sensor data on {n_data} of {len(days)} production days; best day: {best[0]} h, {best[1]} real pieces)")
            continue
        thr0 = tpl["thr"]
        row["fewshot_acc"] = round(float(np.mean([day_accuracy(dd, thr0 * a.prior_scale, 1.0) for dd in judged])), 1)
        if len(judged) >= 4:
            half = len(judged) // 2
            sc, k = fit_settings(judged[:half], thr0)
            row["calibrated_acc"] = round(float(np.mean([day_accuracy(dd, thr0 * sc, k) for dd in judged[half:]])), 1)
            row["ops"] = k
        else:
            row["note"] = "too few judged days to calibrate and test"
    res = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    cols = ["machine", "process", "labels", "labels_from", "labels_to", "enrolled", "judged_days", "fewshot_acc",
            "calibrated_acc", "ops", "note"]
    print("\n" + res[cols].to_string(index=False))
    missing = res[res.note.str.contains("does not appear in the factory CSV", na=False)]
    if len(missing):
        mm = missing.groupby("machine_id").labels.sum()
        print(f"\nMACHINES WITH LABELS + SENSOR DATA BUT NOT IN THE FACTORY CSV ({len(mm)}): "
              + ", ".join(f"...{k[-6:]} ({v} labels)" for k, v in mm.items()))
    unm = res[res.note.str.contains("unmapped", na=False)]
    if len(unm):
        print(f"PROCESSES WHOSE PRODUCTION IS 'UNMAPPED' IN THE FACTORY CSV: {len(unm)} groups, {int(unm.labels.sum())} labels")
    ev = res.dropna(subset=["fewshot_acc"])
    print("\n===== SUMMARY =====")
    print(f"groups with labels+sensor: {len(res)} | enrolled: {int((res.enrolled != 'no').sum())} | "
          f"judged on real production: {len(ev)}")
    if len(ev):
        print(f"FEW-SHOT (5-6 labels, no production data, threshold x{a.prior_scale:g}, 1 signature per piece): "
              f"mean accuracy {ev.fewshot_acc.mean():.1f}% | processes >= 90%: {int((ev.fewshot_acc >= 90).sum())}/{len(ev)}")
        ca = res.dropna(subset=["calibrated_acc"])
        if len(ca):
            print(f"CALIBRATED on the first half of the days, tested on the second half: mean accuracy "
                  f"{ca.calibrated_acc.mean():.1f}% | processes >= 90%: {int((ca.calibrated_acc >= 90).sum())}/{len(ca)}")
    os.makedirs("templates", exist_ok=True)
    res.to_csv("templates/batch_results.csv", index=False)
    print("saved: templates/batch_results.csv")
 
 
def cmd_calibrate(a):
    """Choose the match-threshold scale and signatures-per-piece from real production on training days,
    then measure the accuracy on test days that were NOT used for the choice."""
    truth = load_truth(a.csv)
    mt = truth[truth.machineId == a.machine]
    path = f"templates/{a.machine}_{a.process}.json"
    with open(path) as f:
        tpl = json.load(f)
    tpl.pop("calibration", None)
    db = get_db()
    tz = timedelta(hours=a.tz_offset)
 
    def collect(d0, d1):
        out = []
        for d in pd.date_range(d0, d1, freq="D"):
            ds = d.strftime("%Y-%m-%d")
            print(f"loading {ds} ...", file=sys.stderr, flush=True)
            proc = mt[(mt.day == ds) & (mt.standardProcessId == a.process)]
            dd = day_data(db, a, d, tz, tpl)
            dd["truth_cov"] = int(proc[proc.hour.isin(dd["covered"])].pieces.sum())
            out.append(dd)
        return out
 
    def usable(dd):
        return dd["df"] is not None and len(dd["covered"]) >= a.min_hours and dd["truth_cov"] >= a.min_truth
 
    train = [dd for dd in collect(a.train_from, a.train_to) if usable(dd)]
    test = [dd for dd in collect(a.test_from, a.test_to) if usable(dd)] if a.test_from else []
    if len(train) < 2:
        raise SystemExit(f"need at least 2 training days with >= {a.min_hours} covered hours and >= {a.min_truth} "
                         f"real pieces (found {len(train)}). Choose other days or lower --min-hours/--min-truth.")
    print(f"\ntraining days used: {[dd['day'] for dd in train]}")
    results = []
    print("threshold scale | signatures per piece | mean error on training days")
    for sc in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        thr = tpl["thr"] * sc
        pairs = [(float(run_pieces(dd["df"], thr)[dd["in_cov"]].sum()), dd["truth_cov"]) for dd in train]
        if a.ops:
            k = a.ops
        else:
            k = float(np.median([p / t for p, t in pairs]))
            if round(k) >= 1 and abs(k - round(k)) <= 0.25:
                k = float(round(k))
        m = float(np.mean([abs(p / k - t) / t for p, t in pairs]))
        print(f"      x{sc:<8g}|      {k:<17.2f}|      {100 * m:.1f}%")
        results.append((m, sc, k))
    best_m = min(r[0] for r in results)
    # a wide threshold can only accept more shapes, so take the SMALLEST scale within 1 point of the best error
    m, sc, k = next(r for r in results if r[0] <= best_m + 0.01)
    thr = tpl["thr"] * sc
    print(f"\nchosen: threshold x{sc:g} (smallest scale within 1 point of the best), {k:g} signature(s) per piece")
 
    def show(title, days):
        if not days:
            return None
        rows = []
        for dd in days:
            _, pcov, _ = predict(dd, thr, k)
            tc = dd["truth_cov"]
            e = 100 * (round(pcov) - tc) / tc
            rows.append(dict(day=dd["day"], hrs=len(dd["covered"]), pred=int(round(pcov)), real=tc,
                             error_pct=round(e, 1), accuracy_pct=round(max(0.0, 100 - abs(e)), 1)))
        r = pd.DataFrame(rows)
        print(f"\n--- {title} ---")
        print(r.to_string(index=False))
        agg = 100 - abs(100 * (r.pred.sum() / r.real.sum() - 1))
        print(f"overall accuracy {agg:.1f}% | mean daily accuracy {r.accuracy_pct.mean():.1f}% | "
              f"days >= 90%: {int((r.accuracy_pct >= 90).sum())}/{len(r)}")
        return float(r.accuracy_pct.mean())
 
    tr_acc = show("training days (the settings were chosen on these: optimistic)", train)
    te_acc = show("TEST days (not used for the choice: the honest number)", test)
    if a.save:
        cal = dict(thr_scale=sc, ops_per_piece=k, train_days=[dd["day"] for dd in train],
                   train_mean_accuracy=tr_acc, test_days=[dd["day"] for dd in test], test_mean_accuracy=te_acc,
                   created_at=pd.Timestamp.now("UTC").isoformat())
        tpl["calibration"] = cal
        import shutil
        shutil.copy(path, path + ".precal")
        with open(path, "w") as f:
            json.dump(tpl, f)
        print(f"\nsaved calibration into {path} (previous file: {path}.precal). count / truth now use it automatically.")
    else:
        print("\n(not saved - add --save to store these settings in the template)")
 
 
def cmd_coverage(a):
    """Per local day: how many sensor packets exist for the machine, and how many while the process is assigned."""
    from bson import ObjectId
    from pymongo.errors import AutoReconnect
    col = get_db()[os.environ.get("PACKETS_COLLECTION", "YOUR_PACKETS_COLLECTION")]
    tz = timedelta(hours=a.tz_offset)
 
    def retry(fn):
        for i in range(4):
            try:
                return fn()
            except AutoReconnect:
                time.sleep(2 * (i + 1))
        return fn()
 
    print(f"{'day':<11}{'packets':>9}{'with process':>14}{'first':>8}{'last':>8}  process codes | orders (last 6 chars)")
    for d in pd.date_range(a.from_day, a.to_day, freq="D"):
        t0 = d.to_pydatetime() - tz
        t1 = t0 + timedelta(days=1)
        q = {"metadata.machineId": ObjectId(a.machine), "timestamp": {"$gte": t0, "$lt": t1}}
        n_all = retry(lambda: col.count_documents(q))
        n_proc, first, last, codes = 0, "-", "-", "-"
        if n_all:
            q2 = dict(q)
            q2["context.assignments.standardProcessIds"] = ObjectId(a.process)
            n_proc = retry(lambda: col.count_documents(q2))
            f = retry(lambda: col.find_one(q, {"timestamp": 1}, sort=[("timestamp", 1)]))
            l = retry(lambda: col.find_one(q, {"timestamp": 1}, sort=[("timestamp", -1)]))
            first, last = f"{f['timestamp'] + tz:%H:%M}", f"{l['timestamp'] + tz:%H:%M}"
            try:
                codes = ",".join(sorted(map(str, retry(lambda: col.distinct("context.assignments.standardProcessCodes", q))))) or "(none)"
            except Exception:
                codes = "?"
            try:
                orders = ",".join(sorted(str(o)[-6:] for o in retry(lambda: col.distinct("context.assignments.orderId", q)))) or "(none)"
            except Exception:
                orders = "?"
            codes = f"{codes} | {orders}"
        print(f"{d:%Y-%m-%d}  {n_all:>9}{n_proc:>14}{first:>8}{last:>8}  {codes}")
 
 
def cmd_count(a):
    db = get_db()
    tpl = load_tpl(a)
    t0, t1 = parse_dt(a.t_from), parse_dt(a.t_to)
    series = load_series(db, a.machine, t0, t1, None if a.no_scope else a.process)
    summary, df = count(series, tpl)
    print(json.dumps(summary, indent=2))
    ops = tpl["_ops_per_piece"]
    if ops != 1.0:
        print(f"pieces_estimate (signatures / {ops:g}): {int(round(summary['total_estimate'] / ops))}")
    gaps = find_gaps(series, t0, t1)
    span = (t1 - t0).total_seconds()
    gap_s = sum((e_ - s_).total_seconds() for s_, e_ in gaps)
    if span > 0 and gap_s / span > 0.15:
        print(f"SENSOR FLAG: no sensor data for {100 * gap_s / span:.0f}% of this window ({gap_s / 3600:.1f} h). "
              "The count above covers only the part with data; the real production in the gaps is unknown.")
        for s_, e_ in gaps[:10]:
            print(f"   gap {s_:%Y-%m-%d %H:%M} -> {e_:%H:%M} UTC ({(e_ - s_).total_seconds() / 60:.0f} min)")
    else:
        print(f"data quality: OK (sensor data present for {100 * (1 - gap_s / max(span, 1)):.0f}% of the window)")
    if gaps:
        os.makedirs("templates", exist_ok=True)
        pd.DataFrame([dict(start=s_, end=e_, minutes=round((e_ - s_).total_seconds() / 60, 1)) for s_, e_ in gaps]).to_csv(
            f"templates/gaps_{a.machine}_{t0:%Y%m%d_%H%M}.csv", index=False)
    labels = load_labels(get_labels_db(), a.machine, a.process, t0, t1)
    print(f"recorded labels in the same range: {len(labels)}")
    if labels:
        print("comparison with labels:", json.dumps(compare_with_labels(df, labels, t0, t1)))
        cmpd = compare_with_labels(df, labels, t0, t1)
        mean_label = float(np.mean([(b_ - a_).total_seconds() for a_, b_ in labels]))
        m = df[df.status == "match"].sort_values("start")
        d = m.start.diff().dt.total_seconds()
        d = d[(d > 1.0) & (d < 20.0)]
        cadence = float(d.median()) if len(d) >= 5 else None
        per = cmpd["detected_per_label"]["median"]
        if cadence:
            print(f"detected runs repeat every ~{cadence:.1f}s; labels last ~{mean_label:.0f}s on average "
                  f"(~{mean_label / cadence:.1f} cadences per label)")
        if per >= 2.5:
            if cadence and mean_label >= 2 * cadence:
                print(f"NOTE: labels are long compared with the repeat time, so each label probably spans "
                      f"~{mean_label / cadence:.0f} pieces (matches ~{per:.0f} detected runs per label). "
                      "If so the totals are plausible, but labels and detections are not one-to-one.")
            else:
                print(f"WARNING: each label overlaps ~{per:.0f} detected runs although labels are short. "
                      "The template is probably built from fragments of a piece - do not trust the totals.")
        if cmpd.get("chance_hit_rate", 0) >= 0.9:
            print("NOTE: detections are so dense that almost any label would overlap one; 'labels_hit' says little.")
        missed = explain_missed(df, labels)
        if missed:
            print(f"\nlabels with no detected piece ({len(missed)}):")
            for a_, b_, why in missed[:20]:
                print(f"  {a_:%H:%M:%S} -> {b_:%H:%M:%S} ({(b_ - a_).total_seconds():.0f}s)  {why}")
    tag = f"templates/{a.machine}_{a.process}_{t0:%Y%m%d}"
    df.to_csv(tag + "_runs.csv", index=False)
    plot_day(series, df, tpl, tag + "_day.png")
    print(f"details: {tag}_runs.csv, {tag}_day.png")
 
 
# --------------------------------------------------------------------------- self-test (no DB)
def _synthetic(n_pieces, dur_mean, dur_sd, shape_id, rng, t_start):
    """Fake current stream: idle level 0.2, each piece has a characteristic profile."""
    pieces, parts, t = [], [], 0.0
    parts.append(np.full(30, 0.2))
    t += 3.0
    for _ in range(n_pieces):
        d = max(1.5, rng.normal(dur_mean, dur_sd))
        n = int(d * FS)
        u = np.linspace(0, 1, n)
        if shape_id == 0:
            prof = 0.2 + 0.6 * np.sin(np.pi * u) ** 0.7 + 0.25 * (np.sin(6 * np.pi * u) > 0.3)
        else:
            prof = 0.2 + 0.9 * u * (1 - u) * 4 + 0.3 * np.cos(10 * np.pi * u) ** 2
        prof = prof + rng.normal(0, 0.03, n)
        gap = rng.uniform(2.0, 4.0)
        parts += [prof, np.full(int(gap * FS), 0.2) + rng.normal(0, 0.01, int(gap * FS))]
        pieces.append((t_start + timedelta(seconds=t), t_start + timedelta(seconds=t + d)))
        t += d + gap
    x = np.concatenate(parts)
    idx = pd.date_range(t_start, periods=len(x), freq="100ms")
    # pieces were placed relative to t0 + 3 s of initial idle
    return pd.Series(x, index=idx), pieces
 
 
def _synthetic_spiky(n_pieces, rng, t_start):
    """Baseline ~0.32 with spike clusters (like the real signal). A piece = 2 clusters ~4-5 s apart,
    followed by 5-8 s of baseline. Returns (series, true piece start/end list)."""
    def seg(v, d):
        return np.full(max(1, int(round(d * FS))), float(v))
 
    def cluster():
        return np.concatenate([seg(3.5, .3), seg(.25, .4), seg(5.5, .3), seg(1.8, 1.0),
                               seg(3.0, .3), seg(.3, .3), seg(1.4, .5)])
 
    parts, pieces, t = [seg(0.32, 3.0)], [], 3.0
    for _ in range(n_pieces):
        c1, c2 = cluster(), cluster()
        mid = seg(0.32, rng.uniform(2.3, 3.2))
        body = np.concatenate([c1, mid, c2])
        idle = seg(0.32, rng.uniform(5.0, 8.0))
        pieces.append((t_start + timedelta(seconds=t), t_start + timedelta(seconds=t + len(body) / FS)))
        parts += [body, idle]
        t += (len(body) + len(idle)) / FS
    x = np.concatenate(parts)
    x = x * (1 + rng.normal(0, 0.03, len(x)))          # amplitude jitter
    x = x + rng.normal(0, 0.015, len(x))
    return pd.Series(x, index=pd.date_range(t_start, periods=len(x), freq="100ms")), pieces
 
 
def selftest_spiky():
    rng = np.random.default_rng(7)
    t0 = datetime(2026, 12, 21, 11, 0, 0)
    cfg = Cfg()
    s, pieces = _synthetic_spiky(60, rng, t0)
    # hand-pressed labels like the real ones: start 0-3 s late, end 0-6 s late
    labels = [(a + timedelta(seconds=rng.uniform(-0.3, 3.0)), b + timedelta(seconds=rng.uniform(0.5, 6.0)))
              for a, b in pieces[:5]]
    win = s[labels[0][0] - timedelta(seconds=3): labels[-1][1] + timedelta(seconds=3)]
    junk = (labels[1][1] + timedelta(seconds=1.0), labels[1][1] + timedelta(seconds=1.7))  # 0.7 s accidental press
    labels_j = sorted(labels + [junk])
    tpl, rows, status, diag = enroll(win, labels_j, cfg)
    print_report(rows, status, tpl, diag)
    acc = sum(r["status"] == "accepted" for r in rows)
    summ, df = count(s, tpl)
    err = 100 * (summ["total_estimate"] - 60) / 60
    print(f"[spiky] accepted {acc}/5 (+1 junk press), counted {summ}, truth=60, error={err:+.1f}%")
    cmp_ = compare_with_labels(df, labels)
    print("[spiky] label comparison:", cmp_)
    return tpl is not None and acc >= 4 and abs(err) <= 5 and cmp_["labels_hit"] == 5
 
 
def selftest():
    rng = np.random.default_rng(1)
    t0 = datetime(2026, 12, 21, 11, 0, 0)
    cfg = Cfg()
    ok = True
 
    # --- enrollment with realistic label noise: 5 good labels (+-1 s hand error) + 2 junk labels
    s, pieces = _synthetic(6, 12.0, 1.5, 0, rng, t0)
    labels = [(a + timedelta(seconds=rng.uniform(-1, 1)), b + timedelta(seconds=rng.uniform(-1, 1)))
              for a, b in pieces[:5]]
    labels.append((t0 + timedelta(seconds=300), t0 + timedelta(seconds=301)))  # no data / idle
    last_end = pieces[5][1]
    labels.append((last_end + timedelta(seconds=0.2), last_end + timedelta(seconds=1.2)))  # 1 s junk press
    s = s.reindex(pd.date_range(s.index[0], t0 + timedelta(seconds=310), freq="100ms")).fillna(0.2)
    tpl, rows, status, diag = enroll(s, labels, cfg)
    print_report(rows, status, tpl, diag)
    acc = sum(r["status"] == "accepted" for r in rows)
    print(f"[test] accepted {acc} of {len(labels)} (expected 5-6), status={status}")
    ok &= tpl is not None and acc >= 5 and sum(r["status"] == "rejected" for r in rows[-2:]) >= 1
 
    # --- counting a long stream of the same process (speed varies) and a different process
    day, truth = _synthetic(80, 12.0, 1.5, 0, rng, t0)
    summ, df = count(day, tpl)
    err = 100 * (summ["total_estimate"] - 80) / 80
    print(f"[test] same process: {summ}  truth=80  error={err:+.1f}%")
    ok &= abs(err) <= 5
 
    other, _ = _synthetic(40, 12.0, 1.5, 1, rng, t0)
    summ2, _ = count(other, tpl)
    print(f"[test] different shape, same speed: {summ2}  (ideally 0 confident matches)")
    ok &= summ2["confident"] <= 4
 
    short, _ = _synthetic(40, 4.0, 0.5, 0, rng, t0)
    summ3, _ = count(short, tpl)
    print(f"[test] much faster process: {summ3}  (ideally 0 matches)")
    ok &= summ3["confident"] == 0
 
    # --- bad enrollment must be refused, not silently accepted
    junk_labels = [(t0 + timedelta(seconds=300 + 5 * i), t0 + timedelta(seconds=301 + 5 * i)) for i in range(6)]
    s2 = pd.Series(0.2, index=pd.date_range(t0, t0 + timedelta(seconds=340), freq="100ms"))
    tpl_bad, _, st_bad, _ = enroll(s2, junk_labels, cfg, idle_thr=0.5)
    print(f"[test] junk labels -> status {st_bad}")
    ok &= tpl_bad is None and st_bad == "NEEDS_MORE_ENROLLMENT"
 
    print("\n--- spiky signal (baseline + bursts, like the real machine) ---")
    ok &= bool(selftest_spiky())
 
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1
 
 
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    zp = sub.add_parser("zoom", help="plot a short window of raw current with the runs the template sees")
    zp.add_argument("--machine", required=True)
    zp.add_argument("--process", required=True)
    zp.add_argument("--from", dest="t_from", required=True)
    zp.add_argument("--to", dest="t_to", required=True)
    tp = sub.add_parser("truth", help="compare the sensor count with the factory's real count per day")
    tp.add_argument("--csv", required=True)
    tp.add_argument("--machine", required=True)
    tp.add_argument("--process", required=True)
    tp.add_argument("--from-day", dest="from_day", required=True, help="local day, e.g. 2026-12-18")
    tp.add_argument("--to-day", dest="to_day", required=True)
    tp.add_argument("--tz-offset", type=float, default=2.0, help="local time = UTC + this (Cairo in winter: 2)")
    tp.add_argument("--no-scope", action="store_true")
    tp.add_argument("--thr-scale", dest="thr_scale", type=float, default=None, help="multiply the match threshold (default: saved calibration)")
    tp.add_argument("--ops-per-piece", dest="ops_per_piece", type=float, default=None,
                    help="how many times the signature occurs per piece (default: saved calibration)")
    tp.add_argument("--skip-first-hour", dest="skip_first_hour", action="store_true",
                    help="leave out the first covered hour after each sensor gap (scan lag)")
    tp.add_argument("--min-hours", dest="min_hours", type=int, default=3,
                    help="min covered hours for a day to count in the accuracy")
    tp.add_argument("--min-truth", dest="min_truth", type=int, default=400,
                    help="min real pieces in the covered hours for a day to count (scans come in batches of ~40 pieces, "
                         "so smaller samples cannot show 90%% accuracy)")
    op = sub.add_parser("orders", help="signatures per piece for each order (hour by hour)")
    op.add_argument("--csv", required=True)
    op.add_argument("--machine", required=True)
    op.add_argument("--process", required=True)
    op.add_argument("--from-day", dest="from_day", required=True)
    op.add_argument("--to-day", dest="to_day", required=True)
    op.add_argument("--tz-offset", type=float, default=2.0)
    op.add_argument("--no-scope", action="store_true")
    op.add_argument("--hourly", action="store_true")
    op.add_argument("--skip-first-hour", dest="skip_first_hour", action="store_true")
    op.add_argument("--thr-scale", dest="thr_scale", type=float, default=None)
    op.add_argument("--ops-per-piece", dest="ops_per_piece", type=float, default=None)
    up = sub.add_parser("audit", help="quality + sensor availability of all labels, per machine / process")
    up.add_argument("--from", dest="t_from", default=None)
    up.add_argument("--to", dest="t_to", default=None)
    up.add_argument("--csv", default=None, help="the factory CSV, only used to show machine / process names")
    up.add_argument("--top", type=int, default=40)
    bp = sub.add_parser("batch", help="enroll + measure accuracy for EVERY machine/process that has labels with sensor data")
    bp.add_argument("--csv", required=True, help="factory production CSV (truth)")
    bp.add_argument("--from", dest="t_from", default=None)
    bp.add_argument("--to", dest="t_to", default=None)
    bp.add_argument("--min-labels", dest="min_labels", type=int, default=5)
    bp.add_argument("--enroll-labels", dest="enroll_labels", type=int, default=6)
    bp.add_argument("--try-sessions", dest="try_sessions", type=int, default=8,
                    help="how many label sessions to try for enrollment (best-looking first)")
    bp.add_argument("--max-days", dest="max_days", type=int, default=12, help="days evaluated per process (evenly sampled)")
    bp.add_argument("--prior-scale", dest="prior_scale", type=float, default=2.0,
                    help="threshold scale used for the few-shot figure (one global value)")
    bp.add_argument("--tz-offset", type=float, default=2.0)
    bp.add_argument("--no-scope", action="store_true")
    bp.add_argument("--skip-first-hour", dest="skip_first_hour", action="store_true")
    bp.add_argument("--min-hours", dest="min_hours", type=int, default=3)
    bp.add_argument("--min-truth", dest="min_truth", type=int, default=400)
    kp = sub.add_parser("calibrate", help="choose threshold scale + signatures per piece from real production (train/test days)")
    kp.add_argument("--csv", required=True)
    kp.add_argument("--machine", required=True)
    kp.add_argument("--process", required=True)
    kp.add_argument("--train-from", dest="train_from", required=True)
    kp.add_argument("--train-to", dest="train_to", required=True)
    kp.add_argument("--test-from", dest="test_from", default=None)
    kp.add_argument("--test-to", dest="test_to", default=None)
    kp.add_argument("--tz-offset", type=float, default=2.0)
    kp.add_argument("--no-scope", action="store_true")
    kp.add_argument("--skip-first-hour", dest="skip_first_hour", action="store_true")
    kp.add_argument("--min-hours", dest="min_hours", type=int, default=3)
    kp.add_argument("--min-truth", dest="min_truth", type=int, default=400)
    kp.add_argument("--ops", type=float, default=None, help="fix the signatures per piece instead of learning it")
    kp.add_argument("--save", action="store_true", help="store the chosen settings in the template")
    cp = sub.add_parser("coverage", help="per day: sensor packets available for a machine / process")
    cp.add_argument("--machine", required=True)
    cp.add_argument("--process", required=True)
    cp.add_argument("--from-day", dest="from_day", required=True)
    cp.add_argument("--to-day", dest="to_day", required=True)
    cp.add_argument("--tz-offset", type=float, default=2.0)
    ap = sub.add_parser("append", help="add another variant (speed/operator) of the same process to the template")
    ap.add_argument("--machine", required=True)
    ap.add_argument("--process", required=True)
    ap.add_argument("--from", dest="t_from", required=True)
    ap.add_argument("--to", dest="t_to", required=True)
    lp = sub.add_parser("labels", help="list machine/process/day combinations with the most labels")
    lp.add_argument("--from", dest="t_from", default=None)
    lp.add_argument("--to", dest="t_to", default=None)
    lp.add_argument("--top", type=int, default=15)
    for name in ("enroll", "count"):
        sp = sub.add_parser(name)
        sp.add_argument("--machine", required=True)
        sp.add_argument("--process", required=True)
        sp.add_argument("--from", dest="t_from", required=True)
        sp.add_argument("--to", dest="t_to", required=True)
        if name == "enroll":
            sp.add_argument("--min-cycle-s", type=float, default=0.0, help="shortest realistic cycle (ask the factory)")
            sp.add_argument("--idle-thr", type=float, default=None)
            sp.add_argument("--min-gap-s", type=float, default=None, help="idle pause that separates two pieces (default: learned)")
            sp.add_argument("--force", action="store_true")
        else:
            sp.add_argument("--no-scope", action="store_true", help="do not filter packets by assigned process")
            sp.add_argument("--thr-scale", dest="thr_scale", type=float, default=None, help="multiply the match threshold (default: saved calibration)")
            sp.add_argument("--ops-per-piece", dest="ops_per_piece", type=float, default=None, help="signatures per piece (default: saved calibration)")
    a = p.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    {"enroll": cmd_enroll, "count": cmd_count, "labels": cmd_labels, "zoom": cmd_zoom, "append": cmd_append, "truth": cmd_truth, "coverage": cmd_coverage, "calibrate": cmd_calibrate, "orders": cmd_orders, "audit": cmd_audit, "batch": cmd_batch}[a.cmd](a)
 
 
if __name__ == "__main__":
    main()
 
