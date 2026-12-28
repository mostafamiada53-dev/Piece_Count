#!/usr/bin/env python3
"""
fingerprint.py - one general model trained on every label that has sensor data; a new process is then
recognised from 5-6 labelled pieces ("fingerprint"), without retraining.

Needs template_counter_v3.py in the same folder (database access, segmentation, evaluation).
    pip install torch

    python fingerprint.py extract                                   # collect training runs from all labels
    python fingerprint.py train                                     # final model on everything
    python fingerprint.py eval --csv truth.csv                      # honest test on processes hidden from training
    python fingerprint.py check ...                                  # model vs DTW with a tuned template
    python fingerprint.py count --machine <id> --process <id> --enroll-from .. --enroll-to .. --from .. --to ..

The model learns "which active runs of the current look like the same operation". It does NOT know how many
runs make one piece: that is 1 by default, or fitted on factory production, or told by the factory.
Nothing is written to the database, and templates/*.json of template_counter are not touched.
"""
import argparse
import glob
import os
import sys
import zlib
from datetime import timedelta

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample
from torch import nn

import template_counter_v3 as tc

L = 128
DATA, MODELS = "fp_data", "fp_models"
FOLDS = 4
THR_FLOOR = 0.15


# ------------------------------------------------------------------ features and model
def raw_shape(seg):
    s = pd.Series(np.asarray(seg, float)).interpolate().bfill().ffill().values
    return resample(tc.smooth(s, 2), L).astype(np.float32)


def features(raw, dur):
    """raw: (n, L) current values; dur: (n,) seconds -> two channels (shape, level) and log duration."""
    raw = np.asarray(raw, np.float32)
    z = (raw - raw.mean(1, keepdims=True)) / (raw.std(1, keepdims=True) + 1e-6)
    x = np.stack([z, raw / 8.0], axis=1)
    return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(np.log(np.maximum(dur, 0.1)).astype(np.float32))[:, None]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GroupNorm(8, o), nn.ReLU(), nn.MaxPool1d(2))

        self.body = nn.Sequential(block(2, 32, 7), block(32, 64, 5), block(64, 96, 5), block(96, 96, 3))
        self.head = nn.Sequential(nn.Linear(96 * 8 + 1, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, x, d):
        h = self.body(x).flatten(1)
        return nn.functional.normalize(self.head(torch.cat([h, d], 1)), dim=1)


def embed(model, raw, dur):
    if len(dur) == 0:
        return np.zeros((0, 64), np.float32)
    model.eval()
    x, d = features(raw, np.asarray(dur))
    with torch.no_grad():
        return np.concatenate([model(x[i:i + 512], d[i:i + 512]).numpy() for i in range(0, len(x), 512)])


def distances(emb, ref, k=2):
    """Cosine distance of each row of emb to its k nearest enrolled embeddings."""
    if len(emb) == 0:
        return np.zeros(0)
    D = 1.0 - emb @ ref.T
    return np.sort(D, axis=1)[:, :min(k, ref.shape[0])].mean(1)


def threshold_from(ref):
    loo = [float(distances(ref[i:i + 1], np.delete(ref, i, 0))[0]) for i in range(len(ref))]
    return max(2.0 * float(np.percentile(loo, 90)), THR_FLOOR)


def augment(raw, dur, rng):
    n = len(dur)
    out = np.empty_like(raw)
    grid = np.arange(L)
    for i in range(n):
        a, b = rng.uniform(-0.08, 0.08, 2) * L          # ragged start/end and speed change
        out[i] = np.interp(np.linspace(a, L - 1 + b, L), grid, raw[i])
    out *= rng.uniform(0.9, 1.1, (n, 1)).astype(np.float32)
    out += rng.normal(0, 0.03, out.shape).astype(np.float32)
    return out, dur * rng.uniform(0.85, 1.15, n)


def train_model(groups, steps, seed=0, log=True):
    """Supervised contrastive training; one class per (machine, process)."""
    keys = [k for k, g in groups.items() if len(g["dur"]) >= 8]
    if len(keys) < 2:
        raise SystemExit("need at least 2 machine/process groups with 8+ runs to train")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Encoder()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    per = 12
    for step in range(steps):
        model.train()
        chosen = rng.choice(len(keys), min(16, len(keys)), replace=False)
        raws, durs, ys = [], [], []
        for c in chosen:
            g = groups[keys[c]]
            idx = rng.choice(len(g["dur"]), per, replace=len(g["dur"]) < per)
            raws.append(g["raw"][idx])
            durs.append(g["dur"][idx])
            ys += [c] * per
        raw, dur = augment(np.concatenate(raws), np.concatenate(durs), rng)
        x, d = features(raw, dur)
        y = torch.tensor(ys)
        z = model(x, d)
        sim = z @ z.T / 0.1
        eye = torch.eye(len(y), dtype=torch.bool)
        sim = sim.masked_fill(eye, -1e9)
        logp = sim - torch.logsumexp(sim, 1, keepdim=True)
        pos = (y[:, None] == y[None, :]) & ~eye
        loss = -((logp * pos).sum(1) / pos.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (step % 100 == 0 or step == steps - 1):
            print(f"  step {step:5d}/{steps}  loss {loss.item():.3f}", file=sys.stderr, flush=True)
    return model


# ------------------------------------------------------------------ extract
def runs_inside(series, labels, tpl):
    """Active runs that lie inside a label: (current values, seconds)."""
    cfg = tc.Cfg(**tpl["cfg"])
    x = series.values
    segs = tc.active_segments(x, tpl["idle_thr"], cfg)
    lo, hi = tpl["dur_min"] * cfg.dur_lo, tpl["dur_max"] * cfg.dur_hi
    out = []
    for (s, e), (ts, te) in zip(segs, tc._seg_times(series, segs)):
        dur = (e - s) / tc.FS
        if not lo <= dur <= hi or np.isnan(x[s:e]).mean() > cfg.max_nan_frac:
            continue
        if any((min(te, b) - max(ts, a)).total_seconds() >= 0.6 * dur for a, b in labels):
            out.append((raw_shape(x[s:e]), dur))
    return out


def cmd_extract(a):
    lab = tc._label_table(a)
    good = lab[lab.has_sensor & (lab.dur >= 1.5) & (lab.dur <= 120)].sort_values("start")
    db = tc.get_db()
    os.makedirs(DATA, exist_ok=True)
    groups = sorted(good.groupby(["machine", "process"]), key=lambda kv: -len(kv[1]))
    for gi, ((m, p), g) in enumerate(groups, 1):
        path = f"{DATA}/{m}_{p}.npz"
        if os.path.exists(path):
            continue
        gs = g.reset_index(drop=True)
        sess = (gs.start - gs.end.shift(1)).dt.total_seconds().fillna(1e9).gt(120).cumsum()
        sessions = [x for _, x in gs.groupby(sess) if len(x) >= 3]
        if len(sessions) > a.max_sessions:
            sessions = [sessions[int(i)] for i in np.linspace(0, len(sessions) - 1, a.max_sessions)]
        raws, durs, used = [], [], 0
        for s in sessions:
            labels = list(zip(s.start.dt.to_pydatetime(), s.end.dt.to_pydatetime()))
            try:
                series = tc.load_series(db, m, labels[0][0] - timedelta(seconds=3),
                                        max(e for _, e in labels) + timedelta(seconds=3), None)
            except SystemExit:
                continue
            tpl = tc.enroll(series, labels[:6], tc.Cfg())[0]     # only to find the threshold of this session
            if tpl is None:
                continue
            r = runs_inside(series, labels, tpl)
            if r:
                used += 1
                raws += [v for v, _ in r]
                durs += [d for _, d in r]
        np.savez_compressed(path, raw=np.array(raws, np.float32).reshape(-1, L), dur=np.array(durs, np.float32),
                            labels=len(g), sessions=used, sessions_total=len(sessions))
        print(f"[{gi}/{len(groups)}] ..{m[-6:]} / ..{p[-6:]}: {len(g)} labels, {used}/{len(sessions)} sessions usable, "
              f"{len(durs)} runs", flush=True)
    summary()


def load_groups():
    groups = {}
    for path in sorted(glob.glob(f"{DATA}/*.npz")):
        m, p = os.path.basename(path)[:-4].split("_")
        z = np.load(path)
        groups[(m, p)] = dict(raw=z["raw"], dur=z["dur"], labels=int(z["labels"]))
    if not groups:
        raise SystemExit("no data: run  extract  first")
    return groups


def summary():
    g = load_groups()
    total = sum(v["labels"] for v in g.values())
    used = sum(v["labels"] for v in g.values() if len(v["dur"]) >= 8)
    print(f"\n{len(g)} groups, {sum(len(v['dur']) for v in g.values())} runs. "
          f"Groups with 8+ runs (used for training) hold {used} of {total} labels.")


def cmd_train(a):
    groups = load_groups()
    os.makedirs(MODELS, exist_ok=True)
    model = train_model(groups, a.steps)
    torch.save(model.state_dict(), f"{MODELS}/all.pt")
    print(f"saved {MODELS}/all.pt (trained on every group; use  eval  for an honest accuracy)")


# ------------------------------------------------------------------ evaluation on hidden processes
def fold_of(process):
    return zlib.crc32(process.encode()) % FOLDS


def fold_model(groups, fold, steps):
    """A model that never saw any process of this fold, on any machine."""
    path = f"{MODELS}/without_fold{fold}.pt"
    model = Encoder()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, weights_only=True))
        return model
    print(f"training the model that hides fold {fold} ...", file=sys.stderr, flush=True)
    model = train_model({k: v for k, v in groups.items() if fold_of(k[1]) != fold}, steps, seed=fold)
    os.makedirs(MODELS, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def auc(own, other):
    """Probability that a run of the same process is closer to the fingerprint than a run of another one."""
    if not len(own) or not len(other):
        return None
    both = np.concatenate([own, other])
    rank = pd.Series(both).rank().values[:len(own)]
    return float(1 - (rank.sum() - len(own) * (len(own) + 1) / 2) / (len(own) * len(other)))


def cmd_retrieval(groups, steps):
    """For every group: fingerprint from 6 runs, then can it tell its own runs from other processes' runs?"""
    rng = np.random.default_rng(0)
    rows = []
    for (m, p), g in groups.items():
        others = [k for k in groups if k[1] != p and len(groups[k]["dur"])]
        if len(g["dur"]) < 16 or not others:
            continue
        model = fold_model(groups, fold_of(p), steps)
        o_raw = np.concatenate([groups[k]["raw"][:100] for k in others])
        o_dur = np.concatenate([groups[k]["dur"][:100] for k in others])
        scores, base = [], []
        for _ in range(5):          # five different fingerprints, averaged
            start = int(rng.integers(0, len(g["dur"]) - 6))
            en = np.arange(start, start + 6)
            rest = np.setdiff1d(np.arange(len(g["dur"])), en)
            rest = rng.choice(rest, min(100, len(rest)), replace=False)
            oth = rng.choice(len(o_dur), min(200, len(o_dur)), replace=False)
            ref = embed(model, g["raw"][en], g["dur"][en])
            scores.append(auc(distances(embed(model, g["raw"][rest], g["dur"][rest]), ref),
                              distances(embed(model, o_raw[oth], o_dur[oth]), ref)))
            # baseline without training: plain correlation of the shapes
            z = lambda r: (lambda q: q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-6))(r - r.mean(1, keepdims=True))
            base.append(auc(distances(z(g["raw"][rest]), z(g["raw"][en])), distances(z(o_raw[oth]), z(g["raw"][en]))))
        rows.append(dict(machine=m[-6:], process=p[-6:], runs=len(g["dur"]),
                         fingerprint_auc=round(float(np.mean(scores)), 3), plain_shape_auc=round(float(np.mean(base)), 3)))
    return pd.DataFrame(rows)


def emb_frame(model, series, df, ref):
    """The same runs as the template counter found, scored by the fingerprint instead of DTW."""
    df = df.copy()
    pick = df.status.isin(["match", "no_match"]) & df.score.notna()
    if pick.any():
        raws, durs = [], []
        for r in df[pick].itertuples():
            seg = series[r.start:r.end].values
            raws.append(raw_shape(seg))
            durs.append(r.dur)
        df.loc[pick, "score"] = distances(embed(model, np.array(raws), np.array(durs)), ref)
        df.loc[pick, "status"] = "match"
    return df


def measure(days, thr0):
    """(few-shot accuracy, calibrated accuracy on later days, signatures per piece) - same rules as batch."""
    few = float(np.mean([tc.day_accuracy(dd, thr0 * 2.0 if thr0 > 0 else thr0, 1.0) for dd in days]))
    if len(days) < 4:
        return round(few, 1), None, None
    half = len(days) // 2
    sc, k = tc.fit_settings(days[:half], thr0)
    return round(few, 1), round(float(np.mean([tc.day_accuracy(dd, thr0 * sc, k) for dd in days[half:]])), 1), k


def cmd_eval(a):
    groups = load_groups()
    print("\n===== 1) fingerprint quality on processes hidden from training (no production data needed) =====")
    r = cmd_retrieval(groups, a.steps)
    if len(r):
        print(r.to_string(index=False))
        print(f"mean: fingerprint {r.fingerprint_auc.mean():.3f} | without training {r.plain_shape_auc.mean():.3f} "
              "(1.0 = perfect, 0.5 = guessing; this is NOT counting accuracy)")
        r.to_csv("fingerprint_retrieval.csv", index=False)

    print("\n===== 2) counting accuracy against factory production =====")
    truth = tc.load_truth(a.csv)
    names_m, names_p = tc._names_from_csv(a.csv)
    db = tc.get_db()
    tz = timedelta(hours=a.tz_offset)
    rows = []
    for (m, p), g in groups.items():
        tr = truth[(truth.machineId == m) & (truth.standardProcessId == p)]
        if tr.empty or len(g["dur"]) < 6:
            continue
        name = f"{names_m.get(m, m[-6:])}/{names_p.get(p, p[-6:])}"
        print(f"evaluating {name} ...", file=sys.stderr, flush=True)
        tpl, ref, model = None, None, None
        batch = pd.read_csv(a.batch, dtype={"machine_id": str, "process_id": str}, encoding="utf-8-sig")
        hit = batch[(batch.machine_id == m) & (batch.process_id == p) & batch.session_from.notna()]
        if hit.empty:
            rows.append(dict(group=name, note="no enrollment session in batch_results.csv"))
            continue
        t0 = pd.Timestamp(hit.session_from.iloc[0]).to_pydatetime()
        t1 = pd.Timestamp(hit.session_to.iloc[0]).to_pydatetime() + timedelta(seconds=2)
        labels = tc.load_labels(tc.get_labels_db(), m, p, t0 - timedelta(seconds=2), t1)[:6]
        if labels:
            series = tc.load_series(db, m, labels[0][0] - timedelta(seconds=3),
                                    max(e for _, e in labels) + timedelta(seconds=3), None)
            tpl = tc.enroll(series, labels, tc.Cfg())[0]
        if tpl is not None:
            runs = runs_inside(series, labels, tpl)
            if len(runs) >= 3:
                model = fold_model(groups, fold_of(p), a.steps)
                ref = embed(model, np.array([v for v, _ in runs]), np.array([d for _, d in runs]))
        if ref is None:
            rows.append(dict(group=name, note="enrollment failed"))
            continue
        all_days = sorted(tr.day.unique())
        if len(all_days) > a.max_days:
            all_days = [all_days[int(i)] for i in np.linspace(0, len(all_days) - 1, a.max_days)]
        ns = argparse.Namespace(machine=m, process=p, no_scope=False, skip_first_hour=False)
        dtw_days, fp_days = [], []
        for ds in all_days:
            dd = tc.day_data(db, ns, pd.Timestamp(ds), tz, tpl)
            if dd["df"] is None or not dd["covered"]:
                continue
            dd["truth_cov"] = int(tr[(tr.day == ds) & (tr.hour.isin(dd["covered"]))].pieces.sum())
            if len(dd["covered"]) < a.min_hours or dd["truth_cov"] < a.min_truth:
                continue
            start = pd.Timestamp(ds).to_pydatetime() - tz
            series = tc.load_series(db, m, start, start + timedelta(days=1), p)
            dtw_days.append(dd)
            fp_days.append(dict(dd, df=emb_frame(model, series, dd["df"], ref)))
        if not dtw_days:
            rows.append(dict(group=name, days=0, note="no day with enough sensor data and production"))
            continue
        f1, c1, k1 = measure(fp_days, threshold_from(ref))
        f2, c2, k2 = measure(dtw_days, tpl["thr"])
        rows.append(dict(group=name, days=len(dtw_days), fp_5labels=f1, fp_calibrated=c1, fp_runs_per_piece=k1,
                         dtw_5labels=f2, dtw_calibrated=c2, dtw_runs_per_piece=k2))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False) if len(res) else "no group has production rows")
    res.to_csv("fingerprint_accuracy.csv", index=False)
    print("\nsaved: fingerprint_accuracy.csv, fingerprint_retrieval.csv")


# ------------------------------------------------------------------ check with a saved (tuned) template
def cmd_check(a):
    """Trained model vs DTW on the SAME tuned segmentation (templates/<machine>_<process>.json), same days,
    same signatures per piece. The model used here never saw this process."""
    import json
    path = f"templates/{a.machine}_{a.process}.json"
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found")
    with open(path) as f:
        tpl = json.load(f)
    cal = tpl.get("calibration") or {}
    dtw_thr = tpl["thr"] * cal.get("thr_scale", 1.0)
    groups = load_groups()
    db = tc.get_db()
    labels = tc.load_labels(tc.get_labels_db(), a.machine, a.process,
                            tc.parse_dt(a.enroll_from), tc.parse_dt(a.enroll_to))
    labels = [(s, e) for s, e in labels if (e - s).total_seconds() >= 1.5][:6]
    if not labels:
        raise SystemExit("no labels in the enrollment window")
    series = tc.load_series(db, a.machine, labels[0][0] - timedelta(seconds=3),
                            max(e for _, e in labels) + timedelta(seconds=3), None)
    runs = runs_inside(series, labels, tpl)
    if len(runs) < 3:
        raise SystemExit(f"only {len(runs)} runs inside the enrollment labels; choose another window")
    model = fold_model(groups, fold_of(a.process), a.steps)
    ref = embed(model, np.array([v for v, _ in runs]), np.array([d for _, d in runs]))
    fp_thr = threshold_from(ref) * 2.0      # fixed before looking at any production number
    print(f"fingerprint from {len(labels)} labels ({len(runs)} runs) | signatures per piece = {a.ops:g}")

    truth = tc.load_truth(a.csv)
    tr = truth[(truth.machineId == a.machine) & (truth.standardProcessId == a.process)]
    tz = timedelta(hours=a.tz_offset)
    ns = argparse.Namespace(machine=a.machine, process=a.process, no_scope=False, skip_first_hour=False)
    rows = []
    for d in pd.date_range(a.from_day, a.to_day, freq="D"):
        ds = d.strftime("%Y-%m-%d")
        dd = tc.day_data(db, ns, d, tz, tpl)
        if dd["df"] is None or not dd["covered"]:
            continue
        real = int(tr[(tr.day == ds) & (tr.hour.isin(dd["covered"]))].pieces.sum())
        if real == 0:
            continue
        start = d.to_pydatetime() - tz
        day = tc.load_series(db, a.machine, start, start + timedelta(days=1), a.process)
        fp_df = emb_frame(model, day, dd["df"], ref)
        n_fp = float(tc.run_pieces(fp_df, fp_thr)[dd["in_cov"]].sum()) / a.ops
        n_dtw = float(tc.run_pieces(dd["df"], dtw_thr)[dd["in_cov"]].sum()) / a.ops
        acc = lambda n: round(max(0.0, 100 - 100 * abs(n - real) / real), 1)
        rows.append(dict(day=ds, hrs=len(dd["covered"]), real=real, model=round(n_fp), model_acc=acc(n_fp),
                         dtw=round(n_dtw), dtw_acc=acc(n_dtw),
                         judged=len(dd["covered"]) >= a.min_hours and real >= a.min_truth))
    if not rows:
        raise SystemExit("no day with both sensor data and production")
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    j = res[res.judged]
    if len(j):
        print(f"\njudged days: {len(j)} | trained model {j.model_acc.mean():.1f}% | DTW {j.dtw_acc.mean():.1f}%")
    else:
        print("\nno day has enough data to judge")


# ------------------------------------------------------------------ use it on a new process
def cmd_count(a):
    path = f"{MODELS}/all.pt"
    if not os.path.exists(path):
        raise SystemExit("no model: run  train  first")
    model = Encoder()
    model.load_state_dict(torch.load(path, weights_only=True))
    db = tc.get_db()
    labels = tc.load_labels(tc.get_labels_db(), a.machine, a.process, tc.parse_dt(a.enroll_from), tc.parse_dt(a.enroll_to))[:6]
    if len(labels) < 3:
        raise SystemExit(f"found {len(labels)} labels in the enrollment window; 5-6 are needed")
    series = tc.load_series(db, a.machine, labels[0][0] - timedelta(seconds=3),
                            max(e for _, e in labels) + timedelta(seconds=3), None)
    tpl = tc.enroll(series, labels, tc.Cfg())[0]
    runs = runs_inside(series, labels, tpl) if tpl else []
    if len(runs) < 3:
        raise SystemExit("could not take a fingerprint from these labels: record 5-6 pieces again")
    ref = embed(model, np.array([v for v, _ in runs]), np.array([d for _, d in runs]))
    day = tc.load_series(db, a.machine, tc.parse_dt(a.t_from), tc.parse_dt(a.t_to), a.process)
    _, df = tc.count(day, dict(tpl, thr=1e9))
    df = emb_frame(model, day, df, ref)
    n = float(tc.run_pieces(df, threshold_from(ref) * 2.0).sum())
    print(f"signatures: {n:.0f} | pieces (at {a.ops:g} per piece): {n / a.ops:.0f}")
    present = day.notna().mean()
    print(f"sensor data present for {100 * present:.0f}% of the window" + ("  <-- SENSOR FLAG" if present < 0.85 else ""))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--from", dest="t_from", default=None)
    e.add_argument("--to", dest="t_to", default=None)
    e.add_argument("--max-sessions", type=int, default=30)
    t = sub.add_parser("train")
    t.add_argument("--steps", type=int, default=1500)
    v = sub.add_parser("eval")
    v.add_argument("--csv", required=True)
    v.add_argument("--batch", default="templates/batch_results.csv")
    v.add_argument("--steps", type=int, default=1500)
    v.add_argument("--max-days", type=int, default=30)
    v.add_argument("--min-hours", type=int, default=3)
    v.add_argument("--min-truth", type=int, default=400)
    v.add_argument("--tz-offset", type=float, default=2.0)
    k = sub.add_parser("check")
    for name in ("csv", "machine", "process", "enroll-from", "enroll-to", "from-day", "to-day"):
        k.add_argument(f"--{name}", required=True)
    k.add_argument("--ops", type=float, default=1.0)
    k.add_argument("--steps", type=int, default=1500)
    k.add_argument("--min-hours", type=int, default=3)
    k.add_argument("--min-truth", type=int, default=400)
    k.add_argument("--tz-offset", type=float, default=2.0)
    c = sub.add_parser("count")
    for name in ("machine", "process", "enroll-from", "enroll-to"):
        c.add_argument(f"--{name}", required=True)
    c.add_argument("--from", dest="t_from", required=True)
    c.add_argument("--to", dest="t_to", required=True)
    c.add_argument("--ops", type=float, default=1.0, help="signatures per piece (from the factory or calibration)")
    a = p.parse_args()
    {"extract": cmd_extract, "train": cmd_train, "eval": cmd_eval, "check": cmd_check, "count": cmd_count}[a.cmd](a)


if __name__ == "__main__":
    main()
