#!/usr/bin/env python3
"""
total.py - count pieces for ALL machines between two dates, without naming a machine or a process.

    python total.py --from 2026-12-20 --to 2026-12-22 [--csv truth.csv]

The machines and processes are read from the sensor packets. Each (machine, process) gets its fingerprint from its
own old labels. Needs template_counter_v3.py, fingerprint1.py (or fingerprint.py) and fp_models/all.pt.
Read-only: nothing is written to the database or to templates/.
"""
import argparse
import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch

import template_counter_v3 as tc

try:
    import fingerprint1 as fp
except ImportError:
    import fingerprint as fp

# The three pairs that were compared with factory production: enrollment window and runs per piece used there.
MEASURED = {
    ("5daedb50bf919601ef5bd050", "5d77fe092d1ac408db969890"): ("2026-12-09T08:49:55", "2026-12-09T08:55:30", 2.0),
    ("5e3ead42afe2e45b4b035746", "5d77fe092d1ac408db96988e"): ("2026-12-12T00:00:00", "2026-12-15T00:00:00", 2.0),
    ("5db0266eb1de141254cc9d8d", "5d77fe092d1ac408db969862"): ("2026-12-21T11:47:30", "2026-12-21T11:48:50", 1.0),
}


def flatten(v):
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from flatten(x)
    elif v is not None:
        yield str(v)


def discover(db, t0, t1):
    """{machine id: set of process ids} that have sensor packets in [t0, t1)."""
    col = db[os.environ.get("PACKETS_COLLECTION", "device_current_readings")]
    found, cur = {}, t0
    while cur < t1:                                   # one day at a time: short queries survive a slow link
        nxt = min(cur + timedelta(days=1), t1)
        for d in col.aggregate([
                {"$match": {"timestamp": {"$gte": cur, "$lt": nxt}}},
                {"$group": {"_id": {"m": "$metadata.machineId", "p": "$context.assignments.standardProcessIds"}}}]):
            m = d["_id"].get("m")
            if m is not None:
                found.setdefault(str(m), set()).update(flatten(d["_id"].get("p")))
        print(f"  looked for machines on {cur:%Y-%m-%d}", flush=True)
        cur = nxt
    return found


def usable(labels):
    return [(s, e) for s, e in labels if 1.5 <= (e - s).total_seconds() <= 120]


def windows(m, p, labels):
    """Label groups to try for the fingerprint: the measured window first, then labelling sessions, newest first."""
    if (m, p) in MEASURED:
        a, b = (tc.parse_dt(x) for x in MEASURED[(m, p)][:2])
        yield [(s, e) for s, e in labels if a <= s < b][:6]
    sessions, cur = [], []
    for s, e in labels:
        if cur and (s - cur[-1][1]).total_seconds() > 120:
            sessions.append(cur)
            cur = []
        cur.append((s, e))
    if cur:
        sessions.append(cur)
    good = [x for x in sessions if len(x) >= 5]
    for x in sorted(good, key=lambda x: x[0][0], reverse=True)[:6]:
        yield x[:6]


def enroll_pair(db, labels_db, model, m, p):
    """(template, fingerprint, runs per piece, note) or (None, None, None, reason)."""
    labels = usable(tc.load_labels(labels_db, m, p, datetime(2025, 1, 1), datetime(2030, 1, 1)))
    if len(labels) < 5:
        return None, None, None, f"only {len(labels)} usable labels"
    saved = None
    path = f"templates/{m}_{p}.json"
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
    for group in windows(m, p, labels):
        if len(group) < 3:
            continue
        try:
            series = tc.load_series(db, m, group[0][0] - timedelta(seconds=3),
                                    max(e for _, e in group) + timedelta(seconds=3), None)
            tpl = saved or tc.enroll(series, group, tc.Cfg())[0]
            runs = fp.runs_inside(series, group, tpl) if tpl else []
        except (SystemExit, ValueError):
            continue
        if len(runs) < 3:
            continue
        ref = fp.embed(model, np.array([v for v, _ in runs]), np.array([d for _, d in runs]))
        if (m, p) in MEASURED:
            return tpl, ref, MEASURED[(m, p)][2], "compared with factory before"
        ops = (tpl.get("calibration") or {}).get("ops_per_piece")
        return tpl, ref, float(ops or 1.0), "estimate" + ("" if ops else ", 1 run per piece assumed")
    return None, None, None, "no label group gave a fingerprint (sensor off while labelling, or bad threshold)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="d_from", required=True, help="first local day, YYYY-MM-DD")
    ap.add_argument("--to", dest="d_to", required=True, help="last local day, YYYY-MM-DD (included)")
    ap.add_argument("--csv", help="factory production (truth.csv), to compare")
    ap.add_argument("--tz-offset", type=float, default=2.0)
    a = ap.parse_args()

    path = f"{fp.MODELS}/all.pt"
    if not os.path.exists(path):
        raise SystemExit("no model: fp_models/all.pt not found")
    model = fp.Encoder()
    model.load_state_dict(torch.load(path, weights_only=True))

    truth = tc.load_truth(a.csv) if a.csv else None
    names = {}
    if a.csv:
        raw = pd.read_csv(a.csv, dtype=str, encoding="utf-8-sig")
        for r in raw.itertuples():
            names[r.machineId] = getattr(r, "machine", None)
            names[r.standardProcessId] = getattr(r, "process", None)
    name = lambda i: names[i] if isinstance(names.get(i), str) else ".." + i[-6:]

    tz = timedelta(hours=a.tz_offset)
    days = pd.date_range(a.d_from, a.d_to, freq="D")
    db, labels_db = tc.get_db(), tc.get_labels_db()
    found = discover(db, days[0].to_pydatetime() - tz, days[-1].to_pydatetime() + timedelta(days=1) - tz)
    if not found:
        raise SystemExit("no sensor data for any machine in these dates")
    work_hours = tc.WORK_END - tc.WORK_START

    rows = []
    for m, procs in sorted(found.items()):
        if not procs:
            rows.append(dict(machine=name(m), process="-", note="not counted: no process assigned in the sensor data"))
            continue
        pairs = []
        for p in sorted(procs):
            print(f"enrolling {name(m)} / {name(p)} ...", flush=True)
            pairs.append((p, enroll_pair(db, labels_db, model, m, p)))
        pairs.sort(key=lambda x: (x[1][0] is None, (m, x[0]) not in MEASURED))
        taken = pd.DatetimeIndex([])        # seconds already counted for another process of this machine
        for p, (tpl, ref, ops, note) in pairs:
            row = dict(machine=name(m), process=name(p))
            if tpl is None:
                rows.append(dict(row, note="not counted: " + note))
                continue
            total, shared, hours, daily = 0.0, 0, 0, []
            cov_model, cov_real = 0.0, 0
            for d in days:
                start = d.to_pydatetime() - tz
                try:
                    series = tc.load_series(db, m, start, start + timedelta(days=1), p)
                except SystemExit:
                    continue
                loc = series.index + tz
                cnt = series.notna().groupby([loc.date, loc.hour]).sum()
                covered = {h for (dt_, h), c in cnt.items() if dt_ == d.date() and c >= tc.MIN_COVERAGE * 360}
                hours += len([h for h in covered if tc.WORK_START <= h < tc.WORK_END])
                dup = series.index.isin(taken) & series.notna().to_numpy()
                shared += int(dup.sum())
                series = series.mask(dup)
                taken = taken.union(series.dropna().index)
                if series.notna().sum() == 0:
                    continue
                _, df = tc.count(series, dict(tpl, thr=1e9))
                if len(df) == 0:
                    n = np.zeros(0)
                    in_cov = np.zeros(0, dtype=bool)
                else:
                    df = fp.emb_frame(model, series, df, ref)
                    n = tc.run_pieces(df, fp.threshold_from(ref) * 2.0) / ops
                    ls = df.start + tz
                    in_cov = np.array([x.date() == d.date() and x.hour in covered for x in ls], dtype=bool)
                total += float(n.sum())
                if truth is not None and covered:
                    real = int(truth[(truth.machineId == m) & (truth.standardProcessId == p)
                                     & (truth.day == d.strftime("%Y-%m-%d")) & (truth.hour.isin(covered))].pieces.sum())
                    got = float(n[in_cov].sum())
                    cov_model, cov_real = cov_model + got, cov_real + real
                    if len(covered) >= 3 and real >= 400:
                        daily.append(max(0.0, 100 - 100 * abs(got - real) / real))
            row.update(pieces=round(total), runs_per_piece=ops,
                       sensor_pct=round(100.0 * hours / (work_hours * len(days))), note=note)
            if truth is not None:
                row.update(model_in_sensor_hours=round(cov_model), factory_in_sensor_hours=cov_real,
                           accuracy=f"{np.mean(daily):.1f}% ({len(daily)}d)" if daily else "-")
            if shared:
                row["note"] += "; shares its time with another process on this machine"
            rows.append(row)

    res = pd.DataFrame(rows)
    for c in ("pieces", "runs_per_piece", "sensor_pct"):
        if c not in res:
            res[c] = np.nan
    cols = ["machine", "process", "pieces", "sensor_pct", "runs_per_piece"]
    if truth is not None and "accuracy" in res:
        cols += ["model_in_sensor_hours", "factory_in_sensor_hours", "accuracy"]
    cols.append("note")
    shown = res[cols].copy()
    for c in ("pieces", "sensor_pct", "model_in_sensor_hours", "factory_in_sensor_hours"):
        if c in shown:
            shown[c] = shown[c].astype("Int64")
    print(f"\n===== {a.d_from} to {a.d_to} =====")
    print(shown.to_string(index=False, na_rep="-"))
    sure = res[res.note.str.startswith("compared")].pieces.sum()
    print(f"\nTOTAL pieces counted: {res.pieces.sum():.0f}   (of which in the pairs compared with factory: {sure:.0f})")
    print(f"not counted: {int(res.pieces.isna().sum())} machine/process pairs; hours without sensor data are NOT in the total")
    out = f"total_{a.d_from}_{a.d_to}.csv"
    shown.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
