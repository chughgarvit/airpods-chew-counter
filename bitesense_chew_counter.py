import sys, os, glob, json
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

BAND = (0.1, 2.5)
BUFFER_S = 0.5
EPISODE_GAP_S = 15.0
MIN_EPISODE_PEAKS = 3
MATCH_TOL_S = 0.30
K_GRID = np.round(np.arange(-1.0, 2.01, 0.05), 2)

def load_session(d):
    kb = pd.read_csv(os.path.join(d, "keyboard_annotations.csv"))
    imu = pd.read_csv(os.path.join(d, "airpods_imu.csv")).sort_values("time")
    t0 = kb.loc[kb.label == "start", "unix_time"].iloc[0] / 1e3
    t1 = kb.loc[kb.label == "stop", "unix_time"].iloc[0] / 1e3
    t = imu.time.values / 1e9 - t0
    keep = (t >= 0) & (t <= t1 - t0)

    chew_t = (kb.loc[kb.label.str.match(r"chew_\d+_start"), "unix_time"].values / 1e3 - t0)
    man_f = os.path.join(d, "manual_annotations.csv")
    if len(chew_t):
        gt, src = len(chew_t), "keyboard"
    elif os.path.exists(man_f):
        gt, src = int(pd.read_csv(man_f).chew_count.iloc[0]), "manual"
    else:
        gt, src = None, None
    gyro = imu.loc[keep, ["rotationRateX", "rotationRateY", "rotationRateZ"]].values
    return dict(name=os.path.basename(os.path.normpath(d)), t=t[keep], gyro=gyro,
                gt=gt, gt_src=src, chew_t=chew_t if len(chew_t) else None,
                n_almonds=int(os.path.basename(os.path.normpath(d)).split("_")[1]))

def gyro_energy(t, gyro):
    fs = 1.0 / np.median(np.diff(t))
    b, a = butter(4, BAND, btype="band", fs=fs)
    g = filtfilt(b, a, gyro, axis=0)
    return np.sqrt((g ** 2).sum(axis=1)), fs

def threshold_from_k(E, k):
    med = np.median(E)
    mad = np.median(np.abs(E - med)) * 1.4826
    return med + k * mad

def group_episodes(peak_t):
    if len(peak_t) == 0:
        return []
    eps, cur = [], [0]
    for i in range(1, len(peak_t)):
        if peak_t[i] - peak_t[i - 1] <= EPISODE_GAP_S:
            cur.append(i)
        else:
            eps.append(cur); cur = [i]
    eps.append(cur)
    return eps

def count_chews(sess, k):
    E, fs = gyro_energy(sess["t"], sess["gyro"])
    thr = threshold_from_k(E, k)
    peaks, _ = find_peaks(E, height=thr, distance=max(1, int(round(BUFFER_S * fs))))
    pt = sess["t"][peaks]
    kept = [i for ep in group_episodes(pt) if len(ep) >= MIN_EPISODE_PEAKS for i in ep]
    peaks = peaks[kept]
    return dict(count=len(peaks), peak_t=sess["t"][peaks], E=E, thr=thr, fs=fs,
                episodes=group_episodes(sess["t"][peaks]))

def match_events(det, ref, tol=MATCH_TOL_S):
    used, tp = np.zeros(len(ref), bool), 0
    for x in det:
        d = np.abs(ref - x); d[used] = np.inf
        j = np.argmin(d) if len(d) else None
        if j is not None and d[j] <= tol:
            used[j] = True; tp += 1
    return tp, len(det) - tp, len(ref) - tp

def loso(sessions):
    rows = []
    for i, s in enumerate(sessions):
        train = [x for j, x in enumerate(sessions) if j != i]
        def mape(k):
            return np.mean([abs(count_chews(x, k)["count"] - x["gt"]) / x["gt"] for x in train])
        k_best = min(K_GRID, key=mape)
        r = count_chews(s, k_best)
        row = dict(session=s["name"], almonds=s["n_almonds"], gt_source=s["gt_src"],
                   gt=s["gt"], pred=r["count"], err=r["count"] - s["gt"],
                   ape=abs(r["count"] - s["gt"]) / s["gt"] * 100, k=k_best,
                   duration_s=round(float(s["t"][-1]), 1),
                   chew_rate_hz=round(r["count"] / s["t"][-1], 2))
        if s["chew_t"] is not None:
            tp, fp, fn = match_events(r["peak_t"], s["chew_t"])
            row.update(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))
            row["f1"] = 2 * row["precision"] * row["recall"] / max(row["precision"] + row["recall"], 1e-9)
        rows.append(row)
    return pd.DataFrame(rows)

def plot_session(sess, r, out_png):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 3.2))
    ax.plot(sess["t"], r["E"], lw=0.8, color="#3b6ea5", label="gyro energy (0.1–2.5 Hz)")
    ax.axhline(r["thr"], color="#c44", ls="--", lw=0.8, label="threshold")
    ax.plot(r["peak_t"], np.interp(r["peak_t"], sess["t"], r["E"]), "o", ms=4,
            color="#e08a1e", label=f"detected chews ({r['count']})")
    if sess["chew_t"] is not None:
        for x in sess["chew_t"]:
            ax.axvline(x, color="#999", lw=0.5, alpha=0.6)
        ax.plot([], [], color="#999", lw=0.5, label=f"keyboard chews ({len(sess['chew_t'])})")
    ax.set_title(f"{sess['name']}  —  GT {sess['gt']} ({sess['gt_src']}), predicted {r['count']}")
    ax.set_xlabel("time since start (s)"); ax.set_ylabel("rad/s")
    ax.legend(loc="upper right", fontsize=8, ncol=4, frameon=False)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "0_almonds")
    sessions = [load_session(d) for d in sorted(glob.glob(os.path.join(root, "*", "")))]
    sessions = [s for s in sessions if s["gt"]]

    df = loso(sessions)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    mae = df.err.abs().mean(); mape = df.ape.mean()
    summary = dict(n_sessions=len(df), MAE_chews=round(mae, 2), MAPE_pct=round(mape, 2),
                   total_gt=int(df["gt"].sum()), total_pred=int(df["pred"].sum()),
                   pearson_r=round(float(np.corrcoef(df["gt"], df["pred"])[0, 1]), 3))
    kbd = df.dropna(subset=["f1"]) if "f1" in df else df.iloc[0:0]
    if len(kbd):
        summary.update(event_precision=round(kbd.precision.mean(), 3),
                       event_recall=round(kbd.recall.mean(), 3), event_f1=round(kbd.f1.mean(), 3))
    print("\nSUMMARY", json.dumps(summary, indent=2))

    out = os.path.join(os.path.dirname(os.path.abspath(root)), "bitesense_results")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "chew_counts_loso.csv"), index=False)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    if "--plots" in sys.argv:
        for s, (_, row) in zip(sessions, df.iterrows()):
            plot_session(s, count_chews(s, row.k), os.path.join(out, f"{s['name']}.png"))
    print("results ->", out)

if __name__ == "__main__":
    main()
