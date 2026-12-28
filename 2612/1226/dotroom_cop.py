"""点群室(20 cm/s)の条件別 被験者×試行ごとのCOP結果。5試行は重ねず試行ごとにパネルを分ける。
出力: 条件ごとに (1)COP軌跡(ML-AP) (2)COP APの時刻歴 (3)COP APのFFT の3ファイル。
COP定義/前処理は 2611/1223_cop_movie/cop_movie.py と同じ:
  AP=(Mx-ob*Fy)/Fz, ML=(My+ob*Fx)/Fz (ob=-FpAz0, ML符号は暫定), 5 Hz 4次ゼロ位相LPF, 刺激直前-1〜0 sの平均を原点。
FFT: 刺激区間(0〜duration)のAPを線形トレンド除去→Hann窓→ゼロ詰め, 片側振幅[mm]。"""
import json, re, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.signal import butter, sosfiltfilt, detrend

HERE = Path(__file__).resolve().parent
SAVED = HERE.parents[1] / "research_sync" / "recordings" / "saved"
OUT = HERE / "dotroom"
RATE = 100
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
LABEL = {"mura": "被験者1 (mura)", "kai": "被験者2 (kai)", "otsubo": "被験者3 (otsubo)", "mori": "被験者4 (mori)", "suzuki_ta": "被験者5 (suzuki_ta)"}
S = "pilot_ap_single_sine_20cm_s_{f}hz_15cycles"
W = "pilot_ap_{a}_{b}hz_sweep_20cm_s_5cycles_up"
# 条件: (図名, 表示名, 刺激周波数[Hz] or 帯域(lo,hi), {被験者: (日付, 条件名, 試行番号)})
CONDS = [
    ("sine0.2", "単一正弦 0.2 Hz ×15周期 (75 s)", 0.2, {
        "mura": ("20261220", S.format(f="0.2"), range(1, 6)), "kai": ("20261220", S.format(f="0.2"), range(1, 6)),
        "otsubo": ("20261220", S.format(f="0.2"), range(10, 15))}),
    ("sine0.4", "単一正弦 0.4 Hz ×15周期 (37.5 s)", 0.4, {
        "mura": ("20261220", S.format(f="0.4"), range(6, 11)), "kai": ("20261220", S.format(f="0.4"), range(6, 11)),
        "otsubo": ("20261220", S.format(f="0.4"), range(11, 16))}),
    ("sweep0.2-0.4", "スイープUP 0.2→0.4 Hz ×5周期 (40.8 s)", (0.2, 0.4), {
        "kai": ("20261222", W.format(a="0.2", b="0.4"), range(6, 11)),
        "otsubo": ("20261220", W.format(a="0.2", b="0.4"), range(16, 21))}),
    ("sweep0.1-0.5", "スイープUP 0.1→0.5 Hz ×5周期 (129.9 s)", (0.1, 0.5), {
        "otsubo": ("20261222", W.format(a="0.1", b="0.5"), range(11, 19)),
        "mori": ("20261222", W.format(a="0.1", b="0.5"), range(1, 11)),
        "suzuki_ta": ("20261221", W.format(a="0.1", b="0.5"), range(1, 11))}),
]


def load(subj, date, cond, n):
    folder = SAVED / f"{date}_{subj}_{cond}_{n:03}"
    meta = json.loads((folder / f"{folder.name}_metadata.json").read_text(encoding="utf-8-sig"))
    if meta.get("termination") != "complete": return None
    dur = meta["stimulus"]["duration_s"]
    q = pd.read_csv(folder / f"{folder.name}_quest.csv"); b = pd.read_csv(folder / f"{folder.name}_combalance.csv")
    qt, el = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    sl, off = np.polyfit(qt - qt[0], el, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * sl + off
    ob = -float(meta["device_parameters"]["FpAz0"]); fz = b.sensor_Fz_N.to_numpy()
    raw = [(b.sensor_Mx_Nm - ob * b.sensor_Fy_N).to_numpy() / fz, (b.sensor_My_Nm + ob * b.sensor_Fx_N).to_numpy() / fz]
    tt = np.arange(t[0], t[-1], 1 / RATE); sos = butter(4, 5, fs=RATE, output="sos"); out = []
    for x in raw:
        xs = sosfiltfilt(sos, np.interp(tt, t, x)); out.append(1000 * (xs - xs[(tt >= -1) & (tt < 0)].mean()))
    # COM(AP) 園部・井上2019(台車固定): (Mx - c*Fy)/(mb g), c=-FpAz0+Jb/(mb lb)+Lf+lb。体重は静止Fz推定、身長は参加者情報
    mass = meta["weight_estimate"]["body_mass_kg"]; h = meta["participant"]["height_cm"] / 100
    mb, lb, jb = .978 * mass, .513 * h, .0473 * mass * h ** 2
    cc = ob + jb / (mb * lb) + .039 * h + lb
    com_raw = ((b.sensor_Mx_Nm - cc * b.sensor_Fy_N) / (mb * 9.80665)).to_numpy()
    cs = sosfiltfilt(sos, np.interp(tt, t, com_raw)); com = 1000 * (cs - cs[(tt >= -1) & (tt < 0)].mean())
    post = 0
    m = (tt >= -5) & (tt <= dur)   # 刺激開始前5 s〜刺激終了(刺激後の記録は使わない)
    vel = 100 * np.interp(tt[m], el, q.ap_velocity_m_s.to_numpy(), left=0, right=0)
    cv = np.gradient(out[0], 1 / RATE)  # COP AP速度 [mm/s]
    com_cv = np.gradient(com, 1 / RATE)
    unf = lambda x: (lambda xi: 1000 * (xi - xi[(tt >= -1) & (tt < 0)].mean()))(np.interp(tt, t, x))   # LPFなしの生波形(同じ原点)
    ap_unf, com_unf = unf(raw[0]), unf(com_raw)
    sos2 = butter(4, 2, fs=RATE, output="sos"); sosd = butter(4, 0.05, fs=RATE, output="sos")   # 2 Hz LPF / 0.05 Hz LPF(ドリフト), 記録全体にゼロ位相で適用
    com2 = sosfiltfilt(sos2, com); ap2 = sosfiltfilt(sos2, out[0]); ap_drift = sosfiltfilt(sosd, out[0]); com_drift = sosfiltfilt(sosd, com)
    return dict(t=tt[m], ap=out[0][m], ml=out[1][m], cv=cv[m], com=com[m], com_cv=com_cv[m], com2=com2[m], ap2=ap2[m], ap_unf=ap_unf[m], com_unf=com_unf[m], ap_drift=ap_drift[m], com_drift=com_drift[m], vel=vel, dur=dur, post=post)


def stim_part(d):
    """刺激区間のみ(軌跡・FFT用)"""
    m = (d["t"] >= 0) & (d["t"] <= d["dur"])
    return {**d, **{k: d[k][m] for k in ("t", "ap", "ml", "cv", "com", "com_cv", "com2", "ap2", "ap_unf", "com_unf", "ap_drift", "com_drift", "vel")}}


def save(fig, path, dpi):
    for i in range(8):   # Windowsで保存が一時的に失敗することがあるためリトライ
        try: fig.savefig(path, dpi=dpi); return
        except OSError: time.sleep(1.5)
    fig.savefig(path, dpi=dpi)


def fft_amp(x, nfft=2 ** 15):
    x = detrend(x); w = np.hanning(len(x))
    return np.fft.rfftfreq(nfft, 1 / RATE), 2 * np.abs(np.fft.rfft(x * w, nfft)) / w.sum()


def fft_cx(x):
    """片側複素スペクトル(振幅=2|X|/N, 位相=区間先頭を時刻0とするcos基準)。線形トレンド除去+矩形窓+ゼロ詰めなし
    (刺激周波数が1/記録長の整数倍なら、そのビンの位相が刺激成分の位相をそのまま表す)"""
    x = detrend(x); n = len(x)
    return np.fft.rfftfreq(n, 1 / RATE), 2 * np.fft.rfft(x) / n


def layout(data, per_row=5):
    """行=被験者(試行が多ければ折返し), 列=試行"""
    rows = [(s, tr[i:i + per_row]) for s, tr in data.items() for i in range(0, len(tr), per_row)]
    return rows


def grid(data, title, size, sub, wave=None, seg=None, stack=False):
    """行=被験者, 列=試行。最上段に刺激速度波形(全員共通)。seg=(a,b)で区間の両端に細線"""
    rows = layout({s: list(d.items()) for s, d in data.items()})
    nc = 5; nr = len(rows)
    fig = plt.figure(figsize=(size[0] * nc, size[1] * nr + 1.6))
    gs = fig.add_gridspec(nr + 1, nc, height_ratios=[0.7] + [1] * nr)
    if stack:   # パネルを上下2段(上=振幅, 下=位相)に分割
        axs = np.empty((nr, nc), object); fig.axs2 = np.empty((nr, nc), object)
        for r in range(nr):
            for c in range(nc):
                sg = gs[r + 1, c].subgridspec(2, 1, hspace=.18)
                axs[r, c] = fig.add_subplot(sg[0]); fig.axs2[r, c] = fig.add_subplot(sg[1], sharex=axs[r, c])
    else:
        axs = np.array([[fig.add_subplot(gs[r + 1, c]) for c in range(nc)] for r in range(nr)])
    if wave is not None:
        t, v, dur = wave; ax0 = fig.add_subplot(gs[0, 0])
        ax0.plot(t, v, c="#444", lw=.7); ax0.axhline(0, c="#bbb", lw=.5); ax0.set_xlim(0, dur)
        ax0.set_ylabel("刺激速度\n[cm/s]", fontsize=9); ax0.set_xlabel("時間 [s]", fontsize=8); ax0.tick_params(labelsize=7)
        ax0.set_title("提示した刺激（AP視覚速度）", fontsize=10, loc="left")
        if seg:
            for x in seg: ax0.axvline(x, c="#d44c17", lw=.8)
    fig.suptitle(title, fontsize=14, y=0.995, x=0.01, ha="left")
    for r, (s, trs) in enumerate(rows):
        for c in range(nc):
            axs[r, c].set_visible(c < len(trs))
            if stack: fig.axs2[r, c].set_visible(c < len(trs))
        first = rows[[i for i, x in enumerate(rows) if x[0] == s][0]] is rows[r]
        if first: axs[r, 0].annotate(LABEL[s], xy=(0, 1.3), xycoords="axes fraction", fontsize=12, weight="bold", color="#176a78")
    fig.text(.01, .002, sub, fontsize=9, color="#666", va="bottom")
    return fig, axs, rows


def ttl(n):
    return n if isinstance(n, str) else f"試行{n:03}"


def run(key, name, stim, subjects, full=None, out=None, sig="cop"):
    out = out or OUT
    U = sig.upper()
    if full is None:
        full = {s: {n: d for n in tr if (d := load(s, date, cond, n))} for s, (date, cond, tr) in subjects.items()}
    else:
        subjects = {s: (None, None, list(ds)) for s, ds in full.items()}
    if sig == "com":   # 解析対象の信号をCOM(AP)に差し替え
        full = {s: {n: {**d, "ap": d["com"], "cv": d["com_cv"], "raw": d["com_unf"], "main": d["com2"], "mainc": "#1b2f5a", "drift": d["com_drift"]} for n, d in ds.items()} for s, ds in full.items()}
    else:
        full = {s: {n: {**d, "raw": d["ap_unf"], "main": d["ap2"], "mainc": "#1b2f5a", "drift": d["ap_drift"]} for n, d in ds.items()} for s, ds in full.items()}
    data = {s: {n: stim_part(d) for n, d in ds.items()} for s, ds in full.items()}
    d0 = next(iter(next(iter(data.values())).values())); wave = (d0["t"], d0["vel"], d0["dur"])
    skipped = {s: [n for n in tr if n not in data[s]] for s, (_, _, tr) in subjects.items()}
    note = (f"{U}: 5 Hz LPF, 刺激直前-1〜0 s平均を原点。AP:上=前。" + ("COM=園部・井上2019(台車固定)の式、体重は静止Fz推定。" if sig == "com" else "ML符号は暫定。")) + (f" 除外(未完了): {skipped}" if any(skipped.values()) else "")
    # 共通スケール
    allap = np.concatenate([d["ap"] for s in data.values() for d in s.values()])
    allml = np.concatenate([d["ml"] for s in data.values() for d in s.values()])
    lim = 1.05 * max(np.abs(allap).max(), np.abs(allml).max())   # 時刻歴の縦軸(全体の最大)
    xy_lim = 1.1 * np.percentile(np.abs(np.concatenate([allap, allml])), 99.8)   # 軌跡用: 外れ値に引きずられない範囲
    # (1) 軌跡(COPのみ。COMはML式が未定義)
    if sig == "cop":
      fig, axs, rows = grid(data, f"COP軌跡 (ML–AP)  |  {name}", (3.1, 3.4), note, wave)
      for r, (s, trs) in enumerate(rows):
          for c, (n, d) in enumerate(trs):
              ax = axs[r, c]; pts = np.c_[d["ml"], d["ap"]].reshape(-1, 1, 2)
              ax.plot(d["ml"], d["ap"], c="#176a78", lw=.45)
              ax.plot(*pts[0, 0], "s", c="k", ms=4); ax.plot(*pts[-1, 0], "o", c="r", ms=4)
              ax.set_xlim(-xy_lim, xy_lim); ax.set_ylim(-xy_lim, xy_lim); ax.set_aspect("equal"); ax.set_title(ttl(n), fontsize=9)
              ax.axhline(0, c="#ddd", lw=.5, zorder=0); ax.axvline(0, c="#ddd", lw=.5, zorder=0)
              ax.set_xlabel("ML [mm]", fontsize=8); ax.set_ylabel("AP [mm]（上=前）", fontsize=8); ax.tick_params(labelsize=7)
      fig.text(.99, .002, "■=開始、●=終了", fontsize=9, color="#666", ha="right", va="bottom")
      fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"cop_xy_{key}.png", 160); plt.close(fig)
    # (2) AP時刻歴
    fig, axs, rows = grid(full, f"{U} APの時刻歴  |  {name}", (3.4, 2.4), note + " 点線=刺激開始(−5〜0 sは刺激開始前)。" + "薄水色=生波形(LPFなし)、濃紺=2 Hz LPF、" + "赤=0.05 Hz LPF(ドリフト)。", wave)
    for r, (s, trs) in enumerate(rows):
        for c, (n, d) in enumerate(trs):
            ax = axs[r, c]; ax.axvline(0, c="#888", lw=.8, ls=":")
            ax.plot(d["t"], d["raw"], c="#9bbcc4", lw=.5, alpha=.8)             # 生波形(LPFなし): 薄く
            ax.plot(d["t"], d["main"], c=d["mainc"], lw=1.0)                    # 2 Hz LPF(濃紺): COP/COM共通
            ax.plot(d["t"], d["drift"], c="#c0392b", lw=1.6)                # 0.05 Hz LPF(ドリフト, 赤)
            ax.axhline(0, c="#bbb", lw=.5); ax.set_ylim(-lim, lim); ax.set_xlim(-5, d["dur"]); ax.set_title(ttl(n), fontsize=9)
            ax.set_xlabel("時間 [s]", fontsize=8); ax.set_ylabel(f"{U} AP [mm]", fontsize=8); ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"{sig}_ap_time_{key}.png", 130); plt.close(fig)
    # (2c) ドリフト除去後(2 Hz LPF − 0.05 Hz LPF)の時刻歴
    dr = {s: {n: {**d, "dr": d["main"] - d["drift"]} for n, d in ds.items()} for s, ds in full.items()}
    fig, axs, rows = grid(dr, f"{U} AP 時刻歴（ドリフト除去後）  |  {name}", (3.4, 2.4), f"{U}: 2 Hz LPF から 0.05 Hz LPF(ドリフト)を差し引いた波形。点線=刺激開始(−5〜0 sは刺激開始前)。縦軸は除去前の図と同じ。", wave)
    for r, (s, trs) in enumerate(rows):
        for c, (n, d) in enumerate(trs):
            ax = axs[r, c]; ax.axvline(0, c="#888", lw=.8, ls=":")
            ax.plot(d["t"], d["dr"], c="#1b2f5a", lw=1.0)
            ax.axhline(0, c="#bbb", lw=.5); ax.set_ylim(-lim, lim); ax.set_xlim(-5, d["dur"]); ax.set_title(ttl(n), fontsize=9)
            ax.set_xlabel("時間 [s]", fontsize=8); ax.set_ylabel(f"{U} AP [mm]", fontsize=8); ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"{sig}_ap_time_dr_{key}.png", 130); plt.close(fig)
    # (2b) COP AP速度の時刻歴
    vlim = 1.05 * np.percentile(np.abs(np.concatenate([d["cv"] for s in data.values() for d in s.values()])), 99.5)
    fig, axs, rows = grid(full, f"{U} AP速度の時刻歴  |  {name}", (3.4, 2.4), f"{U} AP速度=5 Hz LPF後のAPの時間微分。" + "点線=刺激開始(−5〜0 sは刺激開始前)。", wave)
    for r, (s, trs) in enumerate(rows):
        for c, (n, d) in enumerate(trs):
            ax = axs[r, c]; ax.axvline(0, c="#888", lw=.8, ls=":")
            ax.plot(d["t"], d["cv"], c="#7b5ea7", lw=.8)
            ax.axhline(0, c="#bbb", lw=.5); ax.set_ylim(-vlim, vlim); ax.set_xlim(-5, d["dur"]); ax.set_title(ttl(n), fontsize=9)
            ax.set_xlabel("時間 [s]", fontsize=8); ax.set_ylabel(f"{U} AP速度 [mm/s]", fontsize=8); ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"{sig}_ap_vel_time_{key}.png", 130); plt.close(fig)
    # (3) FFT
    spec = {s: {n: fft_amp(d["ap"]) for n, d in ds.items()} for s, ds in data.items()}
    ymax = 1.1 * max(a[(f > .03) & (f < 1)].max() for ds in spec.values() for f, a in ds.values())
    fig, axs, rows = grid({s: {n: (d,) for n, d in ds.items()} for s, ds in spec.items()}, f"{U} APのFFT  |  {name}", (3.4, 2.4),
                          "刺激区間(0〜刺激終了)のAP, 線形トレンド除去+Hann窓+ゼロ詰め。縦破線=刺激周波数(単一正弦のみ)。" + (f" 除外(未完了): {skipped}" if any(skipped.values()) else ""), wave)
    for r, (s, trs) in enumerate(rows):
        for c, (n, ((f, a),)) in enumerate(trs):
            ax = axs[r, c]; ax.plot(f, a, c="#d44c17", lw=.9); ax.set_xlim(0, 1); ax.set_ylim(0, ymax); ax.set_title(ttl(n), fontsize=9)
            if not isinstance(stim, tuple): ax.axvline(stim, c="#176a78", ls="--", lw=.9)
            ax.set_xlabel("周波数 [Hz]", fontsize=8); ax.set_ylabel("振幅 [mm]", fontsize=8); ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"{sig}_ap_fft_{key}.png", 130); plt.close(fig)
    # (3b) ドリフト除去後(2 Hz LPF − 0.05 Hz LPF)のFFT(刺激区間のみ)
    spec2 = {}
    for s, ds in dr.items():
        spec2[s] = {}
        for n, d in ds.items():
            mk = (d["t"] >= 0) & (d["t"] <= d["dur"]); spec2[s][n] = fft_amp(d["dr"][mk])
    ymax2 = 1.1 * max(a[(f > .03) & (f < 1)].max() for ds in spec2.values() for f, a in ds.values())
    fig, axs, rows = grid({s: {n: (v,) for n, v in ds.items()} for s, ds in spec2.items()}, f"{U} AP のFFT（ドリフト除去後）  |  {name}", (3.4, 2.4),
                          f"{U}: 2 Hz LPF − 0.05 Hz LPF(ドリフト)。刺激区間(0〜刺激終了)、線形トレンド除去+Hann窓+ゼロ詰め。縦破線=刺激周波数(単一正弦のみ)。", wave)
    for r, (s, trs) in enumerate(rows):
        for c, (n, ((f, a),)) in enumerate(trs):
            ax = axs[r, c]; ax.plot(f, a, c="#d44c17", lw=.9); ax.set_xlim(0, 1); ax.set_ylim(0, ymax2); ax.set_title(ttl(n), fontsize=9)
            if not isinstance(stim, tuple): ax.axvline(stim, c="#176a78", ls="--", lw=.9)
            ax.set_xlabel("周波数 [Hz]", fontsize=8); ax.set_ylabel("振幅 [mm]", fontsize=8); ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"{sig}_ap_fft_dr_{key}.png", 130); plt.close(fig)
    # (3c) ドリフト除去後の振幅・位相スペクトル(刺激区間のみ, 位相基準=刺激開始時刻のcos)
    spc = {}
    for s_, ds in dr.items():
        spc[s_] = {}
        for n, d in ds.items():
            mk = (d["t"] >= 0) & (d["t"] <= d["dur"]); spc[s_][n] = fft_cx(d["dr"][mk])
    ymax3 = 1.1 * max(np.abs(X)[(f > .03) & (f < 1)].max() for ds in spc.values() for f, X in ds.values())
    fig, axs, rows = grid({s_: {n: (v,) for n, v in ds.items()} for s_, ds in spc.items()}, f"{U} AP 振幅・位相スペクトル（ドリフト除去後）  |  {name}", (3.4, 3.5),
                          f"{U}: 2 Hz LPF − 0.05 Hz LPF。刺激区間(0〜刺激終了)、線形トレンド除去+矩形窓+ゼロ詰めなし(周波数刻み=1/記録長)。位相=刺激開始時刻のcosを基準(x=A·cos(2πft+φ)のφ)、振幅が各パネル最大の15%未満の周波数は位相を非表示。単一正弦の灰破線=刺激速度の位相(−90°)。", wave, None, True)
    for r, (s_, trs) in enumerate(rows):
        for c, (n, ((f, X),)) in enumerate(trs):
            a_, p_ = axs[r, c], fig.axs2[r, c]; A = np.abs(X); band = (f > .03) & (f < 1)
            a_.plot(f, A, "-o", c="#d44c17", lw=.7, ms=1.8); a_.set_xlim(0, 1); a_.set_ylim(0, ymax3); a_.set_title(ttl(n), fontsize=9)
            ok = band & (A > .15 * A[band].max())
            p_.plot(f[ok], np.degrees(np.angle(X[ok])), "o", c="#1b2f5a", ms=3.5)
            p_.set_ylim(-190, 190); p_.set_yticks([-180, -90, 0, 90, 180]); p_.axhline(0, c="#ddd", lw=.5, zorder=0)
            if not isinstance(stim, tuple):
                for ax_ in (a_, p_): ax_.axvline(stim, c="#176a78", ls="--", lw=.9)
                p_.axhline(-90, c="#aaa", ls="--", lw=.8, zorder=0)
            a_.set_ylabel("振幅 [mm]", fontsize=8); p_.set_ylabel("位相 [deg]", fontsize=8); p_.set_xlabel("周波数 [Hz]", fontsize=8)
            a_.tick_params(labelsize=7, labelbottom=False); p_.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"{sig}_ap_amp_phase_dr_{key}.png", 130); plt.close(fig)
    # (4) スイープ: 各周波数の定周波数区間ごとのFFT
    if isinstance(stim, tuple) and key == "sweep0.1-0.5":
        s0 = next(iter(subjects)); date, cond, tr = subjects[s0]
        fb = json.loads((SAVED / f"{date}_{s0}_{cond}_{tr[0]:03}" / f"{date}_{s0}_{cond}_{tr[0]:03}_metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]["frequency_blocks"]
        for blk in fb:
            f0, (a, b) = blk["frequency_hz"], blk["analysis_interval_s"]
            sp = {}
            for sj, ds in data.items():
                sp[sj] = {}
                for n, d in ds.items():
                    mm = (d["t"] >= a) & (d["t"] <= b); sp[sj][n] = fft_amp(d["ap"][mm])
            ymax = 1.1 * max(am[(fq > .03) & (fq < 1)].max() for ds in sp.values() for fq, am in ds.values())
            fig, axs, rows = grid({sj: {n: (v,) for n, v in ds.items()} for sj, ds in sp.items()}, f"{U} APのFFT（{f0} Hz 区間のみ: {a:.1f}〜{b:.1f} s, {b - a:.1f} s）  |  {name}", (3.4, 2.4),
                                  f"スイープの{f0} Hz定周波数区間のみ切り出し。線形トレンド除去+Hann窓+ゼロ詰め。縦破線={f0} Hz。区間が短いほど周波数分解能は粗い(約{1 / (b - a):.2f} Hz)。赤細線=切り出し区間。", wave, (a, b))
            for r, (sj, trs) in enumerate(rows):
                for c, (n, ((fq, am),)) in enumerate(trs):
                    ax = axs[r, c]; ax.plot(fq, am, c="#d44c17", lw=.9); ax.axvline(f0, c="#176a78", ls="--", lw=.9)
                    ax.set_xlim(0, 1); ax.set_ylim(0, ymax); ax.set_title(ttl(n), fontsize=9)
                    ax.set_xlabel("周波数 [Hz]", fontsize=8); ax.set_ylabel("振幅 [mm]", fontsize=8); ax.tick_params(labelsize=7)
            fig.tight_layout(rect=(0, .02, 1, .97), h_pad=3.0); save(fig, out / f"{sig}_ap_fft_sweep0.1-0.5_{f0}hz.png", 130); plt.close(fig)
    print(key, {s: len(d) for s, d in data.items()}, skipped)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for c in CONDS: run(*c); run(*c, sig="com")
