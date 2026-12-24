"""本実験(0.1->0.5 Hz上昇スイープ)の代表1試行ずつ(suzuki_ta, mori, otsubo, seguchi)のCOP軌跡を動画(mp4)にする。

代表試行: 各被験者の解析8試行のうち、目標COM波形(bode_1cycle.pyと同じ再構成・2 Hz LPF)の8試行平均からのRMS偏差が最小の試行。
COP(AP) = (Mx - origin_below*Fy)/Fz （2611/261124/trial_signals.py のAP対応・接触点原点補正と同じ。origin_below=-FpAz0）
COP(ML) = (My + origin_below*Fx)/Fz （ML符号は未検証。AP符号と同じ規約を仮定した暫定値）
刺激開始前(-3〜-1 s)の平均を0とし、5 Hzゼロ位相LPFをかけたものを表示する。左右反転・符号は動画上の「前」の向きで明記。
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from scipy.signal import butter, sosfiltfilt
import imageio_ffmpeg
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1222_suzuki_mori_bode"))
sys.path.insert(0, str(HERE.parent / "1220_otsubo_sweep"))
sys.path.insert(0, str(HERE.parent / "261130"))
from overlay import RATE, SOURCE, load_trial, source_file
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
plt.rcParams["agg.path.chunksize"] = 10000
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

CONDITION = "study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up"
SUBJECTS = {  # subject: (date, trials)
    "suzuki_ta": ("20261221", range(1, 9)), "mori": ("20261222", range(1, 9)),
    "otsubo": ("20261222", range(11, 19)), "seguchi": ("20261222", range(101, 109)),
}
COL = {"suzuki_ta": "#176a78", "mori": "#d44c17", "otsubo": "#7b5ea7", "seguchi": "#555555"}
FPS = 25
TRAIL_S = 4.0


def pick_representative(subject, date, trials):
    folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_{trials[0]:03}"
    stim = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))["stimulus"]
    time = np.arange(round(stim["duration_s"] * RATE) + 1) / RATE
    target = np.array([load_trial(SOURCE, t, time, subject, date, CONDITION)[1] for t in trials])
    rms = np.sqrt(((target - target.mean(0)) ** 2).mean(1))
    return list(trials)[int(rms.argmin())], rms, stim


def cop_signals(subject, date, trial, duration):
    folder = SOURCE / f"{date}_{subject}_{CONDITION.removeprefix('study_')}_{trial:03}"
    meta = json.loads(source_file(folder, "metadata.json").read_text(encoding="utf-8-sig"))
    q = pd.read_csv(source_file(folder, "quest.csv")); b = pd.read_csv(source_file(folder, "combalance.csv"))
    qt, elapsed = q.pc_mapped_time_s.to_numpy(), q.stimulus_elapsed_s.to_numpy()
    slope, offset = np.polyfit(qt - qt[0], elapsed, 1)
    t = (b.pc_estimated_sample_time_s.to_numpy() - qt[0]) * slope + offset
    origin_below = -float(meta["device_parameters"]["FpAz0"])
    fz = b.sensor_Fz_N.to_numpy()
    ap = (b.sensor_Mx_Nm - origin_below * b.sensor_Fy_N).to_numpy() / fz
    ml = (b.sensor_My_Nm + origin_below * b.sensor_Fx_N).to_numpy() / fz
    sos = butter(4, 5, fs=RATE, output="sos")
    grid = np.arange(0, duration + 1e-9, 1 / FPS)
    out = []
    for x in (ap, ml):
        xs = np.interp(np.arange(t[0], t[-1], 1 / RATE), t, x)
        xs = sosfiltfilt(sos, xs)
        tt = np.arange(t[0], t[-1], 1 / RATE)
        x0 = xs[(tt >= -3) & (tt < -1)].mean()
        out.append(1000 * (np.interp(grid, tt, xs) - x0))
    vel = np.interp(grid, elapsed, q.ap_velocity_m_s.to_numpy(), left=0, right=0)
    return grid, out[0], out[1], vel, meta, folder.name


def main():
    info = {}
    for s, (date, trials) in SUBJECTS.items():
        trial, rms, stim = pick_representative(s, date, trials)
        grid, ap, ml, vel, meta, name = cop_signals(s, date, trial, stim["duration_s"])
        info[s] = dict(trial=trial, grid=grid, ap=ap, ml=ml, vel=vel, stim=stim, name=name, rms=rms)
        print(s, "representative trial", trial, "rms(mm)", np.round(1000 * rms, 2), "AP range", np.round([ap.min(), ap.max()], 1),
              "ML range", np.round([ml.min(), ml.max()], 1))
    pd.DataFrame([dict(subject=s, trial=v["trial"], folder=v["name"]) for s, v in info.items()]).to_csv(
        HERE / "representative_trials.csv", index=False, encoding="utf-8-sig")

    duration = max(v["grid"][-1] for v in info.values()); n = int(round(duration * FPS)) + 1
    blocks = info["mori"]["stim"]["frequency_blocks"]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1.9, 1, 1.9], wspace=.28, hspace=.32, left=.05, right=.985, top=.9, bottom=.08)
    fig.suptitle("本実験 上昇スイープ(0.1→0.5 Hz, 速度片振幅0.20 m/s) 代表1試行のCOP軌跡", fontsize=14)
    clock = fig.text(.985, .955, "", ha="right", fontsize=12)
    art = {}
    for k, s in enumerate(SUBJECTS):
        v = info[s]; r, c = divmod(k, 2); c *= 2
        axx = fig.add_subplot(gs[r, c]); axt = fig.add_subplot(gs[r, c + 1])
        lim_ap = 1.1 * np.abs(v["ap"]).max(); lim_ml = 1.1 * np.abs(v["ml"]).max()
        axx.set(xlim=(-lim_ml, lim_ml), ylim=(-lim_ap, lim_ap), xlabel="ML [mm]", ylabel="AP [mm]（上=前）", aspect="equal" if lim_ml > .5 * lim_ap else "auto")
        axx.set_title(f"{s}（試行{v['trial']}）", color=COL[s], fontsize=11)
        axx.axhline(0, color="#dce3eb", lw=.8); axx.axvline(0, color="#dce3eb", lw=.8)
        lc = LineCollection([], colors=COL[s], linewidths=1.8); axx.add_collection(lc)
        dot, = axx.plot([], [], "o", color=COL[s], ms=7)
        axt.plot(v["grid"], v["ap"], color=COL[s], lw=.8, alpha=.85)
        axt.set(xlim=(0, duration), ylim=(-lim_ap, lim_ap), xlabel="時間 [s]", ylabel="COP AP [mm]")
        tw = axt.twinx(); tw.plot(v["grid"], 100 * v["vel"], color="#8491a0", lw=.7, ls="--"); tw.set_ylim(-60, 60); tw.set_yticks([])
        cur = axt.axvline(0, color="k", lw=1)
        for ax in (axx, axt): ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#eef1f5", lw=.6)
        tw.spines[["top", "right"]].set_visible(False)
        art[s] = (lc, dot, cur)
    freq_text = fig.text(.5, .955, "", ha="center", fontsize=12, color="#444")
    fig.text(.05, .02, "破線=刺激速度（相対表示）。軌跡は直近4秒、点が現在位置。COPは刺激前の平均を原点、5 Hz LPF。ML方向の符号は暫定。", fontsize=9, color="#666")

    def freq_at(t):
        for b in blocks:
            a, e = b["analysis_interval_s"]
            if a - 3 <= t <= e + 3: return b["frequency_hz"]
        return None

    writer = FFMpegWriter(fps=FPS, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"])
    out = HERE / "cop_trajectory_representative.mp4"
    with writer.saving(fig, str(out), dpi=100):
        for i in range(n):
            t = i / FPS
            for s, (lc, dot, cur) in art.items():
                v = info[s]; g = v["grid"]; j = min(i, len(g) - 1)
                lo = max(0, j - int(TRAIL_S * FPS))
                pts = np.column_stack([v["ml"][lo:j + 1], v["ap"][lo:j + 1]])
                if len(pts) > 1:
                    segs = np.stack([pts[:-1], pts[1:]], axis=1)
                    lc.set_segments(segs)
                    a = np.linspace(.05, 1, len(segs)); col = np.array(matplotlib.colors.to_rgba(COL[s]))[None].repeat(len(segs), 0); col[:, 3] = a
                    lc.set_color(col)
                dot.set_data([v["ml"][j]], [v["ap"][j]]); cur.set_xdata([t, t])
            f = freq_at(t)
            freq_text.set_text(f"刺激周波数 ≈ {f:g} Hz" if f else "")
            clock.set_text(f"t = {t:6.1f} s")
            writer.grab_frame()
    print("saved", out)


if __name__ == "__main__":
    main()
