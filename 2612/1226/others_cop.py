"""等速前後並進(廊下) と 近接格子スイープ/静止 の被験者別COP図。dotroom_cop.py と同じ4種(軌跡/AP時刻歴/AP速度/APのFFT)。
1被験者1試行なので、パネル=被験者(名前)を横に並べる。seguchi(実験者本人)は除外。"""
import glob, re, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
from pathlib import Path
import dotroom_cop as m

SAVED = m.SAVED
m.LABEL["ALL"] = ""


def find(date, subj, pat):
    fs = sorted(glob.glob(str(SAVED / f"{date}_{subj}_{pat}_[0-9][0-9][0-9]")))
    out = []
    for f in fs:
        name = Path(f).name; n = int(name[-3:]); cond = name[len(date) + len(subj) + 2:-4]
        d = m.load(subj, date, cond, n)
        if d: out.append((n, d))
    return out


def collect(entries, pat):
    """entries: [(subject, date)] -> {"ALL": {"name 試行nnn": d}}"""
    flat = {}
    for subj, date in entries:
        for n, d in find(date, subj, pat): flat[f"{subj}  試行{n:03}"] = d
    return {"ALL": flat}


CORR = [("iwamoto", "20261207"), ("kamiya", "20261207"), ("sakamoto", "20261207"), ("takato", "20261207"), ("tao", "20261207"),
        ("mori", "20261208"), ("otsubo", "20261208")]
GRID = [("kishi", "20261129"), ("mura", "20261129"), ("onishi", "20261129")]

if __name__ == "__main__":
    o1 = m.HERE / "constvel_corridor"; o1.mkdir(exist_ok=True)
    for v in (5, 10, 50, 100, 500):
        full = collect(CORR, f"94s_ap_constant_{v}cm_s_forward_backward")
        for sg in ("cop", "com"):
            m.run(f"const{v}", f"等速前後並進 {v} cm/s（廊下, 94 s: 静止5s→前進→静止→後退→静止）", (0, 0), None, full, o1, sg)
    o2 = m.HERE / "gridnear"; o2.mkdir(exist_ok=True)
    for key, name, pat in [
        ("band2_up", "sweep100 band2 UP 0.108→0.232 Hz（近接格子, 速度片振幅0.10 m/s, 100 s）", "100s_sweep_band2_up"),
        ("band2_down", "sweep100 band2 DOWN 0.232→0.108 Hz（近接格子, 速度片振幅0.10 m/s, 100 s）", "100s_sweep_band2_down"),
        ("band3_up", "sweep100 band3 UP 0.232→0.5 Hz（近接格子, 速度片振幅0.10 m/s, 100 s）", "100s_sweep_band3_up"),
        ("band3_down", "sweep100 band3 DOWN 0.5→0.232 Hz（近接格子, 速度片振幅0.10 m/s, 100 s）", "100s_sweep_band3_down"),
        ("rest", "静止 100 s（近接格子, 刺激なし）", "100s_rest")]:
        fl = collect(GRID, pat)
        for sg in ("cop", "com"):
            m.run(key, name, (0, 0), None, fl, o2, sg)
