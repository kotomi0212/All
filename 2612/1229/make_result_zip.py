"""1229の可視化成果物(2612/1229/*.svg, *.png)のもとになったCOP・頭部加速度データを、被験者/検証のフォルダに整理して 1229_result.zip に梱包する。
zip構成: README.md / <被験者>/<検証>/<n回目_試行番号>.csv (+ _stimulus.csv, 補正版IMU)。"""
import json, shutil, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SAVED = HERE.parents[1] / "research_sync/recordings/saved"
FS = 100.0
STAGE = Path(sys.argv[1]) / "1229_result"
if STAGE.exists(): shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)

def folder(date, name, rest): return SAVED / f"{date}_{name}_{rest}"
def read(d, pat): return next(d.glob(pat))

def load_trial(d, kind, limit100):
    """返値: time_s, cop_ap_mm, head_acc(mm/s2), stim DataFrame|None, meta"""
    c = pd.read_csv(read(d, "*combalance.csv")); meta = json.loads(read(d, "*metadata.json").read_text(encoding="utf-8-sig"))
    p = meta["device_parameters"]; stim = None
    if kind == "force_only":
        s = pd.read_csv(read(d, "*100s.csv")); c = c[c.sample_index.isin(s.sample_index)]; t = c.pc_estimated_sample_time_s.to_numpy(); t = t - t[0]
    else:
        q = pd.read_csv(read(d, "*quest.csv")); t0, t1 = q.pc_mapped_time_s.iloc[0], q.pc_mapped_time_s.iloc[-1]
        c = c[(c.pc_estimated_sample_time_s >= t0) & (c.pc_estimated_sample_time_s <= t1)]; t = c.pc_estimated_sample_time_s.to_numpy() - t0
        stim = pd.DataFrame({"time_s": q.pc_mapped_time_s - t0, "ap_displacement_m": q.ap_displacement_m, "ap_velocity_m_s": q.ap_velocity_m_s, "ap_acceleration_m_s2": q.ap_acceleration_m_s2})
    if limit100:
        n = int(100 * FS); c = c.iloc[:n]; t = t[:n]
        if stim is not None: stim = stim[stim.time_s <= 100.0]
    cop = -c.sensor_Mx_Nm.to_numpy() / c.sensor_Fz_N.to_numpy() * 1000
    ar = ["G2", "G4", "G8", "G16"].index(p["AccelRange"])
    sc = np.array(p["AccelPrf"]["values"]).reshape(2, 3, 4)[1, 2, ar]; ze = np.array(p["AccelZero"]["values"]).reshape(2, 3, 4)[1, 2, ar]
    acc = (c.external_imu_count_2.to_numpy() - ze) * sc * 9.80665 * 1000
    return t, cop, acc, stim, meta

def stitch(x, gap=3.0):
    w = 200; d = np.array([x[i:i + w].mean() - x[i - w:i].mean() for i in range(w, len(x) - w)]); i = int(np.argmax(np.abs(d))) + w
    a = x[:i - 50]; b = x[i + int(gap * FS):]; b = b - b[:500].mean() + a[-500:].mean()
    idx = np.r_[np.arange(0, i - 50), np.arange(i + int(gap * FS), len(x))]
    return np.concatenate([a, b]), idx / FS, i / FS

NOIMU = set()   # (被験者, 日付, 試行番号) 頭部IMU未装着
rows = []       # README 試行表
def export(person, vname, label, num, d, kind, limit100=True, noimu=False, stitch_imu=False):
    t, cop, acc, stim, meta = load_trial(d, kind, limit100)
    out = STAGE / person / vname; out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"time_s": np.round(t, 4), "cop_ap_mm": cop})
    if not noimu: df["head_acc_ap_mm_s2"] = acc
    stem = f"{label}_{num}"; df.to_csv(out / f"{stem}.csv", index=False, float_format="%.6g")
    note = ""
    if stim is not None: stim.to_csv(out / f"{stem}_stimulus.csv", index=False, float_format="%.8g")
    if stitch_imu:
        sa, ot, ts = stitch(acc)
        pd.DataFrame({"time_s_concatenated": np.round(np.arange(len(sa)) / FS, 4), "orig_time_s": np.round(ot, 4), "head_acc_ap_mm_s2_stitched": sa}).to_csv(out / f"{stem}_head_acc_stitched.csv", index=False, float_format="%.6g")
        note = f"IMU位置ずれ(約{ts:.1f} s)。補正版 {stem}_head_acc_stitched.csv を併置"
    if noimu: note = "頭部IMU未装着(加速度列なし)"
    pr = meta["participant"]; ws = meta.get("weight_estimate", {})
    rows.append((person, vname, label, num, d.name, len(t), pr.get("height_cm"), ws.get("body_mass_kg"), meta.get("stimulus", {}).get("eye_height_m"), meta.get("termination"), note))

# ---- 12/28, 12/29 (100 s 立位, 区間は先頭100 s) ----
def cond_dir(date, name, kind, num): return folder(date, name, f"100s_{kind}_{num}")
V = {  # (検証フォルダ名): kind -> 試行リスト
}
SETS = [
    # (被験者, 日付, 保存名, 検証名, kind, [試行], noimu)
    ("ito", "20261228", "ito", "1228_VRなし", "force_only", ["111", "113"], True),
    ("ito", "20261228", "ito", "1228_パススルー", "force_only", ["112", "114"], False),
    ("ito", "20261228", "ito", "1228_head-locked_白壁", "white_head_locked", ["109", "116"], False),
    ("ito", "20261228", "ito", "1228_world-locked_白壁", "white_world_locked", ["110", "115"], False),
    ("mura", "20261228", "mura", "1228_VRなし", "force_only", ["001", "008"], True),
    ("mura", "20261228", "mura", "1228_パススルー", "force_only", ["002", "007"], False),
    ("mura", "20261228", "mura", "1228_head-locked_白壁", "white_head_locked", ["003", "005"], False),
    ("mura", "20261228", "mura", "1228_world-locked_白壁", "white_world_locked", ["004", "006"], False),
    ("mura", "20261229", "mura", "1229_VRなし", "force_only", ["005", "006"], False),
    ("mura", "20261229", "mura", "1229_head-locked_点群壁", "dots_head_locked", ["002", "003"], False),
    ("mura", "20261229", "mura", "1229_world-locked_点群壁", "dots_world_locked", ["001", "004"], False),
    ("takato", "20261229", "takato", "1229_VRなし", "force_only", ["001", "002"], False),
    ("takato", "20261229", "takato", "1229_パススルー", "force_only", ["003", "004"], False),
    ("takato", "20261229", "takato", "1229_head-locked_点群壁", "dots_head_locked", ["006", "007"], False),
    ("takato", "20261229", "takato", "1229_world-locked_点群壁", "dots_world_locked", ["005", "008"], False),
]
for person, date, name, vname, kind, nums, noimu in SETS:
    for k, num in enumerate(nums):
        nm = "tmura" if (person, date, num, kind) == ("mura", "20261229", "001", "dots_world_locked") else name
        export(person, vname, f"{k+1}回目", num, cond_dir(date, nm, kind, num), kind, True, noimu,
               stitch_imu=(person, date, num) == ("mura", "20261229", "004"))
# ---- mura 12/20 正弦, suzuki_ta 12/21 sweep (Quest記録区間全体) ----
for freq, nums in (("0.2", range(1, 6)), ("0.4", range(6, 11))):
    for k, n in enumerate(nums):
        export("mura", f"1220_正弦{freq}Hz", f"試行{k+1}", f"{n:03d}", folder("20261220", "mura", f"pilot_ap_single_sine_20cm_s_{freq}hz_15cycles_{n:03d}"), "quest", False)
for n in range(1, 11):
    export("suzuki_ta", "1221_sweep0.1-0.5Hz", f"試行{n}", f"{n:03d}", folder("20261221", "suzuki_ta", f"pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up_{n:03d}"), "quest", False)

tbl = "| 被験者 | 検証フォルダ | ファイル | 保存フォルダ名(research_sync/recordings/saved) | 点数 | 身長 cm | 推定体重 kg | 眼高 m | 終了 | 備考 |\n|---|---|---|---|---|---|---|---|---|---|\n"
for r in rows:
    tbl += f"| {r[0]} | {r[1]} | {r[2]}_{r[3]}.csv | {r[4]} | {r[5]} | {r[6]} | {r[7]} | {'' if r[8] is None else round(r[8], 3)} | {r[9]} | {r[10]} |\n"
(Path(sys.argv[1]) / "table.md").write_text(tbl, encoding="utf-8")
print(len(rows), "trials")
