"""12/10の静止立位(100 s)のAP方向COM変位の波形とFFT(kamiya・otsubo・takato)."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "2611" / "261129"))
import types  # pywt未導入のためダミー(CWTは使わない)
sys.modules.setdefault("pywt", types.SimpleNamespace(ContinuousWavelet=lambda *a: None))
from plot_rest_wavelet import RATE_HZ, load_filtered_com_signal  # noqa: E402

SAVED = ROOT / "research_sync" / "recordings" / "saved"
SUBJECTS = ["kamiya", "otsubo", "takato"]
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})

fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
for col, name in enumerate(SUBJECTS):
    folder, = SAVED.glob(f"20261210_{name}_100s_rest_*")
    meta = json.loads((folder / f"{folder.name}_metadata.json").read_text(encoding="utf-8-sig"))
    t, x = load_filtered_com_signal(folder, meta, derivative_order=0, static=True)
    x = x - x.mean()
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()   # 振幅 [mm]
    f = np.fft.rfftfreq(len(x), 1 / RATE_HZ)
    ax = axes[0, col]
    ax.plot(t, x, lw=.8, color="#123c6d")
    ax.set(title=f"{name}  ({folder.name[-3:]})", xlabel="時間 [s]", ylabel="COM変位(AP) [mm]", xlim=(0, 100))
    ax = axes[1, col]
    ax.plot(f, spec, lw=.9, color="#bc641c")
    ax.set(xlabel="周波数 [Hz]", ylabel="振幅 [mm]", xlim=(0, 1.0))
    for a in axes[:, col]:
        a.grid(alpha=.3)
fig.suptitle("静止立位(12/10, 100 s)  上: COM変位波形  下: FFT(ハン窓)  ※0.02 Hzハイパス・平均除去", fontsize=13)
for ext in ("png", "svg"):
    fig.savefig(HERE / f"quiet_stance_fft.{ext}", dpi=160)
