import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Meiryo"
fs, T = 100, 100
t = np.arange(0, T, 1/fs)
rng = np.random.default_rng(0)
freqs = np.arange(0.05, 0.5001, 0.01)          # FFT bin(0.01Hz)に一致
x = sum(np.sin(2*np.pi*f*t + rng.uniform(0, 2*np.pi)) for f in freqs)
x = x / (x.max()-x.min())   # p-p = 1 (DC混入を避けるため平均0のまま)
print("p-p =", x.max()-x.min())
X = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1/fs)
A = 2*np.abs(X)/len(x)
fig, ax = plt.subplots(2, 1, figsize=(10, 7))
ax[0].plot(t, x, lw=1); ax[0].set_xlabel("時間 [s]"); ax[0].set_ylabel("振幅")
ax[0].set_title("0.05–0.5 Hz 帯域制限波形 (p-p = 1, 100 s)")
ax[0].axhline(x.max(), c="gray", ls=":"); ax[0].axhline(x.min(), c="gray", ls=":")
ax[1].plot(fr, A, lw=1); ax[1].set_xlim(0, 1)
for f in (0.05, 0.5): ax[1].axvline(f, c="r", ls="--", lw=.8)
ax[1].set_xlabel("周波数 [Hz]"); ax[1].set_ylabel("振幅スペクトル"); ax[1].set_title("FFT")
plt.tight_layout(); plt.savefig("2612/1230/band_limited_wave.png", dpi=150)
band = (fr>=0.05-1e-9)&(fr<=0.5+1e-9)
print("帯域外パワー比:", (A[~band]**2).sum()/(A**2).sum())

