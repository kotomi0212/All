import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Meiryo"
fs, T = 100, 100
t = np.arange(0, T, 1/fs)
rng = np.random.default_rng(0)
freqs = np.arange(0.05, 0.5001, 0.01)
x = sum(np.sin(2*np.pi*f*t + rng.uniform(0, 2*np.pi)) for f in freqs)
x = x/(x.max()-x.min())                       # p-p = 1 (band_limited_wave.pyと同一波形)
X = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1/fs); w = 2j*np.pi*fr
w[0] = 1; X[0] = 0                         # DCなし
d_vel = np.fft.irfft(X/w, len(x))              # 速度 -> 変位
d_acc = np.fft.irfft(X/w**2, len(x))           # 加速度 -> 変位
pp = lambda y: y.max()-y.min()
fig, ax = plt.subplots(3, 2, figsize=(12, 8), sharex="col")
for r, (y, n, u) in enumerate([(x,"入力波形 (p-p=1)",""),(d_vel,"速度として積分→変位",""),(d_acc,"加速度として2回積分→変位","")]):
    ax[r,0].plot(t, y, lw=1); ax[r,0].set_title(f"{n}  p-p={pp(y):.3g}")
    A = 2*np.abs(np.fft.rfft(y))/len(y); ax[r,1].plot(fr, A, lw=1); ax[r,1].set_xlim(0,1)
    ax[r,1].set_title("FFT")
ax[2,0].set_xlabel("時間 [s]"); ax[2,1].set_xlabel("周波数 [Hz]")
plt.tight_layout(); plt.savefig("2612/1230/band_limited_integrate.png", dpi=150)
print(pp(d_vel), pp(d_acc))
