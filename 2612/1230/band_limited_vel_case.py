import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Meiryo"
fs, T = 100, 100
t = np.arange(0, T, 1/fs)
rng = np.random.default_rng(0)
x = sum(np.sin(2*np.pi*f*t + rng.uniform(0, 2*np.pi)) for f in np.arange(0.05, 0.5001, 0.01))
vel = x/(x.max()-x.min())                      # 速度 (p-p=1)
V = np.fft.rfft(vel); fr = np.fft.rfftfreq(len(t), 1/fs); w = 2j*np.pi*fr
W = w.copy(); W[0] = 1; V0 = V.copy(); V0[0] = 0
disp = np.fft.irfft(V0/W, len(t)); acc = np.fft.irfft(V*w, len(t))
pp = lambda y: y.max()-y.min()
fig, ax = plt.subplots(3, 2, figsize=(12, 8), sharex="col")
for r, (y, n) in enumerate([(disp,"変位"),(vel,"速度 (入力, p-p=1)"),(acc,"加速度")]):
    ax[r,0].plot(t, y, lw=1); ax[r,0].set_title(f"{n}  p-p={pp(y):.3g}")
    ax[r,1].plot(fr, 2*np.abs(np.fft.rfft(y))/len(y), lw=1); ax[r,1].set_xlim(0,1); ax[r,1].set_title("FFT")
ax[2,0].set_xlabel("時間 [s]"); ax[2,1].set_xlabel("周波数 [Hz]")
plt.tight_layout(); plt.savefig("2612/1230/band_limited_vel_case.png", dpi=150)
print(pp(disp), pp(vel), pp(acc))
