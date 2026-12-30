import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Meiryo"
fs, T = 100, 100
t = np.arange(0, T, 1/fs)
rng = np.random.default_rng(0)
x = sum(np.sin(2*np.pi*f*t + rng.uniform(0, 2*np.pi)) for f in np.arange(0.05, 0.5001, 0.01))
fr = np.fft.rfftfreq(len(t), 1/fs); w = 2j*np.pi*fr; W = w.copy(); W[0] = 1
V = np.fft.rfft(x); V[0] = 0                  # 速度スペクトル(平坦, 0.05-0.5Hz)
D = V/W
disp0 = np.fft.irfft(D, len(t))
k = 0.30/(disp0.max()-disp0.min())            # 変位 p-p = 0.30 m
disp = k*disp0; vel = k*np.fft.irfft(V, len(t)); acc = k*np.fft.irfft(V*w, len(t))
pd.DataFrame(dict(t_s=t, disp_m=disp, vel_m_s=vel, acc_m_s2=acc)).to_csv("2612/1230/stimulus_30cm.csv", index=False)
rows = [("変位","m",disp),("速度","m/s",vel),("加速度","m/s²",acc)]
fig, ax = plt.subplots(3, 2, figsize=(12, 8), sharex="col")
for r,(n,u,y) in enumerate(rows):
    ax[r,0].plot(t, y, lw=1); ax[r,0].set_ylabel(u)
    ax[r,0].set_title(f"{n}  p-p={y.max()-y.min():.3f} {u}  (max {y.max():.3f} / min {y.min():.3f}, RMS {y.std():.3f})")
    ax[r,1].plot(fr, 2*np.abs(np.fft.rfft(y))/len(y), lw=1); ax[r,1].set_xlim(0,1); ax[r,1].set_title("FFT")
ax[2,0].set_xlabel("時間 [s]"); ax[2,1].set_xlabel("周波数 [Hz]")
plt.tight_layout(); plt.savefig("2612/1230/stimulus_30cm.png", dpi=150)
for n,u,y in rows: print(n, u, "pp=%.4f max=%.4f min=%.4f rms=%.4f"%(y.max()-y.min(), y.max(), y.min(), y.std()))
