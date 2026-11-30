from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'seguchi_band3_up_003_stimulus_fft'
OUT.mkdir(exist_ok=True)
STEM = '20261128_seguchi_100s_sweep_band3_up_003'
source = ROOT / 'research_sync/recordings/saved' / STEM / (STEM + '_quest.csv')
q = pd.read_csv(source)
t = q.stimulus_elapsed_s.to_numpy()
assert np.all(np.diff(t) > 0)
plt.rcParams.update({'font.family': 'Meiryo', 'font.size': 10})
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
summary = []
for row, (col, label, unit, factor) in enumerate([
    ('ap_displacement_m', '元刺激：変位', 'mm', 1000),
    ('ap_velocity_m_s', '元刺激：速度', 'm/s', 1),
]):
    values = q[col].to_numpy() * factor
    axes[row, 0].plot(t, values, lw=.9)
    axes[row, 0].axvspan(10, 95, alpha=.08, color='green')
    axes[row, 0].set(xlabel='時間 [s]', ylabel=f'{label} [{unit}]', xlim=(0,100))
    for start, end, color in [(0, 100, 'tab:blue'), (10, 95, 'tab:orange')]:
        fs = 90.
        grid = np.arange(round(start*fs), round(end*fs)) / fs
        grid = grid[(grid >= t[0]) & (grid <= t[-1])]
        x = np.interp(grid, t, values)
        x -= x.mean()
        w = np.hanning(len(x))
        z = np.fft.rfft(x*w)
        f = np.fft.rfftfreq(len(x), 1/fs)
        amp = 2*np.abs(z)/w.sum()
        amp[0] /= 2
        if len(x)%2 == 0:
            amp[-1] /= 2
        tag = f'{start}_{end}s'
        pd.DataFrame({'frequency_hz': f, 'single_sided_amplitude': amp}).to_csv(OUT / f'{col}_{tag}_fft.csv', index=False)
        axes[row,1].plot(f, amp, label=f'{start}–{end} s (Δf={fs/len(x):.4f} Hz)', color=color)
        peak = np.argmax(amp[1:])+1
        summary.append(dict(signal=col, interval_s=[start,end], observed_grid_s=[float(grid[0]),float(grid[-1])], n=len(x), fs_hz=fs, df_hz=fs/len(x), peak_frequency_hz=float(f[peak]), peak_amplitude=float(amp[peak]), unit=unit))
    ax = axes[row,1]
    ax.axvspan(.23207944168063893,.5,color='green',alpha=.08,label='設定sweep帯域')
    ax.set(xlabel='周波数 [Hz]', ylabel=f'片側振幅 [{unit}]', xlim=(0,.8), ylim=(0,None))
    ax.legend(fontsize=8)
for ax in axes.flat:
    ax.grid(alpha=.25)
fig.suptitle('seguchi / band3 up / 試行003：記録された刺激信号とFFT')
fig.savefig(OUT/'stimulus_fft.png',dpi=170)
plt.close(fig)
(OUT/'method.json').write_text(json.dumps(dict(source=str(source), method='Recorded software stimulus position and velocity; linear interpolation to 90 Hz within observed timestamps only; subtract mean; Hann window; coherent gain corrected single-sided amplitude FFT; no zero padding or filtering.', note='FFT amplitudes describe an entire nonstationary sweep, not instantaneous sinusoidal amplitude or a frequency response. Recorded software transform is not an independent measurement of displayed motion.', summary=summary),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
print(OUT/'stimulus_fft.png')
