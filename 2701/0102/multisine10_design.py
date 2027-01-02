"""10周波数(約0.056-0.556 Hz)マルチサイン刺激の設計: 波形とFFT(ランプ込み)
- 各成分は 90 s(解析区間5-95 s)のFFTビンに厳密に乗る周波数 k/90 Hz (k=5,10,...,50)
- 各成分の速度振幅は等しい, 5 s 5次ランプ, 全体100 s, 変位p-p 0.30 m に正規化
- 位相は試行ごとに別(seed違い), 各seedで2000候補からクレストファクタ最小を採用
"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, r'C:\Users\seguchi\gitseguchi\All')
from research_sync.low_band import envelope
plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']

T, R, fs = 100.0, 5.0, 100.0
t = np.arange(0, T, 1/fs)
f = np.arange(5, 51, 5) / 90.0          # 0.0556 ... 0.5556 Hz
w = 2*np.pi*f
e, d, dd = envelope(t, T, R)

def disp_vel(ph, speed=1.0):
    z = t[:, None]*w + ph
    x = -(speed*w*np.cos(z)/w**2).sum(1)      # 加速度A=speed*w -> 速度振幅=speed
    v = (speed*np.sin(z)).sum(1)
    return e*x, e*v + d*x

def crest(ph):
    x, _ = disp_vel(ph); c = x[(t>=R)&(t<T-R)]
    return (c.max()-c.min())/ (2*np.sqrt(2)*c.std())

variants = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    cand = rng.uniform(0, 2*np.pi, (2000, len(f)))
    ph = cand[np.argmin([crest(p) for p in cand])]
    x, v = disp_vel(ph); s = 0.30/(x.max()-x.min())
    variants.append((ph, s*x, s*v, s))

cols = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
def amp_spec(y, mask):
    y = y[mask]; n = len(y); F = np.fft.rfft(y)/n*2; return np.fft.rfftfreq(n, 1/fs), np.abs(F)
core = (t >= R) & (t < T-R); full = np.ones_like(t, bool)

fig, ax = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
# 時系列
for i, (ph, x, v, s) in enumerate(variants):
    ax[0, 0].plot(t, x*100, color=cols[i], lw=.9, label=f'波形{i+1}')
ax[0, 0].axvspan(0, R, color='0.9'); ax[0, 0].axvspan(T-R, T, color='0.9')
ax[0, 0].set(title='変位波形(灰=ランプ区間5 s)', xlabel='時間 [s]', ylabel='変位 [cm]'); ax[0, 0].legend(ncol=5, fontsize=8)
ax[0, 1].plot(t, variants[0][1]*100, color=cols[0], lw=1); ax[0, 1].plot(t, e*np.max(np.abs(variants[0][1]))*100, 'k--', lw=.8)
ax[0, 1].set(title='波形1とランプ包絡(破線)', xlabel='時間 [s]', ylabel='変位 [cm]')
for a, (mask, lab) in zip((0, 1), ((core, '5-95 s(90 s窓)'), (full, '0-100 s(ランプ込み全体)'))):
    for i, (ph, x, v, s) in enumerate(variants):
        fr, A = amp_spec(v, mask); ax[1, a].plot(fr, A*100, color=cols[i], lw=.9, label=f'波形{i+1}')
    ax[1, a].vlines(f, 0, ax[1, a].get_ylim()[1]*0, color='k')
    for ff in f: ax[1, a].axvline(ff, color='0.8', lw=.6, zorder=0)
    ax[1, a].set(xlim=(0, 1), title=f'速度のFFT振幅 {lab}', xlabel='周波数 [Hz]', ylabel='速度振幅 [cm/s]')
    for i, (ph, x, v, s) in enumerate(variants):
        fr, A = amp_spec(x, mask); ax[2, a].plot(fr, A*100, color=cols[i], lw=.9)
    for ff in f: ax[2, a].axvline(ff, color='0.8', lw=.6, zorder=0)
    ax[2, a].set(xlim=(0, 1), title=f'変位のFFT振幅 {lab}', xlabel='周波数 [Hz]', ylabel='変位振幅 [cm]')
ax[1, 0].legend(ncol=5, fontsize=8)
fig.suptitle('10周波数マルチサイン(0.056-0.556 Hz, 5周期ごと, 等速度振幅, 5 sランプ, 変位p-p 30 cm)', fontsize=12)
fig.savefig('multisine10_design.png', dpi=150)

# CSV
np.savetxt('multisine10_waveforms.csv', np.column_stack([t]+[variants[i][1] for i in range(5)]+[variants[i][2] for i in range(5)]),
           delimiter=',', header='t_s,'+','.join(f'x{i+1}_m' for i in range(5))+','+','.join(f'v{i+1}_m_s' for i in range(5)), comments='')
np.savetxt('multisine10_phases.csv', np.vstack([f, *[variants[i][0] for i in range(5)]]).T, delimiter=',',
           header='freq_Hz,'+','.join(f'phase{i+1}_rad' for i in range(5)), comments='')
for i, (ph, x, v, s) in enumerate(variants):
    print(f'波形{i+1}: 成分あたり速度 {s*100:.2f} cm/s, 速度最大 {np.abs(v).max()*100:.1f} cm/s, 変位p-p {np.ptp(x)*100:.1f} cm, クレスト {crest(ph):.2f}')
    fr, A = amp_spec(v, core); idx = [np.argmin(abs(fr-q)) for q in f]
    inb = A[idx]; off = np.delete(A, idx)[fr[np.delete(np.arange(len(fr)), idx)] < 1]
    print(f'   90s窓: 成分ビン {inb.min()*100:.2f}-{inb.max()*100:.2f} cm/s, 帯域外最大 {off.max()*100:.2f} cm/s')
print('freqs', np.round(f, 4))
