"""代表波形(波形1)のみ: 変位波形 / 速度FFT / 変位FFT (5-95 s窓)"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'sans-serif']
D = np.genfromtxt('multisine10_waveforms.csv', delimiter=',', names=True)
t, x, v = D['t_s'], D['x1_m'], D['v1_m_s']; fs = 100.0; R, T = 5.0, 100.0
f = np.arange(5, 51, 5)/90.0
core = (t >= R) & (t < T-R)
def spec(y):
    y = y[core]; n = len(y); return np.fft.rfftfreq(n, 1/fs), np.abs(np.fft.rfft(y))/n*2
c = '#0072B2'
fig, ax = plt.subplots(3, 1, figsize=(7, 10), constrained_layout=True)
ax[0].plot(t, x*100, color=c, lw=1); ax[0].axvspan(0, R, color='0.9'); ax[0].axvspan(T-R, T, color='0.9')
ax[0].set(title='変位波形(灰=ランプ区間5 s)', xlabel='時間 [s]', ylabel='変位 [cm]')
for a, y, lab, sc in ((ax[1], v, '速度', 'cm/s'), (ax[2], x, '変位', 'cm')):
    fr, A = spec(y); a.plot(fr, A*100, color=c, lw=1.2)
    for ff in f: a.axvline(ff, color='0.8', lw=.6, zorder=0)
    a.set(xlim=(0, 1), title=f'{lab}のFFT振幅 5-95 s(90 s窓)', xlabel='周波数 [Hz]', ylabel=f'{lab}振幅 [{sc}]')
fig.savefig('multisine10_left.png', dpi=150)
