"""Export unfiltered stimulus, estimated COM, and external IMU time series."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / 'research_sync/recordings/saved'
OUT = ROOT / 'raw_timeseries'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Meiryo', 'font.size': 10})
folders = sorted(SOURCE.glob('20261128_seguchi_100s_sweep_*'), key=lambda p: int(p.name.rsplit('_', 1)[1]))
assert len(folders) == 12
overview, axs = plt.subplots(12, 3, figsize=(19, 28), layout='constrained')
audit = []
for row, folder in enumerate(folders):
    name = folder.name
    meta = json.loads((folder / f'{name}_metadata.json').read_text(encoding='utf-8-sig'))
    q = pd.read_csv(folder / f'{name}_quest.csv')
    b = pd.read_csv(folder / f'{name}_combalance.csv')
    assert meta['termination'] == 'complete'
    qt = q.pc_mapped_time_s.to_numpy()
    bt = b.pc_estimated_sample_time_s.to_numpy()
    assert np.all(np.diff(qt) > 0) and np.all(np.diff(bt) > 0)
    # Map sample timestamps via the recorded Quest affine clock. No signal resampling.
    slope, intercept = np.polyfit(qt - qt[0], q.stimulus_elapsed_s, 1)
    t = (bt - qt[0]) * slope + intercept
    mass = meta['weight_estimate']['body_mass_kg']
    height = meta['participant']['height_cm'] / 100
    mb, lb, jb = .978 * mass, .513 * height, .0473 * mass * height**2
    coefficient = jb / (mb * lb) + .039 * height + lb
    params = meta['device_parameters']
    origin_below = -float(params['FpAz0'])
    com = (b.sensor_Mx_Nm - (origin_below + coefficient) * b.sensor_Fy_N) / (mb * 9.80665)
    assert params['AccelRange'] == 'G8'
    scale = np.array(params['AccelPrf']['values']).reshape(2, 3, 4)[1, :, 2]
    zero = np.array(params['AccelZero']['values']).reshape(2, 3, 4)[1, :, 2]
    matrix = np.array(params['AccelItf']['values']).reshape(2, 4, 3, 3)[1, 2]
    counts = b[[f'external_imu_count_{i}' for i in range(3)]].to_numpy()
    acc = ((counts - zero) * scale) @ matrix.T * 9.80665
    assert np.isfinite(acc).all() and np.isfinite(com).all()
    stem = OUT / name
    pd.DataFrame({'stimulus_elapsed_s': q.stimulus_elapsed_s, 'pc_mapped_time_s': qt,
                  'stimulus_displacement_m': q.ap_displacement_m}).to_csv(str(stem) + '_stimulus.csv', index=False)
    export = pd.DataFrame({'stimulus_elapsed_s': t, 'pc_estimated_sample_time_s': bt,
                           'com_displacement_m': com, 'sensor_Fy_N': b.sensor_Fy_N,
                           'sensor_Mx_Nm': b.sensor_Mx_Nm})
    for k, axis in enumerate('xyz'):
        export[f'imu_{axis}_raw_counts'] = counts[:, k]
        export[f'imu_{axis}_acceleration_m_s2'] = acc[:, k]
    export.to_csv(str(stem) + '_com_imu.csv', index=False)
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True, layout='constrained')
    title = name.replace('20261128_seguchi_100s_sweep_', '')
    for targets in (axes, axs[row]):
        targets[0].plot(q.stimulus_elapsed_s, q.ap_displacement_m * 1000, lw=.8, color='tab:blue')
        targets[1].plot(t, com * 1000, lw=.65, color='tab:orange')
        for k, axis in enumerate('XYZ'):
            targets[2].plot(t, acc[:, k], lw=.55, label=axis, alpha=.85)
        for a in targets:
            a.axvspan(10, 95, color='gray', alpha=.08)
            a.axvline(0, color='gray', lw=.6)
            a.grid(alpha=.25)
            a.set_xlim(min(-10, t.min()), max(100, t.max()))
    for a, label in zip(axes, ['刺激変位 [mm]', 'COM推定変位 [mm]', '外部IMU加速度 [m/s²]']):
        a.set_ylabel(label)
    axes[2].legend(loc='upper right', ncol=3)
    axes[-1].set_xlabel('刺激開始からの時間 [s]')
    fig.suptitle(f'2026-11-28 瀬口 {title}｜未フィルタ・平均除去なし・IMU重力補正なし\n灰色：スイープ区間 10–95 s、前後の記録も表示')
    fig.savefig(str(stem) + '.png', dpi=150)
    plt.close(fig)
    axs[row, 0].set_ylabel(title + '\n[mm]')
    axs[row, 1].set_ylabel('[mm]')
    axs[row, 2].set_ylabel('[m/s²]')
    audit.append(dict(trial=name, force_samples=len(b), stimulus_samples=len(q),
                      time_range_s=[float(t.min()), float(t.max())], body_mass_kg=mass,
                      height_m=height, com_coefficient_m=coefficient,
                      imu_g_per_count=scale.tolist(), source=str(folder)))
for a, title in zip(axs[0], ['刺激変位', 'COM推定変位', '外部IMU加速度 XYZ（重力を含む）']):
    a.set_title(title)
for a in axs[-1]:
    a.set_xlabel('刺激開始からの時間 [s]')
axs[0, 2].legend(ncol=3)
overview.savefig(OUT / 'all_12_trials.png', dpi=120)
plt.close(overview)
method = dict(processing='No software filtering, detrending, baseline subtraction or gravity compensation. Native signal sample grids retained.',
              com_formula='COM=(Mx-(-FpAz0+Jb/(mb*lb)+0.039*h+lb)*Fy)/(mb*g); mb=.978*m; lb=.513*h; Jb=.0473*m*h^2',
              com_note='Estimated COM, not a directly recorded displacement. Same AP sign convention as 261124/trial_signals.py. Absolute baseline retained.',
              imu_note='External IMU channels 0,1,2 interpreted as sensor XYZ acceleration using OEM AccelPrf/Zero/Itf at G8. Anatomical AP orientation not newly validated; gravity retained. Original counts exported.',
              time_note='PC estimated sample times mapped to stimulus elapsed seconds using recorded Quest timestamps. Device acquisition and display latencies uncalibrated.', trials=audit)
(OUT / 'method.json').write_text(json.dumps(method, ensure_ascii=False, indent=2), encoding='utf-8')
links = ''.join(f'<h2>{p.name}</h2><img src="{p.name}.png" style="width:100%"><p><a href="{p.name}_stimulus.csv">刺激CSV</a> / <a href="{p.name}_com_imu.csv">COM・IMU CSV</a></p>' for p in folders)
(OUT / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>261128 瀬口 時刻歴</title><body style="max-width:1500px;margin:auto;font-family:sans-serif"><h1>261128 瀬口：未フィルタ時刻歴（12試行）</h1><p>刺激変位・COM推定変位・外部IMU加速度XYZ。平均除去なし、IMUは重力成分を含む。灰色は10–95秒。COM算出式・換算係数はmethod.json。</p>'+links, encoding='utf-8')
print(f'Exported {len(audit)} trials to {OUT}')
