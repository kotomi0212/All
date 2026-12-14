"""Fit the slide's target COM model to the 12 December stepped-sine trials."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '1211_seguchi_repeats'))
from analyze import h1
from analyze_target_com import SOURCE, fit, load, plt, target_signal


def coefficient(response, basis):
    return np.maximum(0, np.sum((response * basis.conj()).real, axis=-1) / np.vdot(basis, basis).real)


def main():
    trial_ids = np.arange(11, 26)
    folders = sorted(SOURCE.glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*'))
    time = np.arange(-1000, 13000) / 100
    baseline = (time >= -8) & (time < -1)
    assert len(folders) == len(trial_ids)
    coefficients, accelerations, targets = [], [], []
    for trial, folder in zip(trial_ids, folders):
        meta, (ct, com, qt, velocity, _, acceleration, _) = load(folder)
        assert meta['participant']['trial_number'] == trial
        blocks = meta['stimulus']['frequency_blocks']
        if trial == trial_ids[0]:
            reference_blocks = blocks
            frequency = np.array([block['frequency_hz'] for block in blocks])
            windows = [(block['analysis_interval_s'][0] + 2 / f, block['analysis_interval_s'][1])
                       for block, f in zip(blocks, frequency)]
            masks = [(time >= start) & (time < end) for start, end in windows]
        assert blocks == reference_blocks
        target = target_signal(meta, time, ct, com)
        target -= target[baseline].mean()
        stimulus_velocity = np.interp(time, qt, velocity, left=0, right=0)
        coefficients.append([fit(time[mask], stimulus_velocity[mask], target[mask], f)[0]
                             for mask, f in zip(masks, frequency)])
        accelerations.append(np.interp(time, qt, acceleration, left=0, right=0))
        targets.append(target)

    u, y = np.moveaxis(np.array(coefficients), -1, 0)
    response, coherence = h1(u, y)
    slide = pd.read_csv(HERE / 'bode.csv').query('trials == "011–025"')
    np.testing.assert_allclose(frequency, slide.Hz)
    np.testing.assert_allclose(response, slide.gain_s * np.exp(1j * np.deg2rad(slide.phase_deg)))
    np.testing.assert_allclose(coherence, slide.coherence)
    trial_response = y / u
    basis = -2j * np.pi * frequency
    gamma = coefficient(response, basis)
    model = gamma * basis
    include = frequency != 0.2
    gamma_without = coefficient(response[include], basis[include])
    counts = np.random.default_rng(1212).multinomial(len(trial_ids), np.ones(len(trial_ids)) / len(trial_ids), 10000)
    boot = (counts @ (y * u.conj())) / (counts @ abs(u) ** 2)
    ci = np.percentile(coefficient(boot, basis), [2.5, 97.5])

    target_mm = 1000 * np.array(targets)
    acceleration = np.array(accelerations)
    predicted_mm = -1000 * gamma * acceleration
    fit_mask = np.any(masks, axis=0)
    rmse = lambda a, axis=None: np.sqrt(np.mean(abs(a) ** 2, axis=axis))
    waveform_error = (target_mm - predicted_mm)[:, fit_mask]
    results = pd.DataFrame(dict(frequency_hz=frequency, observed_gain_s=abs(response), model_gain_s=abs(model),
                                observed_phase_deg=np.angle(response, deg=True), model_phase_deg=np.angle(model, deg=True),
                                coherence=coherence, complex_error_s=abs(response - model)))
    per_trial = pd.DataFrame(dict(trial=trial_ids, fitted_gamma_s2=coefficient(trial_response, basis),
                                 common_model_frf_rmse_s=rmse(trial_response - model, axis=1),
                                 common_model_waveform_rmse_mm=rmse(waveform_error, axis=1),
                                 zero_waveform_rmse_mm=rmse(target_mm[:, fit_mask], axis=1)))
    summary = pd.DataFrame([dict(gamma_s2=gamma, gamma_ci_low_s2=ci[0], gamma_ci_high_s2=ci[1],
                                 gamma_without_0p2_hz_s2=gamma_without, frf_rmse_s=rmse(response - model),
                                 mean_waveform_rmse_mm=rmse(waveform_error.mean(0)),
                                 mean_waveform_zero_rmse_mm=rmse(target_mm[:, fit_mask].mean(0)),
                                 pooled_waveform_rmse_mm=rmse(waveform_error),
                                 pooled_waveform_zero_rmse_mm=rmse(target_mm[:, fit_mask]))])
    dest = HERE / 'acceleration_fit'
    dest.mkdir(exist_ok=True)
    for name, table in [('summary', summary), ('frequency', results), ('trials', per_trial)]:
        table.to_csv(dest / f'{name}.csv', index=False, float_format='%.9g')
        print(table.to_string(index=False, float_format=lambda value: f'{value:.6f}'))

    measured, predicted = '#123b63', '#be501e'
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True, layout='constrained')
    for ax, transform, label in zip(axes, [lambda z: abs(z) * 1000, lambda z: np.angle(z, deg=True)],
                                    ['ゲイン [ms]', '位相 [°]']):
        ax.plot(frequency, transform(model), color=predicted, lw=2, label='加速度モデル')
        ax.scatter(frequency, transform(response), color=measured, s=43, zorder=3, label='15試行の実測から推定')
        ax.set(ylabel=label, xticks=frequency, xlim=(.075, .525))
        ax.grid(alpha=.23)
        ax.set_axisbelow(True)
    axes[0].set_ylim(bottom=0)
    axes[1].set(ylim=(-105, -15), xlabel='提示周波数 [Hz]')
    axes[0].legend(frameon=False, loc='upper left')
    fig.suptitle(f'視覚加速度モデルの当てはめ　試行011–025　' + rf'$\gamma_a = {gamma:.5f}\,\mathrm{{s}}^2$')
    fig.savefig(dest / 'bode_fit.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), layout='constrained')
    for ax, indices in zip(axes, [range(2), range(2, 5)]):
        start = blocks[indices.start]['analysis_interval_s'][0]
        end = windows[indices.stop - 1][1]
        for i in indices:
            lo, hi = windows[i]
            ax.axvspan(lo, hi, color='#e8eff6', zorder=0)
            ax.text((lo + hi) / 2, .95, f'{frequency[i]:.1f} Hz', ha='center', va='top',
                    transform=ax.get_xaxis_transform(), color='#475e70')
        ax.plot(time, target_mm.mean(0), color=measured, lw=1.5, label='逆推定した目標重心の15試行平均')
        ax.plot(time, predicted_mm.mean(0), color=predicted, lw=1.4, label='加速度モデルの予測')
        ax.axhline(0, color='#9aa5ac', lw=.7, zorder=0)
        ax.set(xlim=(start, end), ylabel='目標重心変位 [mm]')
        ax.grid(axis='y', alpha=.22)
    axes[0].legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1), ncols=2)
    axes[-1].set_xlabel('刺激開始からの時間 [s]')
    fig.suptitle('15試行の平均波形　背景色は各周波数の後半3周期')
    fig.savefig(dest / 'waveform_fit.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
