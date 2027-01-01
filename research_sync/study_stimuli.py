"""Runnable visual profiles for the acquisition application."""
import copy
import json
from pathlib import Path
import numpy as np
from .band_sweeps import LABELS as BAND_LABELS, PROFILES as BAND_PROFILES, profile as band_profile
from .experiment_stimuli import LABELS as EXPERIMENT_LABELS, PROFILES as EXPERIMENT_PROFILES

ROOT=Path(__file__).resolve().parent/'study_profiles'
LOW_BAND_EQUAL_VELOCITY = 'study_multicosine5_equal_velocity_low_band'
BANDLIMITED_30CM = 'study_bandlimited_005_05hz_equal_velocity_30cm'
LABELS={
    '100秒 マルチコサイン10周波数（20秒×4周期）':'study_multicosine10',
    '10周波数 100秒・速度成分一定【最大加速度2.09 m/s²】':'study_multicosine10_equal_velocity',
    '5周波数 100秒・各速度3.7 cm/s（0.05–0.45 Hz）':LOW_BAND_EQUAL_VELOCITY,
    '46周波数 100秒・速度成分一定・変位p-p 30 cm（0.05–0.50 Hz, 0.01 Hz刻み）':BANDLIMITED_30CM,
}
LABELS.update(BAND_LABELS)

def profile(condition):
    if condition in EXPERIMENT_PROFILES:
        return copy.deepcopy(EXPERIMENT_PROFILES[condition])
    if condition in BAND_PROFILES:
        return band_profile(condition)
    if condition == LOW_BAND_EQUAL_VELOCITY:
        from .low_band import LIMITS, check_limits

        c = json.loads((ROOT/'study_multicosine10.json').read_text(encoding='utf-8'))
        c.pop('acceleration_component_m_s2')
        c['frequencies_hz'] = c['frequencies_hz'][:5]
        # Phases optimized for displacement peak under the velocity and
        # acceleration limits over the entire ramped waveform.
        c['phases_rad'] = [2.426723948, 1.610004920, 2.544845225,
                           -0.389663110, 2.941852954]
        omega = 2 * np.pi * np.asarray(c['frequencies_hz'])
        speed = .037
        c.update(condition=condition, velocity_component_m_s=speed,
                 acceleration_components_m_s2=(speed * omega).tolist(),
                 normalization='0.037 m/s per component; phases optimized to reduce peak displacement',
                 note='Five components in the 10–90 s core; onset/offset ramps add sidebands.',
                 engineering_limits=LIMITS)
        c['maxima'], violations = check_limits(c)
        if violations:
            raise ValueError('Stimulus exceeds configured bounds: ' + ', '.join(violations))
        return c
    if condition == BANDLIMITED_30CM:
        from .low_band import LIMITS, check_limits, evaluate as lb_evaluate

        # 0.05-0.50 Hz in 0.01 Hz steps (46 components), equal velocity amplitude per
        # component, random phases (seed 0), 5 s quintic ramps, scaled so the whole
        # 100 s displacement trace has a peak-to-peak range of exactly 0.30 m.
        frequencies = np.round(np.arange(5, 51) * .01, 2)
        phases = np.random.default_rng(0).uniform(0, 2 * np.pi, len(frequencies))
        omega = 2 * np.pi * frequencies
        c = dict(schema=4, waveform='pilot_acceleration_multicosine', condition=condition,
                 enabled=True, fixation=None, duration_s=100, ramp_s=5, analysis_interval_s=[5, 95],
                 frequencies_hz=frequencies.tolist(), phases_rad=phases.tolist(),
                 acceleration_components_m_s2=omega.tolist())
        x = lb_evaluate(np.linspace(0, 100, 50001), c)[0]
        speed = .30 / (x.max() - x.min())
        c.update(acceleration_components_m_s2=(speed * omega).tolist(), velocity_component_m_s=speed,
                 target_displacement_pp_m=.30, engineering_limits=LIMITS,
                 normalization='Equal per-component velocity; displacement peak-to-peak (whole 100 s incl. ramps) = 0.30 m',
                 status='runnable_user_authorized',
                 limit_override='Requested 30 cm p-p design; calculated velocity/acceleration peaks may exceed provisional limits',
                 caution='Provisional engineering limits may be exceeded; human safety not established',
                 note='0.01 Hz components over a 100 s period; 5 s ramps add sidebands, analysis core 5-95 s.')
        c['maxima'], c['limit_violations'] = check_limits(c)
        return c
    if condition=='study_multicosine10_equal_velocity':
        from .low_band import BASE_A, LIMITS, check_limits
        c=json.loads((ROOT/'study_multicosine10.json').read_text(encoding='utf-8'))
        original=copy.deepcopy(c);original['acceleration_component_m_s2']=4*BASE_A
        target=check_limits(original)[0]['displacement_m']['value']/2
        c.pop('acceleration_component_m_s2',None)
        omega=2*np.pi*np.asarray(c['frequencies_hz'])
        c['acceleration_components_m_s2']=omega.tolist()
        unit=check_limits(c)[0]['displacement_m']['value']
        speed=target/unit
        c['acceleration_components_m_s2']=(speed*omega).tolist()
        c.update(condition=condition,enabled=True,velocity_component_m_s=speed,
            target_max_displacement_m=target,engineering_limits=LIMITS,
            normalization='Equal per-component velocity; maximum displacement equals half of previous 10-frequency 4x stimulus',
            status='runnable_user_authorized',
            limit_override='User authorized acquisition with calculated acceleration peak 2.09 m/s2',
            caution='Provisional engineering limits may be exceeded; human safety not established')
        c['maxima'],c['limit_violations']=check_limits(c)
        return c
    if condition not in LABELS.values():raise ValueError('Unknown study stimulus')
    c=json.loads((ROOT/(condition+'.json')).read_text(encoding='utf-8'))
    if c.get('condition')!=condition or not c.get('enabled'):raise ValueError('Stimulus is not enabled')
    if c['waveform']=='sampled_centered_sweep':
        samples=np.asarray(c['samples_xva'],float)
        if samples.shape!=(4501,3) or not np.isfinite(samples).all() or c['sample_step_s']!=.02 or c['duration_s']!=90:
            raise ValueError('Invalid sweep samples')
        peaks=np.max(abs(samples),axis=0)
        if np.any(peaks>np.array([.30,.10,.20])):raise ValueError('Sweep exceeds configured bounds')
        if max(abs(samples[[0,-1],1]))>1e-8:raise ValueError('Sweep endpoint velocity is not zero')
    elif c['waveform']=='ap_velocity_log_downsweep':
        if (c['duration_s'], c['start_frequency_hz'], c['end_frequency_hz'],
            c['velocity_amplitude_m_s'], c['sample_step_s'],
            c['initial_phase_rad'], c['initial_position_m']) != (300, .70, .05, .10, .001, 0, 0):
            raise ValueError('Invalid 300-second AP downsweep parameters')
    elif c['waveform']=='pilot_acceleration_multicosine':
        from .low_band import check_limits
        _,violations=check_limits(c)
        if violations:raise ValueError('Stimulus exceeds configured bounds: '+', '.join(violations))
    else:raise ValueError('Unsupported study waveform')
    return copy.deepcopy(c)

def available_conditions():
    from .trial_stimuli import WHITE_TRIALS
    conditions = {label: key for label, key in LABELS.items() if key == BANDLIMITED_30CM}
    conditions.update({label: key for key in ('dots_head_locked', 'dots_world_locked') for label, value in WHITE_TRIALS.items()
                       if key == value})
    return conditions


def supported_conditions():
    """Keep previously supported acquisition commands available to existing clients."""
    return {**EXPERIMENT_LABELS, '静止100秒：ノイズ確認':'pilot_rest',
            '巨大回し車・ピッチ 10°/s（時計→静止30秒→反時計・106秒）':'corridor_pitch_10deg_s',
            '巨大回し車・ピッチ 50°/s（時計→静止30秒→反時計・48.4秒）':'corridor_pitch_50deg_s',
            '【補助・ロール】10°/s（時計回り1周／38秒）':'corridor_roll_10deg_s'}
