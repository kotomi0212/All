"""Visual AP protocols for the sweep and position-bias experiment."""

PROFILES = {}
LABELS = {}
FILENAMES = {}

for direction, first, last in (('up', .05, .70), ('down', .70, .05)):
    condition = f'study_ap_sine_sweep_{direction}'
    PROFILES[condition] = dict(
        schema=9, waveform='ap_position_log_sweep', condition=condition,
        enabled=True, fixation=None, duration_s=200, direction=direction,
        start_frequency_hz=first, end_frequency_hz=last,
        displacement_amplitude_m=.01, analysis_interval_s=[10, 190],
    )
    LABELS[f'正弦波スイープ {direction.upper()} {first:.2f}→{last:.2f} Hz（200秒）'] = condition
    FILENAMES[condition] = f'200s_ap_sine_sweep_{direction}'

for speed_cm_s in (2.7, 3.6, 4.5):
    speed_label = f'{speed_cm_s:.1f}'.replace('.', 'p')
    for direction, sign, label in (('forward', 1, '前方'), ('backward', -1, '後方')):
        condition = f'study_ap_constant_{speed_label}cm_s_{direction}'
        PROFILES[condition] = dict(
            schema=9, waveform='ap_constant_velocity', condition=condition,
            enabled=True, fixation=None, duration_s=23, direction=direction,
            velocity_m_s=sign * speed_cm_s / 100,
            baseline_interval_s=[0, 5], analysis_interval_s=[6, 11],
            post_motion_interval_s=[12, 17], return_interval_s=[17, 23],
        )
        LABELS[f'等速並進 {label} {speed_cm_s:.1f} cm/s（23秒）'] = condition
        FILENAMES[condition] = f'23s_ap_constant_{speed_label}cm_s_{direction}'
