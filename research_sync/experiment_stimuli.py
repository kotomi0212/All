"""Visual AP protocols for frequency-response and position-bias experiments."""

PROFILES = {}
LABELS = {}
FILENAMES = {}

FREQUENCIES_HZ = tuple(i / 10 for i in range(1, 8))
RAMP_S = 3
CYCLES_PER_FREQUENCY = 5

for direction, frequencies in (('up', FREQUENCIES_HZ), ('down', FREQUENCIES_HZ[::-1])):
    condition = f'study_ap_stepped_sine_{direction}'
    blocks = []
    time_s = 0
    for frequency in frequencies:
        start = time_s + RAMP_S
        end = start + CYCLES_PER_FREQUENCY / frequency
        blocks.append(dict(frequency_hz=frequency, analysis_interval_s=[start, end]))
        time_s = end + RAMP_S
    PROFILES[condition] = dict(
        schema=9, waveform='ap_position_stepped_sine', condition=condition,
        enabled=True, fixation=None, duration_s=time_s, direction=direction,
        displacement_amplitude_m=.01, ramp_s=RAMP_S,
        cycles_per_frequency=CYCLES_PER_FREQUENCY, frequency_blocks=blocks,
    )
    LABELS[f'段階正弦波 {direction.upper()} {frequencies[0]:.1f}→{frequencies[-1]:.1f} Hz（各5周期）'] = condition
    FILENAMES[condition] = f'ap_stepped_sine_5cycles_{direction}'
    FILENAMES[f'study_ap_sine_sweep_{direction}'] = f'200s_ap_sine_sweep_{direction}'

for speed_cm_s in (1, 5, 10, 50, 100):
    speed_label = f'{speed_cm_s:g}'.replace('.', 'p')
    for direction, sign, label in (('forward', 1, '前方'), ('backward', -1, '後方')):
        condition = f'study_ap_constant_{speed_label}cm_s_{direction}'
        PROFILES[condition] = dict(
            schema=9, waveform='ap_constant_velocity', condition=condition,
            enabled=True, fixation=None, duration_s=102, direction=direction,
            velocity_m_s=sign * speed_cm_s / 100,
            baseline_interval_s=[0, 5], analysis_interval_s=[6, 36],
            post_motion_interval_s=[37, 42], return_interval_s=[42, 102],
        )
        LABELS[f'等速並進 {label} {speed_cm_s:g} cm/s（定常30秒・全102秒）'] = condition
        FILENAMES[condition] = f'102s_ap_constant_{speed_label}cm_s_{direction}'
