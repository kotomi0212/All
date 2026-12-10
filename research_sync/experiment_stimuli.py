"""Visual AP protocols for frequency-response and position-bias experiments."""

from math import tau

PROFILES = {}
LABELS = {}
FILENAMES = {}

FREQUENCIES_HZ = tuple(i / 10 for i in range(1, 6))
RAMP_S = 3
CYCLES_PER_FREQUENCY = 5

for speed_cm_s in (5, 10):
    speed_m_s = speed_cm_s / 100
    for direction, frequencies in (('up', FREQUENCIES_HZ), ('down', FREQUENCIES_HZ[::-1])):
        condition = f'study_ap_stepped_sine_{speed_cm_s}cm_s_{direction}'
        blocks = []
        time_s = 0
        for frequency in frequencies:
            start = time_s + RAMP_S
            end = start + CYCLES_PER_FREQUENCY / frequency
            blocks.append(dict(
                frequency_hz=frequency, analysis_interval_s=[start, end],
                displacement_amplitude_m=speed_m_s / (tau * frequency),
            ))
            time_s = end + RAMP_S
        PROFILES[condition] = dict(
            schema=9, waveform='ap_position_stepped_sine', condition=condition,
            enabled=True, fixation=None, duration_s=time_s, direction=direction,
            velocity_amplitude_m_s=speed_m_s, ramp_s=RAMP_S,
            cycles_per_frequency=CYCLES_PER_FREQUENCY, frequency_blocks=blocks,
        )
        label = f'段階正弦波 {direction.upper()} ±{speed_cm_s} cm/s（p-p {2 * speed_cm_s} cm/s）'
        band = f'{frequencies[0]:.1f}→{frequencies[-1]:.1f} Hz'
        LABELS[f'{label} {band}・各{CYCLES_PER_FREQUENCY}周期'] = condition
        FILENAMES[condition] = f'ap_stepped_sine_{speed_cm_s}cm_s_5cycles_{direction}'

for direction in ('up', 'down'):
    FILENAMES[f'study_ap_stepped_sine_{direction}'] = f'ap_stepped_sine_5cycles_{direction}'
    FILENAMES[f'study_ap_sine_sweep_{direction}'] = f'200s_ap_sine_sweep_{direction}'

for speed_cm_s in (1, 5, 10, 50, 100, 500):
    speed_label = f'{speed_cm_s:g}'
    condition = f'study_ap_constant_{speed_label}cm_s_forward_backward'
    PROFILES[condition] = dict(
        schema=10, waveform='ap_constant_velocity_pair', condition=condition,
        enabled=True, fixation=None, duration_s=94, direction='forward_backward',
        velocity_m_s=speed_cm_s / 100, ramp_s=1,
        baseline_interval_s=[0, 5], inter_motion_interval_s=[37, 57],
        post_motion_interval_s=[89, 94],
        motion_blocks=[
            dict(direction='forward', velocity_m_s=speed_cm_s / 100,
                 motion_interval_s=[5, 37], analysis_interval_s=[6, 36]),
            dict(direction='backward', velocity_m_s=-speed_cm_s / 100,
                 motion_interval_s=[57, 89], analysis_interval_s=[58, 88]),
        ],
    )
    LABELS[f'等速並進 前→後 {speed_cm_s:g} cm/s（各30秒・間隔20秒・全94秒）'] = condition
    FILENAMES[condition] = f'94s_ap_constant_{speed_label}cm_s_forward_backward'
