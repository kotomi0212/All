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
            schema=18, waveform='ap_position_stepped_sine', condition=condition,
            enabled=True, fixation=None, duration_s=time_s, direction=direction,
            velocity_amplitude_m_s=speed_m_s, ramp_s=RAMP_S,
            transition_shape='quintic_velocity_bounded',
            cycles_per_frequency=CYCLES_PER_FREQUENCY, frequency_blocks=blocks,
        )
        label = f'段階正弦波 {direction.upper()} ±{speed_cm_s} cm/s（p-p {2 * speed_cm_s} cm/s）'
        band = f'{frequencies[0]:.1f}→{frequencies[-1]:.1f} Hz'
        LABELS[f'{label} {band}・各{CYCLES_PER_FREQUENCY}周期'] = condition
        FILENAMES[condition] = f'ap_stepped_sine_{speed_cm_s}cm_s_5cycles_{direction}'

for direction in ('up', 'down'):
    FILENAMES[f'study_ap_stepped_sine_{direction}'] = f'ap_stepped_sine_5cycles_{direction}'
    FILENAMES[f'study_ap_sine_sweep_{direction}'] = f'200s_ap_sine_sweep_{direction}'

for speed_cm_s in (10, 50):
    stem = f'ap_constant_{speed_cm_s}cm_s_forward_backward_rest100s'
    FILENAMES[f'study_{stem}'] = f'174s_{stem}'

# Keep old filename labels so previously recorded trials remain exportable.
for speed in (1, 5, 10, 50, 100, 500):
    FILENAMES[f'study_ap_constant_{speed}cm_s_forward_backward'] = f'94s_ap_constant_{speed}cm_s_forward_backward'

for speed_cm_s, rest_s in ((5, 30), (10, 30), (50, 30), (100, 30), (500, 30)):
    speed_label = f'{speed_cm_s:g}'
    condition = f'study_ap_constant_{speed_label}cm_s_forward_backward'
    suffix = f'_rest{rest_s}s' if rest_s != 20 else ''
    condition += suffix
    ramp_s = 1
    steady_s = 30
    baseline_s = 5
    leg_s = 2 * ramp_s + steady_s
    forward_start = baseline_s
    forward_end = forward_start + leg_s
    backward_start = forward_end + rest_s
    backward_end = backward_start + leg_s
    duration_s = backward_end + baseline_s
    PROFILES[condition] = dict(
        schema=10, waveform='ap_constant_velocity_pair', condition=condition,
        enabled=True, fixation=None, duration_s=duration_s, direction='forward_backward',
        velocity_m_s=speed_cm_s / 100, ramp_s=ramp_s,
        baseline_interval_s=[0, forward_start],
        inter_motion_interval_s=[forward_end, backward_start],
        post_motion_interval_s=[backward_end, duration_s],
        motion_blocks=[
            dict(direction='forward', velocity_m_s=speed_cm_s / 100,
                 motion_interval_s=[forward_start, forward_end],
                 analysis_interval_s=[forward_start + ramp_s, forward_end - ramp_s]),
            dict(direction='backward', velocity_m_s=-speed_cm_s / 100,
                 motion_interval_s=[backward_start, backward_end],
                 analysis_interval_s=[backward_start + ramp_s, backward_end - ramp_s]),
        ],
    )
    if rest_s == 20:
        label = f'等速並進 前→後 {speed_label} cm/s（各30秒・間隔20秒・全94秒）'
    else:
        label = f'等速並進 {speed_label} cm/s（前進→静止{rest_s}秒→後退・全{duration_s}秒）'
    LABELS[label] = condition
    FILENAMES[condition] = f'{duration_s}s_ap_constant_{speed_label}cm_s_forward_backward{suffix}'
