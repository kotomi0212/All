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
        start = RAMP_S
        for frequency in frequencies:
            end = start + CYCLES_PER_FREQUENCY / frequency
            blocks.append(dict(
                frequency_hz=frequency, analysis_interval_s=[start, end],
                displacement_amplitude_m=speed_m_s / (tau * frequency),
            ))
            start = end
        PROFILES[condition] = dict(
            schema=20, waveform='ap_position_stepped_sine', condition=condition,
            enabled=True, fixation=None, duration_s=start + RAMP_S, direction=direction,
            velocity_amplitude_m_s=speed_m_s, ramp_s=RAMP_S,
            transition_shape='zero_crossing',
            cycles_per_frequency=CYCLES_PER_FREQUENCY, frequency_blocks=blocks,
        )
        label = f'段階正弦波 {direction.upper()} ±{speed_cm_s} cm/s（p-p {2 * speed_cm_s} cm/s）'
        band = f'{frequencies[0]:.1f}→{frequencies[-1]:.1f} Hz'
        LABELS[f'{label} {band}・各{CYCLES_PER_FREQUENCY}周期'] = condition
        FILENAMES[condition] = f'ap_stepped_sine_{speed_cm_s}cm_s_5cycles_{direction}'

for direction in ('up', 'down'):
    FILENAMES[f'study_ap_stepped_sine_{direction}'] = f'ap_stepped_sine_5cycles_{direction}'
    FILENAMES[f'study_ap_sine_sweep_{direction}'] = f'200s_ap_sine_sweep_{direction}'

# Keep the pilot conditions separate from the existing five-cycle protocols.
SINGLE_CYCLES = 15
STEPPED_CYCLES = 10
PILOT_TRANSITION_S = 2.5


def register_pilot_sine(stem, label, frequencies, cycles, transition_s=PILOT_TRANSITION_S):
    condition = f'study_{stem}'
    # transition_s is one duration for every transition or one duration per transition.
    gaps = list(transition_s) if isinstance(transition_s, (list, tuple)) else [transition_s] * (len(frequencies) - 1)
    blocks = []
    transitions = []
    start = 0
    for index, frequency in enumerate(frequencies):
        end = start + cycles / frequency
        blocks.append(dict(frequency_hz=frequency, analysis_interval_s=[start, end],
                           displacement_amplitude_m=.20 / (tau * frequency)))
        if index < len(frequencies) - 1:
            start = end + gaps[index]
            transitions.append([end, start])
    PROFILES[condition] = dict(
        schema=21, waveform='ap_velocity_sine', condition=condition, enabled=True,
        fixation=None, duration_s=end, velocity_amplitude_m_s=.20,
        initial_phase_rad=0, initial_position_m=0, cycles_per_frequency=cycles,
        frequency_blocks=blocks,
    )
    if transitions:
        PROFILES[condition].update(
            transition_shape='half_cosine_frequency',
            transition_duration_s=gaps[0] if len(set(gaps)) == 1 else gaps,
            transition_intervals_s=transitions, hold_final_position=True,
            return_to_baseline_after_recording=True,
        )
    LABELS[label] = condition
    FILENAMES[condition] = stem


for frequency in FREQUENCIES_HZ:
    # Preserve filenames for earlier recordings.
    old_stem = f'pilot_ap_single_sine_20cm_s_{frequency:.1f}hz_10cycles'
    FILENAMES[f'study_{old_stem}'] = old_stem
    register_pilot_sine(
        f'pilot_ap_single_sine_20cm_s_{frequency:.1f}hz_{SINGLE_CYCLES}cycles',
        f'予備① 単一正弦波 {frequency:.1f} Hz・±20 cm/s・{SINGLE_CYCLES}周期', (frequency,), SINGLE_CYCLES,
    )

for direction, frequencies in (('up', FREQUENCIES_HZ), ('down', FREQUENCIES_HZ[::-1])):
    band = f'{frequencies[0]:.1f}→{frequencies[-1]:.1f} Hz'
    register_pilot_sine(
        f'pilot_ap_stepped_sine_20cm_s_{STEPPED_CYCLES}cycles_{direction}',
        f'予備② 段階正弦波 {direction.upper()} {band}・±20 cm/s・各{STEPPED_CYCLES}周期・遷移2.5秒',
        frequencies, STEPPED_CYCLES,
    )

PAIR_FREQUENCIES_HZ = (.2, .4)
# The half-cosine sweep advances by one full cycle at its mean frequency.
# Both plateaus begin and end at zero velocity with the same carrier phase.
PAIR_TRANSITION_S = 2 / sum(PAIR_FREQUENCIES_HZ)
for direction, frequencies in (('up', PAIR_FREQUENCIES_HZ), ('down', PAIR_FREQUENCIES_HZ[::-1])):
    band = f'{frequencies[0]:.1f}→{frequencies[-1]:.1f} Hz'
    register_pilot_sine(
        f'pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_{direction}',
        f'予備③ {band}・±20 cm/s・各5周期・遷移3.33秒',
        frequencies, 5, transition_s=PAIR_TRANSITION_S,
    )

# Main-experiment sweep 0.1 -> 0.5 Hz. As in the 0.2 -> 0.4 Hz pilot, every half-cosine
# transition lasts one cycle at the mean of its neighbouring frequencies, 2 / (f0 + f1),
# so each plateau starts at zero velocity with the same carrier phase.
MAIN_CYCLES = 5
MAIN_TRANSITIONS_S = [2 / (f0 + f1) for f0, f1 in zip(FREQUENCIES_HZ, FREQUENCIES_HZ[1:])]
register_pilot_sine(
    f'pilot_ap_0.1_0.5hz_sweep_20cm_s_{MAIN_CYCLES}cycles_up',
    f'本実験 0.1→0.5 Hz UP・±20 cm/s・各{MAIN_CYCLES}周期・遷移は隣接周波数の平均周期（6.67/4.00/2.86/2.22秒）',
    FREQUENCIES_HZ, MAIN_CYCLES, transition_s=MAIN_TRANSITIONS_S,
)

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
