"""Visual profiles for the existing synchronized acquisition service."""
import copy
import json
from pathlib import Path

# Trials shown in the 'white_wall' environment: 白壁 (white_*) or 点群壁 (dots_*, same room with dot-cloud surfaces and a blank 20° fixation aperture, no red dot).
WHITE_TRIALS = {
    '白壁＋赤点 ｜ 空間固定（静止100秒）': 'white_world_locked',
    '白壁＋赤点 ｜ 映像固定（頭部追従・100秒）': 'white_head_locked',
    '点群壁（無点領域を注視） ｜ 空間固定（静止100秒）': 'dots_world_locked',
    '点群壁（無点領域を注視） ｜ 映像固定（頭部追従・100秒）': 'dots_head_locked',
}

def wall_scene(scene, condition):
    """Set lock mode (and dot-cloud surfaces for dots_*) on a freshly loaded scene.json dict."""
    scene['whiteWall']['lock'] = 'head_locked' if str(condition).endswith('head_locked') else 'world_locked'
    if str(condition).startswith('dots_'):
        scene['whiteWall'].update(scene['dotWall'])
    return scene

def select_stimulus(default,condition):
    if condition in WHITE_TRIALS.values() or condition=='static_vr':
        result = select_stimulus(default, 'pilot_rest')
        result.update(condition=condition, fixation=None)
        return result
    if condition in ('corridor_pitch_10deg_s', 'corridor_pitch_50deg_s'):
        speed = 10 if condition == 'corridor_pitch_10deg_s' else 50
        leg = 360 / speed + 2
        return dict(schema=17, condition=condition, waveform='corridor_pitch_pair',
                    enabled=True, fixation=None, duration_s=2 * leg + 30,
                    pitch_speed_deg_s=speed, ramp_s=2, leg_duration_s=leg,
                    inter_motion_interval_s=[leg, leg + 30], pitch_axis_height_m=0, wheel_center_height_m=0,
                    wheel_radius_m=15, wheel_width_m=6, wheel_floor=False,
                    wheel_side_walls=True, wheel_shell=False, wheel_ceiling=False, wheel_surface='grid',
                    wheel_layout='side_discs_only_center_at_feet', rotation_order='positive_then_negative',
                    rotation_convention='positive: clockwise viewed from the participant right side')
    if condition in ('corridor_roll', 'corridor_roll_10deg_s', 'corridor_roll_50deg_s'):
        result=json.loads(Path(__file__).with_name('corridor_roll.json').read_text(encoding='utf-8'))
        if condition != 'corridor_roll':
            speed = 10 if condition == 'corridor_roll_10deg_s' else 50
            result.update(condition=condition, roll_speed_deg_s=speed,
                          duration_s=360 / speed + result['ramp_s'])
        return result
    if condition.startswith('study_'):
        from .study_stimuli import profile
        result=profile(condition)
        if not result.get('enabled'):raise ValueError('Stimulus is not enabled for acquisition')
        return result
    if condition.startswith('pilot_'):
        from .low_band import profile
        return profile(condition)
    if condition=='multicosine':
        result=copy.deepcopy(default);result['condition']=condition;result['fixation']=None
        return result
    if condition not in ('none','dot','spinner'):raise ValueError('Unknown visual condition')
    return dict(schema=3,waveform='fixation_single_sine',duration_s=30,condition=condition,
        frequency_hz=.2,ramp_s=3,target_velocity_peak_m_s=.1,
        fixation=dict(condition=condition,distance_m=2.5,point_radius_m=.025,spinner_radius_m=.065,spinner_rate_hz=1),
        timing_note='Same Quest/PC clock probes and force capture path as the 90 second trial')
