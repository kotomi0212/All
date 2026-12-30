"""Verify selectable profiles, renderer parity and measurement UI catalogue."""
import json
from pathlib import Path
import subprocess
import unittest
import numpy as np
from .study_stimuli import ROOT,LABELS,profile,available_conditions
from .experiment_stimuli import PROFILES as EXPERIMENT_PROFILES
from .trial_stimuli import select_stimulus
from .named_recording import STIMULI
from .low_band import evaluate

class StudyStimuliTests(unittest.TestCase):
    def test_band_sweep_profiles_and_independent_copies(self):
        from .band_sweeps import PROFILES, EDGES
        self.assertEqual(len(PROFILES),6)
        for name in PROFILES:
            c=select_stimulus({},name)
            self.assertEqual(c['duration_s'],100)
            self.assertEqual(c['analysis_interval_s'],[10,95])
            self.assertEqual(c['onset_s']+c['sweep_s']+c['offset_s'],100)
            self.assertNotIn(name,available_conditions().values())
            self.assertIn(name,STIMULI)
            self.assertEqual(c,json.loads((ROOT/f'{name}.json').read_text(encoding='utf-8')))
            c['analysis_interval_s'][0]=0
            self.assertEqual(profile(name)['analysis_interval_s'],[10,95])
        self.assertAlmostEqual(EDGES[-1],.5)
        self.assertAlmostEqual(EDGES[1]/EDGES[0],EDGES[3]/EDGES[2])
        for old in ('study_sweep90','study_sweep300'):
            self.assertNotIn(old,available_conditions().values())
            with self.assertRaises(ValueError):select_stimulus({},old)
    def test_new_profiles_and_enabled_catalogue(self):
        conditions=available_conditions()
        expected = [f'study_pilot_ap_single_sine_20cm_s_{f:.1f}hz_15cycles' for f in (.1,.2,.3,.4,.5)]
        for key in expected:
            stem = key.removeprefix('study_')
            self.assertEqual(STIMULI[key], stem)
            self.assertEqual(STIMULI[key.replace('15cycles','10cycles')], stem.replace('15cycles','10cycles'))
        expected += [f'study_pilot_ap_0.2_0.4hz_sweep_20cm_s_5cycles_{d}' for d in ('up','down')]
        expected += ['study_pilot_ap_0.1_0.5hz_sweep_20cm_s_5cycles_up']
        expected += ['study_bandlimited_005_05hz_equal_velocity_30cm']
        self.assertEqual(list(conditions.values()), expected)
        for condition in (*EXPERIMENT_PROFILES, *LABELS.values()):
            c=select_stimulus({},condition)
            self.assertTrue(c['enabled']);self.assertIn(condition,STIMULI)
        self.assertTrue(select_stimulus({},'pilot_rest')['enabled'])
        self.assertFalse(any('constant_1cm_s_' in c for c in conditions.values()))
        for speed in (5, 10, 50, 100, 500):
            c = select_stimulus({}, f'study_ap_constant_{speed}cm_s_forward_backward_rest30s')
            self.assertEqual(c['inter_motion_interval_s'], [37, 67])
        for direction in ('up','down'):
            for waveform in ('sine_sweep', 'stepped_sine'):
                retired = f'study_ap_{waveform}_{direction}'
                self.assertNotIn(retired, conditions.values())
                self.assertIn(retired, STIMULI)
            for speed_cm_s in (5, 10):
                condition = f'study_ap_stepped_sine_{speed_cm_s}cm_s_{direction}'
                self.assertNotIn(condition, conditions.values())
                self.assertEqual(profile(condition)['velocity_amplitude_m_s'], speed_cm_s / 100)

    def test_corridor_roll_speed_variants(self):
        for speed, duration in ((10, 38), (50, 9.2)):
            condition = f'corridor_roll_{speed}deg_s'
            c = select_stimulus({}, condition)
            self.assertNotIn(condition,available_conditions().values())
            self.assertIn(condition, STIMULI)
            self.assertEqual(c['roll_speed_deg_s'], speed)
            self.assertEqual(c['duration_s'], duration)
            self.assertEqual(c['ramp_s'], 2)
            code = "const {evaluate}=require('./research_sync/waveform.js');const c=JSON.parse(process.argv[1]);console.log(JSON.stringify([evaluate(0,c),evaluate(2,c),evaluate(c.duration_s,c)]));"
            start, plateau, end = json.loads(subprocess.check_output(
                ['node', '-e', code, json.dumps(c)], text=True))
            self.assertEqual(start['roll_deg_s'], 0)
            self.assertEqual(plateau['roll_deg_s'], speed)
            self.assertAlmostEqual(end['roll_deg'], 360)
            self.assertEqual(end['roll_deg_s'], 0)
            self.assertEqual(end['x'], 0)

    def test_pitch_pair(self):
        for speed, leg, duration in ((10, 38, 106), (50, 9.2, 48.4)):
            condition=f'corridor_pitch_{speed}deg_s'
            c=select_stimulus({},condition)
            self.assertNotIn(condition,available_conditions().values())
            self.assertIn(condition,STIMULI)
            self.assertEqual(c['duration_s'],duration)
            self.assertEqual(c['wheel_radius_m'],15)
            self.assertEqual(c['wheel_width_m'],6)
            self.assertFalse(c['wheel_floor'])
            self.assertFalse(c['wheel_ceiling'])
            self.assertTrue(c['wheel_side_walls'])
            self.assertFalse(c['wheel_shell'])
            self.assertEqual(c['wheel_surface'],'grid')
            self.assertEqual(c['pitch_axis_height_m'],0)
            self.assertEqual(c['wheel_center_height_m'],0)
            self.assertEqual(c['inter_motion_interval_s'],[leg,leg+30])
            times=[0,2,leg,leg+15,leg+30,leg+32,duration,duration+10]
            code="const {evaluate}=require('./research_sync/waveform.js');const [c,t]=JSON.parse(process.argv[1]);console.log(JSON.stringify(t.map(x=>evaluate(x,c))));"
            values=json.loads(subprocess.check_output(['node','-e',code,json.dumps([c,times])],text=True))
            self.assertEqual(values[1]['pitch_deg_s'],speed)
            self.assertAlmostEqual(values[2]['pitch_deg'],360)
            self.assertEqual(values[3]['pitch_deg_s'],0)
            self.assertAlmostEqual(values[3]['pitch_deg'],360)
            self.assertEqual(values[5]['pitch_deg_s'],-speed)
            self.assertAlmostEqual(values[-1]['pitch_deg'],0)
            self.assertEqual(values[-1]['pitch_deg_s'],0)
            for v in values:
                self.assertNotIn('roll_deg',v)
                self.assertEqual([v[k] for k in ('x','v','a')],[0,0,0])

    def test_experiment_waveforms(self):
        step_s = 5e-7
        code = """
const fs = require('fs'), {evaluate} = require('./research_sync/waveform.js');
const {c,t,h} = JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(t.map(time => [time-h,time,time+h].map(
    sample => Object.values(evaluate(sample,c))))));
"""
        for condition in EXPERIMENT_PROFILES:
            with self.subTest(condition=condition):
                c = select_stimulus({}, condition)
                T = c['duration_s']
                blocks = c.get('frequency_blocks', [])
                boundaries = [v for b in blocks for v in b['analysis_interval_s']]
                times = np.unique(np.r_[np.arange(0, T, .01), boundaries, T])
                result = subprocess.run(['node','-e',code], input=json.dumps(dict(c=c,t=times.tolist(),h=step_s)),
                                        text=True,capture_output=True,check=True,cwd=ROOT.parents[1])
                before, actual, after = np.array(json.loads(result.stdout)).transpose(1,0,2)
                self.assertTrue(np.isfinite(actual).all())
                np.testing.assert_allclose((after[:,0]-before[:,0])/(2 * step_s), actual[:,1], atol=1e-7)
                if c['waveform'] == 'ap_velocity_sine':
                    # No trial-edge ramps in the approved velocity waveform.
                    np.testing.assert_allclose((after[1:-1,1]-before[1:-1,1])/(2 * step_s),
                                               actual[1:-1,2], atol=2e-7)
                    self.check_pilot_velocity_sine(c, times, actual)
                    continue
                np.testing.assert_array_equal(actual[[0,-1]], 0)
                # At C2 joins, different one-sided jerks give O(h) finite-difference error.
                np.testing.assert_allclose((after[:,1]-before[:,1])/(2 * step_s),
                                           actual[:,2], atol=2e-7)
                if c['waveform'] == 'ap_constant_velocity_pair':
                    speed = c['velocity_m_s']
                    rest_30s = condition.endswith('_rest30s')
                    rest_end = 67 if rest_30s else 57
                    self.assertEqual(c['inter_motion_interval_s'], [37, rest_end])
                    self.assertEqual(T, 104 if rest_30s else 94)
                    if rest_30s:
                        self.assertIn(speed, (.05, .10, .50, 1, 5))
                        self.assertEqual(c['motion_blocks'][1]['analysis_interval_s'], [68, 98])
                    self.assertLessEqual(np.max(abs(actual[:,1])), speed+1e-12)
                    for block in c['motion_blocks']:
                        start,end=block['analysis_interval_s']
                        self.assertEqual(end-start,30)
                        np.testing.assert_array_equal(actual[(times>=start)&(times<=end),1],block['velocity_m_s'])
                    hold=actual[(times>=37)&(times<=rest_end)]
                    np.testing.assert_allclose(hold,np.broadcast_to([speed*31,0,0],hold.shape))
                    first=actual[(times>=5)&(times<=37),1:]
                    second=actual[(times>=rest_end)&(times<=rest_end+32),1:]
                    np.testing.assert_allclose(first,-second,atol=1e-12)
                else:
                    frequencies = [.1, .2, .3, .4, .5]
                    speed = c['velocity_amplitude_m_s']
                    self.assertLessEqual(np.max(abs(actual[:,1])), speed + 1e-12)
                    if c['direction'] == 'down':
                        frequencies.reverse()
                    self.assertEqual([b['frequency_hz'] for b in blocks], frequencies)
                    self.assertEqual(c['cycles_per_frequency'], 5)
                    self.assertEqual(c['transition_shape'], 'zero_crossing')
                    for current, following in zip(blocks, blocks[1:]):
                        self.assertEqual(current['analysis_interval_s'][1],
                                         following['analysis_interval_s'][0])
                    np.testing.assert_allclose(actual[np.isin(times,boundaries)],
                                               np.tile([0, speed, 0], (len(blocks)+1, 1)), atol=1e-12)
                    self.assertEqual(blocks[0]['analysis_interval_s'][0], c['ramp_s'])
                    for block in blocks:
                        f = block['frequency_hz']
                        start, end = block['analysis_interval_s']
                        self.assertAlmostEqual((end-start)*f, 5)
                        mask = (times>=start)&(times<end)
                        omega = 2*np.pi*f
                        sine = np.sin(omega*(times[mask]-start))
                        np.testing.assert_allclose(actual[mask,0], speed / omega * sine, atol=1e-12)
                        cosine = np.cos(omega * (times[mask] - start))
                        np.testing.assert_allclose(actual[mask,1], speed * cosine, atol=1e-12)
                        np.testing.assert_allclose(actual[mask,2], -speed * omega * sine, atol=1e-12)
                    self.assertEqual(T, blocks[-1]['analysis_interval_s'][1] + c['ramp_s'])

    def check_pilot_velocity_sine(self, c, times, actual):
        blocks = c['frequency_blocks']
        main = '0.1_0.5hz_sweep' in c['condition']
        cycles = 5 if main else {1: 15, 2: 5, 5: 10}[len(blocks)]
        self.assertEqual(c['cycles_per_frequency'], cycles)
        self.assertEqual(c['velocity_amplitude_m_s'], .20)
        np.testing.assert_array_equal(actual[[0, -1], 1:], 0)
        self.assertAlmostEqual(np.max(np.abs(actual[:, 1])), .20, delta=3e-5)
        if len(blocks) == 1:
            freq = blocks[0]['frequency_hz']
            self.assertAlmostEqual(c['duration_s'], 15 / freq)
            self.assertEqual(blocks[0]['analysis_interval_s'], [0, c['duration_s']])
            np.testing.assert_allclose(actual[:, 1], .20 * np.sin(2 * np.pi * freq * times), atol=1e-12)
            np.testing.assert_array_equal(actual[[0, -1], 0], 0)
            return

        pair = len(blocks) == 2
        frequencies = [.2, .4] if pair else [.1, .2, .3, .4, .5]
        transition_s = 10 / 3 if pair else 2.5
        if main:
            transition_s = [2 / (a + b) for a, b in zip(frequencies, frequencies[1:])]
        if c['condition'].endswith('_down'):
            frequencies.reverse()
        self.assertEqual([b['frequency_hz'] for b in blocks], frequencies)
        self.assertEqual(c['transition_shape'], 'half_cosine_frequency')
        if main:
            self.assertAlmostEqual(c['duration_s'], sum(5 / f for f in frequencies) + sum(transition_s))
            np.testing.assert_allclose(c['transition_duration_s'], transition_s)
        else:
            self.assertAlmostEqual(c['duration_s'], 37.5 + 10 / 3 if pair else 238 + 1 / 3)
            self.assertAlmostEqual(c['transition_duration_s'], transition_s)
        phase_cycles = 0
        for index, block in enumerate(blocks):
            start, end = block['analysis_interval_s']
            freq = frequencies[index]
            self.assertAlmostEqual((end - start) * freq, cycles)
            plateau = (times >= start) & (times <= end)
            phase = phase_cycles + freq * (times[plateau] - start)
            np.testing.assert_allclose(actual[plateau, 1], .20 * np.sin(2 * np.pi * phase), atol=1e-12)
            if index == len(blocks) - 1:
                break
            next_start = blocks[index + 1]['analysis_interval_s'][0]
            self.assertEqual(c['transition_intervals_s'][index], [end, next_start])
            duration = transition_s[index] if main else transition_s
            self.assertAlmostEqual(next_start - end, duration)
            transition = (times >= end) & (times <= next_start)
            elapsed = times[transition] - end
            delta = frequencies[index + 1] - freq
            phase = phase_cycles + freq * elapsed + delta / 2 * (
                elapsed - duration / np.pi * np.sin(np.pi * elapsed / duration))
            np.testing.assert_allclose(actual[transition, 1], .20 * np.sin(2 * np.pi * phase), atol=1e-12)
            phase_cycles += (freq + delta / 2) * duration
            if main:
                # One cycle at the mean frequency: each plateau starts at the same carrier phase.
                self.assertAlmostEqual(phase_cycles - round(phase_cycles), 0)
        if main:
            self.assertAlmostEqual(actual[-1, 0], actual[times == blocks[-1]['analysis_interval_s'][0], 0].item())
            return
        if pair:
            self.assertAlmostEqual(phase_cycles, 1)
            self.assertAlmostEqual(actual[-1, 0], actual[times == blocks[-1]['analysis_interval_s'][0], 0].item())
            return
        expected_end = -.189979196089463 if c['condition'].endswith('_down') else .189979196089463
        self.assertAlmostEqual(actual[-1, 0], expected_end, places=12)

    def test_stepped_sine_legacy_bridges(self):
        c = select_stimulus({}, 'study_ap_stepped_sine_5cm_s_up')
        c['schema'] = 18
        c['transition_shape'] = 'quintic_velocity_bounded'
        for index, block in enumerate(c['frequency_blocks']):
            if index:
                start = c['frequency_blocks'][index-1]['analysis_interval_s'][1] + 2*c['ramp_s']
                block['analysis_interval_s'] = [start, start + c['cycles_per_frequency']/block['frequency_hz']]
        c['duration_s'] = c['frequency_blocks'][-1]['analysis_interval_s'][1] + c['ramp_s']
        end = c['frequency_blocks'][0]['analysis_interval_s'][1]
        times = [end + 1.5, end + 3, end + 4.5]
        legacy = dict(c)
        legacy.pop('transition_shape')
        code = "const fs=require('fs'),{evaluate}=require('./research_sync/waveform.js'),q=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(q.c.map(c=>q.t.map(t=>evaluate(t,c)))));"
        result = subprocess.run(['node', '-e', code], input=json.dumps(dict(c=[c,legacy],t=times)),
                                text=True,capture_output=True,check=True,cwd=ROOT.parents[1])
        modern, old = json.loads(result.stdout)
        # Independent reference points from the approved 6-second, 5 cm/s preview.
        expected = [[.0439453125, -.002734375, -.046875],
                    [0, -.04375, 0], [-.0439453125, -.002734375, .046875]]
        np.testing.assert_allclose([[v[k] for k in ('x','v','a')] for v in modern], expected, atol=1e-12)
        np.testing.assert_allclose([old[1][k] for k in ('x','v','a')], 0, atol=1e-12)

    def test_bandlimited_30cm_profile(self):
        condition='study_bandlimited_005_05hz_equal_velocity_30cm'
        c=profile(condition)
        self.assertTrue(c['enabled']);self.assertIn(condition,STIMULI);self.assertIn(condition,LABELS.values())
        self.assertEqual(len(c['frequencies_hz']),46);self.assertEqual(c['duration_s'],100)
        np.testing.assert_allclose(np.array(c['acceleration_components_m_s2'])/(2*np.pi*np.array(c['frequencies_hz'])),c['velocity_component_m_s'])
        x=evaluate(np.linspace(0,100,50001),c)[0]
        self.assertAlmostEqual(x.max()-x.min(),.30,places=4)

    def test_equal_velocity_profile_and_blocked_conditions(self):
        from .low_band import BASE_A, profile as pilot_profile
        condition='study_multicosine10_equal_velocity'
        c=profile(condition)
        self.assertTrue(c['enabled'])
        self.assertNotIn(condition,available_conditions().values())
        self.assertTrue(select_stimulus({},condition)['enabled'])
        self.assertEqual(len(c['frequencies_hz']),10)
        np.testing.assert_allclose(np.array(c['acceleration_components_m_s2'])/(2*np.pi*np.array(c['frequencies_hz'])),c['velocity_component_m_s'])
        self.assertAlmostEqual(c['maxima']['displacement_m']['value'],c['target_max_displacement_m'],places=7)
        self.assertIn(condition,STIMULI)
        for old in ('study_multicosine10_x4','study_five_x4'):
            self.assertNotIn(old,available_conditions().values())
            with self.assertRaises(ValueError):select_stimulus({},old)
        times=np.linspace(0,100,101)
        code="const fs=require('fs'),w=require('./research_sync/waveform.js'),q=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(q.t.map(t=>w.evaluate(t,q.c))));"
        result=subprocess.run(['node','-e',code],input=json.dumps(dict(c=c,t=times.tolist())),text=True,capture_output=True,check=True,cwd=ROOT.parents[1])
        js=np.array([[r[k] for k in ('x','v','a')] for r in json.loads(result.stdout)])
        np.testing.assert_allclose(js,np.array(evaluate(times,c)).T,atol=1e-10)
        for condition in ('pilot_five_x2','pilot_five_x3'):
            with self.assertRaises(ValueError):pilot_profile(condition)

    def test_browser_sweep_matches_independent_design_samples(self):
        c=json.loads((ROOT/'study_sweep90.json').read_text(encoding='utf-8'))
        reference=np.array(json.loads((ROOT/'verification_samples.json').read_text()))
        code="const fs=require('fs'),w=require('./research_sync/waveform.js'),q=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(q.t.map(t=>w.evaluate(t,q.c))));"
        result=subprocess.run(['node','-e',code],input=json.dumps(dict(c=c,t=reference[:,0].tolist())),text=True,capture_output=True,check=True,cwd=ROOT.parents[1])
        actual=np.array([[r[k] for k in ('x','v','a')] for r in json.loads(result.stdout)])
        np.testing.assert_allclose(actual,reference[:,1:],atol=2e-8,rtol=0)

    def test_multicosine_lines_and_browser_derivatives(self):
        c=profile('study_multicosine10');t=np.arange(10,90,.01)
        x,v,a=evaluate(t,c);bins=np.fft.rfftfreq(len(t),.01);s=2*abs(np.fft.rfft(a))/len(t)
        amps=s[np.rint(np.array(c['frequencies_hz'])*80).astype(int)]
        np.testing.assert_allclose(amps,c['acceleration_component_m_s2'],rtol=1e-10)
        self.assertEqual(len(c['frequencies_hz']),10)
        np.testing.assert_allclose(evaluate([0,100],c),0,atol=1e-12)
        code="const fs=require('fs'),w=require('./research_sync/waveform.js'),c=JSON.parse(fs.readFileSync(0,'utf8'));let worst=[0,0];for(let t=.013;t<89.99;t+=.137){const h=1e-5,l=w.evaluate(t-h,c),r=w.evaluate(t+h,c),s=w.evaluate(t,c);worst[0]=Math.max(worst[0],Math.abs((r.x-l.x)/(2*h)-s.v));worst[1]=Math.max(worst[1],Math.abs((r.v-l.v)/(2*h)-s.a));}console.log(JSON.stringify(worst));"
        result=subprocess.run(['node','-e',code],input=json.dumps(json.loads((ROOT/'study_sweep90.json').read_text(encoding='utf-8'))),text=True,capture_output=True,check=True,cwd=ROOT.parents[1])
        self.assertLess(max(json.loads(result.stdout)),1e-7)

if __name__=='__main__':unittest.main()
