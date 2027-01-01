"""Software integration only; does not load or operate measurement hardware."""
import asyncio
import csv
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from urllib.request import urlopen
from websockets.asyncio.client import connect

def free_port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]

class FixationSyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_profiles_and_per_trial_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'session';http,ws=free_port(),free_port()
            process=subprocess.Popen([sys.executable,'-m','research_sync.server','--output',str(output),'--http-port',str(http),'--ws-port',str(ws),'--token','test','--allow-desktop-simulation'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            async def receive(socket,kind):
                while True:
                    msg=json.loads(await asyncio.wait_for(socket.recv(),5))
                    if msg['type']==kind:return msg
            try:
                for i in range(60):
                    try:quest=await connect(f'ws://127.0.0.1:{ws}');break
                    except OSError:await asyncio.sleep(.1)
                else:self.fail('Server did not start')
                async with quest:
                    await quest.send(json.dumps(dict(role='quest',token='test',client_version='pc-control-v20',white_wall=True,dot_room=True)))
                    self.assertFalse((await receive(quest,'config'))['vendor_enabled'])
                    from .study_stimuli import available_conditions
                    with urlopen(f'http://127.0.0.1:{http}/operator.html',timeout=5) as response:
                        html=response.read().decode('utf-8')
                    options=re.search(r'<select id="condition">(.*?)</select>',html).group(1)
                    self.assertEqual(re.findall(r'<option value="([^"]+)"[^>]*>',options),list(available_conditions().values()))
                    self.assertNotIn('<option value="corridor">',html)
                    self.assertIn('<option value="dot_room" selected>',html)
                    with urlopen(f'http://127.0.0.1:{http}/corridor-scene.js',timeout=5) as response:
                        self.assertIn(b'window.CorridorScene',response.read())
                    with urlopen(f'http://127.0.0.1:{http}/dot-room-scene.js',timeout=5) as response:
                        self.assertIn(b'window.DotRoomScene',response.read())
                    async with connect(f'ws://127.0.0.1:{ws}') as operator:
                        await operator.send(json.dumps(dict(role='operator',token='test',subscribe_status=True)));await receive(operator,'config')
                        from .control_app import ControlApp
                        ControlApp.check_server(await receive(operator,'system_status'),True)
                        # Fixed-point trials must not start before an explicit height capture.
                        await operator.send(json.dumps(dict(type='start',condition='dot',start_delay_s=3)))
                        self.assertIn('目線高さ', (await receive(operator,'error'))['message'])
                        await operator.send(json.dumps(dict(type='capture_height')))
                        request=await receive(quest,'capture_height')
                        await quest.send(json.dumps(dict(type='height_result',request_id=request['request_id'],ok=True,height_m=1.55,q_s=1)))
                        async with asyncio.timeout(5):
                            while (await receive(operator,'system_status'))['eye_height_m'] is None:pass
                        for axis,step,x,y in [('y',-1,0,-1),('x',-1,-1,-1),('x',1,0,-1),('x',1,1,-1),('y',1,1,0),('y',0,0,0)]:
                            await operator.send(json.dumps(dict(type='adjust_aperture',axis=axis,step_cm=step)))
                            update=await receive(quest,'aperture_offset')
                            self.assertEqual((update['x_cm'],update['offset_cm'],update['height_m']),(x,y,1.55))
                        await operator.send(json.dumps(dict(type='start',condition='pilot_five_x2',start_delay_s=3)))
                        self.assertIn('上限', (await receive(operator,'error'))['message'])
                        await operator.send(json.dumps(dict(type='start',environment='dot_room',
                            condition='study_ap_constant_50cm_s_forward_backward_rest30s')))
                        self.assertIn('後壁', (await receive(operator,'error'))['message'])
                        from .band_sweeps import PROFILES as BAND_PROFILES
                        from .experiment_stimuli import PROFILES as EXPERIMENT_PROFILES
                        for condition in ('dot','none','spinner','multicosine','pilot_single_x1','pilot_single_x3','pilot_five_x1','pilot_five_x1p4','pilot_rest','study_multicosine10','corridor_pitch_10deg_s','corridor_pitch_50deg_s','corridor_roll_10deg_s',*BAND_PROFILES,*EXPERIMENT_PROFILES,'white_world_locked','white_head_locked','dots_world_locked','dots_head_locked'):
                            environment=(
                                'white_wall' if condition.startswith(('white_','dots_')) else
                                'grid_near' if condition=='pilot_rest' else
                                'dot_room' if condition.startswith('study_pilot_') or condition=='study_ap_stepped_sine_10cm_s_up' else
                                'corridor' if condition.endswith('_rest30s') else 'grid')
                            if condition in ('white_world_locked','dots_world_locked'):
                                await operator.send(json.dumps(dict(type='capture_height',environment=environment,condition=condition)))
                                preview=(await receive(quest,'config'))['stimulus']
                                self.assertEqual(preview['scene']['environment'],'white_wall')
                                self.assertEqual(preview['scene']['whiteWall'].get('surface'),'dots' if condition.startswith('dots_') else None)
                                request=await receive(quest,'capture_height')
                                await quest.send(json.dumps(dict(type='height_result',request_id=request['request_id'],ok=True,height_m=1.55,q_s=1)))
                                await asyncio.sleep(.15)
                                for axis in (('x','y') if condition=='white_world_locked' else ()):
                                    await operator.send(json.dumps(dict(type='adjust_aperture',axis=axis,step_cm=-1)))
                                    update=await receive(quest,'red_offset')
                                    self.assertEqual(update['x_cm'],-1)
                            await operator.send(json.dumps(dict(type='start',condition=condition,environment=environment,start_delay_s=3,participant=dict(subject='A',height_cm=170,trial_number=5))))
                            config=(await receive(quest,'config'))['stimulus'];command=await receive(quest,'start');identifier=command['trial_id']
                            self.assertEqual(config['condition'],condition)
                            self.assertEqual(config['post_recording_s'],10)
                            self.assertEqual(config['scene']['environment'],'corridor' if condition.startswith(('corridor_roll','corridor_pitch')) else environment)
                            if environment=='corridor':
                                self.assertEqual(config['scene']['corridor']['widthM'],4)
                            if environment=='white_wall':
                                self.assertEqual((config['red_x_cm'],config['red_y_cm']),(-1,-1))
                            if condition.startswith('white_'):
                                self.assertIsNone(config['eye_height_m'])
                                await quest.send(json.dumps(dict(type='trial_height',trial_id=identifier,height_m=1.49,q_s=1.9)))
                                config.update(eye_height_m=1.49,eye_height_q_s=1.9)
                            elif environment in ('dot_room','white_wall') or condition in ('dot','spinner'):
                                self.assertEqual(config['eye_height_q_s'],1)
                                self.assertEqual(config['eye_height_m'],1.55)
                            self.assertEqual(config['scene']['frontWallDistanceM'],{'grid_near':1.5,'dot_room':1}.get(environment,3))
                            if environment=='white_wall':
                                self.assertEqual(config['scene']['whiteWall']['lock'],condition.split('_',1)[1])
                                self.assertEqual(config['scene']['whiteWall'].get('surface'),'dots' if condition.startswith('dots_') else None)
                            if environment in ('white_wall','dot_room'):
                                room=config['scene']['dotRoom']
                                self.assertEqual((room['widthM'],room['heightM'],room['depthM'],room['apertureDiameterDeg']),(6,3,7,20))
                                self.assertIsNone(config['fixation'])
                            self.assertEqual(config['scene']['gridSpacingM'],.5)
                            self.assertEqual(config['scene']['gridLineWidthM'],.05 if environment=='grid_near' else .005859375)
                            await operator.send(json.dumps(dict(type='capture_height')))
                            await receive(operator,'error')
                            expected_duration = 300 if condition == 'study_sweep300' else (
                                90 if condition in ('multicosine','study_sweep90') else
                                40 if condition.startswith('pilot_single') else
                                100 if condition.startswith(('white_','dots_','pilot_five')) or condition in ('pilot_rest','study_multicosine10') or condition in BAND_PROFILES else 30)
                            if condition in EXPERIMENT_PROFILES:
                                expected_duration = EXPERIMENT_PROFILES[condition]['duration_s']
                            if condition.startswith('corridor_roll'):
                                expected_duration=38 if condition=='corridor_roll_10deg_s' else 9.2
                                self.assertEqual(config['roll_axis_height_m'],1.55)
                            if condition.startswith('corridor_pitch'):
                                expected_duration=106 if condition.endswith('10deg_s') else 48.4
                                self.assertEqual(config['pitch_axis_height_m'],0)
                                self.assertFalse(config['scene']['corridor']['floor'])
                                self.assertEqual(config['scene']['corridor']['surface'],'grid')
                                self.assertFalse(config['scene']['corridor']['ceiling'])
                                self.assertTrue(config['scene']['corridor']['sideWalls'])
                                self.assertFalse(config['scene']['corridor']['shell'])
                                self.assertEqual(config['scene']['corridor']['axisHeightM'],0)
                                self.assertEqual(config['scene']['corridor']['shape'],'wheel')
                                self.assertEqual(config['scene']['corridor']['radiusM'],15)
                                self.assertEqual(config['scene']['corridor']['widthM'],6)
                                self.assertEqual(config['scene']['corridor']['gridSpacingM'],1)
                            self.assertEqual(config['duration_s'], expected_duration)
                            self.assertEqual(command['duration_s'], expected_duration)
                            if condition == 'pilot_rest':
                                self.assertEqual(config['analysis_interval_s'], [0, 100])
                            await quest.send(json.dumps(dict(type='received',trial_id=identifier,q_receive_s=1)))
                            for k in range(12):
                                q=k*.25;await quest.send(json.dumps(dict(type='probe',q1=q,p2=q+100,p3=q+100.001,q4=q+.003)))
                            frame=dict(type='frame',trial_id=identifier,q_apply_s=2,elapsed_s=1,ap_m=.01,ap_m_s=.02,ap_m_s2=.03,state='software-transform',condition=condition,fixation_anchor=[0,1.55,-2.5] if condition in ('dot','spinner') else None)
                            if condition.startswith('corridor_roll'):frame.update(ap_m=0,ap_m_s=0,ap_m_s2=0,roll_deg=1.875,roll_deg_s=6)
                            if condition.startswith('corridor_pitch'):frame.update(ap_m=0,ap_m_s=0,ap_m_s2=0,pitch_deg=1.875,pitch_deg_s=6)
                            await quest.send(json.dumps(frame))
                            await quest.send(json.dumps(dict(type='ended',trial_id=identifier,reason='complete')))
                            await receive(quest,'status')
                            directory=output/'trials'/identifier
                            meta=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
                            self.assertEqual(meta['participant'],dict(subject='A',height_cm=170.,trial_number=5));self.assertEqual(meta['stimulus'],config);self.assertIsNotNone(meta['quest_clock'])
                            self.assertEqual(meta['scene'],config['scene'])
                            with (directory/'quest.csv').open(encoding='utf-8-sig') as stream:row=next(csv.DictReader(stream))
                            self.assertEqual(row['visual_condition'],condition);self.assertNotEqual(row['pc_mapped_time_s'],'')
                            if condition in ('dot','spinner'):self.assertEqual(float(row['fixation_anchor_y_m']),1.55)
                            if condition.startswith('corridor_roll'):
                                self.assertEqual(float(row['roll_deg']),1.875)
                                self.assertEqual(float(row['roll_deg_s']),6)
                            else:self.assertNotIn('roll_deg',row)
                            if condition.startswith('corridor_pitch'):
                                self.assertEqual(float(row['pitch_deg']),1.875)
                                self.assertEqual(float(row['pitch_deg_s']),6)
                            else:self.assertNotIn('pitch_deg',row)
                        await operator.send(json.dumps(dict(type='shutdown')))
                await asyncio.to_thread(process.wait,10)
                self.assertEqual(process.returncode,0)
            finally:
                if process.poll() is None:process.terminate();await asyncio.to_thread(process.wait,10)
