import asyncio
import base64
import json
from pathlib import Path
import struct
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from websockets.asyncio.client import connect

from . import server
from .imu_quality import ExternalImuStream
from .test_fixation_sync import free_port


def raw_block(index, at, first, second):
    payload = struct.pack('<38H14h', *range(38), first, *([0] * 6), second, *([0] * 6))
    block = dict(kind='raw_block', block_index=index, pc_before_read_s=at,
                 pc_after_read_s=at, base64=base64.b64encode(payload).decode('ascii'))
    return json.dumps(block).encode('ascii')


class LiveImuTests(unittest.IsolatedAsyncioTestCase):
    def test_stream_ignores_force_and_partial_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'raw_blocks.jsonl'
            path.write_bytes(raw_block(0, 10, 0, 0) + b'\n')
            stream = ExternalImuStream(path, 2)
            self.assertEqual(stream.poll(10), 'all_zero')
            changing = raw_block(2, 11, 5, -4)
            with path.open('ab') as file:
                file.write(raw_block(1, 10.5, 5, 5) + b'\n' + changing[:20])
            self.assertEqual(stream.poll(11), 'constant')
            with path.open('ab') as file:
                file.write(changing[20:] + b'\n')
            self.assertEqual(stream.poll(11.1), 'receiving')
            with path.open('ab') as file:
                file.write(raw_block(3, 12.7, 0, 0) + b'\n')
            self.assertEqual(stream.poll(12.8), 'all_zero')
            self.assertEqual(stream.poll(14.3), 'no_data')

    async def test_start_without_imu_and_recording_after_signal_loss(self):
        attempts = []
        drop_signal = asyncio.Event()

        class FakeCapture:
            def __init__(self, vendor, output, batch, duration):
                self.output = output
                self.process = SimpleNamespace(returncode=None)
                self.batch = batch
                self.number = len(attempts) + 1
                attempts.append(self.number)

            async def start(self):
                self.output.mkdir(parents=True)
                metadata = dict(Frequency=100, Matome=self.batch,
                                ForceZero=dict(values=[0] * 12),
                                Prf=dict(values=[1] * 12), Npu=dict(values=[1] * 12),
                                Itf6x12=dict(values=[0] * 72))
                (self.output / 'device_parameters.json').write_text(json.dumps(metadata))
                raw = self.output / 'raw_blocks.jsonl'
                raw.touch()
                self.imu_stream = ExternalImuStream(raw, self.batch)

                async def capture():
                    with raw.open('ab', buffering=0) as stream:
                        index = 0
                        while True:
                            active = self.number in (1, 3, 4) and not drop_signal.is_set()
                            stream.write(raw_block(index, time.perf_counter(), 7 if active else 0,
                                                   -3 if active else 0) + b'\n')
                            index += 1
                            await asyncio.sleep(.02)

                self.task = asyncio.create_task(capture())
                return metadata

            async def stop(self):
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)
                self.process.returncode = 0

        async def receive(ws, kind, predicate=lambda message: True):
            while True:
                message = json.loads(await asyncio.wait_for(ws.recv(), 30))
                if message['type'] == kind and predicate(message):
                    return message

        async def send(ws, **message):
            await ws.send(json.dumps(message))

        with tempfile.TemporaryDirectory() as directory, patch.object(server, 'VendorCapture', FakeCapture), patch.object(server, 'vendor_present', return_value=True):
            output = Path(directory) / 'session'
            port = free_port()
            args = SimpleNamespace(output=output, token='test', http_port=0, ws_port=port, start_delay=3,
                                   allow_desktop_simulation=True, vendor_directory='fake', cert=None, key=None,
                                   stimulus='results/stimulus/stimulus.json')
            running = asyncio.create_task(server.run(args))
            try:
                await asyncio.sleep(.1)
                async with connect(f'ws://127.0.0.1:{port}') as operator:
                    await send(operator, role='operator', token='test', subscribe_status=True)
                    await send(operator, type='check_imu')
                    await receive(operator, 'system_status', lambda m: m['imu_status']=='receiving' and not m['busy'])
                    self.assertEqual(attempts, [1])
                    async with connect(f'ws://127.0.0.1:{port}') as quest:
                        await send(quest, role='quest', token='test', dot_room=True)
                        await receive(quest, 'config')
                        await send(operator, type='start', condition='pilot_rest')
                        start = await receive(quest, 'start')
                        await send(operator, type='set_preview', preview=True)
                        await receive(operator, 'error')
                        identifier = start['trial_id']
                        self.assertEqual(attempts, [1, 2])
                        trial = output / 'trials' / identifier
                        self.assertTrue((trial / 'combalance_raw' / 'raw_blocks.jsonl').exists())
                        await receive(operator, 'system_status', lambda m: m['phase']=='countdown' and m['imu_status']=='all_zero')
                        await asyncio.sleep(.3)
                        await send(quest, type='frame', trial_id=identifier, q_apply_s=2, elapsed_s=1,
                                   ap_m=0, ap_m_s=0, ap_m_s2=0, state='test', condition='pilot_rest')
                        await receive(operator, 'system_status', lambda m: m['phase']=='running')
                        # The second capture never receives a signal.
                        await receive(operator, 'system_status', lambda m: m['phase']=='running' and m['imu_status']=='all_zero')
                        await send(quest, type='ended', trial_id=identifier, reason='complete')
                        await receive(operator, 'system_status', lambda m: m['phase']=='complete')
                        metadata = json.loads((trial / 'metadata.json').read_text(encoding='utf-8'))
                        self.assertEqual(metadata['external_imu_quality']['live_transitions'][-1]['status'], 'all_zero')
                        self.assertTrue(metadata['external_imu_quality']['warning'])
                        await send(operator, type='start', condition='pilot_rest')
                        healthy = await receive(quest, 'start')
                        self.assertEqual(attempts, [1, 2, 3])
                        await receive(operator, 'system_status', lambda m: m['imu_status']=='receiving')
                        await send(operator, type='stop')
                        await receive(operator, 'system_status', lambda m: m['phase']=='stopped' and not m['busy'])
                        def quality(start):
                            path = output / 'trials' / start['trial_id'] / 'metadata.json'
                            return json.loads(path.read_text(encoding='utf-8'))['external_imu_quality']
                        self.assertIsNone(quality(healthy)['warning'])
                        await send(operator,type='set_preview',preview=True)
                        await receive(operator,'system_status',lambda m: not m['vendor_enabled'])
                        await send(operator,type='start',condition='pilot_rest',preview=True)
                        preview=await receive(quest,'start')
                        self.assertEqual(attempts,[1,2,3])
                        await send(operator,type='stop')
                        stopped=await receive(operator,'system_status',lambda m: m['phase']=='stopped' and not m['busy'])
                        self.assertEqual(Path(stopped['last_export']),output/'visual-preview'/preview['trial_id'])
                        await send(operator,type='set_preview',preview=False)
                        await receive(operator,'system_status',lambda m: m['vendor_enabled'])
                        await send(operator,type='start',condition='pilot_rest',preview=True)
                        await receive(operator,'error')
                        await send(operator, type='start', condition='pilot_rest')
                        interrupted = await receive(quest, 'start')
                        drop_signal.set()
                        await receive(operator, 'system_status', lambda m: m['imu_status']=='all_zero')
                        drop_signal.clear()
                        await receive(operator, 'system_status', lambda m: m['imu_status']=='receiving')
                        await send(operator, type='stop')
                        await receive(operator, 'system_status', lambda m: m['phase']=='stopped' and not m['busy'])
                        self.assertTrue(quality(interrupted)['warning'])
                        self.assertEqual([t['status'] for t in quality(interrupted)['live_transitions']],
                                         ['receiving', 'all_zero', 'receiving'])
                        events = [json.loads(line) for line in (output / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
                        self.assertEqual(sum(event['kind']=='command_start' for event in events), 4)
                        await send(operator,type='start',condition='static_vr',environment='dot_room')
                        cfg=await receive(quest,'config',lambda m:m['stimulus'].get('condition')=='static_vr')
                        self.assertEqual(cfg['stimulus']['acceleration_component_m_s2'],0)
                        self.assertEqual(cfg['stimulus']['post_recording_s'],0)
                        self.assertEqual((await receive(quest,'start'))['duration_s'],100)
                        await send(operator,type='stop')
                        await receive(operator,'system_status',lambda m:m['phase']=='stopped' and not m['busy'])
                    for mode in ('force_only','passthrough'):
                        await send(operator,type='start',condition=mode,participant=dict(subject='A',height_cm=170,trial_number=1))
                        status=await receive(operator,'system_status',lambda m:m['phase']=='running')
                        self.assertFalse(status['quest_connected'])
                        self.assertEqual(status['duration_s'],100)
                        await send(operator,type='stop')
                        stopped=await receive(operator,'system_status',lambda m:m['phase']=='stopped' and not m['busy'])
                        meta=json.loads((Path(stopped['last_export'])/'metadata.json').read_text(encoding='utf8'))
                        self.assertEqual(meta['stimulus']['condition'],mode)
                        self.assertGreater(meta['combalance_samples'],0)
                        if mode=='passthrough':
                            self.assertEqual(meta['scene']['environment'],'quest_passthrough')
                            self.assertEqual(meta['quest_frames'],0)
                    async with connect(f'ws://127.0.0.1:{port}') as ar:
                        await send(ar,role='quest',token='test',ar_client=True)
                        await receive(ar,'config')
                        request=dict(type='start',condition='passthrough_ar',participant=dict(subject='A',height_cm=170,trial_number=1))
                        await send(operator,**request)
                        self.assertIn('AR',(await receive(operator,'error'))['message'])
                        async def ping():
                            for i in range(40):
                                q=i*.25
                                await send(ar,type='probe',q1=q,p2=q+10,p3=q+10.001,q4=q+.003)
                                await send(ar,type='ping',q1=q,ar_ready=True,xr_presenting=True,visible=True,rendering=True)
                                await asyncio.sleep(.12)
                        task=asyncio.create_task(ping())
                        try:
                            await receive(operator,'system_status',lambda m:m.get('ar_ready'))
                            await send(operator,**request)
                            cmd=await receive(ar,'start')
                            self.assertEqual((cmd['condition'],cmd['duration_s']),('passthrough_ar',100))
                            identifier=cmd['trial_id']
                            await send(ar,type='received',trial_id=identifier)
                            await send(ar,type='frame',trial_id=identifier,head=[0,1.6,-.1,0,.5,0,3**.5/2],
                                       q_apply_s=3,elapsed_s=0,ap_m=0,ap_m_s=0,ap_m_s2=0,state='immersive-ar',condition='passthrough_ar')
                            await send(ar,type='ended',trial_id=identifier,reason='tracking-lost')
                            await receive(operator,'system_status',lambda m:m['trial_id']==identifier and m['phase']=='stopped')
                            import csv
                            with (output/'trials'/identifier/'quest.csv').open(encoding='utf-8-sig') as src:
                                row=next(csv.DictReader(src))
                            self.assertAlmostEqual(float(row['head_yaw_deg']),60)
                            self.assertAlmostEqual(float(row['head_y_m']),1.6)
                            self.assertTrue(row['pc_mapped_time_s'])
                        finally:
                            task.cancel()
                            await asyncio.gather(task,return_exceptions=True)
                    await send(operator, type='shutdown')
                    await asyncio.wait_for(running, 5)
            finally:
                if not running.done():
                    running.cancel()
                    await asyncio.gather(running, return_exceptions=True)
