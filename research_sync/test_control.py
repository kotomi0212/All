import asyncio
import base64
import csv
import json
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from queue import Queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
import numpy as np
from .control_app import ControlApp, SERVICE_VERSION
from .recording import export_recording

class ControlTests(unittest.TestCase):
    def test_missing_height_offers_capture_before_reservation(self):
        root=tk.Tk();root.withdraw();app=ControlApp(root)
        try:
            app.last_status=dict(eye_height_m=None)
            app.condition.set(next(k for k,v in app.conditions.items() if v=='dots_world_locked'))
            app.select_scene()
            with patch('research_sync.control_app.messagebox.askokcancel',return_value=True), patch.object(app,'capture_height') as capture:
                app.start()
                capture.assert_called_once_with()
        finally:root.destroy()

    def test_pilot_menu_and_dot_room_default(self):
        root=tk.Tk();root.withdraw();app=ControlApp(root)
        try:
            self.assertEqual(len(app.conditions), 12)
            self.assertEqual(sum(k.startswith('study_pilot_') for k in app.conditions.values()),8)
            original=app.condition.get()
            for label,key in app.conditions.items():
                if key.startswith(('white_','dots_')):
                    app.condition.set(label);app.select_scene()
                    self.assertTrue(app.environment.get().startswith('点群壁' if key.startswith('dots_') else '白壁'))
                    self.assertTrue(app.environment_box.instate(['disabled']))
            app.condition.set(original);app.select_scene()
            self.assertEqual(app.conditions[app.condition.get()], 'study_pilot_ap_single_sine_20cm_s_0.1hz_15cycles')
            self.assertTrue(app.environment.get().startswith('点群室'))
        finally:
            root.after_cancel(root.tk.call('after','info')[0])
            root.destroy();app.loop.call_soon_threadsafe(app.loop.stop)

    def test_declining_save_keeps_trial_number(self):
        root=tk.Tk();root.withdraw();app=ControlApp(root)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp);app.trial_number.set('12');app.review_busy=True
                meta=dict(participant=dict(subject='A',height_cm=170,trial_number=12),stimulus=dict(condition='none'),pc_commands=[dict(kind='command_start',pc_epoch_s=1795215600)])
                (path/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
                with patch('research_sync.control_app.messagebox.askyesno',return_value=False) as ask:
                    app.review_recording(str(path))
                self.assertTrue(ask.called);self.assertEqual(app.trial_number.get(),'12');self.assertFalse(app.review_busy)
                self.assertEqual(json.loads((path/'review_decision.json').read_text())['decision'],'not_saved')
        finally:root.destroy();app.loop.call_soon_threadsafe(app.loop.stop)
    def test_pc_screen_allows_donning_and_blocks_busy_or_old_client(self):
        root=tk.Tk();root.withdraw();app=ControlApp(root)
        try:
            app.connected=True
            s=dict(quest_connected=True,quest_software_current=True,quest_rendering=False,quest_xr=False,
                vendor_available=True,vendor_enabled=True,combalance_state='待機',rtt_median_ms=3.,phase='idle',elapsed_s=0,
                duration_s=90,trial_id=None,busy=False,last_error=None,last_export=None,save_directory='test',scheduled_pc_s=None)
            app.show_status(s);self.assertEqual(str(app.start_button['state']),'normal')
            self.assertEqual(app.cards['imu'].get(),'未確認')
            self.assertEqual(str(app.imu_button['state']),'normal')
            s.update(scene=dict(environment='dot_room'),eye_height_m=1.55)
            app.show_status(s)
            app.adjust_aperture=Mock()
            for direction in ('Down','Up','Left','Right'):
                event=Mock(widget=root,keysym=direction,state=0)
                app.aperture_key(event)
                app.aperture_key(event)
                app.adjust_aperture.assert_called_once_with(direction)
                root.after_cancel(app.repeat_timer)
                app.repeat_adjustment()
                self.assertEqual(app.adjust_aperture.call_count,2)
                app.release_key(event)
                self.assertIsNone(app.repeat_timer)
                app.adjust_aperture.reset_mock()
            s.update(vendor_available=False)
            app.show_status(s)
            self.assertTrue(app.preview_box.instate(['!disabled']))
            with patch.object(app,'change_mode',new=Mock()) as change, patch.object(app,'submit'):
                app.preview_box.invoke()
                change.assert_called_once_with(True)
            s.update(vendor_enabled=False,vendor_available=None)
            app.show_status(s)
            self.assertEqual(str(app.start_button['state']),'normal')
            self.assertTrue(app.preview_box.instate(['!disabled']))
            s.update(vendor_enabled=True,vendor_available=True)
            app.show_status(s)
            app.begin_adjustment('Down')
            s['busy']=True;app.show_status(s);self.assertEqual(str(app.start_button['state']),'disabled')
            self.assertEqual(str(app.imu_button['state']),'disabled')
            self.assertTrue(app.preview_box.instate(['disabled']))
            self.assertIsNone(app.repeat_timer)
            self.assertTrue(app.offset_buttons[0].instate(['disabled']))
            s.update(imu_status='receiving',imu_live=True);app.show_status(s)
            self.assertEqual(app.cards['imu'].get(),'受信中')
            s.update(busy=False,quest_software_current=False);app.show_status(s);self.assertEqual(str(app.start_button['state']),'disabled')
            app.force_box.invoke()
            app.show_status(dict(s,quest_connected=False))
            self.assertEqual(str(app.start_button['state']),'normal')
            app.passthrough_box.invoke()
            app.show_status(dict(s,quest_connected=False))
            self.assertEqual(str(app.start_button['state']),'disabled')
            app.show_status(dict(s,quest_software_current=True,quest_ar=True,ar_ready=True))
            self.assertEqual(str(app.start_button['state']),'normal')
            self.assertIn('パススルー',app.start_button['text'])
            app.vr_box.invoke()
            s.update(vendor_enabled=False,vendor_available=None,quest_software_current=True)
            app.preview_mode=True;app.show_status(s)
            self.assertEqual(str(app.start_button['state']),'normal')
            self.assertEqual(app.start_button['text'],'映像再生を予約')
            self.assertEqual(str(app.imu_button['state']),'disabled')
            self.assertEqual(str(app.participant_fields[0]['state']),'disabled')
            app.environment.set('点群の無限廊下')
            app.subject.set('');app.height_cm.set('')
            with patch.object(app,'command',new=Mock()) as command, patch.object(app,'submit'):
                app.start()
            request=command.call_args.args[0]
            self.assertEqual(request['environment'],'corridor')
            self.assertNotIn('participant',request)
            root.update()
        finally:root.destroy();app.loop.call_soon_threadsafe(app.loop.stop)
    def test_preview_starts_without_vendor_library(self):
        app=ControlApp.__new__(ControlApp)
        app.connecting=True;app.connection_task=None;app.events=Queue()
        app.connection_loop=AsyncMock()
        app.api=Mock(side_effect=[ConnectionError(),dict(status=dict(service_version=SERVICE_VERSION,vendor_enabled=False))])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);adb=root/'adb.exe';adb.touch()
            with patch('research_sync.control_app.ROOT',root), patch('research_sync.control_app.ADB',adb), \
                 patch('research_sync.control_app.VENDOR',root/'missing-vendor'), \
                 patch('research_sync.control_app.subprocess.run',return_value=SimpleNamespace(stdout='quest\tdevice\n')) as run, \
                 patch('research_sync.control_app.subprocess.Popen') as popen:
                popen.return_value.poll.return_value=None
                asyncio.run(app.prepare_async(root/'recordings',preview=True))
            args=popen.call_args.args[0]
            self.assertNotIn('--vendor-directory',args)
            self.assertEqual(Path(args[args.index('--output')+1]).parent,root/'recordings'/'visual-preview')
            self.assertEqual(run.call_count,3)
            self.assertTrue(app.preview_mode)
            self.assertEqual(app.events.get_nowait(),('prepared',None))
    def test_standing_window_excludes_countdown_and_end(self):
        from .recording import export_standing
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            with (path/'combalance.csv').open('w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['pc_estimated_sample_time_s','sensor_Fz_N'])
                writer.writerows((i/100,700) for i in range(10301))
            self.assertEqual(export_standing(path,3,100),10000)
            with (path/'standing_100s.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(float(rows[0]['standing_elapsed_s']),0)
            self.assertAlmostEqual(float(rows[-1]['standing_elapsed_s']),99.99)

    def test_csv_acquisition_export_is_not_analysis(self):
        with tempfile.TemporaryDirectory(prefix='pc-record-test-') as tmp:
            root=Path(tmp);raw=root/'raw';raw.mkdir();records=[dict(kind='session',stimulus=dict(scene=dict(gridSpacingM=.5))),dict(kind='connected',role='quest')]
            for i in range(16):
                q=i*.25;records.append(dict(kind='probe',payload=dict(q1=q,p2=q+1000+.001,p3=q+1000+.0011,q4=q+.0021)))
            records.extend([dict(kind='received',payload=dict(trial_id='test',q_receive_s=1)),dict(kind='frame',payload=dict(trial_id='test',q_apply_s=2,elapsed_s=0,ap_m=0,ap_m_s=0,ap_m_s2=0,state='software-transform'))])
            from .event_log import EventLog
            log=EventLog(root,max_bytes=400)
            try:
                for record in records:
                    log.write(json.dumps(record)+'\n')
            finally:
                log.close()
            events=log.first
            self.assertTrue((root/'events_0002.jsonl').exists())
            matrix=np.zeros((6,12));matrix[:,:6]=np.eye(6)
            params=dict(Matome=2,Frequency=100,Serial='synthetic',ForceZero=dict(values=[0]*12),Prf=dict(values=[1]*12),Npu=dict(values=[1]*12),Itf6x12=dict(values=matrix.ravel().tolist()))
            (raw/'device_parameters.json').write_text(json.dumps(params))
            primary=np.arange(38,dtype='<u2').reshape(2,19);external=np.zeros((2,7),dtype='<i2')
            b=dict(kind='raw_block',block_index=0,pc_before_read_s=1001.,pc_after_read_s=1001.001,base64=base64.b64encode(primary.tobytes()+external.tobytes()).decode())
            rawfile=raw/'raw_blocks.jsonl';rawfile.write_text(json.dumps(b));original=rawfile.read_bytes()
            summary=export_recording(events,'test',root/'csv',raw,'pc-stop')
            self.assertEqual(summary['combalance_samples'],2);self.assertEqual(summary['quest_frames'],1)
            with (root/'csv/combalance.csv').open(encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(rows[0]['pc_acquisition_time_s'],'');self.assertEqual(rows[0]['timestamp_quality'],'receipt_fit_unvalidated')
            self.assertNotIn('COM',','.join(rows[0]));self.assertEqual(rawfile.read_bytes(),original)
            with self.assertRaises(FileExistsError):export_recording(events,'test',root/'csv',raw)

if __name__=='__main__':unittest.main()
