"""PC-operated acquisition service. Never performs COM/FRF processing."""
import argparse
import asyncio
from collections import deque
import functools
import http.server
import json
import math
import secrets
import ssl
import statistics
import threading
import time
import uuid
from pathlib import Path
from . import SERVICE_VERSION, PC_TIMED_SCENES
from .event_log import EventLog
from .trial_stimuli import WHITE_TRIALS,wall_scene
from .acquisition import VendorCapture
from .recording import export_recording
from .study_stimuli import LABELS, available_conditions, supported_conditions
from websockets.asyncio.server import serve

STATIC={'/passthrough.js','/train-scene.js','/corridor-scene.js','/dot-room-scene.js','/white-wall-scene.js','/operator.html','/quest.html','/quest.js','/waveform.js','/fixation.js','/fixation_target.js','/operator.js','/grid.svg','/grid-thick.svg','/vendor/aframe.min.js'}

def vendor_present():
    try:
        import ctypes as c
        dll=c.WinDLL('ftd2xx.dll');count=c.c_ulong()
        if dll.FT_CreateDeviceInfoList(c.byref(count))!=0:return False
        for i in range(count.value):
            flags,kind,identity,location=[c.c_ulong() for _ in range(4)]
            serial=c.create_string_buffer(16);description=c.create_string_buffer(64);handle=c.c_void_p()
            if dll.FT_GetDeviceInfoDetail(i,c.byref(flags),c.byref(kind),c.byref(identity),c.byref(location),serial,description,c.byref(handle))==0 and b'MEDICAL_FP_AMP' in description.value:return True
        return False
    except Exception:return None

async def run(args):
    root=Path(__file__).parent
    config=json.loads((root/args.stimulus).read_text(encoding='utf-8'))
    default_config=json.loads(json.dumps(config))
    config['scene']=json.loads((root/'scene.json').read_text(encoding='utf-8'))
    config['scene'].setdefault('environment','dot_room')
    token=args.token or secrets.token_urlsafe(24)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    log=EventLog(out)
    vendor_directory=args.vendor_directory or getattr(args,'standby_vendor',None)
    peers={};subscribers=set();tasks=set();finished=set();finishing=set();trial=None;capture=None
    height_request=None
    stop_event=asyncio.Event();imu_check_stop=asyncio.Event();rtts=deque(maxlen=240)
    state=dict(phase='idle',trial_id=None,elapsed_s=0.,scheduled_pc_s=None,duration_s=config['duration_s'],
        eye_height_m=None,eye_height_q_s=None,height_pending=False,aperture_offset_cm=0,aperture_x_cm=0,red_x_cm=0,red_y_cm=0,
        start_delay_s=args.start_delay,quest_ar=False,ar_ready=False,quest_xr=False,quest_visible=False,quest_rendering=False,
        quest_last_seen_s=None,sync_probes=0,rtt_median_ms=None,quest_software_current=False,
        vendor_available=None,combalance_state='待機（開始時に接続確認）' if args.vendor_directory else '実機取得なし',
        sampling_hz=None,save_directory=str(out),last_export=None,last_error=None,completed_trials=0,
        imu_status='unchecked',imu_checking=False,imu_live=False)
    def record(kind,**data):
        log.write(json.dumps(dict(kind=kind,pc_monotonic_s=time.perf_counter(),pc_epoch_s=time.time(),**data),ensure_ascii=False)+'\n')
    def snapshot():
        return dict(type='system_status',service_version=SERVICE_VERSION,**state,
            pc_now_s=time.perf_counter(),quest_connected='quest' in list(peers.values()),
            vendor_enabled=bool(args.vendor_directory),scene=config['scene'],
            busy=trial is not None or capture is not None or bool(finishing) or state['imu_checking'])
    tls=None
    if bool(args.cert)!=bool(args.key):raise ValueError('Supply both certificate and key')
    if args.cert:
        tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.load_cert_chain(args.cert,args.key)
    class Handler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header('Cache-Control','no-store');super().end_headers()
        def do_GET(self):
            path=self.path.split('?',1)[0]
            if path=='/api/session':
                body=json.dumps(dict(token=token,ws_port=args.ws_port,tls=bool(tls),status=snapshot())).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
            if path in ('/','/q','/p'):
                page='operator.html' if path=='/p' else 'quest.html'
                self.send_response(302);self.send_header('Location',f'/{page}#token={token}');self.end_headers();return
            if path=='/ar':path='/ar.html'
            if path in ('/quest.html','/operator.html','/ar.html'):
                html=(root/path[1:]).read_text(encoding='utf-8')
                if path=='/operator.html':
                    from html import escape
                    html=html.replace('<!--STIMULUS_OPTIONS-->',''.join(f'<option value="{escape(key)}" style="color: {"#888" if key == "corridor_roll_10deg_s" else "inherit"}">{escape(label)}</option>' for label,key in available_conditions().items()))
                bootstrap='<script>history.replaceState(null,"",location.pathname+"#token="+'+json.dumps(token)+');window.controlWsPort='+str(args.ws_port)+';</script>'
                html=html.replace('<script',bootstrap+'<script',1)
                for name in ('passthrough.js','quest.js','waveform.js','operator.js','fixation.js','fixation_target.js','train-scene.js','corridor-scene.js','dot-room-scene.js','white-wall-scene.js'):
                    html=html.replace('src="'+name+'"','src="'+name+'?v='+str((root/name).stat().st_mtime_ns)+'"')
                body=html.encode('utf-8');self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
            if path not in STATIC:self.send_error(404);return
            super().do_GET()
        def do_HEAD(self):
            if self.path.split('?',1)[0] not in STATIC:self.send_error(404);return
            super().do_HEAD()
    httpd=http.server.ThreadingHTTPServer(('127.0.0.1',args.http_port),functools.partial(Handler,directory=str(root)))
    if tls:httpd.socket=tls.wrap_socket(httpd.socket,server_side=True)
    threading.Thread(target=httpd.serve_forever,daemon=True).start()
    async def broadcast(message):
        for ws in list(peers):
            try:await ws.send(json.dumps(message,ensure_ascii=False))
            except Exception:pass
    def launch(coroutine):
        task=asyncio.create_task(coroutine);tasks.add(task);task.add_done_callback(tasks.discard);return task
    async def close_capture(current):
        nonlocal capture
        if current is None:return
        error=None
        try:
            await current.stop();record('vendor_capture_stopped',directory=str(current.output))
        except Exception as exc:
            error=str(exc);record('vendor_capture_error',directory=str(current.output),message=error);state['last_error']=error
            if current.process is not None and current.process.returncode is None:raise
        finally:
            if capture is current and (current.process is None or current.process.returncode is not None):
                capture=None
                state['imu_live']=False
        return error
    async def finish(identifier,reason):
        nonlocal trial
        if identifier is None or identifier in finished or identifier in finishing:return
        finishing.add(identifier)
        if trial==identifier:trial=None
        current=capture;scheduled=state['scheduled_pc_s'] is not None
        state.update(phase='saving',combalance_state='停止・CSV保存中' if current else state['combalance_state'])
        try:
            cleanup_error=await close_capture(current)
            destination=out/'trials'/identifier
            if vendor_directory and not args.vendor_directory:
                destination=out/'visual-preview'/identifier
            summary=await asyncio.to_thread(export_recording,out/'events.jsonl',identifier,destination,current.output if current else None,reason)
            record('csv_saved',trial_id=identifier,directory=str(destination),quest_frames=summary['quest_frames'],combalance_samples=summary['combalance_samples'])
            if summary.get('ar_incomplete'):
                reason='incomplete-ar'
                state['last_error']='100秒の頭部・床反力記録または時計同期が不完全です。保存データを確認してください。'
            state['imu_warning']=summary.get('external_imu_quality',{}).get('warning')
            state.update(phase='error' if cleanup_error else 'complete' if reason=='complete' else 'stopped',
                combalance_state='停止処理を確認してください' if cleanup_error else '待機・設定復元済み' if args.vendor_directory else '実機取得なし')
            if scheduled:state['last_export']=str(destination)
            if reason=='complete':state['completed_trials']+=1
        except Exception as error:
            state.update(phase='error',last_error=str(error));record('finalize_error',trial_id=identifier,message=str(error))
        finally:finishing.discard(identifier);finished.add(identifier)
    async def open_capture(directory,duration):
        nonlocal capture
        current=VendorCapture(args.vendor_directory,directory,batch=2,duration=duration)
        capture=current
        state.update(imu_status='checking',imu_live=True)
        record('vendor_capture_preparing',directory=str(directory))
        meta=await current.start()
        if capture is current:
            record('vendor_capture_ready',directory=str(directory),metadata=meta,
                   timing_kind='PC block receipt timestamps; acquisition latency uncalibrated')
            state.update(combalance_state='取得中',sampling_hz=meta['Frequency'],vendor_available=True)
        return current
    async def wait_for_imu(current,timeout,active):
        deadline=time.perf_counter()+timeout
        while active():
            if current.process.returncode is not None:
                raise RuntimeError('ComBalance取得が予定より先に終了しました')
            now=time.perf_counter()
            state['imu_status']=current.imu_stream.poll(now)
            if state['imu_status']=='receiving' or now>=deadline:
                return state['imu_status']
            await asyncio.sleep(.1)
    async def check_imu():
        try:
            directory=out/'imu_checks'/str(uuid.uuid4())
            current=await open_capture(directory,8)
            result=await wait_for_imu(current,5,lambda:not imu_check_stop.is_set())
            record('imu_check',directory=str(directory),status=result)
            if result is None:state['imu_status']='unchecked'
        except Exception as error:
            state.update(imu_status='error',last_error='頭部IMUの確認に失敗しました: '+str(error))
        finally:
            try:
                cleanup_error=await close_capture(capture)
                state['combalance_state']='停止処理を確認してください' if cleanup_error else '待機・設定復元済み'
            except Exception:
                state['combalance_state']='停止処理を確認してください'
            state['imu_checking']=False
    async def watch_capture(identifier,current):
        try:
            while trial==identifier and capture is current:
                if current.process.returncode is not None:
                    raise RuntimeError('ComBalance取得が予定より先に終了しました')
                now=time.perf_counter()
                if state.get('condition')=='passthrough_ar':
                    if now-state['quest_last_seen_s']>2 or now-state['scheduled_pc_s']>state['elapsed_s']+2:
                        raise RuntimeError('ARのフレーム受信が停止しました。')
                status=current.imu_stream.poll(now)
                if status!=state['imu_status']:
                    record('imu_signal_status',trial_id=identifier,status=status)
                    state['imu_status']=status
                await asyncio.sleep(.2)
        except Exception as error:
            state['last_error']=str(error)
            record('vendor_capture_error',trial_id=identifier,message=state['last_error'])
            await broadcast(dict(type='stop',trial_id=identifier))
            await finish(identifier,'acquisition-ended-unexpectedly')
    async def prepare(identifier,initiator,delay,force_only=False):
        stimulus=config
        ar=state.get('condition')=='passthrough_ar'
        if ar:
            stimulus=dict(condition='passthrough_ar',duration_s=100,post_recording_s=0,
                          scene=dict(environment='quest_passthrough',reference_space='local-floor',
                                     blend_mode='alpha-blend',xr_mode='immersive-ar'))
        if force_only:
            stimulus=dict(condition=state['condition'],duration_s=100,post_recording_s=0,
                          scene=dict(environment=state['environment']),timing_source='pc')
            if state['condition']=='passthrough':
                stimulus['passthrough_verification']='manual_unverified'
        current=None
        try:
            if trial!=identifier:return
            state.update(phase='preparing',combalance_state='接続・取得準備中' if args.vendor_directory else '実機取得なし')
            if args.vendor_directory:
                directory=out/'trials'/identifier/'combalance_raw'
                duration=stimulus['duration_s']+stimulus.get('post_recording_s',0)+delay+10
                current=await open_capture(directory,duration)
                # Allow sensor startup before scheduling VR. Keep force recording
                # available even when the external sensor is disconnected.
                initial=await wait_for_imu(current,1.5,lambda:trial==identifier and capture is current)
                if initial is None:return
                record('imu_signal_status',trial_id=identifier,status=initial)
            if trial!=identifier or (not force_only and 'quest' not in peers.values()):return
            if ar and (not state['ar_ready'] or time.perf_counter()-state['quest_last_seen_s']>1):
                raise RuntimeError('ARの頭部追跡が停止しました。Questを装着してARを再開してください。')
            scheduled=time.perf_counter()+delay
            state.update(phase='countdown',scheduled_pc_s=scheduled)
            record('command_start',trial_id=identifier,scheduled_pc_s=scheduled,initiator=initiator,start_delay_s=delay,stimulus=stimulus,participant=state.get('participant'))
            if force_only:
                launch(watch_capture(identifier,current))
                while trial==identifier:
                    elapsed=time.perf_counter()-scheduled
                    if elapsed>=stimulus['duration_s']:
                        state.update(elapsed_s=stimulus['duration_s'])
                        await finish(identifier,'complete')
                        break
                    if elapsed>=0:state.update(phase='running',elapsed_s=elapsed)
                    await asyncio.sleep(.05)
                return
            await broadcast(dict(type='start',trial_id=identifier,scheduled_pc_s=scheduled,pc_sent_s=time.perf_counter(),condition=stimulus.get('condition'),duration_s=stimulus['duration_s']))
            if current is not None:launch(watch_capture(identifier,current))
        except Exception as error:
            if trial!=identifier:return
            state['last_error']=str(error);record('start_failed',trial_id=identifier,message=str(error))
            await broadcast(dict(type='error',message='計測を開始できませんでした: '+str(error)))
            await finish(identifier,'start-failed')
    async def client(ws):
        nonlocal trial,config,height_request
        try:
            hello=json.loads(await asyncio.wait_for(ws.recv(),10));role=hello.get('role')
            if hello.get('token')!=token or role not in ('quest','operator'):
                record('rejected',reason='authentication');await ws.close(1008,'authentication required');return
            if role=='quest' and hello.get('user_agent') and not args.allow_desktop_simulation and not any(k in hello['user_agent'] for k in ('OculusBrowser','Quest','Android')):
                await ws.close(1008,'Open Quest page on headset');return
            if role=='quest' and 'quest' in peers.values():await ws.close(1008,'one Quest per session');return
            peers[ws]=role
            if hello.get('subscribe_status'):subscribers.add(ws)
            if role=='quest':rtts.clear();state.update(quest_ar=hello.get('ar_client') is True,ar_ready=False,sync_probes=0,quest_last_seen_s=time.perf_counter(),quest_software_current=hello.get('client_version')=='pc-control-v20' or args.allow_desktop_simulation,quest_dot_room=hello.get('dot_room') is True,quest_white_wall=hello.get('white_wall') is True)
            record('connected',role=role)
            await ws.send(json.dumps(dict(type='config',stimulus=config,start_delay_s=args.start_delay,vendor_enabled=bool(args.vendor_directory))))
            async for raw in ws:
                p2=time.perf_counter();msg=json.loads(raw);kind=msg.get('type')
                if role=='quest' and trial and state.get('condition') in PC_TIMED_SCENES and kind!='ping':continue
                if kind=='ping' and role=='quest':
                    state['ar_ready']=state['quest_ar'] and all(msg.get(k) is True for k in ('ar_ready','xr_presenting','visible','rendering')) and state['sync_probes']>=8
                    state.update(quest_last_seen_s=p2,quest_xr=bool(msg.get('xr_presenting')),quest_visible=bool(msg.get('visible')),quest_rendering=bool(msg.get('rendering')))
                    await ws.send(json.dumps(dict(type='pong',q1=msg['q1'],p2=p2,p3=time.perf_counter())))
                elif kind=='set_preview' and role=='operator':
                    preview=msg.get('preview')
                    if type(preview) is not bool or snapshot()['busy'] or state['height_pending']:
                        await ws.send(json.dumps(dict(type='error',message='試行・保存・機器確認が終わってから切り替えてください')));continue
                    if not preview and not vendor_directory:
                        await ws.send(json.dumps(dict(type='error',message='ComBalance制御ソフトが設定されていません')));continue
                    args.vendor_directory=None if preview else vendor_directory
                    state.update(phase='idle',vendor_available=None,last_export=None,last_error=None,
                                 imu_warning=None,imu_status='unchecked',elapsed_s=0.,trial_id=None,
                                 combalance_state='実機取得なし' if preview else '待機（開始時に接続確認）')
                    record('mode_changed',preview=preview)
                    await ws.send(json.dumps(snapshot()))
                elif kind=='check_imu' and role=='operator':
                    if not args.vendor_directory or snapshot()['busy']:
                        await ws.send(json.dumps(dict(type='error',message='ComBalance実機が使用可能で、試行が停止しているときに確認できます')));continue
                    imu_check_stop.clear()
                    state.update(imu_checking=True,imu_status='checking',last_error=None,imu_warning=None,
                                 combalance_state='接続・取得準備中')
                    launch(check_imu())
                elif kind=='adjust_aperture' and role=='operator':
                    step=msg.get('step_cm');axis=msg.get('axis','y')
                    height=state['eye_height_m']
                    if (axis not in ('x','y') or type(step) is not int or step not in (-5,-1,0,1,5) or height is None
                            or snapshot()['busy'] or state['height_pending'] or not state['quest_software_current']
                            or config['scene']['environment'] not in ('dot_room','white_wall')):
                        await ws.send(json.dumps(dict(type='error',message='点群室または白壁の待機中に目線高さを取得してください')));continue
                    white=config['scene']['environment']=='white_wall'
                    xkey,ykey=('red_x_cm','red_y_cm') if white else ('aperture_x_cm','aperture_offset_cm')
                    event='red_offset' if white else 'aperture_offset'
                    x=state[xkey];y=state[ykey]
                    if not step:x=y=0
                    elif axis=='x':x+=step
                    else:y+=step
                    if max(abs(x),abs(y))>50:continue
                    state[xkey]=x;state[ykey]=y
                    config.update({xkey:x,ykey:y})
                    record(event,x_cm=x,offset_cm=y,eye_height_m=height)
                    await broadcast(dict(type=event,x_cm=x,offset_cm=y,height_m=height))
                elif kind=='capture_height' and role=='operator':
                    if trial or capture is not None or finishing or 'quest' not in peers.values() or not state['quest_software_current']:
                        await ws.send(json.dumps(dict(type='error',message='試行の保存完了とQuestの接続を確認してください')));continue
                    env=msg.get('environment')
                    if env=='white_wall' or (env=='dot_room' and config['scene']['environment']=='white_wall'):
                        scene=json.loads((root/'scene.json').read_text(encoding='utf-8'))
                        scene['environment']=env
                        wall_scene(scene,msg.get('condition'))
                        config=dict(default_config,scene=scene,fixation=None,eye_height_m=state['eye_height_m'],
                                    red_x_cm=state['red_x_cm'],red_y_cm=state['red_y_cm'],
                                    aperture_x_cm=state['aperture_x_cm'],aperture_offset_cm=state['aperture_offset_cm'])
                        await broadcast(dict(type='config',stimulus=config))
                    height_request=str(uuid.uuid4());state.update(height_pending=True)
                    record('height_requested',request_id=height_request)
                    state['height_requested_pc_s']=time.perf_counter()
                    await broadcast(dict(type='capture_height',request_id=height_request,x_cm=state['aperture_x_cm'],offset_cm=state['aperture_offset_cm']))
                elif kind=='height_result' and role=='quest':
                    if not state['height_pending'] or not height_request or msg.get('request_id')!=height_request:continue
                    state['height_pending']=False;height_request=None
                    height=msg.get('height_m')
                    if msg.get('ok') and isinstance(height,(int,float)) and math.isfinite(height) and .3<height<=3 and not trial:
                        state.update(eye_height_m=height,eye_height_q_s=msg.get('q_s'),last_error=None)
                        record('height_captured',height_m=height,q_s=msg.get('q_s'))
                    else:
                        state['last_error']=msg.get('message','高さを取得できませんでした')
                        await broadcast(dict(type='error',message=state['last_error']))
                elif kind=='height_invalidated' and role=='quest':
                    height_request=None;state.update(eye_height_m=None,eye_height_q_s=None,height_pending=False)
                    record('height_invalidated')
                elif kind=='start':
                    if 'preview' in msg and msg['preview'] != (not args.vendor_directory):
                        await ws.send(json.dumps(dict(type='error',message='モードが変更されました。表示を確認して再度予約してください')));continue
                    delay=float(msg.get('start_delay_s',args.start_delay))
                    if not 3<=delay<=30:await ws.send(json.dumps(dict(type='error',message='開始待ち時間は3～30秒です')));continue
                    condition=msg.get('condition','multicosine')
                    if (condition in PC_TIMED_SCENES or condition in ('static_vr','passthrough_ar')) and (role!='operator' or not args.vendor_directory):
                        await ws.send(json.dumps(dict(type='error',message='床反力計測モードで準備してください')));continue
                    if condition in PC_TIMED_SCENES:
                        if snapshot()['busy'] or state['height_pending']:
                            await ws.send(json.dumps(dict(type='error',message='前の操作の完了を待ってください')));continue
                        from .named_recording import participant_info
                        try:participant=participant_info(msg['participant'])
                        except (ValueError,KeyError,TypeError) as error:
                            await ws.send(json.dumps(dict(type='error',message=str(error))));continue
                        trial=str(uuid.uuid4())
                        state.update(trial_id=trial,condition=condition,environment=PC_TIMED_SCENES[condition],duration_s=100,participant=participant,
                                     elapsed_s=0.,scheduled_pc_s=None,last_error=None,imu_warning=None,phase='preparing')
                        launch(prepare(trial,role,delay,force_only=True))
                        continue
                    if not state['quest_software_current']:
                        await ws.send(json.dumps(dict(type='error',message='Quest Browserのページを一度再読み込みして表示を更新してください')));continue
                    if snapshot()['busy'] or 'quest' not in peers.values():
                        await ws.send(json.dumps(dict(type='error',message='Questの接続と、前の試行の保存完了を確認してください')));continue
                    if condition=='passthrough_ar':
                        if not state['ar_ready'] or p2-state['quest_last_seen_s']>1 or state['height_pending']:
                            await ws.send(json.dumps(dict(type='error',message='Questで /ar を開き、ARの追跡開始を待ってください。')));continue
                        from .named_recording import participant_info
                        try:participant=participant_info(msg['participant'])
                        except (ValueError,KeyError,TypeError) as error:
                            await ws.send(json.dumps(dict(type='error',message=str(error))));continue
                        trial=str(uuid.uuid4())
                        state.update(trial_id=trial,condition=condition,environment='quest_passthrough',duration_s=100,
                                     participant=participant,elapsed_s=0.,scheduled_pc_s=None,last_error=None,
                                     imu_warning=None,phase='preparing')
                        launch(prepare(trial,role,delay))
                        continue
                    if state['quest_ar']:
                        await ws.send(json.dumps(dict(type='error',message='通常のVR条件はQuestの /q で開いてください。')));continue
                    environment=msg.get('environment','dot_room')
                    if environment not in ('grid','grid_near','dot_room','white_wall','train','corridor'):
                        await ws.send(json.dumps(dict(type='error',message='Unknown environment')));continue
                    if condition in WHITE_TRIALS.values():
                        environment='white_wall'
                    elif condition not in supported_conditions().values() and condition not in LABELS.values() and condition not in ('static_vr','multicosine','none','dot','spinner','pilot_five_x1p4',*[f'pilot_{kind}_x{n}' for kind in ('single','five') for n in (1,2,3)]):
                        await ws.send(json.dumps(dict(type='error',message='Unknown visual condition')));continue
                    if state['height_pending']:
                        await ws.send(json.dumps(dict(type='error',message='目線高さの取得完了を待ってください')));continue
                    if condition in ('dot','spinner') and state['eye_height_m'] is None:
                        await ws.send(json.dumps(dict(type='error',message='先に目線高さを取得してください')));continue
                    participant=None
                    if msg.get('participant') is not None:
                        from .named_recording import participant_info
                        try:participant=participant_info(msg['participant'])
                        except (ValueError,KeyError,TypeError) as error:
                            await ws.send(json.dumps(dict(type='error',message=str(error))));continue
                    from .trial_stimuli import select_stimulus
                    try:next_config=select_stimulus(default_config,condition)
                    except (ValueError,FileNotFoundError) as error:
                        await ws.send(json.dumps(dict(type='error',message=str(error))));continue
                    scene_config=json.loads((root/'scene.json').read_text(encoding='utf-8'))
                    if condition in WHITE_TRIALS.values():
                        wall_scene(scene_config,condition)
                    elif condition=='static_vr' and environment=='white_wall':
                        wall_scene(scene_config,condition)
                    if environment=='white_wall' and not state.get('quest_white_wall'):
                        await ws.send(json.dumps(dict(type='error',message='白壁条件を使用するにはQuest Browserのページを再読み込みしてください')));continue
                    if environment=='dot_room' and next_config['waveform'] not in ('corridor_pitch_pair','corridor_roll'):
                        room=scene_config['dotRoom']
                        if not state.get('quest_dot_room'):
                            await ws.send(json.dumps(dict(type='error',message='点群室を使用するにはQuest Browserのページを再読み込みしてください')));continue
                        if condition in ('dot','spinner'):
                            await ws.send(json.dumps(dict(type='error',message='注視点を表示する条件では中央空白の点群室を使用できません')));continue
                        if next_config['waveform']=='ap_constant_velocity_pair':
                            start,end=next_config['motion_blocks'][0]['analysis_interval_s']
                            travel=next_config['velocity_m_s']*(end-start+next_config['ramp_s'])
                            if travel>=room['depthM']-room['frontWallDistanceM']:
                                await ws.send(json.dumps(dict(type='error',message='この条件では点群室の後壁が基準頭位置を通過します。情景を変更してください')));continue
                        scene_config.update(frontWallDistanceM=room['frontWallDistanceM'],
                                            roomSizeM=room['widthM'],roomHeightM=room['heightM'])
                    if (environment=='dot_room' or (environment=='white_wall' and scene_config['whiteWall'].get('surface')=='dots')) and next_config['waveform'] not in ('corridor_pitch_pair','corridor_roll') and state['eye_height_m'] is None:
                        await ws.send(json.dumps(dict(type='error',message='計測前に「目線高さを取得し直す」を押してください')));continue
                    config=next_config
                    state['participant']=participant
                    config['post_recording_s']=0 if condition=='static_vr' else 10
                    config['eye_height_m']=state['eye_height_m'];config['eye_height_q_s']=state['eye_height_q_s']
                    config['scene']=scene_config
                    if config['waveform']=='corridor_pitch_pair':
                        environment='corridor'
                        config['scene']['corridor'].update(shape='wheel',radiusM=config['wheel_radius_m'],widthM=config['wheel_width_m'],
                            surface=config['wheel_surface'],floor=config['wheel_floor'],
                            sideWalls=config['wheel_side_walls'],shell=config['wheel_shell'],
                            ceiling=config['wheel_ceiling'],gridSpacingM=1.0,
                            axisHeightM=config['wheel_center_height_m'],
                            centerHeightM=config['wheel_center_height_m'])
                    if config['waveform']=='corridor_roll':
                        environment='corridor'
                        if state['eye_height_m'] is not None:
                            config['roll_axis_height_m']=state['eye_height_m']
                    config['scene']['environment']=environment
                    if environment=='white_wall':
                        if scene_config['whiteWall'].get('surface')!='dots':
                            config.update(eye_height_m=None,eye_height_q_s=None)
                        config.update(red_x_cm=state['red_x_cm'],red_y_cm=state['red_y_cm'])
                    if environment=='dot_room':
                        config.update(aperture_x_cm=state['aperture_x_cm'],aperture_offset_cm=state['aperture_offset_cm'])
                    if environment=='grid_near':
                        config['scene'].update(frontWallDistanceM=1.5,gridLineWidthM=.05)
                    trial=str(uuid.uuid4());state.update(trial_id=trial,elapsed_s=0.,scheduled_pc_s=None,last_error=None,imu_warning=None)
                    state.update(duration_s=config['duration_s'],condition=condition,environment=environment)
                    identifier=trial
                    await broadcast(dict(type='config',stimulus=config))
                    launch(prepare(identifier,role,delay))
                elif kind=='trial_height' and role=='quest' and trial and msg.get('trial_id')==trial:
                    height=msg.get('height_m');q=msg.get('q_s')
                    if config['scene']['environment']!='white_wall' or config['scene']['whiteWall'].get('surface')=='dots':continue
                    if not all(type(v) in (float,int) and math.isfinite(v) for v in (height,q)) or not .3<height<=3:continue
                    record('trial_height',trial_id=trial,height_m=height,q_s=q)
                elif kind in ('stop','shutdown'):
                    if state['imu_checking']:imu_check_stop.set()
                    identifier=trial;record('command_stop',trial_id=identifier)
                    await broadcast(dict(type='stop',trial_id=identifier));await finish(identifier,'pc-stop' if role=='operator' else 'quest-stop')
                    if kind=='shutdown' and role=='operator':stop_event.set()
                elif role=='quest' and kind in ('probe','received','frame','ended','blocked','capabilities','setup'):
                    if kind=='frame' and trial and msg.get('trial_id')==trial and state.get('condition')=='passthrough_ar':
                        head=msg.get('head')
                        if not (isinstance(head,list) and len(head)==7 and
                                all(type(v) in (int,float) and math.isfinite(v) for v in head) and
                                abs(sum(v*v for v in head[3:])-1)<.01):
                            state['last_error']='頭部位置または姿勢データが無効です。'
                            await broadcast(dict(type='stop',trial_id=trial))
                            await finish(trial,'invalid-pose')
                            continue
                    record(kind,payload=msg);state['quest_last_seen_s']=p2
                    if kind=='probe':
                        rtt=(msg['q4']-msg['q1'])-(msg['p3']-msg['p2'])
                        if rtt>=-.0001:rtts.append(max(0,rtt));state.update(sync_probes=state['sync_probes']+1,rtt_median_ms=statistics.median(rtts)*1000)
                    elif kind=='frame' and msg['trial_id']==trial:state.update(phase='running',elapsed_s=msg['elapsed_s'],quest_rendering=True)
                    elif kind in ('ended','blocked') and msg.get('trial_id')==trial:
                        if state.get('condition')=='passthrough_ar' and msg.get('reason')!='complete':
                            state['last_error']=msg.get('message') or 'AR計測が中断されました。'
                        if kind=='blocked':state['last_error']=msg.get('message','Quest未準備')
                        await finish(trial,msg.get('reason','quest-not-ready'))
                        await broadcast(dict(type='status',message=kind))
        except Exception as error:record('connection_error',message=str(error))
        finally:
            role=peers.pop(ws,None);subscribers.discard(ws);record('disconnected',role=role)
            if role=='quest':
                height_request=None
                state.update(eye_height_m=None,eye_height_q_s=None,height_pending=False,quest_ar=False,ar_ready=False,quest_xr=False,quest_rendering=False,quest_visible=False,quest_software_current=False)
                if trial and state.get('condition')=='passthrough_ar':
                    state['last_error']='Questが切断され、AR計測を中断しました。'
                if trial and state.get('condition') not in PC_TIMED_SCENES:
                    identifier=trial;await broadcast(dict(type='stop',trial_id=identifier));await finish(identifier,'quest-disconnect')
    async def publish():
        while not stop_event.is_set():
            if state['height_pending'] and time.perf_counter()-state.get('height_requested_pc_s',0)>5:
                state.update(height_pending=False,last_error='高さ取得がタイムアウトしました。装着とVR表示を確認して再取得してください')
            payload=json.dumps(snapshot(),ensure_ascii=False)
            for ws in list(subscribers):
                try:await ws.send(payload)
                except Exception:pass
            await asyncio.sleep(.25)
    async def hardware_poll():
        while not stop_event.is_set():
            if args.vendor_directory and capture is None:
                available=await asyncio.to_thread(vendor_present)
                if args.vendor_directory and capture is None:state['vendor_available']=available
            await asyncio.sleep(5)
    scheme='https' if tls else 'http'
    print(f'PC: {scheme}://localhost:{args.http_port}/operator.html#token={token}',flush=True)
    print(f'Quest: {scheme}://localhost:{args.http_port}/quest.html#token={token}',flush=True)
    record('session',stimulus=config,pc_control=True)
    publisher=asyncio.create_task(publish());hardware=asyncio.create_task(hardware_poll())
    try:
        async with serve(client,'127.0.0.1',args.ws_port,ssl=tls,max_size=262144):await stop_event.wait()
    finally:
        if trial:await finish(trial,'server-shutdown')
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        publisher.cancel();hardware.cancel();await asyncio.gather(publisher,hardware,return_exceptions=True)
        if capture is not None:await close_capture(capture)
        httpd.shutdown();httpd.server_close();log.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cert');p.add_argument('--key');p.add_argument('--token')
    p.add_argument('--stimulus',default='results/stimulus/stimulus.json');p.add_argument('--output',required=True)
    p.add_argument('--http-port',type=int,default=8443);p.add_argument('--ws-port',type=int,default=8765)
    p.add_argument('--start-delay',type=float,default=10);p.add_argument('--allow-desktop-simulation',action='store_true');p.add_argument('--vendor-directory')
    p.add_argument('--standby-vendor')
    args=p.parse_args()
    if not 3<=args.start_delay<=30:p.error('--start-delay must be 3..30 seconds')
    asyncio.run(run(args))
