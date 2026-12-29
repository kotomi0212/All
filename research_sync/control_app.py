"""Native PC acquisition console. Starts/stops recording, never runs analysis."""
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import secrets
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import urllib.request
from uuid import uuid4
from websockets.asyncio.client import connect

from . import SERVICE_VERSION, PC_TIMED_SCENES
from .trial_stimuli import WHITE_TRIALS

ROOT=Path(__file__).resolve().parent
VENDOR=Path(r'C:\Program Files (x86)\テック技販\コムバランス制御ソフトウェア')
ADB=Path(r'C:\Program Files\Meta Quest Developer Hub\resources\bin\adb.exe')
HIDDEN=getattr(subprocess,'CREATE_NO_WINDOW',0)
NEAR_GRID_LABEL='格子室（正面壁まで1.5 m・線幅5 cm）'
DOT_WALL_LABEL='点群壁（正面1.5 m・中央20°無点領域・目線高さ）'
ENVIRONMENTS={
    '従来の格子室':'grid',
    NEAR_GRID_LABEL:'grid_near',
    '点群室（正面1 m・左右各3 m・中央20°）':'dot_room',
    '白壁＋赤点（正面1.5 m・直径2 cm・目線高さ）':'white_wall',
    DOT_WALL_LABEL:'white_wall',
    '電車の車窓（景色の自動スクロールなし）':'train',
    '点群の無限廊下':'corridor',
}

class ControlApp:
    def __init__(self,root):
        self.root=root;root.title('VR × ComBalance 計測');root.geometry('1060x900');root.minsize(860,600)
        self.events=queue.Queue();self.loop=asyncio.new_event_loop();self.ws=None;self.server_process=None
        self.connecting=False;self.connected=False;self.closing=False;self.last_status=None;self.connection_task=None
        self.preview_mode=False;self.switching=False
        self.reviewed_paths=set();self.review_busy=False;self.named_directory=None
        threading.Thread(target=self.loop.run_forever,daemon=True).start()
        style=ttk.Style(root);style.configure('Title.TLabel',font=('Yu Gothic UI',22,'bold'));style.configure('Card.TLabel',font=('Yu Gothic UI',13))
        frame=ttk.Frame(root,padding=24);frame.pack(fill='both',expand=True)
        header=ttk.Frame(frame);header.pack(fill='x')
        ttk.Label(header,text='VR × ComBalance 計測',style='Title.TLabel').pack(side='left')
        ttk.Label(frame,text='予備① 単一正弦波／予備② 0.2↔0.4 Hz 2周波スイープ ｜ USB接続 ｜ CSV保存',padding=(0,7)).pack(anchor='w')
        ttk.Label(frame,text='初回だけQuest Browserで http://localhost:8443 を開き、VRボタンで入ってください。\n以後の開始・停止はこのPCで操作できます。',padding=(0,8)).pack(anchor='w')
        self.preference_path=ROOT/'recordings/naming_preferences.json'
        try:prefs=json.loads(self.preference_path.read_text(encoding='utf-8'))
        except (OSError,ValueError):prefs={}
        form=ttk.Frame(frame);form.pack(fill='x',pady=5)
        self.subject=tk.StringVar(value=prefs.get('subject',''));self.height_cm=tk.StringVar(value=str(prefs.get('height_cm','')));self.trial_number=tk.StringVar(value=str(prefs.get('trial_number',1)))
        self.participant_fields=[]
        for label,var,width in [('被験者',self.subject,18),('身長 cm',self.height_cm,7),('次の試行番号',self.trial_number,7)]:
            ttk.Label(form,text=label).pack(side='left',padx=(0,5));entry=ttk.Entry(form,textvariable=var,width=width);entry.pack(side='left',padx=(0,12));self.participant_fields.append(entry)
        self.reset_number=ttk.Button(form,text='番号を1にリセット',command=lambda:self.trial_number.set('1'));self.reset_number.pack(side='left')
        cards=ttk.Frame(frame);cards.pack(fill='x',pady=14);self.cards={}
        for i,(key,title) in enumerate([('quest','Quest接続'),('vr','VR描画'),('force','ComBalance'),('imu','頭部IMU'),('clock','時刻対応')]):
            box=ttk.LabelFrame(cards,text=title,padding=12);box.grid(row=0,column=i,sticky='nsew',padx=4);cards.columnconfigure(i,weight=1)
            var=tk.StringVar(value='未接続');self.cards[key]=var;ttk.Label(box,textvariable=var,style='Card.TLabel').pack(anchor='w')
        from .study_stimuli import available_conditions
        self.conditions={**available_conditions(), **WHITE_TRIALS}
        self.condition=tk.StringVar(value=next(iter(self.conditions)))
        self.condition_box=ttk.Combobox(frame,textvariable=self.condition,values=list(self.conditions),state='readonly',width=56)
        self.condition_box.configure(postcommand=lambda:self.root.after_idle(self.style_conditions))
        self.condition_box.bind('<<ComboboxSelected>>',lambda _:self.condition_box.configure(
            foreground='#888' if self.conditions[self.condition.get()]=='corridor_roll_10deg_s' else '#000'))
        self.condition_box.pack(anchor='w')
        self.environment=tk.StringVar(value=next(label for label,key in ENVIRONMENTS.items() if key=='dot_room'))
        ttk.Label(frame,text='情景').pack(anchor='w')
        self.environment_box=ttk.Combobox(frame,textvariable=self.environment,values=[k for k in ENVIRONMENTS if k!=DOT_WALL_LABEL],state='readonly',width=56)
        self.environment_box.pack(anchor='w')
        self.condition_box.bind('<<ComboboxSelected>>',self.select_scene,add='+')
        height_row=ttk.Frame(frame);height_row.pack(fill='x',pady=5)
        self.height_button=ttk.Button(height_row,text='目線高さを取得し直す',command=self.capture_height,state='disabled')
        self.height_button.pack(side='left');self.eye_height=tk.StringVar(value='計測前に目線高さを取得してください')
        ttk.Label(height_row,textvariable=self.eye_height).pack(side='left',padx=12)
        self.imu_button=ttk.Button(height_row,text='頭部IMUの信号確認',command=lambda:self.submit(self.command(dict(type='check_imu'))),state='disabled')
        self.imu_button.pack(side='left')
        adjust=ttk.Frame(frame);adjust.pack(fill='x',pady=2)
        self.offset_label=tk.StringVar(value='円形  左右 +0 cm  上下 +0 cm')
        ttk.Label(adjust,textvariable=self.offset_label,width=32).pack(side='left')
        self.offset_buttons=[]
        self.held_direction=self.repeat_timer=None
        self.directions={'Left':('x',-1),'Right':('x',1),'Up':('y',1),'Down':('y',-1)}
        for key,label in zip(self.directions,'←→↑↓'):
            button=ttk.Button(adjust,text=label,width=4,state='disabled',command=lambda k=key:self.adjust_aperture(k))
            button.bind('<ButtonPress-1>',lambda e,k=key:self.begin_adjustment(k))
            button.bind('<ButtonRelease-1>',self.end_adjustment)
            button.bind('<Leave>',self.end_adjustment)
            button.pack(side='left',padx=2);self.offset_buttons.append(button)
            root.bind(f'<KeyPress-{key}>',self.aperture_key)
            root.bind(f'<KeyRelease-{key}>',self.release_key)
        reset=ttk.Button(adjust,text='補正リセット',state='disabled',command=lambda:self.adjust_aperture(None))
        reset.pack(side='left',padx=4);self.offset_buttons.append(reset)
        ttk.Label(adjust,text='矢印で 1 cm、長押しで連続移動').pack(side='left',padx=4)
        root.bind('<FocusOut>',self.end_adjustment)
        self.preview_requested=tk.BooleanVar(value=False)
        modes=ttk.Frame(frame);modes.pack(fill='x',pady=(6,0))
        self.mode=tk.StringVar(value='vr')
        def mode_button(value,label):
            button=ttk.Radiobutton(modes,text=label,variable=self.mode,value=value,command=self.toggle_preview)
            button.pack(side='left',padx=8)
            return button
        self.vr_box=mode_button('vr','VR映像＋床反力')
        self.static_box=mode_button('static','静止立位＋VR（100秒）')
        self.passthrough_box=mode_button('passthrough_ar','パススルー＋頭部・床反力（100秒）')
        self.force_box=mode_button('force_only','床反力のみ（100秒）')
        self.preview_box=mode_button('preview','VR映像のみ')
        self.mirror=None
        ttk.Button(header,text='Quest画面を開く',command=self.open_mirror).pack(side='right')
        row=ttk.Frame(frame);row.pack(fill='x',pady=8)
        self.connect_button=ttk.Button(row,text='USB接続・準備',command=self.prepare);self.connect_button.pack(side='left',ipady=12)
        ttk.Label(row,text='予約後の待ち時間').pack(side='left',padx=(22,5))
        self.delay=tk.StringVar(value='10');ttk.Spinbox(row,from_=3,to=30,textvariable=self.delay,width=5).pack(side='left')
        ttk.Label(row,text='秒').pack(side='left',padx=5)
        self.start_button=tk.Button(row,text='選択した試行を予約',font=('Yu Gothic UI',13,'bold'),bg='#216844',fg='white',padx=18,pady=12,command=self.start,state='disabled');self.start_button.pack(side='left',padx=16)
        self.stop_button=tk.Button(row,text='停止',font=('Yu Gothic UI',13,'bold'),bg='#a82424',fg='white',padx=25,pady=12,command=self.stop,state='disabled');self.stop_button.pack(side='left')
        self.phase=tk.StringVar(value='モードを選び「USB接続・準備」を押してください。床反力のみの場合はComBalanceだけ接続してください。')
        ttk.Label(frame,textvariable=self.phase,font=('Yu Gothic UI',15),wraplength=900,padding=(0,12)).pack(anchor='w')
        self.progress=ttk.Progressbar(frame,maximum=90);self.progress.pack(fill='x',pady=6)
        self.trial=tk.StringVar(value='試行: —');ttk.Label(frame,textvariable=self.trial).pack(anchor='w',pady=5)
        ttk.Label(frame,text='格子室の寸法は幅6 m・奥行6 m・高さ3 m、格子間隔は50 cm').pack(anchor='w',pady=8)
        save=ttk.LabelFrame(frame,text='保存先（接続中は固定）',padding=12);save.pack(fill='x',pady=12)
        self.save_root=tk.StringVar(value=str(ROOT/'recordings'));ttk.Entry(save,textvariable=self.save_root,state='readonly').pack(side='left',fill='x',expand=True)
        self.folder_button=ttk.Button(save,text='変更',command=self.choose_folder);self.folder_button.pack(side='left',padx=5)
        ttk.Button(save,text='保存先を開く',command=self.open_folder).pack(side='left')
        ttk.Label(frame,text='保存: Quest刺激CSV・ComBalance床反力／モーメントCSV・時計プローブ・生受信データ\nセンサ時刻は受信時刻と区別して保存します。センサ取得遅延・実表示遅延は未校正です。',wraplength=900).pack(anchor='w',pady=8)
        self.message=tk.StringVar(value='FRF・COM解析は実行しません。');ttk.Label(frame,textvariable=self.message,wraplength=900).pack(anchor='w')
        root.protocol('WM_DELETE_WINDOW',self.close);root.after(100,self.drain)
    def open_mirror(self):
        if self.mirror and self.mirror.poll() is None:
            self.message.set('Quest画面は開いています。タスクバーから選択してください。')
            return
        exe=Path(os.environ['LOCALAPPDATA'])/'VRComBalance/scrcpy-win64-v5.2/scrcpy.exe'
        try:
            self.mirror=subprocess.Popen([str(exe),'--select-usb','--no-control','--no-audio',
                '--max-size=960','--max-fps=15','--video-bit-rate=2M','--window-width=640',
                '--window-title=Quest Monitor'],env={**os.environ,'ADB':str(ADB)},creationflags=HIDDEN)
        except OSError as error:
            messagebox.showerror('Quest画面を開けません',str(error))
            return
        def check():
            code=self.mirror.poll()
            if code is None:self.root.after(1000,check)
            elif code: self.message.set('Quest画面が切断されました。USB接続・デバッグ許可を確認して再度開いてください。')
        check()

    def select_scene(self,event=None):
        locked=self.conditions[self.condition.get()] in WHITE_TRIALS.values()
        if locked:
            if not hasattr(self,'previous_scene'):self.previous_scene=self.environment.get()
            dots=self.conditions[self.condition.get()].startswith('dots_')
            self.environment.set(DOT_WALL_LABEL if dots else next(k for k,v in ENVIRONMENTS.items() if v=='white_wall'))
        elif hasattr(self,'previous_scene'):
            self.environment.set(self.previous_scene)
            del self.previous_scene
        self.environment_box['state']='disabled' if locked else 'readonly'

    def style_conditions(self):
        popdown=self.root.tk.call('ttk::combobox::PopdownWindow',self.condition_box)
        self.root.tk.call('ttk::combobox::ConfigureListbox',self.condition_box)
        listing=str(popdown)+'.f.l'
        for i,key in enumerate(self.conditions.values()):
            if key=='corridor_roll_10deg_s':
                self.root.tk.call(listing,'itemconfigure',i,'-foreground','#888','-selectforeground','#888')
    def choose_folder(self):
        if self.connection_task is not None and not self.connection_task.done():return
        name=filedialog.askdirectory()
        if name:self.save_root.set(name)
    def capture_height(self):
        self.root.focus_set()
        self.submit(self.command(dict(type='capture_height',environment=ENVIRONMENTS.get(self.environment.get()),condition='static_vr' if self.mode.get()=='static' else self.conditions[self.condition.get()])))
    def aperture_key(self,event):
        if isinstance(event.widget,(ttk.Entry,tk.Entry,tk.Text,tk.Spinbox)) or event.state & 12:return
        return self.begin_adjustment(event.keysym)
    def release_key(self,event):
        if event.keysym==self.held_direction:self.end_adjustment()
    def begin_adjustment(self,key):
        if self.offset_buttons[0].instate(['disabled']):return 'break'
        if self.held_direction!=key:
            self.end_adjustment()
            self.held_direction=key
            self.adjust_aperture(key)
            self.repeat_timer=self.root.after(300,self.repeat_adjustment)
        return 'break'
    def repeat_adjustment(self):
        self.repeat_timer=None
        if self.held_direction:
            self.adjust_aperture(self.held_direction)
            self.repeat_timer=self.root.after(100,self.repeat_adjustment)
    def end_adjustment(self,event=None):
        if self.repeat_timer is not None:self.root.after_cancel(self.repeat_timer)
        self.held_direction=self.repeat_timer=None
    def adjust_aperture(self,key):
        if key is None:self.end_adjustment()
        axis,step=self.directions.get(key,('y',0))
        self.submit(self.command(dict(type='adjust_aperture',axis=axis,step_cm=step)))
    def open_folder(self):
        if self.named_directory:os.startfile(self.named_directory);return
        path=Path(self.last_status.get('last_export') or self.last_status['save_directory']) if self.last_status else Path(self.save_root.get())
        path.mkdir(parents=True,exist_ok=True);os.startfile(str(path))
    def submit(self,coroutine):
        future=asyncio.run_coroutine_threadsafe(coroutine,self.loop)
        def done(f):
            try:f.result()
            except Exception as error:self.events.put(('error',str(error)))
        future.add_done_callback(done);return future
    @staticmethod
    def api():
        with urllib.request.urlopen('http://127.0.0.1:8443/api/session',timeout=2) as response:return json.load(response)
    async def prepare_vendor(self):
        if not (VENDOR/'MedicalFpAmp.dll').exists():raise FileNotFoundError('ComBalance制御ソフトのインストール先が見つかりません')
        helper=ROOT/'bin/ManufacturerCapture.exe'
        source=ROOT/'ManufacturerCapture.cs'
        if not helper.exists() or helper.stat().st_mtime_ns<source.stat().st_mtime_ns:
            helper.parent.mkdir(exist_ok=True)
            compiler=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
            await asyncio.to_thread(subprocess.run,[str(compiler),'/nologo','/target:exe','/reference:System.Web.Extensions.dll','/out:'+str(helper),str(source)],check=True,capture_output=True,creationflags=HIDDEN)

    def set_modes_enabled(self,enabled):
        for button in (self.preview_box,self.static_box,self.vr_box,self.force_box,self.passthrough_box):
            button['state']='normal' if enabled else 'disabled'

    def toggle_preview(self):
        if self.mode.get() in ('vr','preview'):self.select_scene()
        else:
            self.condition_box['state']='disabled'
            self.environment_box['state']='disabled' if self.mode.get() in (*PC_TIMED_SCENES,'passthrough_ar') else 'readonly'
        if self.mode.get() in ('vr','preview'):self.condition_box['state']='readonly'
        target=self.mode.get()=='preview'
        self.preview_requested.set(target)
        if self.connected and target==self.preview_mode and self.last_status:
            self.show_status(self.last_status)
        if not self.connected or target==self.preview_mode:return
        self.switching=True
        self.set_modes_enabled(False)
        self.start_button['state']=self.imu_button['state']='disabled'
        self.submit(self.change_mode(target))

    async def change_mode(self,target):
        if not target:await self.prepare_vendor()
        await self.command(dict(type='set_preview',preview=target))

    def prepare(self):
        if self.connecting or self.closing:return
        self.connecting=True;self.connect_button['state']='disabled';self.phase.set('USBと計測サーバーを準備しています…')
        self.set_modes_enabled(False)
        self.submit(self.prepare_async(Path(self.save_root.get()),self.preview_requested.get(),self.mode.get() in PC_TIMED_SCENES))
    async def prepare_async(self,save_root,preview,force_only=False):
        try:
            def usb():
                if not ADB.exists():raise FileNotFoundError('Meta Quest Developer HubのADBが見つかりません')
                result=subprocess.run([str(ADB),'devices'],capture_output=True,text=True,timeout=15,creationflags=HIDDEN)
                if not any(line.rstrip().endswith('\tdevice') for line in result.stdout.splitlines()):raise RuntimeError('QuestのUSB接続とUSBデバッグの許可を確認してください')
                for port in (8443,8765):subprocess.run([str(ADB),'reverse',f'tcp:{port}',f'tcp:{port}'],capture_output=True,check=True,timeout=15,creationflags=HIDDEN)
            if not force_only:await asyncio.to_thread(usb)
            try:info=await asyncio.to_thread(self.api)
            except Exception:
                standby=preview and (VENDOR/'MedicalFpAmp.dll').exists()
                if preview:
                    if not standby:save_root=save_root/'visual-preview'
                else:
                    await self.prepare_vendor()
                save_root.mkdir(parents=True,exist_ok=True);name='session-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:6]
                startup=(save_root/(name+'-service.log')).open('x',encoding='utf-8')
                token_path=ROOT/'recordings/.control-token';token_path.parent.mkdir(exist_ok=True)
                if not token_path.exists():
                    try:
                        with token_path.open('x',encoding='ascii') as stream:stream.write(secrets.token_urlsafe(24))
                    except FileExistsError:pass
                local_token=token_path.read_text(encoding='ascii').strip()
                args=[sys.executable,'-m','research_sync.server','--output',str(save_root/name),'--token',local_token]
                if not preview:args.extend(['--vendor-directory',str(VENDOR)])
                if standby:args.extend(['--standby-vendor',str(VENDOR)])
                try:self.server_process=subprocess.Popen(args,cwd=str(ROOT.parent),stdout=startup,stderr=subprocess.STDOUT,creationflags=HIDDEN)
                finally:startup.close()
                for _ in range(40):
                    await asyncio.sleep(.25)
                    if self.server_process.poll() is not None:raise RuntimeError('サーバーを開始できません。別の計測ソフトがポートを使用していないか確認してください')
                    try:info=await asyncio.to_thread(self.api);break
                    except Exception:continue
                else:raise TimeoutError('計測サーバーの起動が確認できません')
            self.check_server(info['status'],preview)
            self.preview_mode=preview
            if self.connection_task is None or self.connection_task.done():self.connection_task=asyncio.create_task(self.connection_loop())
            self.events.put(('prepared',None))
        finally:self.connecting=False
    @staticmethod
    def check_server(status,preview):
        if status.get('service_version')!=SERVICE_VERSION:raise RuntimeError('古い計測サーバーが起動しています。旧計測ソフトを終了し、このソフトで再接続してください')
        if preview is not None and status['vendor_enabled'] == preview:raise RuntimeError('別のモードの計測サーバーが起動しています。起動中のソフトを終了し、選択したモードで再接続してください')
    async def connection_loop(self):
        while not self.closing:
            try:
                info=await asyncio.to_thread(self.api)
                self.check_server(info['status'],None)
                async with connect(('wss' if info['tls'] else 'ws')+f'://127.0.0.1:{info["ws_port"]}') as ws:
                    self.ws=ws;await ws.send(json.dumps(dict(role='operator',token=info['token'],subscribe_status=True)))
                    self.events.put(('connected',None))
                    async for raw in ws:
                        msg=json.loads(raw)
                        if msg['type']=='system_status':self.last_status=msg;self.events.put(('status',msg))
                        elif msg['type']=='error':self.events.put(('server_error',msg['message']))
            except Exception as error:
                if not self.closing:self.events.put(('disconnected',str(error)))
            finally:self.ws=None
            if not self.closing:await asyncio.sleep(1)
    async def command(self,message):
        if self.ws is None:raise RuntimeError('PCと計測サーバーが接続されていません')
        await self.ws.send(json.dumps(message))
    def start(self):
        try:
            delay=float(self.delay.get())
            if not 3<=delay<=30:raise ValueError('待ち時間は3～30秒にしてください')
            request=dict(type='start',preview=self.preview_mode,start_delay_s=delay,condition=self.conditions[self.condition.get()],
                         environment=ENVIRONMENTS[self.environment.get()])
            if self.mode.get() in PC_TIMED_SCENES:
                request.update(condition=self.mode.get(),environment=PC_TIMED_SCENES[self.mode.get()])
            elif self.mode.get()=='passthrough_ar':
                request.update(condition='passthrough_ar',environment='quest_passthrough')
            elif self.mode.get()=='static':
                request.update(condition='static_vr')
            condition=request['condition']
            needs_height=(condition.startswith('dots_') or condition in ('dot','spinner') or
                          (request['environment']=='dot_room' and not condition.startswith('corridor_')))
            if needs_height and (self.last_status or {}).get('eye_height_m') is None:
                if messagebox.askokcancel('予約前に目線高さが必要です',
                        'Questを装着してVRに入り、正面を向いてください。OKで目線高さを取得します。\n'
                        '高さを確認後、もう一度予約ボタンを押してください。',parent=self.root):
                    self.capture_height()
                return
            if not self.preview_mode:
                from .named_recording import participant_info
                request['participant']=participant_info(dict(subject=self.subject.get(),height_cm=self.height_cm.get(),trial_number=self.trial_number.get()))
            self.start_button['state']='disabled';self.submit(self.command(request))
        except Exception as error:messagebox.showerror('開始できません',str(error))
    def stop(self):self.submit(self.command(dict(type='stop')))
    def show_status(self,s):
        preview=s.get('vendor_enabled') is False
        self.preview_mode=preview
        if self.switching and preview==self.preview_requested.get():self.switching=False
        if not self.switching:self.preview_requested.set(preview)
        if not self.switching:
            if preview:self.mode.set('preview')
            elif self.mode.get()=='preview':self.mode.set('vr')
        force=self.mode.get() in PC_TIMED_SCENES
        locked=self.switching or self.connecting or self.closing or s['busy'] or self.review_busy
        self.set_modes_enabled(not locked and not s.get('height_pending'))
        static=self.mode.get()=='static'
        self.cards['quest'].set('接続済み' if s['quest_connected'] else '未接続')
        self.cards['vr'].set('表示の更新待ち' if s['quest_connected'] and not s['quest_software_current'] else '描画中' if s['quest_rendering'] and s['quest_xr'] else '装着・VR待ち')
        passthrough=self.mode.get()=='passthrough_ar'
        ar_ready=s.get('ar_ready',False) and s.get('pc_now_s',0)-s.get('quest_last_seen_s',0)<1
        if passthrough:
            self.cards['vr'].set('頭部追跡中' if ar_ready else 'AR準備待ち')
        if force:
            self.cards['quest'].set('PC接続不要')
            self.cards['vr'].set('使用しません')
        force_text=s['combalance_state'] if s['vendor_available'] is not False else 'USB未接続'
        self.cards['force'].set(force_text)
        imu_status=s.get('imu_status','unchecked')
        imu_labels=dict(unchecked='未確認',checking='確認中',no_data='データなし',all_zero='信号が全ゼロ',
                        constant='信号に変化なし',receiving='信号確認済み',error='確認エラー')
        imu_label=imu_labels[imu_status]
        if imu_status=='receiving' and s.get('imu_live'):imu_label='受信中'
        self.cards['imu'].set('使用しません' if preview else 'USB未接続' if s['vendor_available'] is False else imu_label)
        self.cards['clock'].set(f'RTT {s["rtt_median_ms"]:.1f} ms' if s['rtt_median_ms'] is not None else '時計通信待ち')
        phase=s['phase'];labels=dict(idle='待機中',preparing='ComBalanceの接続・取得準備中…',running=f'計測中 {s["elapsed_s"]:.1f} / {s["duration_s"]:g}秒',saving='停止・CSV保存中…',complete='計測完了・保存確認待ち',stopped='中断・保存確認待ち',error='エラー: '+str(s.get('last_error') or '詳細を確認してください'))
        if preview:
            labels.update(idle='VR映像確認・待機中',preparing='再生準備中…',complete='映像再生完了',stopped='映像再生を中断しました',
                          running=f'映像再生中 {s["elapsed_s"]:.1f} / {s["duration_s"]:g}秒')
        if phase=='running' and s['elapsed_s']>=s['duration_s']:
            labels['running']=f'刺激終了・記録中 {s["elapsed_s"]-s["duration_s"]:.1f} / 10秒'
        if phase=='countdown' and s.get('condition') in PC_TIMED_SCENES:
            text=f'約{max(0,s["scheduled_pc_s"]-time.perf_counter()):.0f}秒後に床反力計測を開始します（100秒）'
        elif phase=='countdown' and s.get('condition')=='passthrough_ar':
            text=f'AR計測開始まで約{max(0,s["scheduled_pc_s"]-time.perf_counter()):.0f}秒。正面を向いてください。'
        elif phase=='countdown':
            guide=('QuestブラウザのVRボタンを押してください。' if not s['quest_xr'] else
                   'Questを装着し、VR画面に戻ってください。' if not s['quest_rendering'] or not s.get('quest_visible',True) else
                   '正面を向いてください。')
            text=f'開始まで約{max(0,s["scheduled_pc_s"]-time.perf_counter()):.0f}秒。{guide}'
        elif phase=='stopped' and s.get('last_error') and not s['elapsed_s']:
            text='開始できませんでした。'+s['last_error']
        else:text=labels.get(phase,phase)
        self.phase.set(text);self.progress['maximum']=s['duration_s'];self.progress['value']=min(s['duration_s'],s['elapsed_s']);self.trial.set('試行: '+(s['trial_id'] or '—'))
        enabled=self.connected and not locked and (force or (s['quest_connected'] and s['quest_software_current'])) and not s['busy'] and s['phase']!='error' and s['vendor_available'] is not False
        if passthrough:enabled=enabled and ar_ready
        elif not force and s.get('quest_ar'):enabled=False
        height=s.get('eye_height_m');pending=s.get('height_pending',False)
        self.eye_height.set('取得中…' if pending else f'取得済み: {height:.3f} m（床基準）' if height is not None else '未取得（Questを装着し、VRに入ってから取得）')
        if ENVIRONMENTS.get(self.environment.get())=='white_wall' and self.environment.get()!=DOT_WALL_LABEL and not pending:
            self.eye_height.set('赤点調整は目線高さを取得後に可能（開始時に再取得）')
        if (ENVIRONMENTS.get(self.environment.get())=='dot_room' or self.environment.get()==DOT_WALL_LABEL) and not pending:
            label='計測前に目線高さを取得してください'
            if height is not None:label=f'目線高さ {height:.3f} m で固定（床基準）'
            self.eye_height.set(label)
        if passthrough:self.eye_height.set('Questの床基準で頭部の位置と角度を自動記録')
        self.height_button['state']='normal' if not force and not passthrough and not s.get('quest_ar') and self.connected and s['quest_software_current'] and s['quest_connected'] and not s['busy'] and not pending else 'disabled'
        env=ENVIRONMENTS.get(self.environment.get())
        white=env=='white_wall'
        label='無点領域' if self.environment.get()==DOT_WALL_LABEL else '赤点' if white else '円形'
        offset=s.get('red_y_cm' if white else 'aperture_offset_cm',0)
        x=s.get('red_x_cm' if white else 'aperture_x_cm',0)
        self.offset_label.set(f'{label}  左右 {x:+d} cm  上下 {offset:+d} cm')
        adjustable=(self.height_button.instate(['!disabled']) and height is not None
                    and env in ('white_wall','dot_room') and s.get('scene',{}).get('environment')==env)
        if not adjustable:self.end_adjustment()
        for button in self.offset_buttons:button['state']='normal' if adjustable else 'disabled'
        self.imu_button['state']='normal' if self.connected and not locked and s.get('vendor_enabled') and s['vendor_available'] is not False and not s['busy'] and not self.review_busy else 'disabled'
        for field in self.participant_fields:field['state']='disabled' if preview or s['busy'] or self.review_busy else 'normal'
        self.reset_number['state']='disabled' if preview or s['busy'] or self.review_busy else 'normal'
        self.condition_box['state']='disabled' if static or force or passthrough or s['busy'] else 'readonly'
        self.environment_box['state']='disabled' if force or passthrough or s['busy'] or (not static and self.conditions[self.condition.get()] in WHITE_TRIALS.values()) else 'readonly'
        self.folder_button['state']='disabled' if self.connected else 'normal'
        self.connect_button['state']='disabled' if locked else 'normal'
        self.start_button.configure(text='映像再生を予約' if preview else 'パススルー100秒を予約' if passthrough else '床反力100秒を予約' if force else '静止立位100秒を予約' if static else 'VR＋床反力を予約',
            state='normal' if enabled and not pending and not self.review_busy else 'disabled')
        self.stop_button['state']='normal' if self.connected else 'disabled'
        if s.get('imu_checking'):self.message.set('頭部IMUを手で少し動かし、信号が変化するか確認します。')
        elif passthrough and not ar_ready and not s['busy']:
            self.message.set('Questブラウザの同じタブで http://localhost:8443/ar を開き「ARを開始」を押してください。')
        elif not passthrough and not force and s.get('quest_ar'):
            self.message.set('通常のVRはQuestブラウザで http://localhost:8443/q に戻ってください。')
        elif s.get('last_error'):self.message.set(s['last_error'])
        elif s.get('imu_live') and phase=='running' and imu_status=='no_data':self.message.set('ComBalanceの受信が途切れています。床反力と頭部IMUのデータを確認してください。')
        elif s.get('imu_live') and phase=='running' and imu_status!='receiving':self.message.set('頭部IMUの信号を確認できません。床反力の記録は継続しています。')
        elif s.get('imu_warning'):self.message.set(s['imu_warning'])
        elif passthrough:self.message.set('ARで実際の部屋が見えることを確認してください。カメラ映像は保存しません。')
        elif force:self.message.set('Quest不要。開始前の待ち時間を除いた100秒分を別CSVにも保存します。')
        elif not s['quest_connected']:self.message.set('Questを接続し「USB接続を再確認」を押してください。')
        elif s['quest_connected'] and not s['quest_software_current']:self.message.set('Questで http://localhost:8443 を一度再読み込みしてください。PC操作用の表示に更新されます。')
        elif static:self.message.set('選択した情景を動かさず、床反力を100秒間記録します。')
        elif preview:self.message.set('VR映像確認モードです。床反力・頭部IMUは収録しません。')
        elif self.named_directory:self.message.set('確定保存先: '+self.named_directory)
        else:self.message.set('準備完了後、PCで開始を予約してください。COM・FRF解析は実行しません。')
        path=None if preview else s.get('last_export')
        if path and (Path(path)/'review_decision.json').exists():self.reviewed_paths.add(path)
        if path and not s['busy'] and path not in self.reviewed_paths and not self.review_busy:
            self.reviewed_paths.add(path);self.review_busy=True;self.set_modes_enabled(False);self.start_button['state']='disabled'
            self.root.after_idle(lambda:self.review_recording(path))
    def review_recording(self,path):
        try:
            from .named_recording import basename
            meta=json.loads((Path(path)/'metadata.json').read_text(encoding='utf-8'))
            if not meta.get('participant'):
                self.review_busy=False;self.message.set('旧形式の記録です。被験者情報付きの新しい試行から名前付き保存が利用できます。');return
            name=basename(meta);weight=meta.get('weight_estimate',{}).get('body_mass_kg')
            imu_warning=meta.get('external_imu_quality',{}).get('warning') or ''
            text=f'今回の記録を保存しますか？\n\n{name}\n身長: {meta["participant"]["height_cm"]:g} cm\n体重（床反力推定）: '+(f'{weight:.3f} kg' if weight is not None else '取得不可（CSVは空欄）')+('\n'+imu_warning if imu_warning else '')+'\n\n「いいえ」では名前付きCSVを作りません。復旧用の生データ・一時CSVは保持します。'
            if not messagebox.askyesno('記録の保存',text,parent=self.root):
                (Path(path)/'review_decision.json').write_text(json.dumps(dict(decision='not_saved'),ensure_ascii=False),encoding='utf-8')
                self.review_busy=False;self.message.set('名前付き保存を見送りました。試行番号は変更していません。');return
            self.submit(self.save_reviewed(path))
        except Exception as error:
            self.review_busy=False;self.reviewed_paths.discard(path);messagebox.showerror('保存確認',str(error))
    async def save_reviewed(self,path):
        from .named_recording import save_named
        try:
            result=await asyncio.to_thread(save_named,path,Path(path).parents[2]/'saved')
            result['source']=path
            self.events.put(('named_saved',result))
        except Exception as error:self.events.put(('named_failed',(path,str(error))))
    def drain(self):
        while True:
            try:kind,value=self.events.get_nowait()
            except queue.Empty:break
            if kind=='connected':self.connected=True;self.connect_button['state']='normal';self.connect_button['text']='USB接続を再確認'
            elif kind=='prepared':self.connect_button['state']='normal'
            elif kind=='status':self.show_status(value)
            elif kind=='disconnected':
                self.end_adjustment()
                for button in self.offset_buttons:button['state']='disabled'
                self.switching=False;self.set_modes_enabled(False)
                self.connected=False;self.start_button['state']='disabled';self.imu_button['state']='disabled'
                self.cards['imu'].set('未確認');self.phase.set('自動再接続中…')
            elif kind=='server_error':
                if not self.closing:messagebox.showerror('計測サーバーからのお知らせ',value,parent=self.root)
            elif kind=='error':
                self.message.set(value);self.connect_button['state']='normal'
                if self.switching:
                    self.switching=False;self.preview_requested.set(self.preview_mode)
                    self.mode.set('preview' if self.preview_mode else 'vr')
                    messagebox.showerror('切替できません',value,parent=self.root)
                if self.connection_task is None:
                    self.phase.set('準備できませんでした。'+value)
                    self.set_modes_enabled(True)
            elif kind=='named_saved':
                self.review_busy=False;self.named_directory=value['directory'];self.trial_number.set(str(value['next_trial_number']))
                try:(Path(value['source'])/'review_decision.json').write_text(json.dumps(dict(decision='saved',directory=value['directory']),ensure_ascii=False),encoding='utf-8')
                except OSError:pass
                self.preference_path.parent.mkdir(parents=True,exist_ok=True)
                prefs=dict(subject=self.subject.get(),height_cm=self.height_cm.get(),trial_number=self.trial_number.get())
                self.preference_path.write_text(json.dumps(prefs,ensure_ascii=False,indent=2),encoding='utf-8')
                self.message.set('確定保存先: '+self.named_directory)
            elif kind=='named_failed':
                self.review_busy=False;path,error=value
                # A number collision can be resolved in the review retry dialog.
                if messagebox.askretrycancel('保存できませんでした',error+'\n元の記録は保持されています。再試行しますか？',parent=self.root):
                    from tkinter import simpledialog
                    number=simpledialog.askinteger('試行番号','保存に使う試行番号',initialvalue=int(self.trial_number.get()),minvalue=1,parent=self.root)
                    if number is not None:
                        meta_path=Path(path)/'metadata.json';meta=json.loads(meta_path.read_text(encoding='utf-8'));meta['participant']['trial_number']=number
                        meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');self.review_busy=True;self.root.after_idle(lambda:self.review_recording(path))
            elif kind=='closed':self.root.destroy();return
        self.root.after(100,self.drain)
    def close(self):
        if self.closing:return
        self.end_adjustment()
        if self.connecting:
            messagebox.showinfo('接続準備','接続準備が終わってから終了してください。',parent=self.root);return
        if self.last_status and self.last_status.get('busy'):
            self.stop();messagebox.showinfo('計測の停止','停止を指示しました。保存確認を完了してから終了してください',parent=self.root);return
        if self.review_busy:
            messagebox.showinfo('保存確認','記録の保存確認・保存処理を完了してから終了してください',parent=self.root);return
        if self.mirror and self.mirror.poll() is None:self.mirror.terminate()
        self.closing=True;self.start_button['state']='disabled';self.phase.set('停止・保存を確認して終了しています…')
        self.submit(self.close_async())
    async def close_async(self):
        try:
            try:
                info=await asyncio.to_thread(self.api) if self.connection_task is not None else None
                if info is not None:self.check_server(info['status'],None)
            except Exception:info=None
            if info is not None:
                async with connect(('wss' if info['tls'] else 'ws')+f'://127.0.0.1:{info["ws_port"]}') as ws:
                    await ws.send(json.dumps(dict(role='operator',token=info['token'])));await ws.recv()
                    await ws.send(json.dumps(dict(type='shutdown' if self.server_process is not None else 'stop')))
                    deadline=time.monotonic()+25
                    while time.monotonic()<deadline:
                        await asyncio.sleep(.2)
                        try:status=(await asyncio.to_thread(self.api))['status']
                        except Exception:break
                        if not status['busy']:break
                    else:raise RuntimeError('機器の停止確認に時間がかかっています。生データと機器設定の復元を確認してください')
            if self.server_process is not None:await asyncio.to_thread(self.server_process.wait,20)
            self.events.put(('closed',None))
        except Exception:
            self.closing=False;raise

def main():
    root=tk.Tk();ControlApp(root);root.mainloop()

if __name__=='__main__':main()
