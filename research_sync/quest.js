(() => {
const token=new URLSearchParams(location.hash.slice(1)).get('token')||sessionStorage.getItem('vr-sync-token');
if(!token){location.replace('/q');return;}
sessionStorage.setItem('vr-sync-token',token);
const url=(location.protocol==='https:'?'wss:':'ws:')+'//localhost:'+(window.controlWsPort||8765);
let ws=null,retry=null,attempt=0,config=null,active=null,lastPong=-Infinity,lastFrame=null;
let pendingStart=false,lastUi=-Infinity,pendingEnded=null,returning=null,reservation=null;
const probes=[];
const now=()=>performance.now()/1000;
const scene=()=>document.querySelector('a-scene');
const send=m=>{if(ws?.readyState===1){ws.send(JSON.stringify(m));return true;}return false;};
const immersed=()=>!!scene().renderer?.xr?.isPresenting;
const visible=()=>!document.hidden&&scene().renderer?.xr?.getSession?.()?.visibilityState!=='hidden';
function model(){
  if(probes.length<8)return null;
  const sorted=[...probes].sort((a,b)=>a.rtt-b.rtt).slice(0,Math.max(4,Math.floor(probes.length/2)));
  return sorted.reduce((s,p)=>s+p.offset,0)/sorted.length;
}
function ready(){return !!config&&ws?.readyState===1&&now()-lastPong<2&&model()!==null&&immersed()&&visible()&&!returning&&lastFrame!==null&&now()-lastFrame<.25;}
function applyScene(s={roomHeightM:3,roomSizeM:6,frontWallDistanceM:3,gridSpacingM:.5}){
  window.TrainScene?.select(s.environment||'grid');
  window.CorridorScene?.select(s.environment,s.corridor);
  window.WhiteWallScene?.select(s.environment,s.whiteWall,config.eye_height_m,config.red_x_cm,config.red_y_cm);
  window.DotRoomScene?.select(s.environment,s.dotRoom,config.eye_height_m);
  if(s.environment==='dot_room'&&Number.isFinite(config.eye_height_m)){
    window.DotRoomScene?.setEyeHeight(config.eye_height_m+(config.aperture_offset_cm??0)/100,(config.aperture_x_cm??0)/100);
  }
  const w=s.roomSizeM,h=s.roomHeightM,d=s.frontWallDistanceM,g=s.gridSpacingM,z=w/2-d;
  const texture=s.gridLineWidthM===.05?'#grid-thick':'#grid-standard';
  for(const [id,width,height,position,rotation] of [
    ['front',w,h,`0 ${h/2} ${-d}`,'0 0 0'],['back',w,h,`0 ${h/2} ${w-d}`,'0 180 0'],
    ['left',w,h,`${-w/2} ${h/2} ${z}`,'0 90 0'],['right',w,h,`${w/2} ${h/2} ${z}`,'0 -90 0'],
    ['floor',w,w,`0 0 ${z}`,'-90 0 0'],['ceiling',w,w,`0 ${h} ${z}`,'90 0 0']]){
    const el=document.querySelector('#scene-'+id);if(!el)continue;
    el.setAttribute('width',width);el.setAttribute('height',height);el.setAttribute('position',position);el.setAttribute('rotation',rotation);
    el.setAttribute('src',texture);
    el.setAttribute('material','repeat',`${width/g} ${height/g}`);
  }
}
function ui(force=false){
  const q=now();if(!force&&q-lastUi<.25)return;lastUi=q;
  let text,japanese;
  if(reservation){const off=model();const left=off===null?reservation.fallbackExpiry-q:reservation.scheduled_pc_s-(q+off);text='START IN '+Math.max(0,Math.ceil(left));japanese='PCから開始予約を受信しました。開始まで約'+Math.max(0,Math.ceil(left))+'秒';}
  else if(active){const t=q-active.q_start_s,T=config.duration_s;text='RUNNING '+Math.floor(t)+' / '+T+' s';japanese=t>=T?'刺激終了・記録中 '+Math.floor(t-T)+' / '+(config.post_recording_s||0)+'秒':'刺激中 '+Math.floor(t)+' / '+T+'秒';}
  else if(ws?.readyState!==1){text='RECONNECTING - please wait';japanese='自動再接続中です。そのままお待ちください。';}
  else if(!immersed()){text='Enter VR to continue';japanese='初回はVRボタンで入ってください。試行の開始・停止はPCで操作します。';}
  else if(returning){text='STOPPING - please wait';japanese='停止位置へ戻しています。';}
  else if(!ready()){text='SYNCING '+Math.min(8,probes.length)+' / 8';japanese='時計を同期中です…';}
  else {text='READY - PC control';japanese='準備完了。PCの計測ソフトから開始を予約できます。';}
  document.querySelector('#status').textContent=japanese;
  document.querySelector('#vr-status')?.setAttribute('text','value',text);
  document.querySelector('#vr-menu')?.setAttribute('visible',!active);
  document.querySelector('#vr-stop')?.setAttribute('visible',!!active);
  document.querySelector('#vr-start')?.setAttribute('material','color',ready()&&!pendingStart?'#227345':'#59636b');
}
function finish(reason,cancelReservation=true){
  const target=active||(cancelReservation?reservation:null);
  if(target){
    const event={type:'ended',trial_id:target.trial_id,q_s:now(),reason};
    if(!send(event))pendingEnded=event;
    if(active&&(reason!=='complete'||config.return_to_baseline_after_recording)){
      const z=document.querySelector('#world').object3D.position.z;
      returning={at:now(),z,target_z:active.base_z};
    }
  }
  active=null;if(cancelReservation)reservation=null;pendingStart=false;ui(true);
}
function invalidate(reason,preserveReservation=false){finish(reason,!preserveReservation);probes.length=0;lastPong=-Infinity;ui(true);}
function checkReservation(activate){
  if(!reservation)return;
  const offset=model(),q=now(),late=offset===null?q-reservation.fallbackExpiry:q+offset-reservation.scheduled_pc_s;
  if(late>.15||(late>=0&&!ready())){
    const id=reservation.trial_id;reservation=null;pendingStart=false;
    const reason = !immersed() ? 'VRモードに入っていません。QuestブラウザのVRボタンを押してください。'
      : !visible() ? 'VR画面が非表示です。Questを装着して計測画面に戻ってください。'
      : lastFrame===null || q-lastFrame>=.25 ? 'VR描画が停止しています。Questのページを再読み込みし、VRに入り直してください。'
      : offset===null || q-lastPong>=2 ? '時計同期が未完了です。VRに入って数秒待ってください。'
      : returning ? '映像を初期位置に戻しています。' : '開始時刻を過ぎました。';
    send({type:'blocked',trial_id:id,message:reason+' 準備後に再予約してください。'});ui(true);return;
  }
  if(activate&&late>=0&&ready()){
    if(config.scene?.environment==='white_wall'&&config.scene.whiteWall.surface!=='dots'){
      const id=reservation.trial_id;
      try{
        const xr=scene().renderer.xr;
        const pose=xr.getFrame().getViewerPose(xr.getReferenceSpace());
        const height=pose?.transform.position.y;
        if(!Number.isFinite(height)||height<=.3||height>3||pose.emulatedPosition)throw new Error('Invalid XR pose');
        window.WhiteWallScene.setEyeHeight(height);
        send({type:'trial_height',trial_id:id,height_m:height,q_s:q});
      }catch(error){
        reservation=null;pendingStart=false;
        send({type:'blocked',trial_id:id,message:'目線高さを取得できません。Questの装着とトラッキングを確認して再予約してください。'});
        ui(true);return;
      }
    }
    active={...reservation,q_start_s:reservation.scheduled_pc_s-offset,offset,base_z:document.querySelector('#world').object3D.position.z};reservation=null;ui(true);
  }
}
function requestStart(){
  if(active||reservation||pendingStart||!ready())return;
  pendingStart=send({type:'start'});
}
function stop(){finish('quest-stop');send({type:'stop'});}
function onMessage(event){
  const m=JSON.parse(event.data);
  if(m.type==='config'){
    config=m.stimulus;
    if(['dot_room','white_wall'].includes(config.scene?.environment)&&!active){
      document.querySelector('#world').object3D.position.z=0;
      returning=null;
    }
    applyScene(config.scene);
    if(['ap_velocity_log_downsweep','ap_velocity_log_band_sweep'].includes(config.waveform))ResearchWaveform.evaluate(0,config);
    window.FixationTarget?.configure(scene(),config.fixation);
    const s=config.scene,corridor=s?.environment==='corridor'?s.corridor:null;
    const dotRoom=s?.environment==='dot_room'?s.dotRoom:null;
    send({type:'setup',q_s:now(),reference:(s?.environment==='white_wall' && s.whiteWall.lock)||'fixed local-floor origin',ap_positive:'world -Z',
      environment:s?.environment??'grid',wall_distance_m:corridor?null:dotRoom?.frontWallDistanceM??(s?.environment==='white_wall'?s.whiteWall.frontWallDistanceM:null)??s?.frontWallDistanceM??3,
      wall_width_m:dotRoom?.widthM??corridor?.widthM??s?.roomSizeM??6,wall_height_m:dotRoom?.heightM??corridor?.heightM??s?.roomHeightM??3,
      grid_spacing_m:corridor||dotRoom?null:s?.gridSpacingM??.5,
      grid_line_width_m:corridor||dotRoom?null:s?.gridLineWidthM??.005859375,
      ...(dotRoom?{room_depth_m:dotRoom.depthM,aperture_diameter_deg:dotRoom.apertureDiameterDeg}:{}),alignment_required:false});
    if(pendingEnded){send(pendingEnded);pendingEnded=null;}
  }
  if(m.type==='red_offset'&&config?.scene?.environment==='white_wall'&&!active&&!reservation){
    window.WhiteWallScene.setEyeHeight(m.height_m,m.x_cm,m.offset_cm);
  }
  if(m.type==='aperture_offset'&&config?.scene?.environment==='dot_room'&&!active&&!reservation){
    window.DotRoomScene.setEyeHeight(m.height_m+m.offset_cm/100,(m.x_cm??0)/100);
  }
  if(m.type==='capture_height'){
    try{
      if(active||reservation||returning)throw new Error('試行中・予約中は高さを変更できません');
      if(!immersed()||!visible()||lastFrame===null||now()-lastFrame>.25)throw new Error('Questを装着してVR表示に入ってください');
      const height=window.FixationTarget.captureHeight(scene());
      if(config?.scene?.environment==='white_wall')window.WhiteWallScene.setEyeHeight(height);
      if(config?.scene?.environment==='dot_room'){
        window.DotRoomScene.setEyeHeight(height+(m.offset_cm??0)/100,(m.x_cm??0)/100);
      }
      send({type:'height_result',request_id:m.request_id,ok:true,height_m:height,q_s:now()});
    }catch(error){send({type:'height_result',request_id:m.request_id,ok:false,message:error.message,q_s:now()});}
  }
  if(m.type==='pong'){
    const q4=now(),rtt=q4-m.q1-(m.p3-m.p2),offset=(m.p2+m.p3-m.q1-q4)/2;
    if(rtt>=-.0001){probes.push({rtt,offset});if(probes.length>240)probes.shift();lastPong=q4;}
    send({type:'probe',q1:m.q1,p2:m.p2,p3:m.p3,q4});ui();
  }
  if(m.type==='start'){
    pendingStart=false;
    send({type:'received',trial_id:m.trial_id,q_receive_s:now(),scheduled_pc_s:m.scheduled_pc_s});
    if(active||reservation||!config){
      send({type:'blocked',trial_id:m.trial_id,message:'Already active or missing stimulus configuration'});return;
    }
    reservation={...m,fallbackExpiry:now()+Math.max(0,m.scheduled_pc_s-(m.pc_sent_s??m.scheduled_pc_s-3))};ui(true);
  }
  if(m.type==='stop')finish('remote-stop');
  if(m.type==='error'){pendingStart=false;ui(true);}
}
function connect(){
  if(ws&&(ws.readyState===0||ws.readyState===1))return;
  if(retry!==null){clearTimeout(retry);retry=null;}
  const socket=new WebSocket(url);ws=socket;probes.length=0;lastPong=-Infinity;config=null;
  socket.onopen=()=>{
    if(ws!==socket)return;attempt=0;
    send({role:'quest',token,user_agent:navigator.userAgent,client_version:'pc-control-v20',dot_room:!!window.DotRoomScene,white_wall:!!window.WhiteWallScene});
    send({type:'capabilities',secure_context:window.isSecureContext,xr_available:!!navigator.xr,user_agent:navigator.userAgent});ui(true);
  };
  socket.onmessage=e=>{if(ws===socket)onMessage(e);};
  socket.onclose=()=>{
    if(ws!==socket)return;invalidate('disconnect');
    retry=setTimeout(()=>{retry=null;connect();},Math.min(5000,500*2**attempt++));
  };
  socket.onerror=()=>socket.close();
}
setInterval(()=>{
  checkReservation(false);
  // XR frames can stop on headset removal while page timers and sockets keep
  // running. Detect this here too, without waiting for another XR tick.
  if(active&&lastFrame!==null&&now()-lastFrame>2)invalidate('frame-suspension');
  if(ws?.readyState===1){
    if(Number.isFinite(lastPong)&&now()-lastPong>3){invalidate('heartbeat-lost');ws.close();}
    else send({type:'ping',q1:now(),xr_presenting:immersed(),visible:visible(),rendering:lastFrame!==null&&now()-lastFrame<.25});
  }else if(retry===null)connect();
  ui();
},250);
document.addEventListener('visibilitychange',()=>{
  invalidate(document.hidden?'hidden':'visible-again',true);
  if(!document.hidden)connect();
});
scene().addEventListener('exit-vr',()=>{window.FixationTarget?.clearHeight();send({type:'height_invalidated'});invalidate('xr-exited',true);});
scene().addEventListener('enter-vr',()=>{probes.length=0;lastPong=-Infinity;connect();ui(true);});
document.querySelector('#vr-start')?.addEventListener('click',requestStart);
document.querySelector('#vr-stop')?.addEventListener('click',stop);
AFRAME.registerComponent('research-driver',{
  tick(){
    const q=now(),world=document.querySelector('#world').object3D;
    if(active&&lastFrame!==null&&q-lastFrame>2)invalidate('frame-suspension');
    lastFrame=q;
    window.FixationTarget?.tick(scene(),active?Math.max(0,q-active.q_start_s):0);
    window.WhiteWallScene?.updatePose(scene().renderer?.xr);
    checkReservation(true);
    if(active&&(!immersed()||!visible()||q-lastPong>2))invalidate('xr-or-heartbeat-lost');
    if(!active){
      if(returning){const u=Math.min(1,(q-returning.at)/2),e=u*u*(3-2*u);world.position.z=returning.z*(1-e)+returning.target_z*e;if(u>=1)returning=null;}
      ui();return;
    }
    const t=q-active.q_start_s;
    if(t<0){ui();return;}
    if(t>=config.duration_s+(config.post_recording_s||0)){
      world.position.z=config.hold_final_position?active.base_z-ResearchWaveform.evaluate(config.duration_s,config).x:active.base_z;
      if(config.waveform==='corridor_roll'){
        const end=ResearchWaveform.evaluate(config.duration_s,config);
        window.CorridorScene?.setRoll(end.roll_deg,config.roll_axis_height_m);
      }
      if(config.waveform==='corridor_pitch_pair'){
        const end=ResearchWaveform.evaluate(config.duration_s,config);
        window.CorridorScene?.setPitch(end.pitch_deg,config.pitch_axis_height_m);
      }
      finish('complete');return;
    }
    const post=t>=config.duration_s;
    const s=ResearchWaveform.evaluate(Math.min(t,config.duration_s),config);world.position.z=active.base_z-s.x;
    const roll=s.roll_deg===undefined?{}:{roll_deg:s.roll_deg,roll_deg_s:s.roll_deg_s};
    const pitch=s.pitch_deg===undefined?{}:{pitch_deg:s.pitch_deg,pitch_deg_s:s.pitch_deg_s};
    if(s.pitch_deg!==undefined)window.CorridorScene?.setPitch(s.pitch_deg,config.pitch_axis_height_m);
    if(s.roll_deg!==undefined)window.CorridorScene?.setRoll(s.roll_deg,config.roll_axis_height_m);
    send({type:'frame',trial_id:active.trial_id,q_apply_s:q,pc_estimate_s:q+active.offset,
      condition:config.condition||'multicosine',fixation_anchor:window.WhiteWallScene?.position?.() ?? window.FixationTarget?.position(),elapsed_s:t,ap_m:s.x,ap_m_s:s.v,ap_m_s2:s.a,...roll,...pitch,state:'software-transform',
      recording_phase:post?'post-stimulus':'stimulus',
      timing_kind:'A-Frame tick performance.now; not predicted display time or photons'});ui();
  }
});
connect();
})();
