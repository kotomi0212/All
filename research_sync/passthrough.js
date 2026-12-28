(() => {
'use strict';
const enter = document.querySelector('#enter'), status = document.querySelector('#status');
const token = new URLSearchParams(location.hash.slice(1)).get('token');
const url = (location.protocol==='https:'?'wss:':'ws:')+'//localhost:'+window.controlWsPort;
const now = () => performance.now()/1000;
let socket, session, reference, gl, layer, trial, lastPose=-Infinity, lastSync=-Infinity;
let connected=false, starting=false;
const probes=[];
function send(message) {
  if(socket?.readyState===1) socket.send(JSON.stringify(message));
}
function finish(reason,message) {
  if(!trial) return;
  send({type:'ended',trial_id:trial.id,reason,message,q_s:now()});
  trial=null;
}
function tracking() {
  return session?.visibilityState==='visible' && now()-lastPose<.25;
}
function ready() {
  return connected && tracking() && probes.length>=8 && now()-lastSync<2;
}
function heartbeat() {
  if(!connected) return;
  send({type:'ping',q1:now(),xr_presenting:!!session,visible:session?.visibilityState==='visible',
        rendering:tracking(),ar_ready:ready()});
  if(trial && !ready()) finish('tracking-lost','ARの追跡または時刻同期が途切れました。');
}
function receive(m) {
  if(m.type==='config') {
    connected=true;
    enter.disabled=!!session || starting || !navigator.xr;
    status.textContent=navigator.xr?'PC接続済み。ARを開始してください。':'WebXRを利用できません。Questブラウザで開いてください。';
  } else if(m.type==='pong') {
    const q4=now(), rtt=q4-m.q1-(m.p3-m.p2);
    if(rtt<-.0001 || rtt>.25) return;
    probes.push({rtt,offset:(m.p2-m.q1+m.p3-q4)/2});
    if(probes.length>80) probes.shift();
    lastSync=q4;
    send({type:'probe',q1:m.q1,p2:m.p2,p3:m.p3,q4});
  } else if(m.type==='start') {
    if(!ready() || trial || m.condition!=='passthrough_ar' || m.duration_s!==100) {
      send({type:'blocked',trial_id:m.trial_id,message:'ARの準備が完了していません。'});
      return;
    }
    const best=[...probes].sort((a,b)=>a.rtt-b.rtt).slice(0,Math.floor(probes.length/2));
    const offset=best.reduce((sum,p)=>sum+p.offset,0)/best.length;
    trial={id:m.trial_id,start:m.scheduled_pc_s-offset,last:null};
    send({type:'received',trial_id:m.trial_id,q_receive_s:now(),scheduled_pc_s:m.scheduled_pc_s});
  } else if(m.type==='stop') trial=null;
}
function connect() {
  socket=new WebSocket(url);
  socket.onopen=()=>send({role:'quest',client_version:'pc-control-v19',ar_client:true,token,user_agent:navigator.userAgent});
  socket.onmessage=e=>receive(JSON.parse(e.data));
  socket.onclose=e=>{
    trial=null;connected=false;probes.length=0;enter.disabled=true;
    status.textContent=e.code===1008?'他の計測タブを閉じてください。接続を再試行します。':'PCに再接続しています…';
    setTimeout(connect,1500);
  };
}
function frame(time,xrFrame) {
  if(!session || xrFrame.session!==session) return;
  session.requestAnimationFrame(frame);
  // No DOM overlay, sky, controllers, text, or virtual geometry.
  gl.bindFramebuffer(gl.FRAMEBUFFER,layer.framebuffer);
  gl.clearColor(0,0,0,0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  const q=time/1000;
  const pose=xrFrame.getViewerPose(reference);
  if(!pose || pose.emulatedPosition || gl.isContextLost() || session.visibilityState!=='visible') {
    lastPose=-Infinity;
    finish('tracking-lost','ARが非表示、または位置追跡が停止しました。');
    return;
  }
  const p=pose.transform.position, r=pose.transform.orientation;
  const head=[p.x,p.y,p.z,r.x,r.y,r.z,r.w];
  if(!head.every(Number.isFinite)) {
    lastPose=-Infinity;
    finish('invalid-pose','頭部の座標が無効です。');
    return;
  }
  lastPose=now();
  if(!trial) return;
  const t=q-trial.start;
  if(t<0) return;
  if(!ready() || t-(trial.last??0)>.25 || socket.bufferedAmount>1048576) {
    finish('frame-gap','頭部記録の欠測または通信遅延が発生しました。');
    return;
  }
  if(t>=100) {finish('complete');return;}
  if(trial.last!==null && t<=trial.last) return;
  trial.last=t;
  send({type:'frame',trial_id:trial.id,condition:'passthrough_ar',state:'immersive-ar',
        q_apply_s:q,elapsed_s:t,head,ap_m:0,ap_m_s:0,ap_m_s2:0});
}
enter.onclick=async()=>{
  if(session || starting) return;
  starting=true;enter.disabled=true;
  let xr;
  try {
    xr=await navigator.xr.requestSession('immersive-ar',{requiredFeatures:['local-floor']});
    if(xr.environmentBlendMode!=='alpha-blend') throw Error('透過表示に対応していません。');
    const canvas=document.createElement('canvas');
    gl=canvas.getContext('webgl2',{alpha:true,xrCompatible:true,antialias:false,depth:false});
    if(!gl) throw Error('WebGL2を開始できません。');
    await gl.makeXRCompatible();
    layer=new XRWebGLLayer(xr,gl,{alpha:true,depth:false,antialias:false});
    xr.updateRenderState({baseLayer:layer});
    reference=await xr.requestReferenceSpace('local-floor');
    reference.onreset=()=>finish('reference-reset','床基準座標がリセットされました。');
    xr.onvisibilitychange=()=>{
      if(xr.visibilityState!=='visible') {
        lastPose=-Infinity;
        finish('ar-hidden','AR画面が非表示になりました。');
      }
    };
    xr.onend=()=>{
      finish('ar-ended','AR表示が終了しました。');
      session=null;lastPose=-Infinity;enter.disabled=!connected;
      status.textContent='ARを終了しました。';
    };
    session=xr;probes.length=0;lastPose=-Infinity;
    xr.requestAnimationFrame(frame);
  } catch(error) {
    if(xr) await xr.end().catch(()=>{});
    session=null;enter.disabled=!connected;
    status.textContent='ARを開始できません。'+error.message;
  } finally {starting=false;}
};
connect();
setInterval(heartbeat,250);
})();
