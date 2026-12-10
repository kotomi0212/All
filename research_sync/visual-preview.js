(() => {
const $=id=>document.getElementById(id);
let config=null,parallelConfig=null,rollConfig=null,frameReady=false,sent=false,playing=false,time=0,origin=0;
const isRoll=()=>$('environment').value==='corridor_roll';
function render(){
 if(!config)return;
 $('time').value=time;$('elapsed').textContent=time.toFixed(2)+' / '+config.duration_s+' s';
 if(frameReady){const msg={type:'visual-set',time_s:time,environment:isRoll()?'corridor':$('environment').value};if(!sent){msg.config=config;sent=true;}$('view').contentWindow.postMessage(msg,location.origin);}
}
function selectEnvironment(){
 const roll=isRoll();
 $('heading').textContent=roll?'回転する無限廊下':'90秒・加速度振幅一定マルチコサイン';
 document.title=roll?'回転する無限廊下':'90秒VR刺激プレビュー';
 $('description').textContent=roll?'正面を軸に時計回りに1周する点群廊下の単眼プレビュー':'AP並進刺激の単眼プレビュー';
 $('ap-summary').hidden=$('ap-plots').hidden=roll;
 const next=roll?rollConfig:parallelConfig;
 if(!next)return;
 $('timing').textContent=roll?`${next.duration_s}秒間。最初と最後の各${next.ramp_s}秒で加減速し、途中は${next.roll_speed_deg_s}°/sで回転します。`:'0～10秒は滑らかに接続。10～90秒は振幅一定。90秒で静止に接続します。';
 if(next!==config){
  config=next;sent=false;$('time').max=config.duration_s;$('reset').click();
 }else render();
}
window.addEventListener('message',event=>{
 if(event.origin!==location.origin||event.source!==$('view').contentWindow)return;
 if(event.data.type==='visual-ready'){frameReady=true;sent=false;render();}
 if(event.data.type==='visual-state'){
  const s=event.data.state;
  if(isRoll()!==(s.roll_deg!==undefined))return;
  $('live').textContent=isRoll()?`回転角 ${s.roll_deg.toFixed(1)}°　角速度 ${s.roll_deg_s.toFixed(1)}°/s`:`変位 ${s.x.toFixed(5)} m　速度 ${s.v.toFixed(5)} m/s　加速度 ${s.a.toFixed(5)} m/s²`;
 }
});
$('view').addEventListener('load',()=>{frameReady=true;sent=false;render();});
$('environment').onchange=selectEnvironment;
$('play').onclick=()=>{if(!config)return;if(time>=config.duration_s)time=0;playing=!playing;origin=performance.now()/1000-time;$('play').textContent=playing?'一時停止':'再生';render();};
$('reset').onclick=()=>{playing=false;time=0;$('play').textContent='再生';render();};
$('time').oninput=()=>{time=Number($('time').value);origin=performance.now()/1000-time;render();};
function tick(){if(playing&&config){time=Math.min(config.duration_s,performance.now()/1000-origin);if(time>=config.duration_s){playing=false;$('play').textContent='再生';}render();}requestAnimationFrame(tick);}requestAnimationFrame(tick);
if(new URLSearchParams(location.search).get('environment')==='corridor_roll')$('environment').value='corridor_roll';
selectEnvironment();
Promise.all([fetch('data/stimulus.json').then(r=>r.json()),fetch('data/verification.json').then(r=>r.json()),fetch('scene.json').then(r=>r.json()),fetch('corridor_roll.json').then(r=>r.json())]).then(([c,v,scene,roll])=>{
 parallelConfig={...c,scene};rollConfig={...roll,scene};
 $('max-v').textContent=v.maxima.velocity_m_s.value.toFixed(8)+' m/s';$('max-x').textContent=v.maxima.displacement_m.value.toFixed(5)+' m';$('component').textContent=v.common_acceleration_amplitude_m_s2.toFixed(8)+' m/s²';
 c.frequencies_hz.forEach((f,i)=>{const cell=document.createElement('div');cell.textContent=f.toFixed(2)+' Hz　'+v.measured_component_amplitudes_m_s2[i].toFixed(8);$('amplitudes').appendChild(cell);});selectEnvironment();
}).catch(e=>$('error').textContent='読込エラー: '+e.message);
})();
