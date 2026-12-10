(() => {
let config=null,time=0,environment=null;
window.addEventListener('message',event=>{
 if(event.origin!==location.origin||event.source!==parent||event.data.type!=='visual-set')return;
 if(event.data.config)config=event.data.config;
 const nextEnvironment=event.data.environment||'grid';
 if(nextEnvironment!==environment){
  environment=nextEnvironment;
  window.TrainScene?.select(environment);
  window.CorridorScene?.select(environment,config?.scene?.corridor);
  const near=environment==='grid_near';
  const room=document.querySelector('#sweep-room');
  room.object3D.position.z=near?1.5:0;
  const texture=near?'#grid-thick':'#grid-standard';
  for(const plane of room.querySelectorAll('a-plane')){
   if(plane.getAttribute('src')!==texture)plane.setAttribute('src',texture);
  }
 }
 if(Number.isFinite(event.data.time_s))time=event.data.time_s;
});
AFRAME.registerComponent('visual-preview-driver',{
 tick(){
  if(!config)return;
  const s=ResearchWaveform.evaluate(time,config);
  document.querySelector('#world').object3D.position.z=-s.x;
  window.CorridorScene?.setRoll(s.roll_deg??0,config.roll_axis_height_m??0);
  parent.postMessage({type:'visual-state',state:s},location.origin);
 }
});
parent.postMessage({type:'visual-ready'},location.origin);
})();
