const fs=require('fs'),vm=require('vm'),assert=require('assert');
const waveform=require('./waveform.js');
const config=JSON.parse(fs.readFileSync(__dirname+'/results/stimulus/stimulus.json'));
function harness(){
 let clock=10,component,socket;const messages=[],intervals=[],timeouts=[],docEvents={},sceneEvents={},elements={};
 const world={position:{x:0,y:0,z:0}};
 const scene={renderer:{xr:{isPresenting:true,getSession:()=>({visibilityState:'visible'})}},addEventListener:(k,f)=>sceneEvents[k]=f};
 function element(k){return elements[k]??=( {textContent:'',events:{},attributes:{},setAttribute(...args){this.attributes[args[0]]=args.slice(1);},addEventListener(k,f){this.events[k]=f;}} );}
 const ctx={window:{isSecureContext:true},navigator:{xr:{},userAgent:'Quest 3'},
  location:{hash:'#token=test',pathname:'/quest.html',protocol:'http:',replace(p){ctx.redirect=p;}},
  URLSearchParams,sessionStorage:{getItem(){return null;},setItem(){}},performance:{now:()=>clock*1000},
  setInterval(f){intervals.push(f);},setTimeout(f){timeouts.push(f);return timeouts.length;},clearTimeout(){},
  document:{hidden:false,querySelector:s=>s==='a-scene'?scene:s==='#world'?{object3D:world}:element(s),addEventListener:(k,f)=>docEvents[k]=f},
  ResearchWaveform:waveform,
  WebSocket:class{constructor(){socket=this;this.readyState=0;}send(s){messages.push(JSON.parse(s));}close(){this.readyState=3;this.onclose?.({});}},
  AFRAME:{registerComponent(n,c){component=c;}}};
 vm.runInNewContext(fs.readFileSync(__dirname+'/quest.js','utf8'),ctx);
 const deliver=m=>socket.onmessage({data:JSON.stringify(m)});
 const tick=()=>component.tick.call({el:scene});
 function open(){socket.readyState=1;socket.onopen();deliver({type:'config',stimulus:config});}
 function sync(){for(let i=0;i<8;i++){clock+=.25;deliver({type:'pong',q1:clock-.002,p2:clock+100-.001,p3:clock+100-.001});tick();}}
 return {ctx,messages,world,scene,elements,docEvents,sceneEvents,timeouts,intervals,open,sync,deliver,tick,
  click:k=>element(k).events.click(),advance:s=>clock+=s,get clock(){return clock;},get socket(){return socket;}};
}
const h=harness();h.open();h.click('#vr-start');assert(!h.messages.some(m=>m.type==='start'));
h.sync();h.click('#vr-start');h.click('#vr-start');assert.equal(h.messages.filter(m=>m.type==='start').length,1);
h.deliver({type:'start',trial_id:'solo',scheduled_pc_s:h.clock+103});
// Clock/probes continue during countdown, as on a live connection.
for(let i=0;i<14;i++){h.advance(.25);h.deliver({type:'pong',q1:h.clock-.002,p2:h.clock+100-.001,p3:h.clock+100-.001});h.tick();}
const frame=h.messages.findLast(m=>m.type==='frame');assert(frame);assert(Math.abs(h.world.position.z+frame.ap_m)<1e-12);
assert(h.messages.some(m=>m.type==='setup'&&m.alignment_required===false));
assert(!h.messages.some(m=>m.type==='calibration'));
h.ctx.document.hidden=true;h.docEvents.visibilitychange();
assert(h.messages.some(m=>m.type==='ended'&&m.reason==='hidden'));
const oldFrames=h.messages.filter(m=>m.type==='frame').length;
h.ctx.document.hidden=false;h.advance(20);h.docEvents.visibilitychange();h.tick();
assert.equal(h.messages.filter(m=>m.type==='frame').length,oldFrames);
h.socket.close();h.timeouts.shift()();h.open();h.sync();
assert.equal(h.messages.filter(m=>m.type==='start').length,1,'Reconnect must not replay START');
h.click('#vr-start');assert.equal(h.messages.filter(m=>m.type==='start').length,2,'New explicit START works after wake/reconnect');
h.deliver({type:'start',trial_id:'stop-test',scheduled_pc_s:h.clock+103});h.click('#vr-stop');
assert(h.messages.some(m=>m.type==='stop'));assert(h.messages.some(m=>m.type==='ended'&&m.reason==='quest-stop'));
function drive(h,steps){for(let i=0;i<steps;i++){h.advance(.1);h.deliver({type:'pong',q1:h.clock-.002,p2:h.clock+100-.001,p3:h.clock+100-.001});h.tick();}}
const g=harness();g.open();g.sync();g.deliver({type:'start',trial_id:'gap',scheduled_pc_s:g.clock+103});drive(g,31);g.advance(10);g.tick();
assert(g.messages.some(m=>m.type==='ended'&&m.reason==='frame-suspension'));
const watchdog=harness();watchdog.open();watchdog.sync();watchdog.deliver({type:'start',trial_id:'no-more-xr-frames',scheduled_pc_s:watchdog.clock+103});drive(watchdog,31);watchdog.advance(3);watchdog.intervals[0]();
assert(watchdog.messages.some(m=>m.type==='ended'&&m.reason==='frame-suspension'),'Timer must stop a trial even if no XR tick ever resumes');
console.log('PASS: no alignment gate, in-VR START/STOP, duplicate-click protection, fresh synchronization required');
console.log('PASS: headset hidden/frame suspension interrupts trial; automatic reconnect never replays START; explicit restart works');
const pc=harness();pc.open();pc.sync();pc.scene.renderer.xr.isPresenting=false;pc.ctx.document.hidden=true;
pc.deliver({type:'start',trial_id:'pc-donning',scheduled_pc_s:pc.clock+110,pc_sent_s:pc.clock+100});
pc.advance(2);pc.scene.renderer.xr.isPresenting=true;pc.ctx.document.hidden=false;pc.docEvents.visibilitychange();
pc.sync();drive(pc,61);assert(pc.messages.some(m=>m.type==='frame'&&m.trial_id==='pc-donning'));
assert.equal(pc.elements['#scene-front'].attributes.material[1],'12 6');assert.equal(pc.elements['#scene-floor'].attributes.material[1],'12 12');
const flat=harness();flat.open();flat.sync();flat.scene.renderer.xr.isPresenting=false;
flat.deliver({type:'start',trial_id:'flat',scheduled_pc_s:flat.clock+103});
flat.advance(4);flat.intervals[0]();
assert(flat.messages.some(m=>m.type==='blocked' && m.message.includes('VRボタン')));
const late=harness();late.open();late.sync();late.deliver({type:'start',trial_id:'late',scheduled_pc_s:late.clock+103});late.advance(5);late.intervals[0]();
assert(late.messages.some(m=>m.type==='blocked'&&m.trial_id==='late'));assert(!late.messages.some(m=>m.type==='frame'));
console.log('PASS: PC reservation survives headset donning, starts on time, rejects expired reservation; 50 cm grid verified');

for(const condition of ['none','dot','spinner']){
 const f=harness();f.open();f.sync();
 f.deliver({type:'config',stimulus:{waveform:'fixation_single_sine',duration_s:30,condition}});
 f.deliver({type:'start',trial_id:condition,scheduled_pc_s:f.clock+103});drive(f,331);
 assert(f.messages.some(m=>m.type==='frame'&&m.condition===condition));
 assert(f.messages.some(m=>m.type==='ended'&&m.reason==='complete'));
 assert(Math.abs(f.world.position.z)<1e-12);
}
console.log('PASS: all three fixation conditions record frame labels and auto-complete at 30 seconds');

const height=harness();height.open();height.sync();let captures=0;
height.ctx.window.FixationTarget={captureHeight(){captures++;return 1.57;},tick(){},configure(){},position(){return [0,1.57,-2.5];}};
height.deliver({type:'capture_height',request_id:'manual'});
assert(height.messages.some(m=>m.type==='height_result'&&m.ok&&m.height_m===1.57));
height.deliver({type:'start',trial_id:'lock-height',scheduled_pc_s:height.clock+103});
height.deliver({type:'capture_height',request_id:'busy'});
assert.equal(captures,1);assert(height.messages.some(m=>m.type==='height_result'&&m.request_id==='busy'&&!m.ok));
console.log('PASS: manual eye-height capture succeeds in VR and is blocked during reservation');

for(const id of ['pilot_single_x3','pilot_five_x1p4']){
 const c=JSON.parse(fs.readFileSync(__dirname+'/pilot_profiles/'+id+'.json'));
 const h=harness();h.open();h.sync();h.deliver({type:'config',stimulus:c});
 h.deliver({type:'start',trial_id:id,scheduled_pc_s:h.clock+103});drive(h,Math.ceil((c.duration_s+3.1)*10));
 assert(h.messages.some(m=>m.type==='frame'&&m.condition===id));
 assert(h.messages.some(m=>m.type==='ended'&&m.reason==='complete'));assert.equal(h.world.position.z,0);
}
console.log('PASS: 40/100-second pilot profiles log applied frames and finish at configured duration');

const rest = harness();rest.open();rest.sync();
const restConfig = JSON.parse(fs.readFileSync(__dirname+'/pilot_profiles/pilot_rest.json'));
rest.deliver({type:'config',stimulus:restConfig});
rest.deliver({type:'start',trial_id:'rest',scheduled_pc_s:rest.clock+103});
drive(rest,1029);
assert(!rest.messages.some(m=>m.type==='ended'),'Rest must continue until 100 seconds');
drive(rest,2);
const restFrames = rest.messages.filter(m=>m.type==='frame' && m.trial_id==='rest');
assert(restFrames.some(m=>m.elapsed_s>99));
assert(restFrames.every(m=>m.ap_m===0 && m.ap_m_s===0 && m.ap_m_s2===0));
assert(rest.messages.some(m=>m.type==='ended' && m.trial_id==='rest' && m.reason==='complete'));
console.log('PASS: standing rest stays motionless and finishes at 100 seconds');

const bandSweepIds=Array.from({length:3},(_,i)=>['up','down'].map(d=>`study_sweep100_band${i+1}_${d}`)).flat();
for(const id of ['study_sweep90','study_sweep300','study_multicosine10',...bandSweepIds]){
 const c=JSON.parse(fs.readFileSync(__dirname+'/study_profiles/'+id+'.json'));
 const h=harness();h.open();h.sync();h.deliver({type:'config',stimulus:c});
 h.deliver({type:'start',trial_id:id,scheduled_pc_s:h.clock+103});drive(h,Math.ceil((c.duration_s+3.1)*10));
 assert(h.messages.some(m=>m.type==='frame'&&m.condition===id));
 assert(h.messages.some(m=>m.type==='ended'&&m.reason==='complete'));
 const end=c.hold_final_position?-waveform.evaluate(c.duration_s,c).x:0;
 assert(Math.abs(h.world.position.z-end)<1e-10,'Sweep must hold final position, without resetting the world');
 const base=h.world.position.z;
 h.deliver({type:'start',trial_id:id+'-repeat',scheduled_pc_s:h.clock+103});drive(h,32);
 const frame=h.messages.findLast(m=>m.type==='frame');
 assert(Math.abs(h.world.position.z-(base-frame.ap_m))<1e-10,'Next trial must start from the held baseline');
}
console.log('PASS: new sweep/multicosine render, log, complete and preserve the world baseline');

const pilot=harness();pilot.open();pilot.sync();
const pilotConfig={waveform:'ap_velocity_sine',duration_s:17.5,initial_position_m:0,
 initial_phase_rad:0,velocity_amplitude_m_s:.20,post_recording_s:10,
 hold_final_position:true,return_to_baseline_after_recording:true,
 frequency_blocks:[{frequency_hz:.1,analysis_interval_s:[0,10]},
  {frequency_hz:.2,analysis_interval_s:[12.5,17.5]}]};
pilot.deliver({type:'config',stimulus:pilotConfig});
pilot.deliver({type:'start',trial_id:'pilot',scheduled_pc_s:pilot.clock+103});
drive(pilot,300);
const pilotEnd=-waveform.evaluate(pilotConfig.duration_s,pilotConfig).x;
assert(Math.abs(pilotEnd)>.05);
assert.equal(pilot.world.position.z,pilotEnd);
const postFrames=pilot.messages.filter(m=>m.recording_phase==='post-stimulus');
assert(postFrames.length>90);
assert(postFrames.every(m=>m.ap_m===-pilotEnd&&m.ap_m_s===0&&m.ap_m_s2===0));
drive(pilot,10);
assert(pilot.messages.some(m=>m.type==='ended'&&m.reason==='complete'));
assert(pilot.world.position.z>pilotEnd&&pilot.world.position.z<0);
drive(pilot,20);
assert.equal(pilot.world.position.z,0);
console.log('PASS: pilot sine logs a static post-stimulus interval and then returns to baseline');

const sweep300=JSON.parse(fs.readFileSync(__dirname+'/study_profiles/study_sweep300.json'));
assert.equal(waveform.evaluate(0,sweep300).x,0);
assert.equal(waveform.evaluate(0,sweep300).v,0);
const firstStep=waveform.evaluate(.001,sweep300);
assert(Math.abs(firstStep.x-2.1990980948893911e-7)<1e-15);
const lastStep=waveform.evaluate(300,sweep300);
assert(Math.abs(lastStep.x-(-.22782492426697587))<1e-12);
assert(Math.abs(lastStep.v-(-.063732507942320812))<1e-12);
assert.deepEqual(waveform.evaluate(301,sweep300),{x:lastStep.x,v:0,a:0});
console.log('PASS: 300-second sweep matches CSV endpoints and the first integration step');

// The near-wall scene uses the 5 cm texture at the same grid spacing.
const nearRoom=harness();nearRoom.open();
const defaultScene=JSON.parse(fs.readFileSync(__dirname+'/scene.json'));
const dotRoom=harness();
let selectedRoom;
dotRoom.ctx.window.DotRoomScene={select(environment,params,height){selectedRoom={environment,params,height};}};
dotRoom.open();
assert(dotRoom.messages.find(m=>m.role==='quest').dot_room);
dotRoom.world.position.z=.2;
dotRoom.deliver({type:'config',stimulus:{...config,eye_height_m:1.62,scene:{...defaultScene,environment:'dot_room'}}});
assert.equal(dotRoom.world.position.z,0);
assert.equal(selectedRoom.height,1.62);
assert.equal(selectedRoom.environment,'dot_room');
assert.deepStrictEqual({...selectedRoom.params},defaultScene.dotRoom);
const dotRoomSetup=dotRoom.messages.findLast(m=>m.type==='setup');
assert.equal(dotRoomSetup.wall_distance_m,1);
assert.equal(dotRoomSetup.wall_width_m,6);
assert.equal(dotRoomSetup.room_depth_m,7);
assert.equal(dotRoomSetup.aperture_diameter_deg,20);
assert.equal(dotRoomSetup.grid_spacing_m,null);
const measured=[];
dotRoom.ctx.window.DotRoomScene.setEyeHeight=(y,x)=>measured.push([y,x]);
let eyeY=1.43;
dotRoom.scene.renderer.xr.getReferenceSpace=()=>({});
dotRoom.scene.renderer.xr.getFrame=()=>({getViewerPose:()=>eyeY===null?null:{transform:{position:{y:eyeY}}}});
dotRoom.sync();
dotRoom.ctx.window.FixationTarget={captureHeight:()=>eyeY,configure(){},tick(){},position:()=>null};
for(const height of [1.43,1.63]){
  eyeY=height;
  dotRoom.deliver({type:'capture_height',request_id:String(height)});
  assert.equal(measured.at(-1)[0],height);
  assert.equal(dotRoom.messages.findLast(m=>m.type==='height_result').height_m,height);
}
dotRoom.deliver({type:'aperture_offset',offset_cm:-15,x_cm:7,height_m:eyeY});
assert.deepStrictEqual(measured.at(-1),[eyeY-.15,.07]);
dotRoom.deliver({type:'capture_height',request_id:'adjusted',offset_cm:-15,x_cm:7});
assert.deepStrictEqual(measured.at(-1),[eyeY-.15,.07]);
assert.equal(dotRoom.messages.findLast(m=>m.type==='height_result').height_m,eyeY);
measured.length=0;
for(const [id,height] of [['a',1.51],['b',1.46],['missing',null]]){
  dotRoom.deliver({type:'config',stimulus:{...config,aperture_offset_cm:-15,aperture_x_cm:7,scene:{...defaultScene,environment:'dot_room'}}});
  dotRoom.deliver({type:'start',trial_id:id,scheduled_pc_s:dotRoom.clock+103});
  drive(dotRoom,28);
  eyeY=height;
  drive(dotRoom,4);
  eyeY=1.7;
  drive(dotRoom,3);
  const events=dotRoom.messages.filter(m=>m.trial_id===id);
  if(height===null){
    assert(events.some(m=>m.type==='blocked'));
    assert(!events.some(m=>m.type==='frame'));
  }else{
    assert.equal(events.find(m=>m.type==='trial_height').height_m,height);
    assert(events.some(m=>m.type==='frame'));
    dotRoom.deliver({type:'stop'});
  }
}
assert.deepStrictEqual(measured,[[1.51-.15,.07],[1.46-.15,.07]]);
nearRoom.deliver({type:'config',stimulus:{...config,scene:{...defaultScene,environment:'grid_near',frontWallDistanceM:1.5,gridLineWidthM:.05}}});
assert.equal(nearRoom.elements['#scene-front'].attributes.position[0],'0 1.5 -1.5');
assert.equal(nearRoom.elements['#scene-back'].attributes.position[0],'0 1.5 4.5');
assert.equal(nearRoom.elements['#scene-left'].attributes.position[0],'-3 1.5 1.5');
assert.equal(nearRoom.elements['#scene-floor'].attributes.width[0],6);
assert.equal(nearRoom.elements['#scene-front'].attributes.material[1],'12 6');
assert.equal(nearRoom.messages.findLast(m=>m.type==='setup').wall_distance_m,1.5);
assert.equal(nearRoom.messages.findLast(m=>m.type==='setup').grid_line_width_m,.05);
for(const plane of ['front','back','left','right','floor','ceiling']){
 assert.equal(nearRoom.elements['#scene-'+plane].attributes.src[0],'#grid-thick');
}
nearRoom.deliver({type:'config',stimulus:{...config,scene:{...defaultScene,environment:'grid'}}});
assert.equal(nearRoom.elements['#scene-front'].attributes.position[0],'0 1.5 -3');
for(const plane of ['front','back','left','right','floor','ceiling']){
 assert.equal(nearRoom.elements['#scene-'+plane].attributes.src[0],'#grid-standard');
}
console.log('PASS: 1.5 m wall uses the 5 cm texture on all six surfaces and switches back to standard');

const corridor=harness();corridor.open();corridor.sync();
let field;
const query=corridor.ctx.document.querySelector;
corridor.ctx.document.querySelector=selector=>selector==='#world'
 ?{object3D:corridor.world,setObject3D:(name,object)=>{field=object;}}:query(selector);
corridor.ctx.AFRAME.THREE={
 BufferGeometry:class{dispose(){}setAttribute(name,attribute){this[name]=attribute;}},
 Float32BufferAttribute:class{constructor(array,itemSize){this.array=Float32Array.from(array);this.itemSize=itemSize;}},
 PointsMaterial:class{dispose(){}constructor(options){Object.assign(this,options);}},
 TextureLoader:class{load(url){return {url,dispose(){}};}},
 MeshBasicMaterial:class{dispose(){}constructor(options){Object.assign(this,options);}},
 Mesh:class{constructor(geometry,material){Object.assign(this,{geometry,material,rotation:{},position:{},isMesh:true});}},
 RepeatWrapping:1000,SRGBColorSpace:'srgb',DoubleSide:2,LinearMipmapLinearFilter:1008,LinearFilter:1006,
 Points:class{constructor(geometry,material){Object.assign(this,{geometry,material,rotation:{},position:{}});}},
};
corridor.ctx.window.TrainScene={select(environment){
 corridor.ctx.document.querySelector('#sweep-room').setAttribute('visible',environment!=='train');
}};
vm.runInNewContext(fs.readFileSync(__dirname+'/corridor-scene.js','utf8'),corridor.ctx);
const c=defaultScene.corridor;
corridor.deliver({type:'config',stimulus:{...config,scene:{...defaultScene,environment:'corridor'}}});
assert(field.visible&&!field.frustumCulled);
assert.equal(corridor.elements['#sweep-room'].attributes.visible[0],false);
assert.equal(corridor.elements['a-sky'].attributes.color[0],c.backgroundColor);
const points=field.geometry.position.array;
assert.equal(points.length/3, c.pairsPerSurface*6);
for(let i=0;i<points.length;i+=6){
 assert.equal(points[i],-points[i+3]);assert.equal(points[i+1],points[i+4]);assert.equal(points[i+2],points[i+5]);
 assert(Math.abs(points[i])===c.widthM/2||points[i+1]===0||points[i+1]===c.heightM);
 assert(Math.abs(points[i+2])<c.tileLengthM/2);
}
const shader={uniforms:{},vertexShader:'#include <begin_vertex>\n#include <logdepthbuf_vertex>',fragmentShader:'#include <alphatest_fragment>'};
field.material.onBeforeCompile(shader);
assert(shader.vertexShader.includes('transformed.z = worldZ - originZ'));
assert(shader.fragmentShader.includes('smoothstep(corridorFadeStart, corridorFadeEnd, corridorDepth)'));
assert(shader.uniforms.corridorFadeEnd.value<shader.uniforms.corridorHalfLength.value);
assert(shader.vertexShader.includes('smoothstep(0.5, 1.5, gl_PointSize)'));
assert(shader.fragmentShader.includes('diffuseColor.a *= corridorPixelCoverage'));
assert.equal(corridor.messages.findLast(m=>m.type==='setup').wall_distance_m,null);
corridor.deliver({type:'start',trial_id:'corridor',scheduled_pc_s:corridor.clock+103});
drive(corridor,42);
const corridorFrame=corridor.messages.findLast(m=>m.type==='frame');
assert.equal(corridorFrame.trial_id,'corridor');
assert(Math.abs(corridor.world.position.z+corridorFrame.ap_m)<1e-12);
corridor.deliver({type:'stop'});
corridor.deliver({type:'config',stimulus:{...config,scene:defaultScene}});
assert.equal(field.visible,false);
assert.equal(corridor.elements['#sweep-room'].attributes.visible[0],true);
assert.equal(corridor.elements['a-sky'].attributes.color[0],'#b8bcc2');
console.log('PASS: point corridor uses symmetric surfaces, fades before wrapping, and follows the logged AP displacement');

const roll={...require('./corridor_roll.json'),scene:{...defaultScene,environment:'corridor'}};
const rollState=t=>waveform.evaluate(t,roll);
assert.equal(rollState(0).roll_deg_s,0);
assert.equal(rollState(1).roll_deg_s,6);
assert.equal(rollState(2).roll_deg_s,12);
assert.equal(rollState(16).roll_deg,180);
assert.equal(rollState(31).roll_deg_s,6);
assert.equal(rollState(32).roll_deg,360);
assert.equal(rollState(32).roll_deg_s,0);
for(let t=.1;t<32;t+=.1){
 const dt=1e-5;
 assert(Math.abs((rollState(t+dt).roll_deg-rollState(t-dt).roll_deg)/(2*dt)-rollState(t).roll_deg_s)<1e-7);
}
drive(corridor,21); // Finish the AP stop return before reserving the next trial.
const baseZ=corridor.world.position.z;
corridor.deliver({type:'config',stimulus:roll});
corridor.deliver({type:'start',trial_id:'roll',scheduled_pc_s:corridor.clock+103});
drive(corridor,110);
const rollFrame=corridor.messages.findLast(m=>m.type==='frame');
assert.equal(rollFrame.trial_id,'roll');
assert.equal(rollFrame.ap_m,0);
assert.equal(corridor.world.position.z,baseZ);
assert.equal(rollFrame.roll_deg_s,12);
assert(rollFrame.roll_deg>0);
assert(Math.abs(field.rotation.z+rollFrame.roll_deg*Math.PI/180)<1e-12);
assert(Math.abs(field.position.x-roll.roll_axis_height_m*Math.sin(field.rotation.z))<1e-12);
assert(Math.abs(field.position.y+roll.roll_axis_height_m*Math.cos(field.rotation.z)-roll.roll_axis_height_m)<1e-12);
drive(corridor,241);
assert(corridor.messages.some(m=>m.type==='ended'&&m.trial_id==='roll'&&m.reason==='complete'));
assert.equal(Math.abs(field.rotation.z),0);
corridor.deliver({type:'start',trial_id:'roll-stop',scheduled_pc_s:corridor.clock+103});
drive(corridor,110);
const stoppedAngle=field.rotation.z;
corridor.deliver({type:'stop'});drive(corridor,25);
assert.equal(field.rotation.z,stoppedAngle);
corridor.deliver({type:'config',stimulus:{...config,scene:roll.scene}});
assert.equal(field.rotation.z,0);
assert.equal(field.position.y,0);
console.log('PASS: roll-only stimulus, eye-height pivot, 360° completion, stop and scene reset');

const postCapture=harness();postCapture.open();postCapture.sync();
postCapture.deliver({type:'config',stimulus:{...roll,post_recording_s:10}});
postCapture.deliver({type:'start',trial_id:'post-capture',scheduled_pc_s:postCapture.clock+103});
drive(postCapture,360);
assert(!postCapture.messages.some(m=>m.type==='ended'));
const postFrame=postCapture.messages.findLast(m=>m.type==='frame');
assert.equal(postFrame.recording_phase,'post-stimulus');
assert.equal(postFrame.roll_deg,360);
assert.equal(postFrame.roll_deg_s,0);
drive(postCapture,100);
assert(postCapture.messages.some(m=>m.type==='ended'&&m.reason==='complete'));
console.log('PASS: recording continues with a stationary scene for 10 seconds after the stimulus');

corridor.scene.renderer.capabilities={getMaxAnisotropy:()=>16};
for(const speed of [10,50]){
 const leg=360/speed+2, duration=2*leg+30, height=0, pivot=0;
 const pitch={waveform:'corridor_pitch_pair',condition:`corridor_pitch_${speed}deg_s`,
  duration_s:duration,pitch_speed_deg_s:speed,ramp_s:2,leg_duration_s:leg,
  inter_motion_interval_s:[leg,leg+30],pitch_axis_height_m:pivot,post_recording_s:10,
  scene:{...defaultScene,environment:'corridor',corridor:{...c,shape:'wheel',radiusM:10,floor:false,axisHeightM:height,centerHeightM:height,surface:'grid',sideWalls:true,ceiling:false,gridSpacingM:.5}}};
 corridor.deliver({type:'config',stimulus:pitch});
 assert(field.isMesh,'Pitch scene uses solid grid surfaces rather than particles');
 assert.equal(field.material.map.url,'grid.svg');
 assert.equal(field.material.map.wrapS,1000);
 assert.equal(field.material.map.anisotropy,4,'Limit oblique filtering cost even on capable GPUs');
 assert.equal(field.material.map.minFilter,1008);
 assert.equal(field.material.map.generateMipmaps,true);
 const vertices=field.geometry.position.array;
 for(let i=0;i<vertices.length;i+=18){
  for(const offset of [0,9]){
   const side=offset===0?-c.widthM/2:c.widthM/2;
   for(let j=0;j<9;j+=3)assert.equal(vertices[i+offset+j],side,
     'Every triangle belongs entirely to a left or right wall');
   assert.equal(vertices[i+offset+1],0);assert.equal(vertices[i+offset+2],0);
   for(const j of [3,6])assert(Math.abs(Math.hypot(vertices[i+offset+j+1],vertices[i+offset+j+2])-10)<1e-6);
  }
 }
 // Only two side-wall triangles per segment; no surrounding shell.
 assert.equal(vertices.length/3/6,Math.ceil(2*Math.PI*10/.1));
 assert.equal(field.geometry.uv.array.length,vertices.length/3*2);
 const id=`pitch-${speed}`,start=corridor.clock+3;
 corridor.deliver({type:'start',trial_id:id,scheduled_pc_s:start+100});
 function until(t){while(corridor.clock<start+t)drive(corridor,1);}
 until(5);
 let frame=corridor.messages.findLast(m=>m.type==='frame');
 assert.equal(frame.pitch_deg_s,speed);assert.equal(frame.ap_m,0);
 assert.equal(field.position.y,0);assert.equal(field.position.z,0);
 assert(!('roll_deg' in frame));assert.equal(field.rotation.z,0);
 assert(Math.abs(field.rotation.x-(frame.pitch_deg%360)*Math.PI/180)<1e-12);
 assert(Math.abs(field.position.z+pivot*Math.sin(field.rotation.x))<1e-12);
 assert(Math.abs(field.position.y+pivot*Math.cos(field.rotation.x)-pivot)<1e-12);
 // A fixed pivot at the feet (0,0,0) remains fixed under the full rigid transform.
 assert(Math.abs(pivot*Math.cos(field.rotation.x)+field.position.y-pivot)<1e-12);
 assert(Math.abs(pivot*Math.sin(field.rotation.x)+field.position.z)<1e-12);
 until(leg+15);frame=corridor.messages.findLast(m=>m.type==='frame');
 assert.equal(frame.pitch_deg_s,0);assert(Math.abs(frame.pitch_deg-360)<1e-10);
 until(leg+35);frame=corridor.messages.findLast(m=>m.type==='frame');
 assert.equal(frame.pitch_deg_s,-speed);
 until(duration+5);frame=corridor.messages.findLast(m=>m.type==='frame');
 assert(Math.abs(frame.pitch_deg)<1e-10);assert.equal(frame.pitch_deg_s,0);
 assert.equal(frame.recording_phase,'post-stimulus');
 assert(!corridor.messages.some(m=>m.type==='ended'&&m.trial_id===id));
 until(duration+10.2);
 assert(corridor.messages.some(m=>m.type==='ended'&&m.trial_id===id&&m.reason==='complete'));
 assert(Math.abs(field.rotation.x)<1e-10);
}
corridor.deliver({type:'config',stimulus:{...config,scene:roll.scene}});
assert.equal(field.rotation.x,0);assert.equal(field.position.z,0);
console.log('PASS: Circular grid wall centered at the feet pitches about the feet, rotates both ways with 30 s rest, logs pitch, and records 10 s after completion');
