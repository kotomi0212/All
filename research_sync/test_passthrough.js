const assert=require('node:assert/strict');
const vm=require('node:vm'),fs=require('node:fs');
async function run() {
  let clock=0,socket,timer,tick,clearCount=0;
  const sent=[],enter={},status={},ref={};
  const xr={
    environmentBlendMode:'alpha-blend',visibilityState:'visible',
    requestReferenceSpace:async kind=>{assert.equal(kind,'local-floor');return ref;},
    updateRenderState(){},requestAnimationFrame(fn){tick=fn;}
  };
  const gl={makeXRCompatible:async()=>{},bindFramebuffer(){},isContextLost:()=>false,
    clearColor(...v){assert.deepEqual(v,[0,0,0,0]);},clear(){clearCount++;}};
  const ctx={performance:{now:()=>clock},URLSearchParams,location:{protocol:'http:',hash:'#token=test'},
    navigator:{userAgent:'Quest',xr:{requestSession:async(mode,options)=>{
      assert.equal(mode,'immersive-ar');assert.equal(options.requiredFeatures.join(),'local-floor');return xr;
    }}},document:{querySelector:id=>id==='#enter'?enter:status,createElement:()=>({getContext:()=>gl})},
    XRWebGLLayer:class{constructor(s,g,opts){assert.ok(opts.alpha);}},
    WebSocket:class{constructor(){socket=this;this.readyState=1;this.bufferedAmount=0;}send(data){sent.push(JSON.parse(data));}},
    setInterval:fn=>timer=fn,window:{controlWsPort:8765}};
  vm.runInNewContext(fs.readFileSync(__dirname+'/passthrough.js','utf8'),ctx);
  const receive=m=>socket.onmessage({data:JSON.stringify(m)});
  socket.onopen();receive({type:'config'});await enter.onclick();
  const frame={session:xr,getViewerPose:()=>({transform:{position:{x:.1,y:1.6,z:-.2},orientation:{x:0,y:0,z:0,w:1}}})};
  function advance(ms) {
    for(let j=0;j<ms;j+=10) {
      clock+=10;
      tick(clock,frame);
      if(clock%250===0) {
        timer();
        const q=clock/1000;
        receive({type:'pong',q1:q,p2:q+100,p3:q+100});
      }
    }
  }
  advance(3000);
  assert.ok(sent.some(m=>m.ar_ready));
  const start=id=>receive({type:'start',trial_id:id,duration_s:100,condition:'passthrough_ar',scheduled_pc_s:clock/1000+103});
  start('full');advance(103000);
  const frames=sent.filter(m=>m.type==='frame');
  assert.equal(frames.length,10000);
  assert.equal(frames[0].elapsed_s,0);
  assert.deepEqual(frames[0].head,[.1,1.6,-.2,0,0,0,1]);
  assert.ok(frames.at(-1).elapsed_s<100);
  assert.equal(sent.filter(m=>m.reason==='complete').length,1);
  assert.equal(clearCount,10600);
  start('reset');ref.onreset();assert.equal(sent.at(-1).reason,'reference-reset');
  start('hidden');xr.visibilityState='visible-blurred';xr.onvisibilitychange();
  assert.equal(sent.at(-1).reason,'ar-hidden');
  console.log('PASS transparent AR, 100 s / 10000 poses, reset and visibility loss');
}
run().catch(e=>{console.error(e);process.exitCode=1});
