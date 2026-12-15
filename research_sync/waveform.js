(function(root){
  const apDownsweepCache=new WeakMap();
  const bandSweepCache=new WeakMap();
  const velocitySineCache=new WeakMap();

  // Quintic ramp, its first two derivatives, and its integral on [0, 1].
  function smoothRamp(u){
    return {
      e:u**3*(10-15*u+6*u*u),
      d:30*u*u*(1-u)**2,
      dd:60*u*(1-u)*(1-2*u),
      integral:u**4*(2.5-3*u+u*u),
    };
  }

  function windowedSine(A,phase,w,wd,u,ramp,rising){
    const sin=Math.sin(phase),cos=Math.cos(phase);
    const {e,d,dd}=smoothRamp(Math.max(0,Math.min(1,u)));
    const ed=d/ramp*(rising?1:-1),edd=dd/ramp**2;
    return {x:A*e*sin,v:A*(ed*sin+e*w*cos),
      a:A*(edd*sin+2*ed*w*cos+e*(wd*cos-w*w*sin))};
  }

  function evaluatePositionSweep(t,c){
    const T=c.duration_s;
    if(t<=0||t>=T)return{x:0,v:0,a:0};
    const [start,end]=c.analysis_interval_s;
    const sweepTime=Math.min(end-start,Math.max(0,t-start));
    const k=Math.log(c.end_frequency_hz/c.start_frequency_hz)/(end-start);
    const w0=2*Math.PI*c.start_frequency_hz;
    const w=w0*Math.exp(k*sweepTime);
    // Sweep the carrier in the analysis interval and keep phase continuous
    // through the constant-frequency segments on either side.
    const phase=w0*Math.expm1(k*sweepTime)/k+w*(t-start-sweepTime);
    const wd=t>=start&&t<end?k*w:0;
    const rising=t<start,ramp=rising?start:T-end;
    return windowedSine(c.displacement_amplitude_m,phase,w,wd,(rising?t:T-t)/ramp,ramp,rising);
  }

  function evaluateFrequencyTransition(time,f0,f1,speed){
    const turn=2*Math.PI;
    const r0=1/(turn*f0),delta=1/(turn*f1)-r0;
    // Interpolate dt/dphase over one turn. Its slope vanishes at each zero
    // crossing, where the displacement's changing amplitude could exceed speed.
    let low=0,high=turn;
    for(let i=0;i<48;i++){
      const phase=(low+high)/2,sin=Math.sin(phase);
      const elapsed=r0*phase+delta*(phase*phase-sin*sin)/(2*turn);
      if(elapsed<time)low=phase;
      else high=phase;
    }
    const phase=(low+high)/2,sin=Math.sin(phase),cos=Math.cos(phase);
    const r=r0+delta*(phase-sin*cos)/turn;
    const rPrime=2*delta*sin*sin/turn,rDoublePrime=4*delta*sin*cos/turn;
    const q=rPrime/r;
    return {
      x:speed*r*sin,
      v:speed*(cos+q*sin),
      a:speed/r*(-sin+q*cos+(rDoublePrime/r-q*q)*sin),
    };
  }

  function evaluateSteppedSine(t,c){
    if(t<=0||t>=c.duration_s)return{x:0,v:0,a:0};
    const ramp=c.ramp_s;
    if(c.transition_shape==='continuous_frequency'||c.transition_shape==='quintic_velocity_bounded'){
      for(let i=0;i<c.frequency_blocks.length-1;i++){
        const current=c.frequency_blocks[i],next=c.frequency_blocks[i+1];
        const end=current.analysis_interval_s[1],start=next.analysis_interval_s[0];
        if(t>=end&&t<=start){
          const V=c.velocity_amplitude_m_s;
          if(c.transition_shape==='continuous_frequency'){
            return evaluateFrequencyTransition(t-end,current.frequency_hz,next.frequency_hz,V);
          }
          // Match x=0, v=V, a=0 at both ends without clipping velocity.
          // v/V = 1-30*u^2*(1-u)^2 is bounded by [-7/8, 1].
          const duration=start-end,u=(t-end)/duration;
          return {x:V*duration*u*(1-u)*(1-2*u)*(1+3*u-3*u*u),
            v:V*(1-30*u*u*(1-u)*(1-u)),
            a:-60*V/duration*u*(1-u)*(1-2*u)};
        }
      }
    }
    // Consecutive zero-crossing blocks share their rising zero crossing.
    // At that instant, evaluate the new frequency at phase zero.
    const block=c.transition_shape==='zero_crossing'||c.transition_shape==='continuous_frequency'
      ? c.frequency_blocks.find(b=>t<b.analysis_interval_s[1])??c.frequency_blocks.at(-1)
      : c.frequency_blocks.find(b=>t<b.analysis_interval_s[1]+ramp);
    const [start,end]=block.analysis_interval_s;
    const w=2*Math.PI*block.frequency_hz;
    const rising=t<start;
    const u=rising?1+(t-start)/ramp:1+(end-t)/ramp;
    const A=block.displacement_amplitude_m??c.displacement_amplitude_m;
    return windowedSine(A,w*(t-start),w,0,u,ramp,rising);
  }

  // Positive nodes and weights of 16-point Gauss–Legendre quadrature on [-1, 1].
  const gaussLegendre16=[
    [0.0950125098376374,0.1894506104550685], [0.2816035507792589,0.1826034150449236],
    [0.4580167776572274,0.1691565193950025], [0.6178762444026438,0.1495959888165767],
    [0.7554044083550030,0.1246289712555339], [0.8656312023878318,0.0951585116824928],
    [0.9445750230732326,0.0622535239386479], [0.9894009349916499,0.0271524594117541],
  ];

  function halfCosineFrequencySegment(start,end,f0,f1,phase0,x0,speed){
    const duration=end-start,delta=f1-f0,mean=(f0+f1)/2,k=Math.PI/duration;
    const phaseAt=u=>phase0+2*Math.PI*(mean*u-delta*Math.sin(k*u)/(2*k));
    function state(u){
      const phase=phaseAt(u),frequency=mean-delta*Math.cos(k*u)/2;
      const half=u/2;
      let integral=0;
      for(const [node,weight] of gaussLegendre16){
        integral+=weight*(Math.sin(phaseAt(half*(1-node)))+Math.sin(phaseAt(half*(1+node))));
      }
      return {x:x0+speed*half*integral,v:speed*Math.sin(phase),a:speed*2*Math.PI*frequency*Math.cos(phase)};
    }
    return {start,end,state,endPhase:phase0+2*Math.PI*mean*duration};
  }

  function evaluateVelocitySine(t,c){
    let data=velocitySineCache.get(c);
    if(!data){
      const segments=[],speed=c.velocity_amplitude_m_s;
      let x=c.initial_position_m,phase=c.initial_phase_rad;
      for(const [index,block] of c.frequency_blocks.entries()){
        const [start,end]=block.analysis_interval_s;
        const f=block.frequency_hz,w=2*Math.PI*f,x0=x,phase0=phase;
        segments.push({start,end,state(u){
          const angle=phase0+w*u;
          return {x:x0+speed/w*(Math.cos(phase0)-Math.cos(angle)),
            v:speed*Math.sin(angle),a:speed*w*Math.cos(angle)};
        }});
        // Each plateau has an integer number of cycles and zero net displacement.
        const next=c.frequency_blocks[index+1];
        if(next){
          const transition=halfCosineFrequencySegment(end,next.analysis_interval_s[0],
            f,next.frequency_hz,phase,x,speed);
          segments.push(transition);
          x=transition.state(transition.end-transition.start).x;
          phase=transition.endPhase;
        }
      }
      data={segments,finalPosition:x};
      velocitySineCache.set(c,data);
    }
    if(t<=0)return {x:c.initial_position_m,v:0,a:0};
    if(t>=c.duration_s)return {x:data.finalPosition,v:0,a:0};
    const segment=data.segments.find(({end})=>t<end);
    return segment.state(t-segment.start);
  }

  function evaluateConstantVelocity(t,c){
    const baselineEnd=c.baseline_interval_s[1];
    const [start,end]=c.analysis_interval_s;
    const postStart=c.post_motion_interval_s[0];
    const [returnStart,returnEnd]=c.return_interval_s;
    const speed=c.velocity_m_s,rise=start-baselineEnd,fall=postStart-end;
    const finalX=speed*(rise/2+end-start+fall/2);
    if(t<=baselineEnd||t>=returnEnd)return{x:0,v:0,a:0};
    if(t<start){
      const {e,d,integral}=smoothRamp((t-baselineEnd)/rise);
      return{x:speed*rise*integral,v:speed*e,a:speed*d/rise};
    }
    if(t<end)return{x:speed*(rise/2+t-start),v:speed,a:0};
    if(t<postStart){
      const {e,d,integral}=smoothRamp((postStart-t)/fall);
      return{x:finalX-speed*fall*integral,v:speed*e,a:-speed*d/fall};
    }
    if(t<returnStart)return{x:finalX,v:0,a:0};
    const duration=returnEnd-returnStart;
    const {e,d,dd}=smoothRamp((returnEnd-t)/duration);
    return{x:finalX*e,v:-finalX*d/duration,a:finalX*dd/duration**2};
  }

  function evaluateConstantVelocityPair(t,c){
    // Each leg uses the same speed envelope; only its direction changes.
    let x=0,v=0,a=0;
    for(const block of c.motion_blocks){
      const [onset,stop]=block.motion_interval_s;
      const [start,end]=block.analysis_interval_s;
      const leg=evaluateConstantVelocity(t,{
        baseline_interval_s:[0,onset], analysis_interval_s:[start,end],
        post_motion_interval_s:[stop,Infinity], return_interval_s:[Infinity,Infinity],
        velocity_m_s:block.velocity_m_s,
      });
      x+=leg.x;v+=leg.v;a+=leg.a;
    }
    return{x,v,a};
  }

  function evaluateBandSweep(t,c){
    let data=bandSweepCache.get(c);
    if(!data){
      if(c.duration_s!==100||c.onset_s!==10||c.sweep_s!==85||c.offset_s!==5||
         c.sample_step_s!==.001||c.velocity_amplitude_m_s!==.1||
         c.initial_position_m!==0||c.initial_phase_rad!==0||c.hold_final_position!==true||
         !Number.isFinite(c.start_frequency_hz)||!Number.isFinite(c.end_frequency_hz)||
         Math.min(c.start_frequency_hz,c.end_frequency_hz)<.05-1e-12||
         Math.max(c.start_frequency_hz,c.end_frequency_hz)>.5+1e-12||
         c.start_frequency_hz===c.end_frequency_hz)throw new Error('Invalid band-sweep configuration');
      const start=c.onset_s,end=start+c.sweep_s,T=c.duration_s;
      const f0=c.start_frequency_hz,f1=c.end_frequency_hz;
      const k=Math.log(f1/f0)/c.sweep_s;
      const phase0=2*Math.PI*f0*start;
      const phaseEnd=phase0+2*Math.PI*f0*Math.expm1(k*c.sweep_s)/k;
      function state(time){
        let phase,f;
        if(time<start){phase=2*Math.PI*f0*time;f=f0;}
        else if(time<=end){const u=time-start;phase=phase0+2*Math.PI*f0*Math.expm1(k*u)/k;f=f0*Math.exp(k*u);}
        else{phase=phaseEnd+2*Math.PI*f1*(time-end);f=f1;}
        let e=1,ed=0;
        if(time<=0||time>=T){e=0;}
        else if(time<start||time>end){
          const ramp=time<start?start:c.offset_s;
          const u=time<start?time/ramp:(T-time)/ramp;
          e=u*u*u*(10+u*(-15+6*u));
          ed=30*u*u*(1-u)*(1-u)/ramp*(time<start?1:-1);
        }
        return {v:c.velocity_amplitude_m_s*e*Math.sin(phase),
          a:c.velocity_amplitude_m_s*(ed*Math.sin(phase)+e*2*Math.PI*f*Math.cos(phase))};
      }
      const dt=c.sample_step_s,n=Math.round(T/dt),positions=new Float64Array(n+1);
      let prev=state(0).v;
      for(let i=1;i<=n;i++){
        const next=state(i*dt).v;
        positions[i]=positions[i-1]+(prev+next)*dt/2;prev=next;
      }
      data={positions,state};bandSweepCache.set(c,data);
    }
    const {positions,state}=data,T=c.duration_s,dt=c.sample_step_s,last=positions.length-1;
    if(t<=0)return{x:positions[0],v:0,a:0};
    if(t>=T)return{x:positions[last],v:0,a:0};
    const q=state(t),i=Math.min(last-1,Math.floor(t/dt));
    const x=positions[i]+(state(i*dt).v+q.v)*(t-i*dt)/2;
    return{x,v:q.v,a:q.a};
  }

  function evaluateApDownsweep(t,c){
    let data=apDownsweepCache.get(c);
    const dt=c.sample_step_s;
    if(!data){
      const k=Math.log(c.end_frequency_hz/c.start_frequency_hz)/c.duration_s;
      const omega0=2*Math.PI*c.start_frequency_hz;
      const phaseAt=time=>c.initial_phase_rad+omega0*Math.expm1(k*time)/k;
      const intervals=Math.round(c.duration_s/dt);
      const positions=new Float64Array(intervals+1);
      positions[0]=c.initial_position_m;
      let previousVelocity=c.velocity_amplitude_m_s*Math.sin(c.initial_phase_rad);
      for(let i=1;i<=intervals;i++){
        const velocity=c.velocity_amplitude_m_s*Math.sin(phaseAt(i*dt));
        positions[i]=positions[i-1]+(previousVelocity+velocity)*dt/2;
        previousVelocity=velocity;
      }
      data={positions,phaseAt,k,omega0};
      apDownsweepCache.set(c,data);
    }
    const {positions,phaseAt,k,omega0}=data;
    const last=positions.length-1;
    if(t<0)return{x:positions[0],v:0,a:0};
    if(t>c.duration_s)return{x:positions[last],v:0,a:0};

    const phase=phaseAt(t);
    const v=c.velocity_amplitude_m_s*Math.sin(phase);
    const a=c.velocity_amplitude_m_s*omega0*Math.exp(k*t)*Math.cos(phase);
    if(t===c.duration_s)return{x:positions[last],v,a};
    const i=Math.min(last-1,Math.floor(t/dt));
    const sampleTime=i*dt;
    const sampleVelocity=c.velocity_amplitude_m_s*Math.sin(phaseAt(sampleTime));
    // Integrate the fractional last step when a display frame falls between samples.
    const x=positions[i]+(sampleVelocity+v)*(t-sampleTime)/2;
    return{x,v,a};
  }

  function evaluateCorridorRoll(t,c){
    const ramp=c.ramp_s, end=c.duration_s, speed=c.roll_speed_deg_s;
    let angle=0, velocity=0;
    if(t>=end)angle=speed*(end-ramp);
    else if(t>0){
      const {e,integral}=smoothRamp(Math.min(t,end-t,ramp)/ramp);
      velocity=speed*e;
      if(t<ramp)angle=speed*ramp*integral;
      else if(t>end-ramp)angle=speed*(end-ramp-ramp*integral);
      else angle=speed*(t-ramp/2);
    }
    return{x:0,v:0,a:0,roll_deg:angle,roll_deg_s:velocity};
  }

  function evaluatePitchPair(t,c){
    if(t<=0||t>=c.duration_s)return {x:0,v:0,a:0,pitch_deg:0,pitch_deg_s:0};
    const leg=c.leg_duration_s, reverseStart=c.inter_motion_interval_s[1];
    if(t>=leg&&t<=reverseStart)return {x:0,v:0,a:0,pitch_deg:360,pitch_deg_s:0};
    const forward=evaluateCorridorRoll(Math.min(t,leg),
      {ramp_s:c.ramp_s,duration_s:leg,roll_speed_deg_s:c.pitch_speed_deg_s});
    const reverse=evaluateCorridorRoll(t-reverseStart,
      {ramp_s:c.ramp_s,duration_s:leg,roll_speed_deg_s:c.pitch_speed_deg_s});
    return {x:0,v:0,a:0,pitch_deg:forward.roll_deg-reverse.roll_deg,
      pitch_deg_s:forward.roll_deg_s-reverse.roll_deg_s};
  }

  function evaluate(t,c){
    if(c.waveform==='corridor_pitch_pair')return evaluatePitchPair(t,c);
    if(c.waveform==='corridor_roll')return evaluateCorridorRoll(t,c);
    if(c.waveform==='ap_position_stepped_sine')return evaluateSteppedSine(t,c);
    if(c.waveform==='ap_velocity_sine')return evaluateVelocitySine(t,c);
    if(c.waveform==='ap_position_log_sweep')return evaluatePositionSweep(t,c);
    if(c.waveform==='ap_constant_velocity_pair')return evaluateConstantVelocityPair(t,c);
    if(c.waveform==='ap_constant_velocity')return evaluateConstantVelocity(t,c);
    if(c.waveform==='ap_velocity_log_band_sweep')return evaluateBandSweep(t,c);
    if(c.waveform==='ap_velocity_log_downsweep')return evaluateApDownsweep(t,c);
    if(c.waveform==='sampled_centered_sweep'){
      const T=c.duration_s,h=c.sample_step_s,s=c.samples_xva;
      if(t<0)return{x:s[0][0],v:0,a:0};
      if(t>T)return{x:s[s.length-1][0],v:0,a:0};
      const i=Math.min(s.length-2,Math.floor(t/h)),u=(t-i*h)/h;
      const [x0,v0,a0]=s[i],[x1,v1,a1]=s[i+1];
      // Quintic Hermite interpolation: x, v, a are derivatives of the same curve.
      const c0=x0,c1=h*v0,c2=h*h*a0/2;
      const dx=x1-c0-c1-c2,dv=h*v1-c1-2*c2,da=h*h*a1-2*c2;
      const c3=10*dx-4*dv+da/2,c4=-15*dx+7*dv-da,c5=6*dx-3*dv+da/2;
      return{x:c0+u*(c1+u*(c2+u*(c3+u*(c4+u*c5)))),
        v:(c1+u*(2*c2+u*(3*c3+u*(4*c4+u*5*c5))))/h,
        a:(2*c2+u*(6*c3+u*(12*c4+u*20*c5)))/(h*h)};
    }
    if(c.waveform==='pilot_acceleration_multicosine'){
      const T=c.duration_s,R=c.ramp_s;if(t<=0||t>=T)return{x:0,v:0,a:0};
      let x=0,v=0,a=0;
      c.frequencies_hz.forEach((f,k)=>{const w=2*Math.PI*f,z=w*t+c.phases_rad[k],amp=c.acceleration_components_m_s2?.[k]??c.acceleration_component_m_s2;x-=amp*Math.cos(z)/w**2;v+=amp*Math.sin(z)/w;a+=amp*Math.cos(z);});
      const u=Math.max(0,Math.min(1,Math.min(t,T-t)/R));
      const e=10*u**3-15*u**4+6*u**5,d=u>0&&u<1?(30*u**2-60*u**3+30*u**4)/R*(t<T/2?1:-1):0;
      const dd=u>0&&u<1?(60*u-180*u**2+120*u**3)/R**2:0;
      return{x:e*x,v:e*v+d*x,a:e*a+2*d*v+dd*x};
    }
    if(c.waveform==='fixation_single_sine')return (root.FixationStimulus||(typeof require!=='undefined'?require('./fixation.js'):null)).state(t);
    if(c.schema===2&&c.waveform==='endpoint_stationary_multicosine'){
      const T=c.duration_s,R=c.stationary_start_s;
      if(t<0||t>T)return{x:0,v:0,a:0};
      let x=0,v=0,a=0;
      c.frequencies_hz.forEach((f,k)=>{
        const w=2*Math.PI*f,theta=c.endpoint_phases_rad[k],z=w*(t-T)+theta;
        x+=(Math.cos(theta)-Math.cos(z))/w**2;v+=Math.sin(z)/w;a+=Math.cos(z);
      });
      const u=Math.max(0,Math.min(1,t/R)),e=10*u**3-15*u**4+6*u**5;
      const d=t>0&&t<R?(30*u**2-60*u**3+30*u**4)/R:0;
      const dd=t>0&&t<R?(60*u-180*u**2+120*u**3)/R**2:0;
      const A=c.acceleration_component_m_s2;
      return{x:A*e*x,v:A*(e*v+d*x),a:A*(e*a+2*d*v+dd*x)};
    }
    let x=0,v=0,a=0;
    c.frequencies_hz.forEach((f,k)=>{const w=2*Math.PI*f,z=w*t+c.phases_rad[k];x-=Math.cos(z)/w**2;v+=Math.sin(z)/w;a+=Math.cos(z);});
    const A=c.acceleration_component_m_s2,u=Math.max(0,Math.min(1,Math.min(t,90-t)/5));
    const e=10*u**3-15*u**4+6*u**5;
    const d=(u>0&&u<1)?(30*u**2-60*u**3+30*u**4)*(t<45?1:-1)/5:0;
    const dd=(u>0&&u<1)?(60*u-180*u**2+120*u**3)/25:0;
    return {x:A*e*x,v:A*(e*v+d*x),a:A*(e*a+2*d*v+dd*x)};
  }
  root.ResearchWaveform={evaluate};
  if(typeof module!=='undefined')module.exports={evaluate};
})(typeof window!=='undefined'?window:globalThis);
