(() => {
  let field, fieldConfig;

  function buildGridWheel(c) {
    const T=AFRAME.THREE, radius=c.radiusM;
    const segments=Math.ceil(2*Math.PI*radius/.1), positions=[], uvs=[];
    const point=(x,theta)=>[x,(c.centerHeightM??c.axisHeightM)+radius*Math.cos(theta),radius*Math.sin(theta)];
    for(let i=0;i<segments;i++){
      const a=i*2*Math.PI/segments,b=(i+1)*2*Math.PI/segments,w=c.widthM/2;
      if(c.sideWalls){
        for(const x of [-w,w]){
          const center=[x,c.centerHeightM??c.axisHeightM,0];
          // Circular end walls; the fragment shader maps these coordinates to a polar grid.
          for(const vertex of [center,point(x,a),point(x,b)]){
            positions.push(...vertex);
            uvs.push(vertex[2]/c.gridSpacingM,(vertex[1]-center[1])/c.gridSpacingM);
          }
        }
      }
    }
    const geometry=new T.BufferGeometry();
    geometry.setAttribute('position',new T.Float32BufferAttribute(positions,3));
    geometry.setAttribute('uv',new T.Float32BufferAttribute(uvs,2));
    const texture=new T.TextureLoader().load('grid.svg');
    texture.wrapS=texture.wrapT=T.RepeatWrapping;texture.colorSpace=T.SRGBColorSpace;
    // Improve oblique wall detail without increasing eye-buffer resolution.
    // Cap sampling at 4x and respect devices without anisotropic filtering.
    const renderer=document.querySelector('a-scene').renderer;
    texture.anisotropy=Math.min(4,renderer?.capabilities?.getMaxAnisotropy?.()??1);
    texture.minFilter=T.LinearMipmapLinearFilter;
    texture.magFilter=T.LinearFilter;
    texture.generateMipmaps=true;
    const material=new T.MeshBasicMaterial({map:texture,side:T.DoubleSide,fog:false});
    material.onBeforeCompile=shader=>{
      // Convert per-fragment coordinates, so spokes converge exactly at the axis.
      // Keep the existing grid texture's line width, color and mipmap filtering.
      const mapFragment=T.ShaderChunk.map_fragment.replace(/\bvMapUv\b/g,'wheelGridUv');
      shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',`
        #ifdef USE_MAP
          float wheelRadius = length(vMapUv);
          float wheelAngle = wheelRadius > 0.000001 ? atan(vMapUv.y, vMapUv.x) : 0.0;
          vec2 wheelGridUv = vec2(wheelAngle * (18.0 / 6.283185307179586), wheelRadius);
        #endif
        ${mapFragment}
      `);
    };
    field=new T.Mesh(geometry,material);field.frustumCulled=false;
    document.querySelector('#world').setObject3D('point-corridor',field);
  }

  function build(c) {
    if(c.shape==='wheel'&&c.surface==='grid'){buildGridWheel(c);return;}
    const T = AFRAME.THREE;
    const halfWidth = c.widthM / 2;
    const halfLength = c.tileLengthM / 2;
    let seed = c.seed;
    function random() {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 2**32;
    }

    const positions = [];
    function pair(x, y) {
      const z = random() * c.tileLengthM - halfLength;
      positions.push(x, y, z, -x, y, z);
    }
    const wheel=c.shape==='wheel';
    if(wheel){
      const outer=c.radiusM, inner=c.innerRadiusM, height=c.axisHeightM;
      for(let i=0;i<c.pairsPerSurface;i++){
        // Two concentric running surfaces joined by annular side walls.
        // The top of the inner surface is y=0, directly below the participant.
        for(let surface=0;surface<4;surface++){
          const theta=random()*2*Math.PI;
          const rad=surface===0?inner:surface===1?outer:
            Math.sqrt(inner*inner+random()*(outer*outer-inner*inner));
          const x=surface<2?random()*halfWidth:halfWidth;
          const y=height+rad*Math.cos(theta),z=rad*Math.sin(theta);
          positions.push(x,y,z,-x,y,z);
        }
      }
    }
    for (let i = 0; !wheel && i < c.pairsPerSurface; i++) {
      pair(halfWidth, random() * c.heightM);
      pair(random() * halfWidth, 0);
      pair(random() * halfWidth, c.heightM);
    }

    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3));
    const material = new T.PointsMaterial({
      color: c.pointColor, size: c.pointDiameterM, transparent: true,
      depthWrite: false, fog: false,
    });
    if(!wheel) material.onBeforeCompile = shader => {
      shader.uniforms.corridorHalfLength = {value: halfLength};
      shader.uniforms.corridorFadeStart = {value: c.fadeStartM};
      shader.uniforms.corridorFadeEnd = {value: c.fadeEndM};
      shader.vertexShader = `
        uniform float corridorHalfLength;
        varying float corridorDepth;
        varying float corridorPixelCoverage;
        ${shader.vertexShader}
      `.replace('#include <begin_vertex>', `
        #include <begin_vertex>
        // Wrap only at the far ends, beyond the visible part of the corridor.
        float originZ = modelMatrix[3].z;
        float worldZ = mod(position.z + originZ + corridorHalfLength,
          2.0 * corridorHalfLength) - corridorHalfLength;
        transformed.z = worldZ - originZ;
        corridorDepth = abs(worldZ);
      `).replace('#include <logdepthbuf_vertex>', `
        // Hardware clamps tiny points to a pixel; fade their coverage instead.
        corridorPixelCoverage = smoothstep(0.5, 1.5, gl_PointSize);
        #include <logdepthbuf_vertex>
      `);
      shader.fragmentShader = `
        uniform float corridorFadeStart;
        uniform float corridorFadeEnd;
        varying float corridorDepth;
        varying float corridorPixelCoverage;
        ${shader.fragmentShader}
      `.replace('#include <alphatest_fragment>', `
        diffuseColor.a *= corridorPixelCoverage * (1.0 - smoothstep(0.25, 0.5, length(gl_PointCoord - 0.5)))
          * (1.0 - smoothstep(corridorFadeStart, corridorFadeEnd, corridorDepth));
        #include <alphatest_fragment>
      `);
    };
    if(wheel)material.onBeforeCompile=shader=>{
      shader.fragmentShader=shader.fragmentShader.replace('#include <alphatest_fragment>',`
        diffuseColor.a *= 1.0-smoothstep(0.25,0.5,length(gl_PointCoord-0.5));
        #include <alphatest_fragment>
      `);
    };
    field = new T.Points(geometry, material);
    // The shader keeps particles near the origin even as #world moves far away.
    field.frustumCulled = false;
    document.querySelector('#world').setObject3D('point-corridor', field);
  }

  window.CorridorScene = {
    select(environment, config) {
      const active = environment === 'corridor';
      if (active) {
        const nextConfig = JSON.stringify(config);
        if (nextConfig !== fieldConfig) {
          field?.geometry.dispose();
          field?.material.map?.dispose();
          field?.material.dispose();
          build(config);
          fieldConfig = nextConfig;
        }
        document.querySelector('#sweep-room').setAttribute('visible', false);
      }
      if (field) {
        field.visible = active;
        field.rotation.x = field.rotation.y = field.rotation.z = 0;
        field.position.x = field.position.y = field.position.z = 0;
      }
      document.querySelector('a-sky').setAttribute('color', active && config.surface!=='grid' ? config.backgroundColor : '#b8bcc2');
    },
    setPitch(angleDeg, axisHeight) {
      if(!field?.visible)return;
      // Positive x rotation: clockwise when viewed from the participant's right.
      const angle=(angleDeg % 360)*Math.PI/180;
      field.rotation.x=angle;field.rotation.z=0;
      field.position.x=0;
      field.position.y=axisHeight*(1-Math.cos(angle));
      field.position.z=-axisHeight*Math.sin(angle);
    },
    setRoll(angleDeg, axisHeight) {
      if (!field?.visible) return;
      // Rotate about the forward axis through the nominal eyes, in world space.
      const angle = -(angleDeg % 360) * Math.PI / 180;
      field.rotation.z = angle;
      field.position.x = axisHeight * Math.sin(angle);
      field.position.y = axisHeight * (1 - Math.cos(angle));
    },
  };
})();
