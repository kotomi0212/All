(() => {
  let field, fieldConfig;

  function build(c) {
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
      const radius=c.radiusM, height=c.axisHeightM;
      for(let i=0;i<c.pairsPerSurface;i++){
        // A cylindrical running surface and two circular side walls.
        for(let surface=0;surface<3;surface++){
          const theta=random()*2*Math.PI;
          const rad=surface===0?radius:radius*Math.sqrt(random());
          const x=surface===0?random()*halfWidth:halfWidth;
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
      document.querySelector('a-sky').setAttribute('color', active ? config.backgroundColor : '#b8bcc2');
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
