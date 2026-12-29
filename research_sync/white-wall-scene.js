(() => {
  let group, room, dot, sceneConfig, savedSky, lock, anchor, aperture, dx=0, dy=0;

  // Static diffuse daylight in room coordinates. No XR shadow pass or moving light.
  function surface(name, width, height, color) {
    const T = AFRAME.THREE;
    const geometry = new T.PlaneGeometry(width, height, 96, 64);
    const uv = geometry.attributes.uv;
    const colors = new Float32Array(uv.count * 3);
    const soft = t => .5 + .5 * Math.tanh(t);
    const edge = (t, size) => Math.exp(-Math.min(t, 1-t) * size / .17);
    for (let i = 0; i < uv.count; i++) {
      const u = uv.getX(i), v = uv.getY(i);
      const x = (u - .5) * width, y = v * height;
      const contact = (1 - .23 * edge(u,width)) * (1 - .32 * edge(v,height));
      let ambient = .72, light = 0;
      if (name === 'front') {
        // Diffuse side light with no identifiable source or cast pattern.
        const side = soft((-x-.15)/.95);
        const bounce = Math.exp(-y/.5);
        ambient = .69 + .105*v + .045*bounce;
        light = .19 * side * (.75 + .25*v) + .05 * Math.exp(-((y-1.85)**2)/.95);
      } else if (name === 'floor' || name === 'ceiling') {
        const depth = name === 'floor' ? height-y : y;
        light = .23 * Math.exp(-((x+.9)**2 + depth**2)/2.6);
      } else {
        ambient = .64 + .13*v;
        light = name === 'left' ? .17*u : name === 'right' ? .08*(1-u) : .04*u;
      }
      // Slightly cool indirect light and warm sun on white paint.
      colors[i*3]   = contact * Math.min(1, ambient*.975 + light*1.09);
      colors[i*3+1] = contact * Math.min(1, ambient*.99 + light);
      colors[i*3+2] = contact * Math.min(1, ambient + light*.84);
    }
    geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
    return new T.Mesh(geometry, new T.MeshBasicMaterial({
      color, vertexColors: true, side: T.DoubleSide, toneMapped: false
    }));
  }

  // Dot-cloud variant: dark flat panels plus seeded random discs, same generator and
  // density as the dot room (DotRoomScene). The floor stays plain, as in the dot room.
  function flat(width, height, color) {
    const T = AFRAME.THREE;
    return new T.Mesh(new T.PlaneGeometry(width, height),
      new T.MeshBasicMaterial({color, side: T.DoubleSide, toneMapped: false}));
  }

  function dotCloud(c, w, h, d, front) {
    const T = AFRAME.THREE;
    const centerZ = front + d / 2, radius = c.pointDiameterM / 2, offset = .0005;
    const vertices = [], uv = [], indices = [];
    let seed = c.seed >>> 0;
    const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
    for (const [center, u, v, width, height, inward] of [
      [[0, h / 2, front], [1,0,0], [0,1,0], w, h, [0,0,1]],
      [[0, h / 2, front + d], [1,0,0], [0,1,0], w, h, [0,0,-1]],
      [[-w / 2, h / 2, centerZ], [0,0,1], [0,1,0], d, h, [1,0,0]],
      [[w / 2, h / 2, centerZ], [0,0,1], [0,1,0], d, h, [-1,0,0]],
      [[0, h, centerZ], [1,0,0], [0,0,1], w, d, [0,-1,0]],
    ]) {
      const count = Math.round(width * height * c.pointsPerSquareM);
      for (let i = 0; i < count; i++) {
        const du = (random() - .5) * (width - c.pointDiameterM);
        const dv = (random() - .5) * (height - c.pointDiameterM);
        const first = vertices.length / 3;
        for (const [a, b] of [[-1,-1],[1,-1],[1,1],[-1,1]]) {
          for (let k = 0; k < 3; k++) {
            vertices.push(center[k] + inward[k] * offset + u[k] * (du + a * radius) + v[k] * (dv + b * radius));
          }
          uv.push(a, b);
        }
        indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
      }
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
    geometry.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
    geometry.setIndex(indices);
    const material = new T.MeshBasicMaterial({color: c.pointColor, side: T.DoubleSide, toneMapped: false});
    // Blank (dot-free) fixation region: a cone about room -Z from the eye, in room
    // coordinates. Head-locked rooms carry it with the head, so it stays at view centre.
    const uniforms = {
      headPosition: {value: new T.Vector3(0, 0, 0)},
      apertureCos: {value: c.apertureDiameterDeg > 0 ? Math.cos(c.apertureDiameterDeg / 2 * Math.PI / 180) : 2},
    };
    aperture = uniforms.headPosition.value;
    material.onBeforeCompile = shader => {
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = `varying vec2 dotUV; varying vec3 dotPosition;\n${shader.vertexShader}`
        .replace('#include <begin_vertex>', '#include <begin_vertex>\ndotUV = uv;\ndotPosition = position;');
      shader.fragmentShader = `varying vec2 dotUV; varying vec3 dotPosition;
        uniform vec3 headPosition; uniform float apertureCos;\n${shader.fragmentShader}`
        .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>
          vec3 toDot = dotPosition - headPosition;
          if (dot(dotUV, dotUV) > 1.0 || -toDot.z >= apertureCos * length(toDot)) discard;`);
    };
    return new T.Mesh(geometry, material);
  }

  function build(c) {
    const T = AFRAME.THREE;
    const g = new T.Group();
    room = new T.Group();
    const w = c.widthM, h = c.heightM, d = c.depthM, front = -c.frontWallDistanceM;
    const center = front + d / 2;
    function panel(name, width, height, color, x, y, z, rx=0, ry=0) {
      const dots = c.surface === 'dots';
      const mesh = dots ? flat(width, height, name === 'back' ? c.backWallColor ?? color : color)
                        : surface(name, width, height, color);
      mesh.name = name;
      mesh.position.set(x,y,z);
      mesh.rotation.set(rx,ry,0);
      room.add(mesh);
    }
    panel('front', w,h,c.wallColor, 0,h/2,front);
    panel('back', w,h,c.wallColor, 0,h/2,front+d, 0,Math.PI);
    panel('left', d,h,c.sideColor, -w/2,h/2,center, 0,Math.PI/2);
    panel('right', d,h,c.sideColor, w/2,h/2,center, 0,-Math.PI/2);
    panel('floor', w,d,c.floorColor, 0,0,center, -Math.PI/2);
    panel('ceiling', w,d,c.ceilingColor, 0,h,center, Math.PI/2);
    if (c.surface === 'dots') {
      const cloud = dotCloud(c, w, h, d, front);
      cloud.name = 'dot-cloud';
      room.add(cloud);
    }
    g.add(room);
    dot = new T.Mesh(new T.CircleGeometry(c.dotDiameterM / 2, 64),
      new T.MeshBasicMaterial({color:c.dotColor, side:T.DoubleSide, toneMapped:false}));
    dot.position.set(0,0,front+.002);
    // Dot-cloud rooms use the blank aperture as the fixation place: no red dot is drawn.
    // The (invisible) anchor still marks the aperture centre on the front wall for logging.
    dot.visible = c.surface !== 'dots';
    g.add(dot);
    anchor = new T.Vector3();
    document.querySelector('#world').setObject3D('white-wall',g);
    return g;
  }

  function alignHeight(height) {
    // Only the head-locked room uses an eye-relative origin.
    room.position.y = lock === 'head_locked' ? -height : 0;
    dot.position.x = dx / 100;
    dot.position.y = (lock === 'head_locked' ? 0 : height) + dy / 100;
    aperture?.set(dx / 100, height + dy / 100, 0);
  }

  window.WhiteWallScene = {
    select(environment, config, eyeHeightM, xCm=0, yCm=0) {
      const active = environment === 'white_wall';
      const sky = document.querySelector('a-sky');
      if (active) {
        lock = config.lock;
        dx=xCm; dy=yCm;
        const next = JSON.stringify(config);
        if (next !== sceneConfig) {
          group?.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
          group = build(config);
          sceneConfig = next;
        }
        alignHeight(eyeHeightM ?? config.defaultEyeHeightM);
        document.querySelector('#sweep-room').setAttribute('visible',false);
        if (savedSky === undefined) savedSky = sky.getAttribute('color');
        sky.setAttribute('color',config.backgroundColor);
      } else if (savedSky !== undefined) {
        sky.setAttribute('color',savedSky);
        savedSky = undefined;
      }
      if (group) group.visible = active;
    },
    updatePose(xr) {
      // Never copy the headset pose into a world-locked scene, even before START.
      if (!group?.visible || lock !== 'head_locked') return;
      const frame = xr?.getFrame?.();
      const pose = frame?.getViewerPose(xr.getReferenceSpace());
      if (!pose || pose.emulatedPosition) return;
      group.position.copy(pose.transform.position);
      group.quaternion.copy(pose.transform.orientation);
    },
    setEyeHeight(height, xCm=dx, yCm=dy) {
      if (!group?.visible) throw new Error('白壁の準備ができていません');
      dx=xCm; dy=yCm;
      alignHeight(height);
    },
    position() {
      return group?.visible ? dot.getWorldPosition(anchor).toArray() : null;
    }
  };
})();
