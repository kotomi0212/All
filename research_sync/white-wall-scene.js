(() => {
  let group, room, dot, sceneConfig, savedSky, lock, anchor, dx=0, dy=0;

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

  function build(c) {
    const T = AFRAME.THREE;
    const g = new T.Group();
    room = new T.Group();
    const w = c.widthM, h = c.heightM, d = c.depthM, front = -c.frontWallDistanceM;
    const center = front + d / 2;
    function panel(name, width, height, color, x, y, z, rx=0, ry=0) {
      const mesh = surface(name, width, height, color);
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
    g.add(room);
    dot = new T.Mesh(new T.CircleGeometry(c.dotDiameterM / 2, 64),
      new T.MeshBasicMaterial({color:c.dotColor, side:T.DoubleSide, toneMapped:false}));
    dot.position.set(0,0,front+.002);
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
