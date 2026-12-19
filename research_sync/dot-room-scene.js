(() => {
  let room, floor, sceneConfig, apertureOrigin, heightLocked;

  function build(c, eyeHeightM) {
    const T = AFRAME.THREE;
    const centerZ = c.depthM / 2 - c.frontWallDistanceM;
    const frontZ = -c.frontWallDistanceM;
    const backZ = frontZ + c.depthM;
    const halfWidth = c.widthM / 2;
    const walls = new T.Group();
    const vertices = [], uv = [], indices = [];
    let seed = c.seed >>> 0;
    function random() {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    }

    function panel(center, axisU, axisV, width, height, color) {
      const surface = new T.Mesh(new T.PlaneGeometry(width, height),
        new T.MeshBasicMaterial({color, side: T.DoubleSide, toneMapped: false}));
      surface.position.set(...center);
      surface.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(
        axisU, axisV, new T.Vector3().crossVectors(axisU, axisV)));
      return surface;
    }

    const x = new T.Vector3(1, 0, 0), y = new T.Vector3(0, 1, 0), z = new T.Vector3(0, 0, 1);
    const radius = c.pointDiameterM / 2;
    const surfaceOffset = .0005;
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    const point = new T.Vector3();
    for (const [center, u, v, width, height, color, inward] of [
      [[0, c.heightM / 2, frontZ], x, y, c.widthM, c.heightM, c.frontColor, [0, 0, 1]],
      [[0, c.heightM / 2, backZ], x, y, c.widthM, c.heightM, c.backColor, [0, 0, -1]],
      [[-halfWidth, c.heightM / 2, centerZ], z, y, c.depthM, c.heightM, c.sideColor, [1, 0, 0]],
      [[halfWidth, c.heightM / 2, centerZ], z, y, c.depthM, c.heightM, c.sideColor, [-1, 0, 0]],
      [[0, c.heightM, centerZ], x, z, c.widthM, c.depthM, c.ceilingColor, [0, -1, 0]],
    ]) {
      walls.add(panel(center, u, v, width, height, color));
      const origin = new T.Vector3(...center).addScaledVector(new T.Vector3(...inward), surfaceOffset);
      const count = Math.round(width * height * c.pointsPerSquareM);
      for (let i = 0; i < count; i++) {
        const du = (random() - .5) * (width - c.pointDiameterM);
        const dv = (random() - .5) * (height - c.pointDiameterM);
        const first = vertices.length / 3;
        for (const [a, b] of corners) {
          point.copy(origin).addScaledVector(u, du + a * radius).addScaledVector(v, dv + b * radius);
          vertices.push(point.x, point.y, point.z);
          uv.push(a, b);
        }
        indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
      }
    }

    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
    geometry.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
    geometry.setIndex(indices);
    const uniforms = {
      headPosition: {value: new T.Vector3(0, eyeHeightM ?? 0, 0)},
      headForward: {value: new T.Vector3(0, 0, -1)},
      apertureCos: {value: Math.cos(T.MathUtils.degToRad(c.apertureDiameterDeg / 2))},
    };
    heightLocked = false;
    apertureOrigin = uniforms.headPosition.value;
    const material = new T.MeshBasicMaterial({color: c.pointColor, side: T.DoubleSide, toneMapped: false});
    material.onBeforeCompile = shader => {
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = `varying vec2 dotUV; varying vec3 dotPosition;\n${shader.vertexShader}`
        .replace('#include <begin_vertex>', `#include <begin_vertex>
          dotUV = uv;
          dotPosition = position;`);
      shader.fragmentShader = `varying vec2 dotUV; varying vec3 dotPosition;
        uniform vec3 headPosition; uniform vec3 headForward; uniform float apertureCos;
        ${shader.fragmentShader}`.replace('#include <clipping_planes_fragment>', `
          #include <clipping_planes_fragment>
          vec3 toDot = dotPosition - headPosition;
          if (dot(dotUV, dotUV) > 1.0 || dot(toDot, headForward) >= apertureCos * length(toDot)) discard;`);
    };
    const dots = new T.Mesh(geometry, material);
    const eyePosition = new T.Vector3();
    let referenceSession;
    dots.onBeforeRender = (renderer, scene, camera) => {
      // Fall back to XR height only without a PC measurement. Keep the aperture in room
      // coordinates so head motion and stimulus translation never change which dots vanish.
      const session = renderer.xr.isPresenting ? renderer.xr.getSession() : null;
      if (heightLocked || Number.isFinite(eyeHeightM) || referenceSession === session) return;
      const xrEyes = renderer.xr.isPresenting ? renderer.xr.getCamera().cameras : null;
      const views = xrEyes?.length ? xrEyes : [camera];
      let height = 0;
      for (const view of views) {
        height += eyePosition.setFromMatrixPosition(view.matrixWorld).y;
      }
      uniforms.headPosition.value.set(0, height / views.length, 0);
      referenceSession = session;
    };
    walls.add(dots);
    document.querySelector('#world').setObject3D('dot-room', walls);
    const ground = panel([0, 0, centerZ], x, z, c.widthM, 3 * c.depthM, c.floorColor);
    document.querySelector('a-scene').setObject3D('dot-room-floor', ground);
    return {walls, ground};
  }

  window.DotRoomScene = {
    setEyeHeight(height, x = 0) {
      if (!room?.visible || !apertureOrigin) throw new Error('点群室の準備ができていません');
      heightLocked = true;
      apertureOrigin.set(x, height, 0);
    },
    select(environment, config, eyeHeightM) {
      const active = environment === 'dot_room';
      if (active) {
        const nextConfig = JSON.stringify([config, eyeHeightM]);
        if (nextConfig !== sceneConfig) {
          room?.traverse(object => {
            object.geometry?.dispose();
            object.material?.dispose();
          });
          floor?.geometry.dispose();
          floor?.material.dispose();
          ({walls: room, ground: floor} = build(config, eyeHeightM));
          sceneConfig = nextConfig;
        }
        document.querySelector('#sweep-room').setAttribute('visible', false);
        document.querySelector('a-sky').setAttribute('color', config.frontColor);
      }
      if (room) room.visible = floor.visible = active;
    },
  };
})();
