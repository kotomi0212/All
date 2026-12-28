(() => {
  // 白壁＋赤点の条件。壁と赤点は #world の子なので、刺激のAP並進を一緒に受ける。
  // 赤点の高さは試行開始時にPCアプリ/Questが取得した目線高さ（床基準）に合わせる。
  let group, sceneConfig, savedSky;

  function build(c, eyeHeightM) {
    const T = AFRAME.THREE;
    const g = new T.Group();
    const wall = new T.Mesh(new T.PlaneGeometry(c.widthM, c.heightM),
      new T.MeshBasicMaterial({color: c.wallColor, side: T.DoubleSide, toneMapped: false}));
    wall.position.set(0, c.heightM / 2, -c.frontWallDistanceM);
    g.add(wall);
    const dot = new T.Mesh(new T.CircleGeometry(c.dotDiameterM / 2, 64),
      new T.MeshBasicMaterial({color: c.dotColor, side: T.DoubleSide, toneMapped: false}));
    dot.position.set(0, eyeHeightM ?? c.defaultEyeHeightM, -c.frontWallDistanceM + .002);
    g.add(dot);
    document.querySelector('#world').setObject3D('white-wall', g);
    return g;
  }

  window.WhiteWallScene = {
    select(environment, config, eyeHeightM) {
      const active = environment === 'white_wall';
      const sky = document.querySelector('a-sky');
      if (active) {
        const next = JSON.stringify([config, eyeHeightM]);
        if (next !== sceneConfig) {
          group?.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
          group = build(config, eyeHeightM);
          sceneConfig = next;
        }
        document.querySelector('#sweep-room').setAttribute('visible', false);
        if (savedSky === undefined) savedSky = sky.getAttribute('color');
        sky.setAttribute('color', config.backgroundColor);
      } else if (savedSky !== undefined) {
        sky.setAttribute('color', savedSky);
        savedSky = undefined;
      }
      if (group) group.visible = active;
    },
    setEyeHeight(height) {
      if (!group?.visible) throw new Error('白壁の準備ができていません');
      group.children[1].position.y = height;
    },
  };
})();
