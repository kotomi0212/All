const assert = require('node:assert/strict');
const vector = () => ({copy(v){Object.assign(this,v)},set(x,y,z){Object.assign(this,{x,y,z})}});
class Group {
  constructor(){this.children=[];this.position=vector();this.quaternion=vector()}
  add(child){this.children.push(child)}
  traverse(fn){fn(this)}
}
class Stub {}
global.AFRAME={THREE:{Group,Mesh:Group,MeshBasicMaterial:Stub,CircleGeometry:Stub,PlaneGeometry:Stub}};
let group;
global.document={querySelector:()=>({setObject3D(_,g){group=g},setAttribute(){},getAttribute(){return '#888'}})};
global.window={};
require('./white-wall-scene.js');
const wall=window.WhiteWallScene;
const pose=x=>({position:{x,y:1.6,z:0},orientation:{x:0,y:x,z:0,w:Math.sqrt(1-x*x)}});
const xr={getReferenceSpace(){},getFrame:()=>({getViewerPose:()=>({transform:pose(.2)})})};
for(const lock of ['world_locked','head_locked']){
  wall.select('white_wall',{...require('./scene.json').whiteWall,lock});
  wall.setEyeHeight(1.6,pose(0));
  wall.updatePose(xr);
  const expected=lock==='head_locked'?.2:0;
  assert.equal(group.position.x,expected);
  assert.equal(group.quaternion.y,expected);
  assert.equal(group.children[1].position.y,0);
  assert.equal(group.children[1].position.z,-.998);
  wall.select('grid');
  assert.equal(group.visible,false);
}
console.log('PASS: world and head lock, translation, rotation, dot position and scene exit');
