const assert = require('node:assert/strict');
const vector = () => ({x:0,y:0,z:0,copy(v){Object.assign(this,v)},set(x,y,z){Object.assign(this,{x,y,z})}});
class Group {
  constructor(geometry){
    this.children=[];this.position=vector();this.quaternion=vector();this.rotation=vector();
    this.geometry=geometry;
  }
  add(child){this.children.push(child)}
  traverse(fn){fn(this)}
}
class Plane {
  constructor(){this.attributes={uv:{count:2,getX:()=>.5,getY:i=>i/2}}}
  setAttribute(key,value){this.attributes[key]=value}
}
class Stub {constructor(array){this.array=array}dispose(){}}
global.AFRAME={THREE:process.env.TEST_THREE ? require(process.env.TEST_THREE) : {
  Group,Mesh:Group,MeshBasicMaterial:Stub,CircleGeometry:Stub,PlaneGeometry:Plane,Vector3:Stub,BufferAttribute:Stub
}};
let group;
global.document={querySelector:()=>({setObject3D(_,g){group=g},setAttribute(){},getAttribute(){return '#888'}})};
global.window={};
require('./white-wall-scene.js');
const wall=window.WhiteWallScene;
const pose=x=>({position:{x,y:1.6+x,z:-x},orientation:{x:0,y:x,z:0,w:Math.sqrt(1-x*x)}});
let offset;
const xr={getReferenceSpace(){},getFrame:()=>({getViewerPose:()=>({transform:pose(offset)})})};
for(const lock of ['world_locked','head_locked','world_locked']){
  const head=lock==='head_locked';
  wall.select('white_wall',{...require('./scene.json').whiteWall,lock});
  const [room,dot]=group.children;
  assert.equal(room.children.length,6);
  const panel=name=>room.children.find(m=>m.name===name);
  assert.equal(panel('ceiling').position.y,3);
  assert.equal(panel('floor').position.y,0);
  const colors=panel('front').geometry.attributes.color.array;
  assert.ok(Math.max(...colors)>Math.min(...colors));
  for(offset of [.1,-.1]){
    wall.updatePose(xr);
    assert.equal(group.position.x,head?offset:0,'countdown');
    assert.equal(group.quaternion.y,head?offset:0);
  }
  wall.setEyeHeight(1.62);
  assert.equal(dot.position.y,head?0:1.62);
  assert.equal(room.position.y,head?-1.62:0);
  assert.equal(dot.position.z,-1.498);
  for(offset of [.2,-.2,0]){
    wall.updatePose(xr);
    assert.equal(group.position.x,head?offset:0,'trial');
    assert.equal(group.quaternion.y,head?offset:0);
    if(process.env.TEST_THREE){
      if(!head)assert.deepEqual(wall.position(),[0,1.62,-1.498]);
      else {
        const local=group.worldToLocal(new AFRAME.THREE.Vector3(...wall.position()));
        assert.ok(local.distanceTo(new AFRAME.THREE.Vector3(0,0,-1.498))<1e-8);
      }
    }
  }
  wall.setEyeHeight(1.62,-2,3);
  wall.setEyeHeight(1.5);
  assert.equal(dot.position.x,-.02);
  assert.equal(dot.position.y,head?.03:1.53);
  assert.equal(room.position.y,head?-1.5:0);
  wall.select('grid');
  assert.equal(group.visible,false);
  assert.equal(wall.position(),null);
}
console.log('PASS: world/head lock before and after START, room height, shadows and reset');
