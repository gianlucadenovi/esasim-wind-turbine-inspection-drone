// The forces on the drone, drawn on it: at each of the six rotors an arrow along the rotor's axis, its length in
// proportion to the rotor's speed (rpm, from the flight: each rotor turns as fast as its own thrust needs), and from
// the drone's centre the pull of gravity, straight down (its weight, 11.9 kg x 9.81 m/s2 = 117 N).
// Scale: a rotor at hover speed (about 3,650 rpm) draws 0.55 m; gravity draws 1.6 m.
var THREE = S.THREE;
var RPM_HOVER = 3650, L_HOVER = 0.55, L_G = 1.6;
var drone = null, props = [], arrows = [], gArrow = null, label = null;
// the rotors' hubs in the body frame (x forward, z up; metres), as in the flight model
var ROTORS = [[0.4573, 0.3229, 0.074], [-0.0242, 0.5782, 0.087], [-0.4937, 0.2558, 0.081],
              [-0.4605, -0.3537, 0.078], [0.0325, -0.5485, 0.083], [0.5055, -0.2727, 0.085]];

function arrow(color) {
  var g = new THREE.Group();
  var mat = new THREE.MeshBasicMaterial({ color: color, depthTest: true, toneMapped: false, fog: false });
  var shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 1, 10), mat);
  var head = new THREE.Mesh(new THREE.ConeGeometry(0.055, 0.14, 14), mat);
  shaft.position.y = 0.5; g.add(shaft); g.add(head);
  g.userData = { shaft: shaft, head: head };
  g.renderOrder = 5;
  return g;
}
function setArrow(a, from, dir, len) {            // world frame (y up), the arrow's local y along dir
  a.position.copy(from);
  a.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
  var shaft = Math.max(0.01, len - 0.14);
  a.userData.shaft.scale.set(1, shaft, 1); a.userData.shaft.position.y = shaft / 2;
  a.userData.head.position.y = shaft + 0.07;
  a.visible = len > 0.02;
}
function makeLabel(text) {
  var c = document.createElement("canvas"); c.width = 256; c.height = 64;
  var g = c.getContext("2d"); g.font = "bold 30px system-ui, sans-serif"; g.fillStyle = "#ffd166"; g.strokeStyle = "rgba(0,0,0,.7)"; g.lineWidth = 5;
  g.strokeText(text, 8, 42); g.fillText(text, 8, 42);
  var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  var s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, toneMapped: false, fog: false }));
  s.scale.set(0.9, 0.225, 1); s.renderOrder = 6;
  return s;
}

S.on("step", function () {
  if (!drone) {
    S.root.traverse(function (o) { if (!drone && o.name === "drone") drone = o; });
    if (!drone) S.root.children.forEach(function (o) { if (!drone && o.getObjectByName("prop_1")) drone = o; });
    if (!drone) return;
    ROTORS.forEach(function () { var a = arrow(0x35e0ff); S.scene.add(a); arrows.push(a); });
    gArrow = arrow(0xffb020); S.scene.add(gArrow);
    label = makeLabel("gravity 117 N"); S.scene.add(label);
  }
  var rpm = S.value("drone.rpm"), dp = S.value("drone.pos");
  var on = drone.visible && Array.isArray(rpm) && rpm.length === 6 && dp && dp.length === 3;
  arrows.forEach(function (a) { a.visible = on; }); gArrow.visible = on; label.visible = on;
  if (!on) return;
  drone.updateMatrixWorld(true);
  var up = new THREE.Vector3(0, 1, 0);  var upW = S.root.localToWorld(new THREE.Vector3(0, 0, 1)).sub(S.root.localToWorld(new THREE.Vector3()));
  var qd = S.value("drone.quat");
  if (qd && qd.length === 4) {
    var q = new THREE.Quaternion(qd[0], qd[1], qd[2], qd[3]).normalize();
    var bz = new THREE.Vector3(0, 0, 1).applyQuaternion(q);                    // the body's z in the scene frame
    up = S.root.localToWorld(bz.clone()).sub(S.root.localToWorld(new THREE.Vector3())).normalize();
  }
  var qb = (qd && qd.length === 4) ? new THREE.Quaternion(qd[0], qd[1], qd[2], qd[3]).normalize() : new THREE.Quaternion();
  ROTORS.forEach(function (r, i) {
    var p = new THREE.Vector3(r[0], r[1], r[2] + 0.06).applyQuaternion(qb).add(new THREE.Vector3(dp[0], dp[1], dp[2]));
    setArrow(arrows[i], S.root.localToWorld(p), up, L_HOVER * (+rpm[i] || 0) / RPM_HOVER);
  });
  var c = S.root.localToWorld(new THREE.Vector3(dp[0], dp[1], dp[2]));
  setArrow(gArrow, c, upW.clone().negate(), L_G);
  label.position.copy(c).addScaledVector(upW, -L_G - 0.2);
});
S.on("stop", function () { arrows.concat([gArrow, label]).forEach(function (a) { if (a && a.parent) a.parent.remove(a); }); });
