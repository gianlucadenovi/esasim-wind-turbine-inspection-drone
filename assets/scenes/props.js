// Spinning propellers: a camera sees a fast propeller as a translucent disc, not as two blades. Over each rotor a disc
// (a soft grey, darker at the rim where the blade tips sweep, with a thin dark ring) fades in with the rotor's speed,
// and the modelled blades fade out: at idle the blades are seen turning, at flying speed the disc.
//   0 rpm .. 900 rpm: blades only;  900 .. 2600 rpm: crossing over;  above 2600 rpm: disc only
var THREE = S.THREE;
var R_PROP = 0.27;                      // the M600's 21-inch propellers: 0.27 m radius
var LO = 900, HI = 2600;

var c = document.createElement("canvas"); c.width = c.height = 256;
var g = c.getContext("2d");
var rg = g.createRadialGradient(128, 128, 0, 128, 128, 128);
rg.addColorStop(0.00, "rgba(40,40,44,0.55)");
rg.addColorStop(0.12, "rgba(40,40,44,0.30)");
rg.addColorStop(0.70, "rgba(40,40,44,0.22)");
rg.addColorStop(0.93, "rgba(20,20,22,0.45)");
rg.addColorStop(1.00, "rgba(20,20,22,0.0)");
g.fillStyle = rg; g.beginPath(); g.arc(128, 128, 128, 0, Math.PI * 2); g.fill();
g.strokeStyle = "rgba(0,0,0,0.65)"; g.lineWidth = 3; g.beginPath(); g.arc(128, 128, 112, 0, Math.PI * 2); g.stroke();   // the black circle
g.fillStyle = "rgba(10,10,12,0.8)"; g.beginPath(); g.arc(128, 128, 14, 0, Math.PI * 2); g.fill();                        // the hub
var tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;

var drone = null, props = [], discs = [];
function setup() {
  S.root.traverse(function (o) { if (!drone && o.name === "drone") drone = o; });
  if (!drone) return false;
  for (var i = 1; i <= 6; i++) {
    var p = drone.getObjectByName("prop_" + i); if (!p) return false;
    var mats = [];
    p.traverse(function (o) {
      if (!o.isMesh) return;
      o.material = Array.isArray(o.material) ? o.material.map(function (m) { return m.clone(); }) : o.material.clone();
      (Array.isArray(o.material) ? o.material : [o.material]).forEach(function (m) { m.transparent = true; mats.push(m); });
    });
    props.push({ node: p, mats: mats });
    var d = new THREE.Mesh(new THREE.CircleGeometry(1, 48), new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, side: THREE.DoubleSide, opacity: 0, fog: true }));
    d.renderOrder = 4; d.visible = false; drone.add(d); discs.push(d);
  }
  return true;
}
var wp = new THREE.Vector3(), ws = new THREE.Vector3();
S.on("step", function () {
  if (!discs.length && !setup()) return;
  var rpm = S.value("drone.rpm"), rm = +S.value("drone.rpm_mean");
  drone.updateMatrixWorld(true);
  drone.getWorldScale(ws);
  for (var i = 0; i < 6; i++) {
    var r = rpm && rpm.length === 6 ? +rpm[i] : (isFinite(rm) ? rm : 0);
    var k = Math.max(0, Math.min(1, (r - LO) / (HI - LO))); k = k * k * (3 - 2 * k);
    var d = discs[i], P = props[i];
    // over the rotor, in the drone's rotor plane (the holder's x-y plane: z is the body's up), 2 cm above the blades
    P.node.getWorldPosition(wp); drone.worldToLocal(wp);
    d.position.set(wp.x, wp.y, wp.z + 0.02 / Math.max(1e-6, ws.z));
    d.scale.set(R_PROP / ws.x, R_PROP / ws.y, 1);
    d.material.opacity = k; d.visible = k > 0.01;
    for (var j = 0; j < P.mats.length; j++) { P.mats[j].opacity = 1 - 0.92 * k; P.mats[j].depthWrite = k < 0.5; }
  }
});
S.on("stop", function () { discs.forEach(function (d) { if (d.parent) d.parent.remove(d); d.geometry.dispose(); d.material.dispose(); }); tex.dispose(); });
