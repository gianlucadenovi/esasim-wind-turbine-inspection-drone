// The lighthouse's light: two beams from the lantern, turning (one turn every 12 s, a flash every 6 s), with a glow at
// the lamp that flares when a beam sweeps past the viewer. The beams are streams of soft particles lit by the lamp,
// fading out over 260 m, drawn additively (they light the air, they hide nothing).
// Model: "FREE Old Style Lighthouse Assets (fixed)" by aresdavide94 (sketchfab.com/aresdavide94), CC BY 4.0.
var THREE = S.THREE;
var LAMP = new THREE.Vector3(-55.3, 88.2, -5.225 + 5.59 * 5);   // the lantern's lamp, scene frame (z up)
var TURN = 2 * Math.PI / 12, LEN = 140, R_END = 16, TILT = -0.02;
var group = null, glow = null;

function glowTexture() {
  var c = document.createElement("canvas"); c.width = c.height = 128; var g = c.getContext("2d");
  var r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  r.addColorStop(0, "rgba(255,250,235,1)"); r.addColorStop(0.15, "rgba(255,235,190,0.65)"); r.addColorStop(0.5, "rgba(255,200,140,0.12)"); r.addColorStop(1, "rgba(255,180,120,0)");
  g.fillStyle = r; g.fillRect(0, 0, 128, 128);
  var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
// The beams: not a mesh but a stream of soft particles (billboards with a gaussian texture) set along each beam's axis,
// wider the farther from the lamp (the beam's spread) and fainter; overlapping they make a smooth, soft-edged shaft
// of light, 140 m long. They stay where they are on the beam: the beams turn round the lighthouse, all together.
var R0 = 0.5, SPREAD = Math.tan(3.4 * Math.PI / 180);
var parts = [], gauss = null;
function gaussTexture() {
  var c = document.createElement("canvas"); c.width = c.height = 128; var g = c.getContext("2d"), img = g.createImageData(128, 128);
  for (var y = 0; y < 128; y++) for (var x = 0; x < 128; x++) {
    var dx = (x - 63.5) / 64, dy = (y - 63.5) / 64, v = Math.exp(-(dx * dx + dy * dy) / (2 * 0.16)) - 0.0439;
    v = Math.max(0, v / (1 - 0.0439)); var i = 4 * (y * 128 + x);
    img.data[i] = 255; img.data[i + 1] = 255; img.data[i + 2] = 255; img.data[i + 3] = Math.round(v * 255);
  }
  g.putImageData(img, 0, 0);
  var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
function build() {
  group = new THREE.Group(); group.position.copy(LAMP); S.root.add(group);
  gauss = gaussTexture();
  // the particles along a beam: each the beam's width there, the next a fifth of that width farther out, so they
  // overlap evenly all along it (close together at the lamp, where the beam is narrow; farther apart out where it
  // is wide), all exactly on the beam's axis
  var ds = [], d = 0.3;
  while (d < LEN) { ds.push(d); d += 0.2 * 2.6 * (R0 + d * SPREAD); }
  for (var k = 0; k < 2; k++) {                                     // two beams, back to back
    ds.forEach(function (dist) {
      var m = new THREE.SpriteMaterial({ map: gauss, color: 0xfff0d0, blending: THREE.AdditiveBlending, depthWrite: false,
                                         transparent: true, toneMapped: false, fog: false });
      var sp = new THREE.Sprite(m); sp.raycast = function () {};
      var r = R0 + dist * SPREAD, u = dist / LEN, size = 2.6 * r;
      sp.position.set((k ? -1 : 1) * dist * Math.cos(TILT), 0, dist * Math.sin(TILT));
      sp.scale.set(size, size, 1);
      sp.material.opacity = 0.07 * Math.min(1, dist / 1.5) * Math.pow(1 - u, 1.5);
      group.add(sp); parts.push(sp);
    });
  }
  glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false })); glow.raycast = function () {};
  glow.scale.set(4, 4, 1); S.root.add(glow);                       // (not turning with the beams)
}
S.on("step", function () {
  if (!group) build();
  var t = performance.now() / 1000, a = t * TURN;
  group.rotation.z = a;                                             // the beams turn about the lighthouse's axis, all together
  // the glow: a steady lamp, flaring as a beam's axis sweeps past the viewer
  var cam = S.root.worldToLocal(S.camera.position.clone()).sub(LAMP), dist = cam.length();
  var toCam = Math.atan2(cam.y, cam.x), d1 = Math.cos(toCam - a), flare = Math.pow(Math.max(Math.abs(d1), 0), 40);
  var s = Math.max(4, dist * 0.012) * (1 + 3.5 * flare);
  glow.scale.set(s, s, 1); glow.material.opacity = 0.75 + 0.25 * flare;
  glow.position.copy(cam).setLength(1.2).add(LAMP);                 // just in front of the lantern's glass, towards the viewer
});
S.on("stop", function () { [group, glow].forEach(function (o) { if (o && o.parent) o.parent.remove(o); }); });
