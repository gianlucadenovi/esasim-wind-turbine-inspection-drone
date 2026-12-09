// The main view: the drone at work, nothing on top of it but five camera buttons at the top left.
//   Follow    behind the drone, turning with it, a little lag
//   Behind    over the drone's shoulder, along the camera's line of sight, the surface it photographs ahead
//   Side      beside the drone, square to what it photographs: the drone, the standoff and the surface in one shot
//   Director  cuts by itself between these and a few wider shots (from the field, a crane over the turbine, a slow
//             orbit), the way a broadcast would
//   Free      the mouse: drag to turn round, right-drag to move, wheel to come closer
var THREE = S.THREE;
S.take({ camera: true });
var OPT = S.scene.userData.cameraModes || {};                     // (the Structure view uses these modes too: its own start, its tools kept)
if (S.tools && !OPT.keepTools) S.tools.style.display = "none";   // no 3D mouse, Picture, Record here: a clean picture

var MODES = [["follow", "Follow"], ["behind", "Behind"], ["side", "Side"], ["director", "Director"], ["free", "Free"]];
var mode = OPT.start || "follow", shot = mode === "director" ? "follow" : mode, shotT = 0, cut = true, orbitA = 0;
var bar = document.createElement("div");
bar.style.cssText = "position:absolute;left:12px;top:12px;display:flex;gap:6px;z-index:6;pointer-events:auto";
MODES.forEach(function (m) {
  var b = document.createElement("button");
  b.textContent = m[1]; b.dataset.mode = m[0];
  b.style.cssText = "all:unset;cursor:pointer;padding:4px 11px;border:1px solid #2a303b;border-radius:7px;background:rgba(10,14,22,.72);color:#e8ecf2;font:12px " + (S.font || "system-ui");
  b.onclick = function () { setMode(m[0]); };
  bar.appendChild(b);
});
if (getComputedStyle(S.el).position === "static") S.el.style.position = "relative";
S.el.appendChild(bar);
paint();
function paint() { Array.prototype.forEach.call(bar.children, function (b) { b.style.background = b.dataset.mode === mode ? "rgba(92,141,255,.45)" : "rgba(10,14,22,.72)"; }); }
function setMode(m) {
  mode = m; cut = true; shotT = 0;
  S.controls.enabled = m === "free";
  if (m === "free") { var d = dronePos(); if (d) S.controls.target.copy(d); S.controls.update(); }
  shot = m === "director" ? "follow" : m;
  paint();
}

// the run's numbers, in the scene's frame (z up) turned into the view's
function W(p) { return S.root.localToWorld(new THREE.Vector3(p[0], p[1], p[2])); }
function dronePos() { var p = S.value("drone.pos"); return p && p.length === 3 ? W(p) : null; }
function droneYaw() { var q = S.value("drone.quat"); if (!q || q.length !== 4) return 0; return Math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])); }
function camFwd() {             // where the camera points (its x axis), level part kept for the framing shots
  var q = S.value("cam.quat"); if (!q || q.length !== 4) return null;
  var f = new THREE.Vector3(1, 0, 0).applyQuaternion(new THREE.Quaternion(q[0], q[1], q[2], q[3]));
  return f;
}
function lookTarget() {         // the surface the camera photographs, or ahead of the drone on transfers
  var p = S.value("cam.pos"), d = +(S.value("cam.dist") || 0), f = camFwd();
  if (p && f && d > 0.5) return W([p[0] + f.x * d, p[1] + f.y * d, p[2] + f.z * d]);
  var dp = S.value("drone.pos"), y = droneYaw();
  return dp ? W([dp[0] + 12 * Math.cos(y), dp[1] + 12 * Math.sin(y), dp[2]]) : null;
}

var want = new THREE.Vector3(), aim = new THREE.Vector3(), aimNow = new THREE.Vector3(), fovNow = 50;
function frame(kind, dt) {
  var dp = S.value("drone.pos"); if (!dp) return null;
  var D = W(dp), T = lookTarget() || D, y = droneYaw(), fov = 50;
  var f = camFwd(), fx = f ? f.x : Math.cos(y), fy = f ? f.y : Math.sin(y), n = Math.hypot(fx, fy) || 1; fx /= n; fy /= n;
  if (kind === "follow") {
    want.copy(W([dp[0] - 7 * Math.cos(y), dp[1] - 7 * Math.sin(y), dp[2] + 2.5])); aim.copy(D); fov = 55;
  } else if (kind === "behind") {
    want.copy(W([dp[0] - 3.2 * fx, dp[1] - 3.2 * fy, dp[2] + 1.1])); aim.copy(T); fov = 60;
  } else if (kind === "side") {
    var d = D.distanceTo(T), s = Math.max(9, d * 1.3);
    want.copy(W([dp[0] - fy * s + fx * d * 0.35, dp[1] + fx * s + fy * d * 0.35, dp[2] + 1.5])); aim.copy(D).lerp(T, 0.5); fov = 48;
  } else if (kind === "field") {                 // from the field, a long lens on the drone
    want.copy(W([-150, -120, Math.max(5, dp[2] * 0.3)])); aim.copy(D);
    fov = Math.max(2, Math.min(30, 2 * Math.atan(28 / 2 / want.distanceTo(D)) * 180 / Math.PI));
  } else if (kind === "crane") {                 // high over the turbine, looking down at the work
    want.copy(W([dp[0] * 0.5 - 30, dp[1] * 0.5 - 30, Math.max(dp[2] + 35, 110)])); aim.copy(D); fov = 45;
  } else if (kind === "orbit") {                 // turning slowly round the drone
    orbitA += dt * 0.18;
    want.copy(W([dp[0] + 14 * Math.cos(orbitA), dp[1] + 14 * Math.sin(orbitA), dp[2] + 3])); aim.copy(D).lerp(T, 0.3); fov = 50;
  }
  return fov;
}

// the director: a shot for some seconds, then another; the close ones while it photographs, wider ones on transfers
var CLOSE = ["behind", "side", "follow", "orbit"], WIDE = ["field", "crane", "follow", "orbit"], last = "";
function nextShot() {
  var working = +(S.value("cam.dist") || 0) > 0.5, list = working ? CLOSE : WIDE, k;
  do { k = list[Math.floor(Math.random() * list.length)]; } while (k === last && list.length > 1);
  last = k; return k;
}

S.on("step", function (dt) {
  dt = Math.min(0.1, dt || 0.016);
  S.controls.enabled = mode === "free";
  if (mode === "free") { S.controls.update(); return; }
  if (mode === "director") {
    shotT += dt;
    var len = shot === "field" || shot === "crane" ? 6 : 8;
    if (shotT > len) { shot = nextShot(); shotT = 0; cut = true; }
  }
  var fov = frame(shot, dt); if (fov == null) return;
  var cam = S.camera, k = cut ? 1 : 1 - Math.exp(-dt / (shot === "follow" ? 0.35 : 0.5));
  cam.position.lerp(want, k);
  aimNow.lerp(aim, cut ? 1 : 1 - Math.exp(-dt / 0.2));
  fovNow += (fov - fovNow) * (cut ? 1 : 1 - Math.exp(-dt / 0.4));
  cam.up.set(0, 1, 0); cam.lookAt(aimNow);
  if (Math.abs(cam.fov - fovNow) > 0.01) { cam.fov = fovNow; cam.updateProjectionMatrix(); }
  cut = false;
});
S.on("stop", function () { if (bar.parentNode) bar.parentNode.removeChild(bar); S.controls.enabled = true; });
setMode("follow");
