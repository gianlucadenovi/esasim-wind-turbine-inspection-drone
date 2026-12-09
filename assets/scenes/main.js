// The main view: the drone at work. Five camera buttons at the top left; at the top right the view's tools (3D mouse,
// Picture, Record, Sound, settings) and Structure (the inspection drawn over the scene: the cells seen, the camera's
// field of view, the drone's path and the forces on it: structure.js and forces.js) (sounds: sea, gulls, wind,
// rotors). Bottom left, the battery; when the drone has landed, what the inspection found.
//   Follow    behind the drone, turning with it, a little lag
//   Behind    over the drone's shoulder, along the camera's line of sight, the surface it photographs ahead
//   Side      beside the drone, square to what it photographs: the drone, the standoff and the surface in one shot
//   Director  (the start) cuts by itself between these and a few wider shots (from the field, a crane over the turbine,
//             a slow orbit), the way a broadcast would; on the ground, at take-off and landing, a low shot close by
//   Free      the mouse: drag to turn round, right-drag to move, wheel to come closer
var THREE = S.THREE;
S.take({ camera: true });
var OPT = S.scene.userData.cameraModes || {};

var MODES = [["follow", "Follow"], ["behind", "Behind"], ["side", "Side"], ["director", "Director"], ["free", "Free"]];
var mode = OPT.start || "director", shot = mode === "director" ? "close" : mode, shotT = 0, cut = true, orbitA = 0;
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
  shot = m === "director" ? (nearGround() ? "close" : "follow") : m;
  paint();
}

// the drone on the ground, taking off or landing: where it stands, and whether it is near it now
var LAUNCH = null;   // (set from the flight; until then the parking spot)
function phase() { return String(S.value("drone.pass") || ""); }
function nearGround() {
  var dp = S.value("drone.pos"); if (!dp || dp.length !== 3) { LAUNCH = LAUNCH || PARK.slice(); return true; }
  if (!LAUNCH || +S.value("drone.rpm_mean") === 0) LAUNCH = dp.slice();
  return /ground|Motors|Taking off|Landing|Landed/.test(phase()) && dp[2] - LAUNCH[2] < 16;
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
var PARK = [4.6, 2.9, 0.18];                 // where the drone stands before the flight (part_mission LAUNCH_XY)
function frame(kind, dt) {
  var dp = S.value("drone.pos") || PARK;
  var D = W(dp), T = lookTarget() || D, y = droneYaw(), fov = 50;
  var f = camFwd(), fx = f ? f.x : Math.cos(y), fy = f ? f.y : Math.sin(y), n = Math.hypot(fx, fy) || 1; fx /= n; fy /= n;
  if (kind === "follow") {
    want.copy(W([dp[0] - 4.2 * Math.cos(y), dp[1] - 4.2 * Math.sin(y), dp[2] + 1.4])); aim.copy(D); fov = 50;
  } else if (kind === "behind") {
    want.copy(W([dp[0] - 2.6 * fx, dp[1] - 2.6 * fy, dp[2] + 0.8])); aim.copy(D).lerp(T, 0.6); fov = 60;
  } else if (kind === "side") {
    var d = D.distanceTo(T), s = Math.max(4.5, d * 0.75);
    want.copy(W([dp[0] - fy * s + fx * d * 0.25, dp[1] + fx * s + fy * d * 0.25, dp[2] + 1.0])); aim.copy(D).lerp(T, 0.35); fov = 50;
  } else if (kind === "close") {                 // low on the ground a few metres off, tilting up as it climbs
    var L = LAUNCH || dp, a0 = Math.atan2(-L[1], -L[0]) + 2.1, gh = S.scene.userData.groundHeight;
    var cx = L[0] + 5.2 * Math.cos(a0), cy = L[1] + 5.2 * Math.sin(a0), gzz = gh ? gh(cx, cy) : NaN;
    want.copy(W([cx, cy, Math.max(L[2] + 0.9, isFinite(gzz) && gzz > -1e8 ? gzz + 1.2 + 1.3 : -1e9)]));   // (its ground meshes lie 1.2 m under the drawn ground)
    aim.copy(W([dp[0], dp[1], dp[2] + 0.15]));
    fov = Math.max(18, Math.min(55, 2 * Math.atan(2.2 / Math.max(0.1, want.distanceTo(aim))) * 180 / Math.PI));
  } else if (kind === "field") {                 // from the field, a long lens on the drone
    want.copy(W([-150, -120, Math.max(5, dp[2] * 0.3)])); aim.copy(D);
    fov = Math.max(1.5, Math.min(30, 2 * Math.atan(9 / 2 / want.distanceTo(D)) * 180 / Math.PI));   // a long lens: 9 m of the scene across
  } else if (kind === "crane") {                 // above and behind the drone, looking down at it and the work
    want.copy(W([dp[0] - 9 * Math.cos(y + 0.8), dp[1] - 9 * Math.sin(y + 0.8), dp[2] + 7])); aim.copy(D); fov = 50;
  } else if (kind === "orbit") {                 // turning slowly round the drone
    orbitA += dt * 0.18;
    want.copy(W([dp[0] + 6 * Math.cos(orbitA), dp[1] + 6 * Math.sin(orbitA), dp[2] + 1.5])); aim.copy(D).lerp(T, 0.2); fov = 50;
  }
  return fov;
}

// Before the flight's first data: a slow turn round the foot of the turbine, where the drone will stand, from about
// 30 m away and 9 m over the ground
var idleA = -2.2;
function idle(dt) {
  idleA += dt * 0.05;
  var gh = S.scene.userData.groundHeight, cx = 30 * Math.cos(idleA), cy = 30 * Math.sin(idleA), g = gh ? gh(cx, cy) : NaN;
  var gz = isFinite(g) && g > -1e8 ? g + 1.2 : 2;
  want.copy(W([cx, cy, Math.max(gz, 0) + 9])); aim.copy(W([0, 0, 7]));
  return 50;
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
  if (mode === "free") { S.scene.userData.lookDist = 0; fly(); S.controls.update(); return; }
  if (mode === "director") {
    shotT += dt;
    var low = nearGround();
    if (low && shot !== "close") { shot = "close"; shotT = 0; cut = true; }
    else if (!low && shot === "close") { shot = "orbit"; shotT = 0; cut = true; }
    else if (!low) {
      var len = shot === "field" || shot === "crane" ? 6 : 8;
      if (shotT > len) { shot = nextShot(); shotT = 0; cut = true; }
    }
  } else nearGround();
  var fov = frame(shot, dt);
  if (fov == null) fov = idle(dt);                 // no flight yet (the run starting, the models loading)
  if (fov == null) return;
  var cam = S.camera, k = cut ? 1 : 1 - Math.exp(-dt / (shot === "follow" ? 0.35 : 0.5));
  cam.position.lerp(want, k);
  aimNow.lerp(aim, cut ? 1 : 1 - Math.exp(-dt / 0.2));
  fovNow += (fov - fovNow) * (cut ? 1 : 1 - Math.exp(-dt / 0.4));
  cam.up.set(0, 1, 0); cam.lookAt(aimNow);
  S.scene.userData.lookDist = cam.position.distanceTo(aimNow);       // (look.js keeps the ground out from between the camera and this)
  if (Math.abs(cam.fov - fovNow) > 0.01) { cam.fov = fovNow; cam.updateProjectionMatrix(); }
  cut = false;
});
// Free: fly anywhere. Drag to look round, right-drag (or two fingers) to slide, wheel to come closer or go away;
// W A S D or the arrow keys to fly forward, left, back, right, E / Q (or Page Up / Down) up and down, Shift to go
// five times faster. (Click the view first, so it hears the keys.)
var KEYS = {}, lastFly = performance.now();
function onKey(e) { KEYS[e.code] = e.type === "keydown"; if (/^(Arrow|Page)/.test(e.code) && mode === "free") e.preventDefault(); }
window.addEventListener("keydown", onKey); window.addEventListener("keyup", onKey);
window.addEventListener("blur", function () { KEYS = {}; });
function fly() {
  var now = performance.now(), dt = Math.min(0.1, (now - lastFly) / 1000); lastFly = now;
  var c = S.controls; c.enablePan = true; c.screenSpacePanning = true; c.panSpeed = 1.4; c.zoomSpeed = 1.6; c.rotateSpeed = 0.8;
  c.maxDistance = 4000; c.minDistance = 0.5; c.maxPolarAngle = Math.PI * 0.97;
  var f = 0, r = 0, u = 0;
  if (KEYS.KeyW || KEYS.ArrowUp) f += 1; if (KEYS.KeyS || KEYS.ArrowDown) f -= 1;
  if (KEYS.KeyD || KEYS.ArrowRight) r += 1; if (KEYS.KeyA || KEYS.ArrowLeft) r -= 1;
  if (KEYS.KeyE || KEYS.PageUp) u += 1; if (KEYS.KeyQ || KEYS.PageDown) u -= 1;
  if (!f && !r && !u) return;
  var cam = S.camera, sp = (KEYS.ShiftLeft || KEYS.ShiftRight ? 60 : 12) * dt;
  var fw = cam.getWorldDirection(new THREE.Vector3()), upW = S.root.localToWorld(new THREE.Vector3(0, 0, 1)).sub(S.root.localToWorld(new THREE.Vector3())).normalize();
  var fh = fw.clone().addScaledVector(upW, -fw.dot(upW)); if (fh.lengthSq() < 1e-6) fh.copy(fw); fh.normalize();
  var rt = new THREE.Vector3().crossVectors(fh, upW).normalize();
  var mv = fh.multiplyScalar(f * sp).addScaledVector(rt, r * sp).addScaledVector(upW, u * sp);
  cam.position.add(mv); c.target.add(mv);
}
// Structure and Sound, beside the view's own tools
var BTN = "all:unset;cursor:pointer;padding:4px 11px;border:1px solid #2a303b;border-radius:7px;background:rgba(10,14,22,.72);color:#e8ecf2;font:12px " + (S.font || "system-ui");
function toolButton(label, title, onclick) {
  var b = document.createElement("button"); b.textContent = label; b.title = title; b.style.cssText = BTN; b.onclick = onclick;
  if (S.tools) S.tools.insertBefore(b, S.tools.firstChild); else bar.appendChild(b);
  return b;
}
function lit(b, on) { b.style.background = on ? "rgba(92,141,255,.45)" : "rgba(10,14,22,.72)"; }
window.S3D_SOUND = 1;                                   // (the sounds' volumes read it: main.scene.json; the view's own Sound button mutes them all)
var strBtn = toolButton("Structure", "The inspection over the scene: the cells the camera has seen (green, red where it found an issue), its field of view, the drone's path and the forces on it", function () {
  S.scene.userData.structureMode = !S.scene.userData.structureMode; lit(strBtn, S.scene.userData.structureMode);
});

// A recording keeps the scene's sound: the view records only the sound it is playing, and plays none until its Sound
// button is pressed (browsers allow sound only after a click). So pressing Record with the sound off turns it on first
// (in the same click: the recording then has the sea, the gulls, the wind and the rotors)
(function () {
  var T = S.tools; if (!T) return;
  T.addEventListener("click", function (e) {
    var rec = T.querySelector(".recb"), snd = T.querySelector(".snd"), chk = S.el.querySelector(".c-snd");
    if (!rec || !snd || !(e.target === rec || rec.contains(e.target))) return;
    if (!/Record/.test(rec.textContent)) return;                  // (stopping a recording: leave the sound as it is)
    if (chk && !chk.checked) return;                               // "Record the sound" switched off in the settings
    if (/off/i.test(snd.textContent)) snd.click();
  }, true);
})();

// the battery: small at the bottom left all along, large in the middle once the drone has landed
function battSvg(pct, w) {
  var col = pct > 50 ? "#4cd964" : pct > 30 ? "#ffcc00" : "#ff453a", f = Math.max(0, Math.min(100, pct)) / 100;
  return '<svg width="' + w + '" height="' + (w * 0.5) + '" viewBox="0 0 52 26"><rect x="1" y="1" width="45" height="24" rx="4" fill="none" stroke="#e8ecf2" stroke-width="2"/>' +
    '<rect x="47" y="8" width="4" height="10" rx="1.5" fill="#e8ecf2"/><rect x="4" y="4" width="' + (39 * f).toFixed(1) + '" height="18" rx="2" fill="' + col + '"/></svg>';
}
var batt = document.createElement("div");
batt.style.cssText = "position:absolute;left:12px;bottom:var(--s3d-bottom,12px);display:flex;align-items:center;gap:7px;padding:4px 10px;border-radius:7px;background:rgba(10,14,22,.62);color:#e8ecf2;font:12px " + (S.font || "system-ui") + ";pointer-events:none;z-index:5";
S.el.appendChild(batt);
var card = document.createElement("div");
card.style.cssText = "position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);display:none;flex-direction:column;align-items:center;gap:10px;padding:18px 26px;border-radius:14px;background:rgba(10,14,22,.72);border:1px solid #2a303b;color:#e8ecf2;font:14px " + (S.font || "system-ui") + ";pointer-events:none;z-index:6;text-align:center";
S.el.appendChild(card);
var battShown = "";
S.on("step", function () {
  var bv = S.value("drone.battery"), b = +bv; if (bv == null || !isFinite(b)) { batt.style.display = "none"; return; }
  batt.style.display = "flex";
  var landed = !!S.value("drone.landed"), crashed = !!S.value("drone.crashed"), key = Math.round(b) + "|" + landed + "|" + crashed + "|" + S.value("mission.found");
  if (key === battShown) return; battShown = key;
  batt.innerHTML = battSvg(b, 30) + "<span>" + Math.round(b) + " %</span>";
  if (crashed) {
    var nf2 = +S.value("mission.found");
    card.innerHTML = '<div style="font-size:22px;font-weight:600;color:#ff6b5e">Mission failed</div><div style="font-size:15px">The drone hit the turbine and fell</div><div style="opacity:.75;font-size:12px">Found ' + (isFinite(nf2) ? nf2 : 0) + " item" + (nf2 === 1 ? "" : "s") + " before the collision</div>";
    card.style.display = "flex";
  } else if (landed) {
    var nf = +S.value("mission.found"), nfa = +S.value("mission.false_alarms");
    card.innerHTML = '<div style="font-size:22px;font-weight:600">Inspection ended</div><div style="font-size:16px">Found ' + (isFinite(nf) ? nf : 0) + " item" + (nf === 1 ? "" : "s") +
      (nfa > 0 ? " · " + nfa + " unconfirmed" : "") + '</div><div style="opacity:.7;font-size:12px">' + (phase().replace(/^Landed: /, "") || "") + "</div>";
    card.style.display = "flex";
  } else card.style.display = "none";
});

S.on("stop", function () { [strBtn, batt, card].forEach(function (e) { if (e.parentNode) e.parentNode.removeChild(e); });
  window.removeEventListener("keydown", onKey); window.removeEventListener("keyup", onKey); if (bar.parentNode) bar.parentNode.removeChild(bar); S.controls.enabled = true; });
setMode(mode);
