// The Camera view: what the drone's camera (the Zenmuse XT2 on its gimbal) sees, drawn here in the browser with the
// same island, sky, turbines and grass as the other views, so it moves as smoothly as they do (60 frames a second).
// The camera follows the flight's "cam" channel: where the camera is, where it points (columns forward, left, up in
// the scene frame) and its field of view at the zoom it holds; the engine smooths those between the samples.
// The pictures the inspection keeps (and finds defects in) are the sensor's own, rendered on the worker: they are in
// Findings and the Report.
var THREE = S.THREE;
S.take({ camera: true });
S.scene.userData.noSolidCheck = true;     // look.js must not move this camera off the turbine: it photographs it from 8 m
if (S.tools) S.tools.style.display = "none";
if (S.controls) S.controls.enabled = false;
var ASPECT_SENSOR = 640 / 512;
var LAT0 = 55.09680, LON0 = -1.62370;   // the site's survey point (the tower's foot), WGS84; local x east, y north

// the HUD: the lens, the distance, the resolution on the surface, a reticle
if (getComputedStyle(S.el).position === "static") S.el.style.position = "relative";
var hud = document.createElement("div");
hud.style.cssText = "position:absolute;inset:0;pointer-events:none;z-index:6;font:12px " + (S.font || "system-ui") + ";color:#eef2f6;text-shadow:0 1px 2px #000";
hud.innerHTML = '<div data-k="tl" style="position:absolute;left:12px;top:10px"></div>' +
  '<div data-k="tr" style="position:absolute;right:12px;top:10px;text-align:right"></div>' +
  '<div style="position:absolute;left:50%;top:50%;width:34px;height:34px;margin:-17px 0 0 -17px;border:1px solid rgba(255,255,255,.55);border-radius:50%"></div>' +
  '<div style="position:absolute;left:50%;top:50%;width:4px;height:4px;margin:-2px 0 0 -2px;background:rgba(255,255,255,.8);border-radius:50%"></div>' +
  '<div data-k="frame" style="position:absolute;border:1px solid rgba(255,255,255,.35)"></div>';
S.el.appendChild(hud);
var tl = hud.querySelector('[data-k="tl"]'), tr = hud.querySelector('[data-k="tr"]'), frame = hud.querySelector('[data-k="frame"]');

// The look of an onboard camera, as the last step of the picture: a little colour fringing towards the edges (the
// lens's chromatic aberration), sensor noise, the corners darker (vignetting), and small disturbances as it runs:
// a slow sub-pixel drift of the frame, the exposure breathing, now and then a few rows of the picture slipping sideways
// (interference on the video link).
var LENS = {
  enabled: true, needsSwap: true, clear: false, renderToScreen: false,
  uni: { tDiffuse: { value: null }, uRes: { value: new THREE.Vector2(1, 1) }, uTime: { value: 0 }, uShake: { value: new THREE.Vector2() },
         uGain: { value: 1 }, uGlitch: { value: 0 }, uGlitchY: { value: 0.5 }, uGlitchH: { value: 0.02 } },
  setSize: function (w, h) { this.uni.uRes.value.set(w, h); },
  dispose: function () { this.quad.geometry.dispose(); this.mat.dispose(); }
};
LENS.mat = new THREE.ShaderMaterial({
  uniforms: LENS.uni, depthTest: false, depthWrite: false,
  vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
  fragmentShader: [
    "uniform sampler2D tDiffuse; uniform vec2 uRes, uShake; uniform float uTime, uGain, uGlitch, uGlitchY, uGlitchH; varying vec2 vUv;",
    "float h(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }",
    "void main() {",
    "  vec2 uv = vUv + uShake / uRes;",
    "  float band = step(abs(uv.y - uGlitchY), uGlitchH) * uGlitch;",                          // a band of rows slipping
    "  uv.x += band * (h(vec2(floor(uv.y * uRes.y / 3.0), floor(uTime * 30.0))) - 0.5) * 0.02;",
    "  vec2 c = uv - 0.5; float r2 = dot(c, c);",
    "  uv = 0.5 + c * (1.0 + 0.035 * r2);",                                                      // a touch of barrel distortion
    "  vec2 ca = c * (0.0035 + 0.006 * r2);",                                                     // the colour fringes grow outwards
    "  vec3 col = vec3(texture2D(tDiffuse, uv + ca).r, texture2D(tDiffuse, uv).g, texture2D(tDiffuse, uv - ca).b);",
    "  float n = h(vUv * uRes + fract(uTime * 7.31) * 100.0) - 0.5;",
    "  col += n * 0.045 * (0.6 + 0.4 * (1.0 - dot(col, vec3(0.333))));",                          // sensor noise, more in the shadows
    "  col *= mix(1.0, smoothstep(0.85, 0.18, sqrt(r2) * 1.18), 0.55);",                          // vignetting
    "  col *= uGain * (1.0 - band * 0.15);",
    "  col = mix(vec3(dot(col, vec3(0.299, 0.587, 0.114))), col, 0.72);",                       // a thermal-camera-grade sensor: muted colours
    "  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);",
    "}"].join("\n")
});
LENS.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), LENS.mat); LENS.quad.frustumCulled = false;
LENS.scene = new THREE.Scene(); LENS.scene.add(LENS.quad); LENS.ocam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
LENS.render = function (renderer, writeBuffer, readBuffer) {
  this.uni.tDiffuse.value = readBuffer.texture;
  renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
  renderer.render(this.scene, this.ocam);
};
(S.scene.userData.postPasses = S.scene.userData.postPasses || []).push(LENS);
var glitchUntil = 0, nextGlitch = 4 + Math.random() * 8, shakeT = 0;
function lensStep(dt) {
  var t = performance.now() / 1000, U = LENS.uni;
  U.uTime.value = t;
  // the shake: the gimbal's small residual vibration (a fraction of a pixel to about a pixel)
  shakeT += dt;
  U.uShake.value.set(0.25 * Math.sin(t * 1.3) + 0.15 * Math.sin(t * 2.9 + 1.7), 0.25 * Math.sin(t * 1.1 + 0.6) + 0.15 * Math.sin(t * 3.3));
  U.uGain.value = 1.0 + 0.025 * Math.sin(t * 0.9) + 0.012 * Math.sin(t * 2.7 + 1.1);     // the auto-exposure breathing
  nextGlitch -= dt;
  if (nextGlitch <= 0) { glitchUntil = t + 0.06 + Math.random() * 0.12; nextGlitch = 5 + Math.random() * 12; U.uGlitchY.value = Math.random(); U.uGlitchH.value = 0.005 + Math.random() * 0.03; }
  U.uGlitch.value = t < glitchUntil ? 1 : 0;
}

var drone = null, q = new THREE.Quaternion(), M = new THREE.Matrix4(), f = new THREE.Vector3(), up = new THREE.Vector3();
function num(v, d) { return (typeof v === "number" && isFinite(v)) ? v : d; }
S.on("step", function (dt) {
  lensStep(Math.min(0.1, dt || 0.016));
  var cam = S.camera;
  if (!drone) S.root.traverse(function (o) { if (!drone && o.name === "drone") drone = o; });
  if (drone) drone.visible = false;                         // the camera hangs under it: it would only show its legs
  var p = S.value("cam.pos"), qq = S.value("cam.quat");
  if (!p || p.length !== 3 || !qq || qq.length !== 4) { tl.textContent = "Waiting for the flight…"; tr.textContent = ""; return; }
  q.set(qq[0], qq[1], qq[2], qq[3]).normalize();
  M.makeRotationFromQuaternion(q);
  var e = M.elements;                                        // columns: forward, left, up (scene frame)
  f.set(e[0], e[1], e[2]); up.set(e[8], e[9], e[10]);
  var o = S.root.localToWorld(new THREE.Vector3(p[0], p[1], p[2]));
  var fw = S.root.localToWorld(new THREE.Vector3(p[0] + f.x, p[1] + f.y, p[2] + f.z)).sub(o);
  var uw = S.root.localToWorld(new THREE.Vector3(p[0] + up.x, p[1] + up.y, p[2] + up.z)).sub(o);
  cam.position.copy(o); cam.up.copy(uw.normalize()); cam.lookAt(o.clone().add(fw));
  // the lens: its horizontal field of view on the sensor's width, the frame of the sensor in the panel
  var hf = num(S.value("cam.fov"), 32.5), asp = cam.aspect || 1.5;
  var sensorW = Math.min(1, asp / ASPECT_SENSOR);           // how much of the panel's width the sensor's frame fills
  var hpan = 2 * Math.atan(Math.tan(hf * Math.PI / 360) / sensorW);
  var vf = 2 * Math.atan(Math.tan(hpan / 2) / asp) * 180 / Math.PI;
  if (Math.abs(cam.fov - vf) > 0.01) { cam.fov = vf; cam.near = 0.05; cam.updateProjectionMatrix(); }
  var fw_px = sensorW * 100, fh_px = Math.min(100, sensorW * 100 * asp / ASPECT_SENSOR);
  frame.style.left = (50 - fw_px / 2) + "%"; frame.style.width = fw_px + "%"; frame.style.top = (50 - fh_px / 2) + "%"; frame.style.height = fh_px + "%";
  var z = num(S.value("cam.zoom"), 1), d = num(S.value("cam.dist"), 0), g = num(S.value("cam.gsd_mm"), 0);
  S.scene.userData.lookDist = d > 0.5 ? d : 40;
  // where the drone is, as its RTK GNSS gives it: the site's local frame (metres east, north, up from the tower's foot)
  // turned into latitude and longitude about the site's survey point
  var lat = LAT0 + p[1] / 111320, lon = LON0 + p[0] / (111320 * Math.cos(LAT0 * Math.PI / 180));
  tl.innerHTML = "<b>XT2</b> · " + z.toFixed(1) + "× · " + hf.toFixed(1) + "°<br><span style='opacity:.85'>RTK fix · " + lat.toFixed(6) + "° N " + Math.abs(lon).toFixed(6) + "° W · " + (p[2] + 0.25).toFixed(1) + " m above the tower's foot</span>";
  tr.innerHTML = d > 0.5 ? (d.toFixed(1) + " m to the surface<br>" + g.toFixed(1) + " mm a pixel") : "In transit";
});
S.on("stop", function () { if (hud.parentNode) hud.parentNode.removeChild(hud); if (drone) drone.visible = true; });
