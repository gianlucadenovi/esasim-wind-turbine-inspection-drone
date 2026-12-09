// The Camera view: what the drone's camera (the Zenmuse XT2 on its gimbal) sees, drawn here in the browser with the
// same island, sky, turbines and grass as the other views, so it moves as smoothly as they do (60 frames a second).
// The camera follows the flight's "cam" channel: where the camera is, where it points (columns forward, left, up in
// the scene frame) and its field of view at the zoom it holds; the engine smooths those between the samples.
// The pictures the inspection keeps (and finds defects in) are the sensor's own, rendered on the worker: they are in
// Findings and the Report.
var THREE = S.THREE;
S.take({ camera: true });
if (S.tools) S.tools.style.display = "none";
if (S.controls) S.controls.enabled = false;
var ASPECT_SENSOR = 640 / 512;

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

var drone = null, q = new THREE.Quaternion(), M = new THREE.Matrix4(), f = new THREE.Vector3(), up = new THREE.Vector3();
function num(v, d) { return (typeof v === "number" && isFinite(v)) ? v : d; }
S.on("step", function () {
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
  tl.innerHTML = "<b>XT2</b> · " + z.toFixed(1) + "× · " + hf.toFixed(1) + "°";
  tr.innerHTML = d > 0.5 ? (d.toFixed(1) + " m to the surface<br>" + g.toFixed(1) + " mm a pixel") : "In transit";
});
S.on("stop", function () { if (hud.parentNode) hud.parentNode.removeChild(hud); if (drone) drone.visible = true; });
