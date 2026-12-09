S.scene.userData.cameraModes = { start: "free", keepTools: true };   // the five camera modes (main.js, loaded after this), starting free
// The structure view: the turbine as the inspection judges it.
//  - over the turbine, the inspection's cells: green where the camera has seen the surface well enough and found
//    nothing, red where it found an issue, nothing where it has not looked yet ("coverage": each cell's state;
//    "shape": where the cells are on the marketplace turbine, measured on its mesh by the run);
//  - the camera's field of view as a pyramid from the gimbal to the surface it photographs.
// The "Inspection colours" switch turns the colours off and on.
var THREE = S.THREE;
var showColours = true, OVER = {}, SHAPE_SIG = "";
var TINT = [null, [0.30, 0.92, 0.40], [1.0, 0.22, 0.18]];
var overMat = new THREE.MeshStandardMaterial({ vertexColors: true, transparent: true, depthWrite: false, roughness: 0.7, metalness: 0,
  side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });

// each part's cells as a thin skin 5 cm over the turbine's surface: one quad per cell, its own colour
function cellGrid(part, sh) {
  var nu = sh.nu, nv = sh.nv, P;                     // P(iu, iv): the corner of the cells, in the turbine's frame
  if (part === "tower") {
    P = function (iu, iv) { var a = 2 * Math.PI * iu / nu, r = sh.r[iv]; return [r * Math.cos(a), r * Math.sin(a), sh.H * iv / nv]; };
  } else {
    var bin = atob(sh.pts), buf = new Int16Array(bin.length / 2);
    for (var i = 0; i < buf.length; i++) { var lo = bin.charCodeAt(2 * i), hi = bin.charCodeAt(2 * i + 1); var v = lo | (hi << 8); buf[i] = v > 32767 ? v - 65536 : v; }
    P = function (iu, iv) { var k = 3 * (iv * (nu + 1) + iu); return [sh.o[0] + buf[k] / 100, sh.o[1] + buf[k + 1] / 100, sh.o[2] + buf[k + 2] / 100]; };
  }
  var pos = new Float32Array(nu * nv * 18), k = 0;
  for (var iv = 0; iv < nv; iv++) for (var iu = 0; iu < nu; iu++) {
    var a = P(iu, iv), b = P(iu + 1, iv), c = P(iu + 1, iv + 1), d = P(iu, iv + 1);
    [a, b, c, a, c, d].forEach(function (q) { pos[k++] = q[0]; pos[k++] = q[1]; pos[k++] = q[2]; });
  }
  var g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nu * nv * 24), 4));
  g.computeVertexNormals();
  var m = new THREE.Mesh(g, overMat); m.frustumCulled = false; m.renderOrder = 2;
  S.root.add(m);
  return { mesh: m, nu: nu, nv: nv, sig: null };
}

function paintAll(cov, shape) {
  if (shape) {
    var sig = Object.keys(shape).filter(function (k) { return shape[k] && shape[k].nu; }).map(function (k) { return k + shape[k].nu + "x" + shape[k].nv; }).join();
    if (sig !== SHAPE_SIG) {
      Object.keys(OVER).forEach(function (k) { S.root.remove(OVER[k].mesh); OVER[k].mesh.geometry.dispose(); });
      OVER = {}; SHAPE_SIG = sig;
      Object.keys(shape).forEach(function (k) { if (shape[k] && shape[k].nu) OVER[k] = cellGrid(k, shape[k]); });
    }
  }
  if (!cov || !cov.parts) return;
  Object.keys(OVER).forEach(function (k) {
    var o = OVER[k], info = cov.parts[k]; if (!info || info.nu !== o.nu || info.nv !== o.nv) return;
    var sig = showColours ? info.cells : "";
    if (o.sig === sig) return;
    o.sig = sig;
    var col = o.mesh.geometry.attributes.color, cells = info.cells;
    for (var i = 0; i < o.nu * o.nv; i++) {
      var t = showColours ? TINT[+cells.charAt(i) || 0] : null;
      for (var j = 0; j < 6; j++) col.setXYZW(i * 6 + j, t ? t[0] : 1, t ? t[1] : 1, t ? t[2] : 1, t ? 0.72 : 0);
    }
    col.needsUpdate = true;
  });
}

// the camera's field of view
var fovGeo = new THREE.BufferGeometry();
fovGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(16 * 3), 3));
var fovLines = new THREE.LineSegments(fovGeo, new THREE.LineBasicMaterial({ color: 0x38e0ff, transparent: true, opacity: 0.85, depthTest: true }));
fovLines.frustumCulled = false; fovLines.visible = false;
S.root.add(fovLines);
function drawFov(pos, q, fovDeg, dist) {
  var Q = new THREE.Quaternion(q[0], q[1], q[2], q[3]);
  var f = new THREE.Vector3(1, 0, 0).applyQuaternion(Q), l = new THREE.Vector3(0, 1, 0).applyQuaternion(Q), u = new THREE.Vector3(0, 0, 1).applyQuaternion(Q);
  var th = Math.tan(fovDeg * Math.PI / 360), tw = th * 16 / 9, o = new THREE.Vector3(pos[0], pos[1], pos[2]);
  var corners = [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(function (s) {
    return o.clone().addScaledVector(f, dist).addScaledVector(l, s[0] * tw * dist).addScaledVector(u, s[1] * th * dist);
  });
  var a = fovGeo.attributes.position, k = 0;
  function seg(p, q2) { a.setXYZ(k++, p.x, p.y, p.z); a.setXYZ(k++, q2.x, q2.y, q2.z); }
  for (var i = 0; i < 4; i++) { seg(o, corners[i]); seg(corners[i], corners[(i + 1) % 4]); }
  a.needsUpdate = true; fovLines.visible = true;
}

S.on("control", function (name, value) {
  if (name === "coverage") { showColours = !!value; Object.keys(OVER).forEach(function (k) { OVER[k].sig = null; }); }
});

S.on("step", function () {
  paintAll(S.value("coverage"), S.value("shape"));
  var pos = S.value("cam.pos"), q = S.value("cam.quat");
  var dist = +(S.value("cam.dist") || 0);
  if (pos && q && pos.length === 3 && q.length === 4 && dist > 0.5) drawFov(pos, q, +(S.value("cam.fov") || 32), dist);
  else fovLines.visible = false;                       // on the way between passes the camera is not photographing
});

S.on("stop", function () {
  Object.keys(OVER).forEach(function (k) { S.root.remove(OVER[k].mesh); OVER[k].mesh.geometry.dispose(); });
  OVER = {}; SHAPE_SIG = "";
});
