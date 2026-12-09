// A few trees about the island, alone or in twos and threes on level grass ("Tree Animate", credited in the
// readme), swaying in the wind: each sways from its trunk up (more the higher), its leaves fluttering, with its own
// timing. Places: x, y, ground z, yaw (degrees), height (m), which of the three trees.
var THREE = S.THREE;
var TREES = [[167.58,105.02,-39.502,152.4,6.95,1],[-108.75,-216.73,-71.383,357.4,7.34,0],[-112.26,-227.29,-71.85,79.8,7.24,1],[-116.26,-213.84,-71.056,236.2,8.26,2],[-162.19,76.08,-31.972,67.4,9.4,0],[40.5,133.09,-23.775,99.4,6.56,0],[46.79,129.69,-23.749,256.2,8.82,2],[39.59,143.96,-24.012,227.9,6.55,1],[183.46,-31.95,-50.732,212.9,7.77,2],[189.4,-37.36,-51.176,203.3,9.15,2],[1.5,52.5,-16.092,40.0,8.6,1],[21.5,48.5,-15.892,190.0,7.4,0],[10.5,56.5,-16.093,300.0,9.3,2]];
var made = false, placed = [], U = { uTime: { value: 0 }, uWind: { value: new THREE.Vector2(6, 0) } };
function sway(mat, phase, leaf, yaw) {
  mat.onBeforeCompile = function (sh) {
    sh.uniforms.uTime = U.uTime; sh.uniforms.uPhase = { value: phase }; sh.uniforms.uWind = U.uWind; sh.uniforms.uYaw = { value: yaw };
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nuniform float uTime, uPhase, uYaw; uniform vec2 uWind;")
      .replace("#include <begin_vertex>", [
        "#include <begin_vertex>",
        "{ float h = clamp(transformed.z, 0.0, 1.2);",                   // (the tree's own height: 1 at its top)
        // the wind, in the tree's own frame: it leans with the mean wind and sways more, and faster, as it blows harder
        "  float c = cos(-uYaw), sn = sin(-uYaw); vec2 wl = vec2(c * uWind.x - sn * uWind.y, sn * uWind.x + c * uWind.y);",
        "  float W = length(wl); vec2 wd = W > 0.01 ? wl / W : vec2(1.0, 0.0); float k = clamp(W / 14.0, 0.0, 1.2);",
        "  float s = sin(uTime * (0.7 + 0.5 * k) + uPhase) + 0.45 * sin(uTime * (1.8 + 1.2 * k) + uPhase * 1.7);",
        "  vec2 d = wd * (0.010 + 0.022 * k) * (0.6 + 0.4 * s) * h * h + vec2(-wd.y, wd.x) * 0.004 * s * h * h;",
        (leaf ? "  d += (0.002 + 0.006 * k) * vec2(sin(uTime * 6.5 + dot(transformed, vec3(31.0, 17.0, 23.0))), cos(uTime * 5.7 + dot(transformed, vec3(13.0, 29.0, 19.0)))) * h;" : ""),
        "  transformed.xy += d; }"].join("\n"));
  };
  mat.customProgramCacheKey = function () { return "sway2" + (leaf ? 1 : 0); };
}
S.on("step", function () {
  U.uTime.value = performance.now() / 1000;
  var wv = S.scene.userData.wind; if (wv) U.uWind.value.set(wv.x, wv.y);   // (nature.js: the wind, smoothed)
  if (made) return;
  var src = null;
  S.root.traverse(function (o) { if (!src && o.name === "trees_src") src = o; });
  if (!src) return;
  var meshes = []; src.traverse(function (o) { if (o.isMesh) meshes.push(o); });
  if (meshes.length < 9) return;
  made = true; src.visible = false;
  S.root.updateMatrixWorld(true);
  var inv = new THREE.Matrix4().copy(S.root.matrixWorld).invert();
  // each tree's parts, in the scene frame, its trunk's foot at the origin, its height 1
  var trees = [[], [], []];
  meshes.forEach(function (m) {
    var nm = m.name || (m.geometry && m.geometry.name) || ""; var k = /t([012])_/.exec(nm + " " + (m.parent ? m.parent.name : ""));
    if (!k) return;
    var g = m.geometry.clone(); g.applyMatrix4(new THREE.Matrix4().multiplyMatrices(inv, m.matrixWorld));
    trees[+k[1]].push({ g: g, mat: m.material, leaf: /leaf|branch/.test(nm + " " + (m.parent ? m.parent.name : "")) });
  });
  trees.forEach(function (parts) {
    if (!parts.length) return;
    var bark = parts.filter(function (p) { return !p.leaf; })[0] || parts[0];
    var P = bark.g.attributes.position, minz = 1e9, sx = 0, sy = 0, n = 0, top = -1e9;
    for (var i = 0; i < P.count; i++) minz = Math.min(minz, P.getZ(i));
    for (i = 0; i < P.count; i++) if (P.getZ(i) < minz + 0.02 * 100) { sx += P.getX(i); sy += P.getY(i); n++; }
    parts.forEach(function (p) { p.g.computeBoundingBox(); top = Math.max(top, p.g.boundingBox.max.z); });
    var bx = sx / n, by = sy / n, k = 1 / (top - minz);
    parts.forEach(function (p) { p.g.translate(-bx, -by, -minz); p.g.scale(k, k, k); p.g.computeBoundingSphere(); });
  });
  TREES.forEach(function (t, i) {
    var parts = trees[t[5]]; if (!parts.length) return;
    var holder = new THREE.Group();
    holder.position.set(t[0], t[1], t[2] - 0.25);                 // (its roots a little into the ground)
    holder.rotation.z = t[3] * Math.PI / 180; holder.scale.setScalar(t[4]);
    parts.forEach(function (p) {
      var mat = p.mat.clone(); mat.envMapIntensity = 0.45; if (p.leaf) { mat.alphaTest = 0.3; }
      sway(mat, i * 1.7, p.leaf, t[3] * Math.PI / 180);
      var m = new THREE.Mesh(p.g, mat); m.castShadow = true; m.receiveShadow = true;
      holder.add(m);
    });
    S.root.add(holder); placed.push(holder);
  });
});
S.on("stop", function () { placed.forEach(function (h) { if (h.parent) h.parent.remove(h); }); });
