// The island's ground in the views, tessellated in proportion to the distance from the camera.
// WebGL has no tessellation stage, so the mesh does it itself: a grid that moves with the camera, its vertices 10 cm
// apart under the camera and spaced ~3% of their distance farther out (so every triangle covers about the same part
// of the picture), raised in the vertex shader from
//  - the island's heights (textures/ground-height-1k.png: 0.64 m, two bytes a height, bicubic; and the same averaged
//    to 2.6 m where the vertices are farther apart than that, so the far ground does not shimmer as the camera moves);
//  - close to the camera, the ground's bumps (textures/ground-bumps.png, the same pattern as its normal map) at the
//    scale the vertices can carry: tufts and ruts at a few centimetres to ~30 cm.
// The near tile's baked mesh stays in the scene for the camera's collisions and the sun's occlusion, and is drawn
// 1.2 m lower where this ground does not reach (from far away); its photo colours this ground. The grass stands on the very same heights (nature.js
// reads them from S.scene.userData.ground).
var THREE = S.THREE;
var INFO = { x0: -330.0, ytop: 330.0, dx: 0.6448461162677088, n: 1024, lo: -100.0, hi: 60.0 };
// and the rest of the island (the far scan, filled down into the sea past its edge): 1024 x 768 at 1.64 m
var FARI = { x0: -600.0, ytop: 570.0, dx: 1680.0 / 1023.0, dy: 1260.0 / 767.0, w: 1024, h: 768 };
var FAST = S.quality === "fast";
// the vertices' spacing: 10 cm under the camera, growing by 4% of the distance, up to CAP (so a hilltop or a tower's
// foot far away keeps its shape), then CAP apart out to REACH
var S0 = 0.10, A = 0.04, REACH = 420, CAP = FAST ? 6.0 : (S.quality === "high" ? 3.0 : 4.0);
var K1 = Math.ceil(Math.log(CAP / S0) / A), D1 = S0 * (Math.exp(A * K1) - 1) / A;
var N = K1 + Math.ceil((REACH - D1) / CAP);
function ringDist(k) { return k <= K1 ? S0 * (Math.exp(A * k) - 1) / A : D1 + (k - K1) * CAP; }
function ringSpace(k) { return Math.min(CAP, S0 * Math.exp(A * k)); }

var U = {
  gH: { value: null }, gH4: { value: null }, gHF: { value: null }, gMapF: { value: null }, gBump: { value: null }, gNrm: { value: null }, gDetail: { value: null },
  gInfo: { value: new THREE.Vector4(INFO.x0, INFO.ytop, INFO.dx, INFO.n) },
  gCam: { value: new THREE.Vector3() }, gCentre: { value: new THREE.Vector2() }, gA: { value: A }, gS0: { value: S0 }
};
// the ground's height (scene frame, z up), for the ground and for anything that stands on it
var GLSL = [
  "uniform sampler2D gH, gH4, gHF, gBump; uniform vec4 gInfo; uniform vec3 gCam;",
  "float gT(sampler2D t, ivec2 c, int n) { c = clamp(c, ivec2(0), textureSize(t, 0) - 1); vec4 v = texelFetch(t, c, 0);",
  "  return " + INFO.lo.toFixed(1) + " + (floor(v.r * 255.0 + 0.5) * 256.0 + floor(v.g * 255.0 + 0.5)) / 65535.0 * " + (INFO.hi - INFO.lo).toFixed(1) + "; }",   // two bytes a height, read on the GPU
  "float gCR(float a, float b, float c, float d, float t) { return b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a))); }",
  "float gCubic(sampler2D t, vec2 q, int n) {",
  "  vec2 f = floor(q); vec2 u = q - f; ivec2 c = ivec2(f); float r0, r1, r2, r3;",
  "  r0 = gCR(gT(t, c + ivec2(-1, -1), n), gT(t, c + ivec2(0, -1), n), gT(t, c + ivec2(1, -1), n), gT(t, c + ivec2(2, -1), n), u.x);",
  "  r1 = gCR(gT(t, c + ivec2(-1, 0), n), gT(t, c + ivec2(0, 0), n), gT(t, c + ivec2(1, 0), n), gT(t, c + ivec2(2, 0), n), u.x);",
  "  r2 = gCR(gT(t, c + ivec2(-1, 1), n), gT(t, c + ivec2(0, 1), n), gT(t, c + ivec2(1, 1), n), gT(t, c + ivec2(2, 1), n), u.x);",
  "  r3 = gCR(gT(t, c + ivec2(-1, 2), n), gT(t, c + ivec2(0, 2), n), gT(t, c + ivec2(1, 2), n), gT(t, c + ivec2(2, 2), n), u.x);",
  "  float lo = min(min(gT(t, c, n), gT(t, c + ivec2(1, 0), n)), min(gT(t, c + ivec2(0, 1), n), gT(t, c + ivec2(1, 1), n)));",
  "  float hi = max(max(gT(t, c, n), gT(t, c + ivec2(1, 0), n)), max(gT(t, c + ivec2(0, 1), n), gT(t, c + ivec2(1, 1), n)));",
  "  return clamp(gCR(r0, r1, r2, r3, u.y), lo, hi); }",            // no overshoot where the land drops to the sea
  // spacing: how far apart the vertices are there (the detail they can carry)
  "float groundBase(vec2 p, float spacing) {",
  "  vec2 q = vec2(p.x - gInfo.x, gInfo.y - p.y) / gInfo.z; int n = int(gInfo.w);",
  "  float h = gCubic(gH, q, n);",
  // beyond the near tile, the far scan; the two blended over the near tile's last 12 m
  "  vec2 qf = vec2((p.x - (" + FARI.x0.toFixed(1) + ")) / " + FARI.dx.toFixed(6) + ", (" + FARI.ytop.toFixed(1) + " - p.y) / " + FARI.dy.toFixed(6) + ");",
  "  float e = min(min(p.x - gInfo.x, gInfo.x + 660.0 - p.x), min(p.y - (gInfo.y - 660.0), gInfo.y - p.y));",
  "  float wn = smoothstep(0.0, 12.0, e);",
  "  if (wn < 1.0) h = mix(gCubic(gHF, qf, 1024), h, wn);",
  "  return h; }",
  "float groundBumps(vec2 p, float spacing) {",
  "  float d = length(p - gCam.xy); float fade = 1.0 - smoothstep(20.0, 60.0, d);",
  "  float dt = min(min(length(p), length(p - vec2(-249.0, -25.5))), length(p - vec2(-55.3, 88.2)));",   // level round the turbines' and the lighthouse's feet
  "  fade *= smoothstep(6.5, 11.0, dt);",
  "  if (fade <= 0.0) return 0.0;",
  "  vec2 w = vec2(p.x, -p.y);",                                    // as the normal map is laid (the world's x, z)
  "  float l1 = log2(max(spacing, 0.005) / (2.7 / 512.0)), l2 = log2(max(spacing, 0.005) / (19.0 / 512.0));",
  "  float a = textureLod(gBump, w / 2.7, l1).r - 0.5, b = textureLod(gBump, w / 19.0 + 0.37, l2).r - 0.5;",
  "  float c = textureLod(gBump, w / 6.3 + 0.71, log2(max(spacing, 0.005) / (6.3 / 512.0))).r - 0.5;",
  "  return fade * (a * 0.10 + c * 0.22 + b * 0.42); }",
  "float groundZ(vec2 p, float spacing) { return groundBase(p, spacing) + groundBumps(p, spacing); }"
].join("\n");
var G = S.scene.userData.ground = { ready: false, uniforms: U, glsl: GLSL };

function load(name, fn) {
  var a = S.ctx.assets.find(name); if (!a) { console.warn("[ground] missing " + name); return; }
  S.ctx.assets.url(a).then(fn);
}
// the heights: two bytes each (high, low) in the picture's red and green
load("textures/ground-height-far.png", function (url) {
  var tl = new THREE.TextureLoader(); tl.setCrossOrigin("anonymous");
  tl.load(url, function (t) {
    t.colorSpace = THREE.NoColorSpace; t.flipY = false; t.premultiplyAlpha = false; t.generateMipmaps = false;
    t.magFilter = t.minFilter = THREE.NearestFilter; t.needsUpdate = true; U.gHF.value = t;
    G.ready = !!(U.gBump.value && U.gH.value);
  });
});
load("textures/ground-height-1k.png", function (url) {
  // the heights stay as bytes in a texture, decoded in the shader: nothing on the way (canvas, colour management) may
  // touch them, and a byte off by one in the high byte would be 0.6 m
  var tl = new THREE.TextureLoader(); tl.setCrossOrigin("anonymous");
  tl.load(url, function (t) {
    t.colorSpace = THREE.NoColorSpace; t.flipY = false; t.premultiplyAlpha = false; t.generateMipmaps = false;
    t.magFilter = t.minFilter = THREE.NearestFilter; t.needsUpdate = true;
    U.gH.value = t; U.gH4.value = t;
    G.info = INFO; G.ready = !!(U.gBump.value && U.gHF.value);
  }, undefined, function (e) { console.warn("[ground] heights failed", e); });
});
load("textures/ground-bumps.png", function (url) {
  new THREE.TextureLoader().load(url, function (t) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter; t.needsUpdate = true;
    U.gBump.value = t; G.ready = !!(U.gH.value && U.gHF.value);
  });
});
load("textures/ground-normals.png", function (url) {
  new THREE.TextureLoader().load(url, function (t) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.anisotropy = S.renderer.capabilities.getMaxAnisotropy(); U.gNrm.value = t; });
});
load("textures/terrain-detail.jpg", function (url) {
  new THREE.TextureLoader().load(url, function (t) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = S.renderer.capabilities.getMaxAnisotropy(); U.gDetail.value = t; });
});

// the grid: (i, j) in -N..N, at distance d(k) = S0 (e^(A k) - 1) / A along its ring k = max(|i|, |j|)
function makeGrid() {
  var n = 2 * N + 1, P = new Float32Array(n * n * 3), idx = [];
  for (var j = -N; j <= N; j++) for (var i = -N; i <= N; i++) {
    var k = Math.max(Math.abs(i), Math.abs(j)), d = ringDist(k), v = ((j + N) * n + (i + N)) * 3;
    P[v] = k ? i / k * d : 0; P[v + 1] = k ? j / k * d : 0; P[v + 2] = ringSpace(k);    // z: the spacing there
  }
  for (j = 0; j < n - 1; j++) for (i = 0; i < n - 1; i++) {
    var a = j * n + i, b = a + 1, c = a + n, e = c + 1;
    if ((i < N) === (j < N)) idx.push(a, b, e, a, e, c); else idx.push(a, b, c, b, e, c);   // diagonals away from the centre
  }
  var geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(P, 3));
  geo.setIndex(n * n > 65535 ? new THREE.Uint32BufferAttribute(idx, 1) : new THREE.Uint16BufferAttribute(idx, 1));
  geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e6);
  return geo;
}

var mesh = null, near = null, far = null;
function makeGround(map) {
  var mat = new THREE.MeshStandardMaterial({ map: map, roughness: 0.97, metalness: 0 });
  mat.onBeforeCompile = function (sh) {
    Object.assign(sh.uniforms, U);
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\n" + GLSL + "\nuniform vec2 gCentre; varying vec3 vWorldD; varying float vSpace; varying vec2 vGP;")
      .replace("void main() {", [                              // the vertex's place on the ground, first thing
        "void main() {",
        "float sp = position.z;",
        "vec2 gp = gCentre + position.xy;",
        "gp = clamp(gp, vec2(-600.0, -690.0), vec2(1080.0, 570.0));",
        "float gz = groundZ(gp, sp);"].join("\n"))
      .replace("#include <beginnormal_vertex>", [
        "float e = max(sp, 0.25);",
        "float hx = groundZ(gp + vec2(e, 0.0), sp) - groundZ(gp - vec2(e, 0.0), sp);",
        "float hy = groundZ(gp + vec2(0.0, e), sp) - groundZ(gp - vec2(0.0, e), sp);",
        "vec3 objectNormal = normalize(vec3(-hx, -hy, 2.0 * e));",
        "#ifdef USE_TANGENT\nvec3 objectTangent = vec3(1.0, 0.0, 0.0);\n#endif"].join("\n"))
      .replace("#include <begin_vertex>", "vec3 transformed = vec3(gp, gz); vSpace = sp;")
      .replace("#include <uv_vertex>", "#include <uv_vertex>\n#ifdef USE_MAP\nvMapUv = vec2((gp.x + 330.0) / 660.0, 1.0 - (gp.y + 330.0) / 660.0);\n#endif\nvGP = gp;")
      .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvWorldD = (modelMatrix * vec4(transformed, 1.0)).xyz;");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vWorldD; varying float vSpace; varying vec2 vGP; uniform sampler2D gNrm, gDetail, gMapF;")
      .replace("#include <map_fragment>", [                       // the near photo, and beyond it the far one
        "#ifdef USE_MAP",
        "{ float e = min(min(vGP.x + 330.0, 330.0 - vGP.x), min(vGP.y + 330.0, 330.0 - vGP.y));",
        "  vec4 cn = texture2D(map, vMapUv);",
        "  vec4 cf = texture2D(gMapF, vec2((vGP.x + 600.0) / 1680.0, 1.0 - (vGP.y + 690.0) / 1260.0));",
        "  diffuseColor *= mix(cf, cn, smoothstep(0.0, 12.0, e)); }",
        "#endif", "// map done"].join("\n"))
      .replace("#include <normal_fragment_maps>", [            // the bumps finer than the vertices: the normal map
        "#include <normal_fragment_maps>",
        "{ float dn = length(vWorldD - cameraPosition);",
        "  vec2 a = texture2D(gNrm, vWorldD.xz / 2.7).xy * 2.0 - 1.0;",
        "  vec2 b = texture2D(gNrm, vWorldD.xz / 19.0 + 0.37).xy * 2.0 - 1.0;",
        "  float geo = smoothstep(0.02, 0.3, vSpace);",              // what the mesh already carries close up is not added again
        "  vec2 g = (a * 0.65 * geo + b * 0.5 * smoothstep(0.1, 1.5, vSpace)) * (1.0 - smoothstep(30.0, 400.0, dn) * 0.7);",
        "  normal = normalize(normal + (viewMatrix * vec4(g.x, 0.0, g.y, 0.0)).xyz * 0.9); }"].join("\n"))
      .replace("// map done", [
        "{ float dist = length(vWorldD - cameraPosition);",
        "  float d1 = texture2D(gDetail, vWorldD.xz / 2.7).r, d2 = texture2D(gDetail, vWorldD.xz / 19.0 + 0.37).r;",
        "  float k = 1.0 - smoothstep(25.0, 260.0, dist);",
        "  diffuseColor.rgb *= mix(1.0, 2.0 * mix(d2, d1, 0.65), 0.85 * k + 0.25 * (1.0 - k)); }"].join("\n"));
  };
  mesh = new THREE.Mesh(makeGrid(), mat);
  mesh.name = "ground_lod"; mesh.frustumCulled = false; mesh.receiveShadow = true; mesh.castShadow = false;
  mesh.raycast = function () {};                                // (rays use the baked tile)
  S.root.add(mesh);
}

S.on("step", function () {
  if (!near) {
    S.root.traverse(function (o) {
      if (near || !o.isMesh) return;
      var n = "", p = o; while (p && n.length < 120) { n += " " + (p.name || ""); p = p.parent; }
      if (/terrain_near|terrain-near/.test(n)) near = o;
    });
  }
  if (!far) {
    S.root.traverse(function (o) {
      if (far || !o.isMesh) return;
      var n = "", p = o; while (p && n.length < 120) { n += " " + (p.name || ""); p = p.parent; }
      if (/terrain_far|terrain-far/.test(n)) far = o;
    });
  }
  if (!near || !far || !G.ready) return;
  if (!mesh) {
    if (!near.material || !near.material.map) return;
    U.gMapF.value = far.material.map;
    makeGround(near.material.map);
    // the baked tile stays drawn, 1.2 m lower: it shows only beyond the tessellated ground's reach (seen from far
    // away), and never pokes through it near the camera
    var down = S.root.localToWorld(new THREE.Vector3(0, 0, -1.2)).sub(S.root.localToWorld(new THREE.Vector3(0, 0, 0)));
    [near, far].forEach(function (m) { var wp = m.getWorldPosition(new THREE.Vector3()).add(down); m.parent.worldToLocal(wp); m.position.copy(wp); });
    console.log("[ground] tessellated ground on, " + (2 * N + 1) * (2 * N + 1) + " vertices");
  }
  var c = S.root.worldToLocal(S.camera.position.clone());
  U.gCam.value.copy(c);
  U.gCentre.value.set(Math.round(c.x / S0) * S0, Math.round(c.y / S0) * S0);
});
// W (over the view): the ground's wireframe, to see its tessellation
function onKey(ev) { if ((ev.key === "w" || ev.key === "W") && mesh && S.el.matches(":hover")) { mesh.material.wireframe = !mesh.material.wireframe; } }
window.addEventListener("keydown", onKey);
S.on("stop", function () { window.removeEventListener("keydown", onKey); });
S.on("stop", function () { if (mesh) { S.root.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); } });
