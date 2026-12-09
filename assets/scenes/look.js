// The look of the site, shared by the views: a sunset with clouds, and what it does to everything.
//  - the sky: a dome (an equirectangular picture, textures/sunset-sky.jpg) that also lights the scene;
//  - the sun: low in the west-south-west, warm; its shadows cover the work wherever it is (the drone, the turbine);
//  - haze thickening towards the horizon; less light and more contrast than the engine's default day;
//  - the ground: the terrain's photo with a detail texture repeating every few metres over it, on smooth normals;
//  - the turbine's foundation: a concrete pedestal at the foot of the tower, on the gravel of the crane pad;
//  - the sea: dark, calm, reflecting the evening sky.
var THREE = S.THREE;
var SUN = [-0.8951, -0.4174, 0.1564];                 // towards the sun, scene frame (z up): 9 degrees up, as in the sky
S.take({ lights: true });
var ready = false, detailTex = null, skyTex = null, patched = new Set(), pedestal = null;
var tmp = new THREE.Vector3();

function asset(name, fn) {
  var a = S.ctx.assets.find(name); if (!a) return;
  S.ctx.assets.url(a).then(function (u) { new THREE.TextureLoader().load(u, fn); });
}
asset("textures/sunset-sky.jpg", function (t) {
  t.mapping = THREE.EquirectangularReflectionMapping; t.colorSpace = THREE.SRGBColorSpace; skyTex = t; ready = false;
});
var groundNrm = { value: null };
asset("textures/ground-normals.png", function (t) {
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.anisotropy = S.renderer.capabilities.getMaxAnisotropy();
  groundNrm.value = t;
});
asset("textures/terrain-detail.jpg", function (t) {
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.anisotropy = S.renderer.capabilities.getMaxAnisotropy();
  detailTex = t; patched.forEach(function (m) { if (m.userData.detail) m.userData.detail.value = t; });
});

function dirWorld(v) {                                   // a direction in the scene's frame, in the view's world
  var o = S.root.localToWorld(new THREE.Vector3(0, 0, 0));
  return S.root.localToWorld(new THREE.Vector3(v[0], v[1], v[2])).sub(o).normalize();
}

function setLook() {
  var sc = S.scene, r = S.renderer;
  if (skyTex) {
    sc.background = skyTex;
    var pm = new THREE.PMREMGenerator(r);
    sc.environment = pm.fromEquirectangular(skyTex).texture;
    sc.environmentIntensity = 0.75;
    sc.backgroundIntensity = 1.0;
  }
  sc.fog = new THREE.FogExp2(0xc6a092, 0.00011);        // the evening haze, thick at the horizon
  r.toneMappingExposure = 0.9;
  S.sun.color.set(0xffb27a); S.sun.intensity = 2.6;
  S.hemi.color.set(0x8f9bc4); S.hemi.groundColor.set(0x4a3e30); S.hemi.intensity = 0.35;
  var sh = S.sun.shadow;
  sh.camera.left = -260; sh.camera.right = 260; sh.camera.top = 260; sh.camera.bottom = -260;     // both turbines and their long shadows
  var ms = Math.min(4096, r.capabilities.maxTextureSize || 4096); sh.mapSize.set(ms, ms); if (sh.map) { sh.map.dispose(); sh.map = null; }
  sh.camera.near = 1; sh.camera.far = 4000; sh.bias = -0.0003; sh.normalBias = 0.06;
  sh.camera.updateProjectionMatrix();
  // the engine's own sky dome gives way to the picture; the sea: darker, glossier
  sc.traverse(function (o) {
    if (o.material && o.material.uniforms && o.material.uniforms.sunPosition) o.visible = false;
    if (false) {
      o.material.color.set(0x2a4156); o.material.roughness = 0.12; o.material.metalness = 0.15; o.material.envMapIntensity = 1.4; o.material.opacity = 1; o.material.transparent = false;
      o.material.needsUpdate = true;
    }
  });
  ready = !!skyTex;
}

// smooth normals: the terrain's facets averaged where they meet (vertices at the same place share one normal)
function smooth(g) {
  var pos = g.attributes.position, n = pos.count, key = {}, idx = g.index ? g.index.array : null;
  var acc = new Float32Array(n * 3), id = new Int32Array(n), groups = 0;
  for (var i = 0; i < n; i++) {
    var k = Math.round(pos.getX(i) * 50) + "," + Math.round(pos.getY(i) * 50) + "," + Math.round(pos.getZ(i) * 50);
    if (key[k] === undefined) key[k] = groups++;
    id[i] = key[k];
  }
  var sum = new Float32Array(groups * 3), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  var tri = idx ? idx.length / 3 : n / 3;
  for (var t = 0; t < tri; t++) {
    var i0 = idx ? idx[3 * t] : 3 * t, i1 = idx ? idx[3 * t + 1] : 3 * t + 1, i2 = idx ? idx[3 * t + 2] : 3 * t + 2;
    a.fromBufferAttribute(pos, i0); b.fromBufferAttribute(pos, i1); c.fromBufferAttribute(pos, i2);
    var f = b.clone().sub(a).cross(c.clone().sub(a));      // area-weighted
    [i0, i1, i2].forEach(function (j) { var q = id[j] * 3; sum[q] += f.x; sum[q + 1] += f.y; sum[q + 2] += f.z; });
  }
  var nor = new Float32Array(n * 3);
  for (var j = 0; j < n; j++) {
    var q = id[j] * 3, x = sum[q], y = sum[q + 1], z = sum[q + 2], L = Math.hypot(x, y, z) || 1;
    nor[3 * j] = x / L; nor[3 * j + 1] = y / L; nor[3 * j + 2] = z / L;
  }
  g.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
}

// the detail texture, in the terrain's material: sampled at the world's ground coordinates at two scales
function addDetail(m) {
  if (patched.has(m)) return;
  patched.add(m);
  var uni = { value: detailTex };
  m.userData.detail = uni;
  m.onBeforeCompile = function (sh) {
    sh.uniforms.detailMap = uni; sh.uniforms.groundNrm = groundNrm;
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vWorldD;")
      .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvWorldD = (modelMatrix * vec4(transformed, 1.0)).xyz;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vWorldD;\nuniform sampler2D detailMap, groundNrm;")
      .replace("#include <normal_fragment_maps>", [                // the ground's bumps: its normal map, at two scales
        "#include <normal_fragment_maps>",
        "{ float dn = length(vWorldD - cameraPosition);",
        "  vec2 a = texture2D(groundNrm, vWorldD.xz / 2.7).xy * 2.0 - 1.0;",
        "  vec2 b = texture2D(groundNrm, vWorldD.xz / 19.0 + 0.37).xy * 2.0 - 1.0;",
        "  vec2 g = (a * 0.65 + b * 0.5) * (1.0 - smoothstep(30.0, 400.0, dn) * 0.7);",
        "  vec3 bumpW = vec3(g.x, 0.0, g.y);",                          // tilt in the world's ground plane (y up)
        "  normal = normalize(normal + (viewMatrix * vec4(bumpW, 0.0)).xyz * 0.9); }"].join("\n"))
      .replace("#include <map_fragment>", [
        "#include <map_fragment>",
        "{ float dist = length(vWorldD - cameraPosition);",
        "  float d1 = texture2D(detailMap, vWorldD.xz / 2.7).r;",
        "  float d2 = texture2D(detailMap, vWorldD.xz / 19.0 + 0.37).r;",
        "  float k = 1.0 - smoothstep(25.0, 260.0, dist);",
        "  float d = mix(d2, d1, 0.65);",
        "  diffuseColor.rgb *= mix(1.0, 2.0 * d, 0.85 * k + 0.25 * (1.0 - k)); }"].join("\n"));
  };
  m.roughness = 0.97; m.metalness = 0;
  m.needsUpdate = true;
}

// the foundation: a concrete pedestal (2.1 m round, 0.2 m out of the gravel), the tower's flange bolted on it
function concreteTex() {
  var c = document.createElement("canvas"); c.width = c.height = 512;
  var g = c.getContext("2d"); g.fillStyle = "#9d978d"; g.fillRect(0, 0, 512, 512);
  var img = g.getImageData(0, 0, 512, 512), s = 9;
  function rnd() { s = (s * 16807) % 2147483647; return s / 2147483647; }
  for (var i = 0; i < img.data.length; i += 4) { var v = (rnd() - 0.5) * 22; img.data[i] += v; img.data[i + 1] += v; img.data[i + 2] += v; }
  g.putImageData(img, 0, 0);
  for (var k = 0; k < 40; k++) { g.fillStyle = "rgba(60,55,48," + (0.03 + rnd() * 0.06) + ")"; g.beginPath(); g.arc(rnd() * 512, rnd() * 512, 10 + rnd() * 60, 0, 7); g.fill(); }
  g.fillStyle = "rgba(70,60,50,0.18)"; g.fillRect(0, 430, 512, 82);          // dirt splashed up its side
  var t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; return t;
}
function addPedestal() {
  var tex = concreteTex();
  var side = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.92 });
  var top = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.88, color: 0xd8d2c6 });
  var geo = new THREE.CylinderGeometry(2.08, 2.2, 1.6, 72, 1, false);
  [[0, 0, 0], [-249.0, -25.5, 22.58]].forEach(function (at) {      // the inspected turbine's, and the other hill's
    var p = new THREE.Mesh(geo, [side, top, side]);
    p.rotation.x = Math.PI / 2;                                 // the cylinder's axis along the scene's z
    p.position.set(at[0], at[1], at[2] - 0.6);                  // from 1.4 m into the ground to 0.2 m above it
    p.castShadow = true; p.receiveShadow = true;
    S.root.add(p); pedestal = p;
  });
}

// ── the camera never goes into the ground ───────────────────────────────────────────────────────────────────────────
// The ground's height on a 2.5 m grid, made once from the terrain tiles' own vertices (the highest one in each cell,
// so the camera errs on the side of the hill); a cell with no vertex takes its neighbours' highest.
var GROUND = { meshes: [], grid: new Map(), CELL: 2.5, CLEAR: 1.6 };
function addGround(o) {
  GROUND.meshes.push(o);
  S.root.updateMatrixWorld(true);
  var M = new THREE.Matrix4().copy(S.root.matrixWorld).invert().multiply(o.matrixWorld);
  var P = o.geometry.attributes.position, v = new THREE.Vector3(), c = GROUND.CELL, g = GROUND.grid;
  for (var i = 0; i < P.count; i++) {
    v.fromBufferAttribute(P, i).applyMatrix4(M);
    var k = Math.round(v.x / c) * 100003 + Math.round(v.y / c), z = g.get(k);
    if (z === undefined || v.z > z) g.set(k, v.z);
  }
}
function groundAt(i, j) {                       // grid corner (i, j); -1e9 where there is no terrain
  var g = GROUND.grid, z = g.get(i * 100003 + j);
  if (z !== undefined) return z;
  var best = -1e9;
  for (var di = -1; di <= 1; di++) for (var dj = -1; dj <= 1; dj++) { var w = g.get((i + di) * 100003 + j + dj); if (w !== undefined && w > best) best = w; }
  return best;
}
function groundHeight(x, y) {
  var c = GROUND.CELL, i = Math.floor(x / c), j = Math.floor(y / c), fx = x / c - i, fy = y / c - j;
  var a = groundAt(i, j), b = groundAt(i + 1, j), e = groundAt(i, j + 1), f = groundAt(i + 1, j + 1);
  if (Math.min(a, b, e, f) < -1e8) return Math.max(a, b, e, f);
  return (a * (1 - fx) + b * fx) * (1 - fy) + (e * (1 - fx) + f * fx) * fy;
}
function floorAt(x, y) { return Math.max(SEA_LEVEL, groundHeight(x, y)) + GROUND.CLEAR; }
// Like a camera on a boom: if the ground comes between the point the camera looks at and the camera, the camera is
// brought in along that line to just before the ground; if the point itself is in the ground, the camera is lifted.
// Only the picture moves: the camera is put back where the controls and shots left it once the picture is drawn, so
// orbiting and zooming keep their own state (and orbiting below the horizon stops at the ground instead of sliding).
function keepAboveGround() {
  var cam = S.camera; if (!GROUND.meshes.length) return null;
  var free = S.controls && S.controls.enabled;
  var lookW = free ? S.controls.target.clone()
                   : cam.position.clone().add(cam.getWorldDirection(new THREE.Vector3()).multiplyScalar(40));
  var c = S.root.worldToLocal(cam.position.clone()), t = S.root.worldToLocal(lookW.clone());
  var L = c.distanceTo(t), n = Math.min(200, Math.max(2, Math.ceil(L / 1.0))), out = null;
  if (t.z > floorAt(t.x, t.y)) {
    for (var i = 1; i <= n; i++) {                          // walk out from the look point to the camera
      var q = t.clone().lerp(c, i / n);
      if (q.z < floorAt(q.x, q.y)) { out = t.clone().lerp(c, (i - 1) / n); break; }
    }
  } else if (c.z < floorAt(c.x, c.y)) { out = c.clone(); out.z = floorAt(c.x, c.y); }
  if (!out) return null;
  var saved = { p: cam.position.clone(), q: cam.quaternion.clone() };
  cam.position.copy(S.root.localToWorld(out));
  if (cam.position.distanceTo(lookW) > 0.5) cam.lookAt(lookW);
  cam.updateMatrixWorld();
  return saved;
}
var SEA_LEVEL = -92.4;

S.on("step", function () {
  if (!ready) setLook();
  if (S.controls && S.controls.maxPolarAngle > Math.PI * 0.6) S.controls.maxPolarAngle = Math.PI * 0.58;
  if (!pedestal) addPedestal();
  // the terrain: smooth normals and the detail texture, once each mesh has come
  S.root.traverse(function (o) {
    if (!o.isMesh || o.userData.lookDone) return;
    var n = "", p = o; while (p && n.length < 120) { n += " " + (p.name || ""); p = p.parent; }
    if (!/terrain/.test(n)) return;
    o.userData.lookDone = true; addGround(o);
    if (!o.geometry.attributes.normal) smooth(o.geometry);     // (the tiles carry smooth normals of their own)
    (Array.isArray(o.material) ? o.material : [o.material]).forEach(addDetail);
    o.receiveShadow = true; o.castShadow = false;               // the low sun on a mesh shadowing itself: stripes
  });
  // the sun's shadows around the work: the drone if there is one, else the turbine
  var focus = S.root.localToWorld(new THREE.Vector3(-90, 30, 0));       // between the two turbines, towards where their shadows fall
  var dir = dirWorld(SUN);
  S.sun.target.position.copy(focus); S.sun.position.copy(focus).addScaledVector(dir, 1500);
  S.sun.target.updateMatrixWorld();
});

// ── the camera's optics: bloom, and a lens flare when the sun is in the picture ─────────────────────────────────────
// The sun is a small, very bright disc in the sky (brighter than anything else, so it is what blooms); the flare is a
// row of ghosts along the line from the sun through the centre of the picture, and a starburst on the sun, fading when
// the turbine or the hill comes between the lens and the sun.
var FX = { composer: null, bloom: null, flare: null, ocam: null, sunSprite: null, vis: 0, visT: 0, ray: new THREE.Raycaster() };
function glowTex(kind) {
  var c = document.createElement("canvas"), N = 256; c.width = c.height = N;
  var g = c.getContext("2d"), m = N / 2;
  if (kind === "star") {
    g.translate(m, m);
    for (var i = 0; i < 6; i++) {
      g.rotate(Math.PI / 6 * (i % 2 ? 1.07 : 0.93) + Math.PI / 3 * 0);
      var gr = g.createLinearGradient(-m, 0, m, 0);
      gr.addColorStop(0, "rgba(255,220,180,0)"); gr.addColorStop(0.5, "rgba(255,235,200,0.55)"); gr.addColorStop(1, "rgba(255,220,180,0)");
      g.fillStyle = gr; g.fillRect(-m, -1.2, N, 2.4);
    }
  } else if (kind === "ring") {
    var r = g.createRadialGradient(m, m, m * 0.55, m, m, m);
    r.addColorStop(0, "rgba(255,255,255,0)"); r.addColorStop(0.75, "rgba(255,255,255,0.35)"); r.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = r; g.fillRect(0, 0, N, N);
  } else if (kind === "hex") {
    g.beginPath(); for (var k = 0; k < 6; k++) { var a = k * Math.PI / 3 + 0.3; g.lineTo(m + Math.cos(a) * m * 0.92, m + Math.sin(a) * m * 0.92); } g.closePath();
    var h = g.createRadialGradient(m, m, 0, m, m, m); h.addColorStop(0, "rgba(255,255,255,0.32)"); h.addColorStop(0.85, "rgba(255,255,255,0.22)"); h.addColorStop(1, "rgba(255,255,255,0.4)");
    g.fillStyle = h; g.fill();
  } else {
    var s = g.createRadialGradient(m, m, 0, m, m, m);
    s.addColorStop(0, "rgba(255,255,255,1)"); s.addColorStop(0.12, "rgba(255,240,215,0.9)"); s.addColorStop(0.35, "rgba(255,190,120,0.25)"); s.addColorStop(1, "rgba(255,160,90,0)");
    g.fillStyle = s; g.fillRect(0, 0, N, N);
  }
  var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
function setupOptics() {
  var r = S.renderer, A = S.A, sz = r.getSize(new THREE.Vector2());
  if (A && A.EffectComposer && A.UnrealBloomPass) {
    // antialiasing: the picture is drawn into a multisampled target (4 samples a pixel; 2 on "fast"), so edges, the
    // grass's lines and the blades' thin trailing edges stay smooth through the bloom
    var pr = r.getPixelRatio(), samples = Math.min(S.quality === "fast" ? 2 : 4, r.capabilities.maxSamples || 4);
    var rt = new THREE.WebGLRenderTarget(Math.max(1, sz.x * pr), Math.max(1, sz.y * pr), { type: THREE.HalfFloatType, samples: samples });
    FX.composer = new A.EffectComposer(r, rt);
    FX.composer.addPass(new A.RenderPass(S.scene, S.camera));
    FX.bloom = new A.UnrealBloomPass(new THREE.Vector2(sz.x, sz.y), 0.55, 0.55, 0.92);
    FX.composer.addPass(FX.bloom);
    if (A.OutputPass) FX.composer.addPass(new A.OutputPass());
    FX.composer.setSize(sz.x, sz.y);
  }
  // the sun's disc, far out along its direction: HDR-bright, so it blooms; hidden by whatever stands in front
  var sm = new THREE.SpriteMaterial({ map: glowTex("sun"), color: new THREE.Color(9, 6.5, 4.2), blending: THREE.AdditiveBlending, depthWrite: false, fog: false, transparent: true });
  FX.sunSprite = new THREE.Sprite(sm); FX.sunSprite.scale.setScalar(900); FX.sunSprite.renderOrder = -1;
  S.scene.add(FX.sunSprite);
  // the flare: drawn over the picture with its own camera
  FX.flare = new THREE.Scene(); FX.ocam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  var parts = [["star", 1.0, 0.55, [1.0, 0.86, 0.7], 0.55], ["ring", 1.0, 0.32, [1.0, 0.7, 0.45], 0.25],
               ["hex", 0.55, 0.06, [0.55, 0.8, 1.0], 0.5], ["hex", 0.32, 0.035, [1.0, 0.6, 0.35], 0.6], ["sun", -0.18, 0.09, [1.0, 0.55, 0.3], 0.35],
               ["hex", -0.45, 0.11, [0.5, 1.0, 0.6], 0.32], ["ring", -0.8, 0.22, [0.6, 0.7, 1.0], 0.3], ["hex", -1.15, 0.05, [1.0, 0.45, 0.7], 0.45]];
  FX.parts = parts.map(function (p) {
    var m = new THREE.SpriteMaterial({ map: glowTex(p[0]), color: new THREE.Color(p[3][0], p[3][1], p[3][2]), blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false, transparent: true, opacity: 0 });
    var s = new THREE.Sprite(m); FX.flare.add(s); return { s: s, k: p[1], size: p[2], a: p[4] };
  });
}
S.on("resize", function (w, h) { if (FX.composer) { FX.composer.setSize(w, h); } });
S.on("draw", function () {
  var heldCam = keepAboveGround();
  var r = S.renderer, cam = S.camera;
  if (!FX.flare) setupOptics();
  var sd = dirWorld(SUN);
  FX.sunSprite.position.copy(cam.position).addScaledVector(sd, 8000);
  if (FX.composer) FX.composer.render(); else r.render(S.scene, cam);
  // where the sun is in the picture, and whether anything hides it (checked ten times a second)
  var p = FX.sunSprite.position.clone().project(cam), onScreen = p.z < 1 && Math.abs(p.x) < 1.3 && Math.abs(p.y) < 1.3;
  var now = performance.now();
  if (now - FX.visT > 100) {
    FX.visT = now;
    var want = 0;
    if (onScreen) {
      FX.ray.set(cam.position, sd); FX.ray.far = 5000;
      var hits = FX.ray.intersectObjects(S.root.children, true).filter(function (h) { return h.object.visible && h.object.isMesh && !(h.object.geometry && h.object.geometry.parameters && h.object.geometry.parameters.width >= 20000); });
      want = hits.length ? 0 : 1;
    }
    FX.want = want;
  }
  FX.vis += ((FX.want || 0) - FX.vis) * 0.25;
  var edge = Math.max(0, 1 - Math.max(Math.abs(p.x), Math.abs(p.y)) * 0.75), a = FX.vis * edge;
  if (a > 0.01) {
    var asp = cam.aspect || 1;
    FX.ocam.left = -asp; FX.ocam.right = asp; FX.ocam.updateProjectionMatrix();
    FX.parts.forEach(function (q) {
      q.s.position.set(p.x * asp * q.k, p.y * q.k, 0); q.s.scale.setScalar(q.size * 2);
      q.s.material.opacity = q.a * a;
    });
    var ac = r.autoClear; r.autoClear = false; r.render(FX.flare, FX.ocam); r.autoClear = ac;
  }
  if (heldCam) { cam.position.copy(heldCam.p); cam.quaternion.copy(heldCam.q); cam.updateMatrixWorld(); }
  return true;
});
