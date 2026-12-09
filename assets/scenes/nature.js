// The living parts of the site: the sea and the grass.
//  - the sea: waves from an ocean spectrum in its normals, the sky reflected (Fresnel), the deep water's colour, the sun's
//    glitter; 30.8 m below the turbine's foot, so it meets the island's shore and never floods it;
//  - the grass: blades growing out of the terrain where its photo is grass (not on the paths), near what the camera
//    looks at; they lean with the run's wind and its gusts, and the drone's downwash flattens them in a ring under it
//    when it flies low.
var THREE = S.THREE;
var SEA_Z = -92.4, BOX = [-330, -330, 330, 330];         // the near tile's extent (scene frame, metres)
var T0 = performance.now() / 1000;
function now() { return performance.now() / 1000 - T0; }

// ── the sea ─────────────────────────────────────────────────────────────────────────────────────────────────────
// A flat surface whose waves are in its normals: a seamless normal map made from an ocean wave spectrum, read at two
// scales drifting with the wind (and a third, broad one), mip-mapped so it calms with distance instead of shimmering.
// What it shows is what water shows: the sky reflected (little straight down, nearly all of it at grazing angles,
// Fresnel), the deep blue-green of the water below, the sun's glitter path, and the evening haze.
var SUN = [-0.8951, -0.4174, 0.1564];
var seaU = { uTime: { value: 0 }, uNormals: { value: null }, uSky: { value: null }, uSun: { value: new THREE.Vector3() },
  uFogColor: { value: new THREE.Color(0xc6a092) }, uFogDensity: { value: 0.00011 } };
function texLoad(name, fn) { var a = S.ctx.assets.find(name); if (a) S.ctx.assets.url(a).then(function (u) { new THREE.TextureLoader().load(u, fn); }); }
texLoad("textures/water-normals.png", function (t) {
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace; t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter; t.anisotropy = S.renderer.capabilities.getMaxAnisotropy(); seaU.uNormals.value = t;
});
texLoad("textures/sunset-sky.jpg", function (t) { t.colorSpace = THREE.SRGBColorSpace; t.minFilter = THREE.LinearFilter; t.generateMipmaps = false; seaU.uSky.value = t; });
var seaMat = new THREE.ShaderMaterial({
  uniforms: seaU, fog: false, toneMapped: true,
  vertexShader: [
    "#include <common>", "#include <logdepthbuf_pars_vertex>",
    "varying vec3 vW;",
    "void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w;",
    "#include <logdepthbuf_vertex>",
    "}"].join("\n"),
  fragmentShader: [
    "#include <common>", "#include <logdepthbuf_pars_fragment>",
    "uniform float uTime; uniform sampler2D uNormals, uSky; uniform vec3 uSun, uFogColor; uniform float uFogDensity;",
    "varying vec3 vW;",
    "vec3 nrm(vec2 p) { return texture2D(uNormals, p).xyz * 2.0 - 1.0; }",
    "vec3 sky(vec3 d) {",                                           // the dome, as the background shows it
    "  d.y = max(d.y, 0.002);",
    "  vec2 uv = vec2(atan(d.z, d.x) / 6.2831853 + 0.5, asin(clamp(d.y, -1.0, 1.0)) / 3.1415927 + 0.5);",
    "  return texture2D(uSky, uv).rgb; }",
    "void main() {",
    // the depth from the fragment's own distance: the sea is two huge triangles, some of whose corners are behind the
    // camera, so a depth interpolated from the corners (as the logarithmic depth buffer does) would put it in front
    // of the land
    "#ifdef USE_LOGDEPTHBUF",
    "  gl_FragDepth = log2(1.0 - (viewMatrix * vec4(vW, 1.0)).z) * logDepthBufFC * 0.5;",
    "#endif",
    "  vec3 toCam = cameraPosition - vW; float dist = length(toCam); vec3 V = toCam / dist;",
    "  vec2 p = vW.xz;",                                            // (world: y is up)
    "  vec3 n1 = nrm(p / 40.0 + vec2(0.020, 0.013) * uTime);",
    "  vec3 n2 = nrm(p / 13.0 * mat2(0.8, -0.6, 0.6, 0.8) + vec2(-0.031, 0.044) * uTime);",
    "  vec3 n3 = nrm(p / 170.0 + vec2(0.006, -0.004) * uTime);",
    "  vec3 t = n1 * 0.5 + n2 * 0.35 + n3 * 0.6;",
    "  float calm = clamp(dist / 2500.0, 0.0, 0.85);",                 // far away the waves blend into a sheen
    "  vec3 N = normalize(vec3(t.x, 1.0 / (1.0 - calm * 0.9) + 0.2, t.y));",
    "  vec3 R = reflect(-V, N); R.y = abs(R.y);",
    "  float cosv = clamp(dot(N, V), 0.0, 1.0);",
    "  float F = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);",               // Schlick, water's F0 = 0.02
    "  vec3 refl = sky(R) * 1.05;",
    "  vec3 deep = vec3(0.010, 0.040, 0.060);",                       // the water itself, lit a little from above
    "  vec3 scatter = vec3(0.02, 0.07, 0.075) * (0.35 + 0.65 * max(dot(N, uSun), 0.0)) * pow(1.0 - cosv, 1.5);",
    "  vec3 col = mix(deep + scatter, refl, F);",
    "  vec3 H = normalize(uSun + V);",                               // the sun's glitter
    "  float spec = pow(max(dot(N, H), 0.0), 720.0) * 60.0 + pow(max(dot(N, H), 0.0), 90.0) * 1.2;",
    "  col += vec3(1.0, 0.72, 0.45) * spec * F * 4.0;",
    "  float fog = 1.0 - exp(-pow(uFogDensity * dist, 2.0));",
    "  col = mix(col, sky(vec3(-V.x, 0.004, -V.z)) * 0.92, fog);",  // the haze: the horizon's own colour
    "  gl_FragColor = vec4(col, 1.0);",
    "  #include <tonemapping_fragment>",
    "  #include <colorspace_fragment>",
    "}"].join("\n")
});
var seaGroup = new THREE.Group(), sea = new THREE.Mesh(new THREE.PlaneGeometry(60000, 60000, 1, 1), seaMat);
sea.frustumCulled = false; seaGroup.add(sea); S.root.add(seaGroup);

// ── the terrain's heights and where grass grows: from the near tile's mesh and its picture ───────────────────────
var HG = null, MASK = null, heightTex = null, maskTex = null, colTex = null, NX = 221, CELL = (BOX[2] - BOX[0]) / (NX - 1);
function buildGround(mesh) {
  var pos = mesh.geometry.attributes.position, v = new THREE.Vector3();
  var H = new Float32Array(NX * NX).fill(-999);
  mesh.updateWorldMatrix(true, false);
  for (var i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld); S.root.worldToLocal(v);
    var cx = Math.round((v.x - BOX[0]) / CELL), cy = Math.round((v.y - BOX[1]) / CELL);
    if (cx >= 0 && cy >= 0 && cx < NX && cy < NX) H[cy * NX + cx] = Math.max(H[cy * NX + cx], v.z);
  }
  for (i = 0; i < H.length; i++) if (H[i] < -900) H[i] = SEA_Z - 5;
  HG = H;
  heightTex = new THREE.DataTexture(H, NX, NX, THREE.RedFormat, THREE.FloatType);
  heightTex.magFilter = heightTex.minFilter = THREE.LinearFilter; heightTex.needsUpdate = true;
  // the picture: grass is green and not too bright (the paths are pale)
  gUni.uMap.value = mesh.material && mesh.material.map;              // the ground's own photo: the grass reads it as the ground draws it
  var img = mesh.material && mesh.material.map && mesh.material.map.image;
  var M = 512, mask = new Uint8Array(M * M).fill(255), d = null;
  if (img) {
    var c = document.createElement("canvas"); c.width = c.height = M; var g = c.getContext("2d");
    g.drawImage(img, 0, 0, M, M);
    d = g.getImageData(0, 0, M, M).data;
    for (var y = 0; y < M; y++) for (var x = 0; x < M; x++) {
      var k = (y * M + x) * 4, r = d[k], gg = d[k + 1], b = d[k + 2];
      // grass: the olive and green of the turf (saturated, green at least as strong as red); paths: pale and grey
      var mx = Math.max(r, gg, b), mn = Math.min(r, gg, b), sat = mx > 0 ? (mx - mn) / mx : 0;
      var green = Math.min(1, Math.max(0, (sat - 0.14) / 0.14)) * (gg >= r * 0.9 ? 1 : 0.3), dark = 1 - Math.max(0, (r + gg + b) / 3 - 165) / 50;
      // the picture's row 0 is the north edge (y = BOX[3]): flip so the texture's v runs with y
      mask[(M - 1 - y) * M + x] = Math.max(0, Math.min(255, Math.round(255 * Math.min(1, green) * Math.max(0, Math.min(1, dark)))));
    }
  }
  MASK = mask;
  var colr = new Uint8Array(M * M * 4).fill(255);
  if (img) {
    for (var yy = 0; yy < M; yy++) for (var xx = 0; xx < M; xx++) {
      var s = (yy * M + xx) * 4, t2 = ((M - 1 - yy) * M + xx) * 4;
      colr[t2] = d[s]; colr[t2 + 1] = d[s + 1]; colr[t2 + 2] = d[s + 2]; colr[t2 + 3] = 255;
    }
  }
  colTex = new THREE.DataTexture(colr, M, M, THREE.RGBAFormat, THREE.UnsignedByteType);
  colTex.colorSpace = THREE.SRGBColorSpace; colTex.magFilter = colTex.minFilter = THREE.LinearFilter; colTex.needsUpdate = true;
  maskTex = new THREE.DataTexture(mask, M, M, THREE.RedFormat, THREE.UnsignedByteType);
  maskTex.magFilter = maskTex.minFilter = THREE.LinearFilter; maskTex.needsUpdate = true;
}
function groundZ(x, y) {
  if (!HG) return null;
  var fx = (x - BOX[0]) / CELL, fy = (y - BOX[1]) / CELL, ix = Math.floor(fx), iy = Math.floor(fy);
  if (ix < 0 || iy < 0 || ix >= NX - 1 || iy >= NX - 1) return null;
  var tx = fx - ix, ty = fy - iy, a = HG[iy * NX + ix], b = HG[iy * NX + ix + 1], c = HG[(iy + 1) * NX + ix], d = HG[(iy + 1) * NX + ix + 1];
  return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

// ── the grass ───────────────────────────────────────────────────────────────────────────────────────────────────
// three layers of blades, each a pattern repeating round the camera and fading out with the distance from it, so the
// grass is densest at the camera's feet and thins out with the distance (to ~27 m, ~63 m and ~135 m); a blade fades
// in or out gradually, and only ever where its layer has already thinned to nothing, so nothing pops or flickers
var LAYERS = (S.quality === "fast") ? [[60, 80000], [140, 60000], [300, 60000]] : [[60, 170000], [140, 130000], [300, 130000]];
var COUNT = LAYERS[0][1] + LAYERS[1][1] + LAYERS[2][1], PERIOD = 300, grass = null;
var gUni = { uSunV: { value: new THREE.Vector3(0, 0, 1) }, uTime: { value: 0 }, uFocus: { value: new THREE.Vector2() }, uFocusN: { value: new THREE.Vector2() }, uWind: { value: new THREE.Vector2(6, 0) },
  uDrone: { value: new THREE.Vector3(0, 0, -999) }, uDown: { value: 0 }, uSunL: { value: new THREE.Vector3(-0.8951, -0.4174, 0.1564) }, uH: { value: null }, uM: { value: null }, uC: { value: null }, uMap: { value: null },
  uBox: { value: new THREE.Vector4(BOX[0], BOX[1], BOX[2] - BOX[0], BOX[3] - BOX[1]) } };
function makeGrass() {
  if (grass) return;
  gUni.uH.value = heightTex; gUni.uM.value = maskTex; gUni.uC.value = colTex;
  // one line per blade: its root (t = 0) and its tip (t = 1); everything else is worked out on the graphics card
  var pos = new Float32Array(COUNT * 2 * 3), off = new Float32Array(COUNT * 2 * 2), rnd = new Float32Array(COUNT * 2 * 4), seed = 12345;
  var per = new Float32Array(COUNT * 2);
  function r() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
  for (var i = 0; i < COUNT; i++) {
    var P = i < LAYERS[0][1] ? LAYERS[0][0] : (i < LAYERS[0][1] + LAYERS[1][1] ? LAYERS[1][0] : LAYERS[2][0]);
    var cx = r() * P, cy = r() * P, n = Math.sqrt(-2 * Math.log(r() + 1e-9)) * 0.18, an = r() * 6.283;     // in clumps
    var ox = (cx + Math.cos(an) * n + P) % P, oy = (cy + Math.sin(an) * n + P) % P, q = [r(), r(), r(), r()];
    for (var e = 0; e < 2; e++) {
      var k = 2 * i + e;
      pos[3 * k + 1] = e; off[2 * k] = ox; off[2 * k + 1] = oy; per[k] = P;
      rnd[4 * k] = q[0]; rnd[4 * k + 1] = q[1]; rnd[4 * k + 2] = q[2]; rnd[4 * k + 3] = q[3];
    }
  }
  var geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("aOff", new THREE.BufferAttribute(off, 2));
  geo.setAttribute("aRnd", new THREE.BufferAttribute(rnd, 4));
  geo.setAttribute("aP", new THREE.BufferAttribute(per, 1));
  var GR = S.scene.userData.ground; Object.assign(gUni, GR.uniforms);
  // the blades are lit like everything else (the sun, the sky, the shadows, the haze): a standard material whose
  // vertices the shader places; each blade's normal comes from its own shape (square to the blade, in the plane it
  // bends in), so a blade catches the sun as it bends; one colour along it, darker only at its root, and its last
  // sixth fading to nothing (alpha to coverage, smooth with the multisampled picture)
  var mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.82, metalness: 0.0, side: THREE.DoubleSide, alphaToCoverage: true, transparent: false });
  mat.onBeforeCompile = function (sh) {
    Object.assign(sh.uniforms, gUni);
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", [
        "#include <common>",
        "attribute vec2 aOff; attribute vec4 aRnd; attribute float aP;",
        GR.glsl,
        "uniform float uTime, uDown; uniform vec2 uFocus, uWind; uniform vec3 uDrone, uSunL; uniform sampler2D uMap, gMapF;",
        "varying vec3 vCol; varying float vT; varying float vSunlit;",
        "float hsh(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }",
        "float nse(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);",
        "  return mix(mix(hsh(i), hsh(i + vec2(1, 0)), f.x), mix(hsh(i + vec2(0, 1)), hsh(i + vec2(1, 1)), f.x), f.y); }"].join("\n"))
      .replace("#include <beginnormal_vertex>", [
        "float P = aP;",
        "vec2 wp = aOff + P * floor((uFocus - aOff) / P + 0.5);",        // each blade's copy nearest the camera
        // the ground's photo under it, the near one or beyond it the far one (as the ground draws them)
        "float eN = min(min(wp.x + 330.0, 330.0 - wp.x), min(wp.y + 330.0, 330.0 - wp.y));",
        "vec3 gcN = texture2D(uMap, vec2((wp.x + 330.0) / 660.0, 1.0 - (wp.y + 330.0) / 660.0)).rgb;",
        "vec3 gcF = texture2D(gMapF, vec2((wp.x + 600.0) / 1680.0, 1.0 - (wp.y + 690.0) / 1260.0)).rgb;",
        "vec3 gl = mix(gcF, gcN, smoothstep(0.0, 12.0, eN));",
        "float keep = step(-600.0, wp.x) * step(wp.x, 1080.0) * step(-690.0, wp.y) * step(wp.y, 570.0);",
        // where grass grows: the turf's olive and green (saturated), not the pale grey paths nor the shore
        "vec3 gs = pow(max(gl, vec3(0.0)), vec3(1.0 / 2.2));",
        "float mx = max(gs.r, max(gs.g, gs.b)), mn = min(gs.r, min(gs.g, gs.b)), sat = mx > 0.0 ? (mx - mn) / mx : 0.0;",
        "float turf = clamp((sat - 0.16) / 0.12, 0.0, 1.0) * (gs.g >= gs.r * 0.9 ? 1.0 : 0.25) * clamp(1.0 - ((gs.r + gs.g + gs.b) / 3.0 - 0.62) / 0.15, 0.0, 1.0);",
        "float gz = groundZ(wp, 0.05);",
        "keep *= step(-91.5, gz);",                                       // not under the sea
        "keep *= step(2.35, min(length(wp), length(wp - vec2(-249.0, -25.5))));",   // nor on the pedestals
        "keep *= step(4.4, length(wp - vec2(-55.3, 88.2)));",                    // nor inside the lighthouse's base
        "float dist = length(wp - uFocus);",
        "float reach = P * (0.12 + 0.33 * fract(aRnd.w * 7.31 + aRnd.z));",   // each blade's own reach: fewer and fewer with distance
        "float fade = 1.0 - smoothstep(reach - 1.5, reach + 1.5, dist);",
        "float h = (0.22 + 0.40 * aRnd.x) * smoothstep(0.1 + 0.45 * aRnd.w, 0.85, turf) * fade * keep;",
        "float t = position.y; vT = t;",
        // the wind: a lean with the mean wind, gusts running across the field, a flutter
        "float W = length(uWind); vec2 wd = W > 0.01 ? uWind / W : vec2(1.0, 0.0);",
        "float gust = nse(wp * 0.06 - wd * uTime * W * 0.06) * 0.9 + nse(wp * 0.21 - wd * uTime * W * 0.21) * 0.45;",
        "float kW = clamp(W / 12.0, 0.0, 1.2);",
        "float lean = kW * (0.25 + 0.85 * gust) + (0.03 + 0.07 * kW) * sin(uTime * (4.0 + 6.0 * kW + 3.0 * aRnd.z) + aRnd.y * 6.0);",
        // the downwash under the drone
        "vec2 dv = wp - uDrone.xy; float dd = length(dv); float hgt = max(uDrone.z - gz, 0.5);",
        "float ring = exp(-pow((dd - 0.35 * hgt) / (0.6 + 0.4 * hgt), 2.0)) * clamp(1.6 - hgt / 9.0, 0.0, 1.0) * uDown;",
        "vec2 out2 = dd > 0.01 ? dv / dd : wd;",
        "float buffet = 0.75 + 0.25 * sin(uTime * 23.0 + aRnd.x * 30.0 + dd * 3.0);",
        "vec2 bend = wd * lean + out2 * ring * 1.3 * buffet + vec2(cos(aRnd.y * 6.28), sin(aRnd.y * 6.28)) * 0.25;",
        "float bl = min(length(bend), 1.35); vec2 bdir = bend / max(length(bend), 1e-4);",
        "vec3 gPos = vec3(wp + bdir * sin(bl * t) * h, gz - 0.02 + cos(bl * t) * h * t);",
        // the blade's normal: square to it, in the plane it bends in (a curved blade turns its face to the sky)
        "vec3 tang = normalize(vec3(bdir * cos(bl * t) * bl, cos(bl * t) - bl * t * sin(bl * t)));",
        "vec3 side = normalize(vec3(-bdir.y, bdir.x, 0.0));",
        "vec3 objectNormal = normalize(cross(side, tang));",
        "if (objectNormal.z < 0.0) objectNormal = -objectNormal;",
        "#ifdef USE_TANGENT\nvec3 objectTangent = tang;\n#endif",
        // one colour: the ground's, a little greener; darker only near the root, where the blades shade each other
        "vec3 blade = mix(gl, vec3(0.30, 0.36, 0.10), 0.2) * (0.95 + 0.3 * aRnd.x);",
        "vCol = blade * mix(0.55, 1.0, smoothstep(0.0, 0.35, t));",
        // whether the sun reaches this patch of ground at all (a slope turned away from it is in its own shade)
        "float sx = groundBase(wp + vec2(1.5, 0.0), 1.5) - groundBase(wp - vec2(1.5, 0.0), 1.5);",
        "float sy = groundBase(wp + vec2(0.0, 1.5), 1.5) - groundBase(wp - vec2(0.0, 1.5), 1.5);",
        "vSunlit = smoothstep(0.02, 0.2, dot(normalize(vec3(-sx, -sy, 3.0)), uSunL));"].join("\n"))
      .replace("#include <begin_vertex>", "vec3 transformed = gPos;");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vCol; varying float vT; varying float vSunlit; uniform vec3 uSunV;")
      .replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb *= vCol;\ndiffuseColor.a *= 1.0 - smoothstep(5.0 / 6.0, 1.0, vT);")
      // a blade is a thin leaf seen from either side: its face turned to the viewer. With the sun behind the
      // viewer the faces are lit; looking towards the sun they are in their own shade, and the sun shines through
      // them (and glints off their edges): the low sun lights the grass up on the side towards it
      .replace("#include <normal_fragment_maps>", "#include <normal_fragment_maps>\nif (dot(normal, vViewPosition) < 0.0) normal = -normal;")
      .replace("#include <emissivemap_fragment>", [
        "#include <emissivemap_fragment>",
        "{ vec3 Vv = normalize(vViewPosition);",
        "  float back = pow(max(dot(-Vv, uSunV), 0.0), 5.0);",
        "  float edge = pow(1.0 - abs(dot(normal, Vv)), 3.0) * max(dot(-Vv, uSunV), 0.0);",
        "  totalEmissiveRadiance += diffuseColor.rgb * vec3(1.0, 0.72, 0.42) * (1.4 * back + 0.5 * edge) * smoothstep(0.1, 0.5, vT) * vSunlit; }"].join("\n"));
  };
  grass = new THREE.LineSegments(geo, mat);
  grass.receiveShadow = true; grass.castShadow = false;
  var cov = 0; for (var mi = 0; mi < MASK.length; mi += 7) cov += MASK[mi] > 128 ? 1 : 0;
  S.el.dataset.grass = COUNT + " blades, " + Math.round(100 * cov / (MASK.length / 7)) + "% turf";
  console.log("[grass] " + COUNT + " blades; grows on " + Math.round(100 * cov / (MASK.length / 7)) + "% of the near ground");
  grass.frustumCulled = false;
  S.root.add(grass);
}

// ── every frame ─────────────────────────────────────────────────────────────────────────────────────────────────
var ray = new THREE.Raycaster(), tmp = new THREE.Vector3();
S.on("step", function () {
  var t = now();
  seaU.uTime.value = t; gUni.uTime.value = t;
  var o = S.root.localToWorld(new THREE.Vector3(0, 0, 0));
  seaU.uSun.value.copy(S.root.localToWorld(new THREE.Vector3(SUN[0], SUN[1], SUN[2])).sub(o).normalize());
  // the sea follows the camera (its waves stay put: they are computed where they are)
  var c = S.root.worldToLocal(S.camera.position.clone());
  seaGroup.position.set(Math.round(c.x / 50) * 50, Math.round(c.y / 50) * 50, SEA_Z);     // (big enough to reach the horizon)
  if (!HG) {
    S.root.traverse(function (o) {
      if (HG || !o.isMesh) return;
      var n = "", p = o; while (p && n.length < 120) { n += " " + (p.name || ""); p = p.parent; }
      if (/terrain_near|terrain-near/.test(n)) buildGround(o);
    });
    return;
  }
  if (!grass) { var GR = S.scene.userData.ground; S.el.dataset.grass = "waiting: ground " + (GR ? (GR.ready ? "ready" : "loading") : "missing"); if (GR && GR.ready) makeGrass(); }
  // the grass's centre: the camera's own place over the ground
  var lc = S.root.worldToLocal(S.camera.position.clone());
  gUni.uFocus.value.set(lc.x, lc.y); gUni.uFocusN.value.set(lc.x, lc.y);
  // the sun's direction in the camera's frame, for the grass
  var sw = S.root.localToWorld(new THREE.Vector3(SUN[0], SUN[1], SUN[2])).sub(S.root.localToWorld(new THREE.Vector3()));
  gUni.uSunV.value.copy(sw.transformDirection(S.camera.matrixWorldInverse));
  // the wind over the field: the flight's wind (where the drone is), eased over a couple of seconds so the grass and
  // the trees lean with the mean wind and its slow swings; the gusts run across the field in the grass's own waves
  var w = S.value("drone.wind_vec"), wnow = performance.now() / 1000, wdt = Math.min(0.1, wnow - (S.scene.userData.windT || wnow));
  S.scene.userData.windT = wnow;
  var wv = S.scene.userData.wind || (S.scene.userData.wind = { x: 6, y: 0 });
  if (w && w.length >= 2 && isFinite(+w[0]) && isFinite(+w[1])) { var kw = 1 - Math.exp(-wdt / 2.0); wv.x += (+w[0] - wv.x) * kw; wv.y += (+w[1] - wv.y) * kw; }
  gUni.uWind.value.set(wv.x, wv.y);
  var dp = S.value("drone.pos");
  if (dp && dp.length === 3) { var rm = +(S.value("drone.rpm_mean")); gUni.uDrone.value.set(dp[0], dp[1], dp[2]); gUni.uDown.value = isFinite(rm) ? Math.min(1.3, Math.pow(rm / 3650, 2)) : 1.0; } else gUni.uDown.value = 0.0;   // the downwash: as the rotors' thrust (speed squared)
});
