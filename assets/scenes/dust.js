// The dust the rotors blow off the ground: while the drone is low (taking off, landing) and its rotors turn, puffs of
// dust leave the ground under it and roll outwards along the ground, growing and thinning, as the downwash spreads
// against the ground. The more thrust and the closer the drone is to the ground, the more dust.
var THREE = S.THREE;
var N = 3000, H_MAX = 7.0, RPM_HOVER = 3650;
var pos = new Float32Array(N * 3), vel = new Float32Array(N * 3), age = new Float32Array(N), life = new Float32Array(N), size0 = new Float32Array(N);
var aSize = new Float32Array(N), aAlpha = new Float32Array(N), aRot = new Float32Array(N), spin = new Float32Array(N);
for (var i = 0; i < N; i++) { life[i] = 0; pos[i * 3 + 2] = -1e4; }

// a puff of dust (textures/dust-puff.jpg: its brightness is the puff's opacity); a soft round one until it loads
var c = document.createElement("canvas"); c.width = c.height = 64;
var g = c.getContext("2d"), gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.45, "rgba(255,255,255,.45)"); gr.addColorStop(1, "rgba(0,0,0,1)");
g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
var tex = new THREE.CanvasTexture(c);
(function () {
  var a = S.ctx.assets.find("textures/dust-puff.jpg"); if (!a) return;
  S.ctx.assets.url(a).then(function (u) { new THREE.TextureLoader().load(u, function (t) { var old = mat.uniforms.map.value; mat.uniforms.map.value = t; old.dispose(); }); });
})();

var geo = new THREE.BufferGeometry();
geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
geo.setAttribute("size", new THREE.BufferAttribute(aSize, 1));
geo.setAttribute("alpha", new THREE.BufferAttribute(aAlpha, 1));
geo.setAttribute("rot", new THREE.BufferAttribute(aRot, 1));
var mat = new THREE.ShaderMaterial({
  uniforms: { map: { value: tex }, color: { value: new THREE.Color(0xb39a7a) }, scale: { value: 600 } },
  vertexShader: [
    "#include <common>", "#include <logdepthbuf_pars_vertex>",
    "attribute float size; attribute float alpha; attribute float rot; varying float vA; varying float vRot; uniform float scale;",
    "void main() { vA = alpha; vRot = rot; vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;",
    "  gl_PointSize = size * scale / max(0.5, -mv.z);", "#include <logdepthbuf_vertex>", "}"].join("\n"),
  fragmentShader: [
    "#include <common>", "#include <logdepthbuf_pars_fragment>",
    "uniform sampler2D map; uniform vec3 color; varying float vA; varying float vRot;",
    "void main() {", "#include <logdepthbuf_fragment>",
    "  vec2 pc = gl_PointCoord; float c = cos(vRot), s = sin(vRot); pc = vec2(c * (pc.x - 0.5) - s * (pc.y - 0.5), s * (pc.x - 0.5) + c * (pc.y - 0.5)) + 0.5; float a = texture2D(map, pc).r * vA * smoothstep(0.5, 0.42, length(pc - 0.5)); if (a < 0.004) discard; gl_FragColor = vec4(color, a); }"].join("\n"),
  transparent: true, depthWrite: false
});
var pts = new THREE.Points(geo, mat);
pts.frustumCulled = false; pts.renderOrder = 3;
S.root.add(pts);

var next = 0, carry = 0, lastT = performance.now();
function ground(x, y) { var f = S.scene.userData.groundHeight; var z = f ? f(x, y) : NaN; return isFinite(z) && z > -1e8 ? z + 1.2 : null; }   // (the meshes it reads lie 1.2 m under the drawn ground)
var gStill = null, sx = 0, sy = 0;                                   // the ground under the drone, as it stood with its motors off

S.on("step", function () {
  var now = performance.now(), dt = Math.min(0.05, (now - lastT) / 1000); lastT = now;
  mat.uniforms.scale.value = S.renderer ? S.renderer.domElement.height * 0.5 / Math.tan((S.camera.fov || 50) * Math.PI / 360) / 1.0 : 600;
  var dp = S.value("drone.pos"), rpm = +(S.value("drone.rpm_mean"));
  if (dp && dp.length === 3) {
    if (rpm === 0) { gStill = dp[2] - 0.4; sx = dp[0]; sy = dp[1]; }
    var gz = ground(dp[0], dp[1]); if (gz === null) gz = gStill; if (gz === null) gz = dp[2] - 0.4;
    if (gStill !== null && Math.hypot(dp[0] - sx, dp[1] - sy) < 4) gz = gStill;      // where it stood: exact
    var h = dp[2] - gz, k = isFinite(rpm) ? Math.pow(Math.max(0, rpm - 900) / (RPM_HOVER - 900), 2) : 0;
    var rate = k * Math.max(0, 1 - h / H_MAX) * 420;                 // puffs a second: enough that they merge into a cloud
    carry += rate * dt;
    while (carry >= 1) {
      carry -= 1;
      var j = next; next = (next + 1) % N;
      var a = Math.random() * Math.PI * 2, r = 0.2 + Math.random() * 1.0, sp = (2.5 + Math.random() * 4.5) * (0.6 + 0.4 * k);
      pos[j * 3] = dp[0] + r * Math.cos(a); pos[j * 3 + 1] = dp[1] + r * Math.sin(a); pos[j * 3 + 2] = gz + 0.05 + Math.random() * 0.15;
      vel[j * 3] = sp * Math.cos(a); vel[j * 3 + 1] = sp * Math.sin(a); vel[j * 3 + 2] = 0.3 + Math.random() * 0.9;
      age[j] = 0; aRot[j] = Math.random() * 6.283; spin[j] = (Math.random() - 0.5) * 1.2; life[j] = 1.6 + Math.random() * 2.2; size0[j] = 0.7 + Math.random() * 0.8;
    }
  }
  var w = S.value("drone.wind_vec"), wx = w ? (+w[0] || 0) * 0.25 : 0, wy = w ? (+w[1] || 0) * 0.25 : 0;
  for (var i = 0; i < N; i++) {
    if (life[i] <= 0) { aAlpha[i] = 0; continue; }
    age[i] += dt;
    var u = age[i] / life[i];
    if (u >= 1) { life[i] = 0; aAlpha[i] = 0; pos[i * 3 + 2] = -1e4; continue; }
    var drag = Math.exp(-dt * 1.6);
    vel[i * 3] = vel[i * 3] * drag + wx * dt; vel[i * 3 + 1] = vel[i * 3 + 1] * drag + wy * dt; vel[i * 3 + 2] = vel[i * 3 + 2] * Math.exp(-dt * 1.0) - 0.15 * dt;
    pos[i * 3] += vel[i * 3] * dt; pos[i * 3 + 1] += vel[i * 3 + 1] * dt; pos[i * 3 + 2] += vel[i * 3 + 2] * dt;
    aSize[i] = size0[i] * (1 + 3.5 * u); aRot[i] += spin[i] * dt;
    aAlpha[i] = 0.09 * Math.min(1, u * 5) * Math.pow(1 - u, 1.3);
  }
  geo.attributes.position.needsUpdate = true; geo.attributes.size.needsUpdate = true; geo.attributes.alpha.needsUpdate = true; geo.attributes.rot.needsUpdate = true;
});
S.on("stop", function () { S.root.remove(pts); geo.dispose(); mat.dispose(); tex.dispose(); });
