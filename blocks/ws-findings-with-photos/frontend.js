// ── EsaSim block ──────────────────────────────────────────────────────
// Findings with photos (ws-findings-with-photos) · version 1 · view, JavaScript: function render(ctx)
// A table of the inspection's findings, each row with the photo it was found on (click to enlarge)
// Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
// Saved: 2026-12-09
//
// Inputs   ctx.input("id") gives { files, stream }; ctx.rows("id"), ctx.json("id"), ctx.text("id")
//   data        Table (csv)               Findings
//   photos      Files (jpg, png)          Photos · several
// Settings ctx.params.key
//   (none)
// EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
// ── end of EsaSim block header ────────────────────────────────────────

/* Findings with photos: one row per finding (findings.csv), each with the photo it was found on. Click a photo to see it
   large. Sortable by any column, searchable. */
function render(ctx) {
  var rows = [], cols = [], sortKey = null, dir = 1, q = '', urls = {}, big = null;
  ctx.el.innerHTML = '<div class="viz-pad" style="height:100%;box-sizing:border-box;display:flex;flex-direction:column">'
    + '<input type="search" placeholder="Search the findings" style="width:100%;box-sizing:border-box;padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--panel-2);color:var(--ink);margin-bottom:8px">'
    + '<div class="t" style="flex:1;overflow:auto"></div><div class="n viz-muted" style="margin-top:6px"></div></div>';
  var search = ctx.el.querySelector('input'), box = ctx.el.querySelector('.t'), cnt = ctx.el.querySelector('.n');
  search.addEventListener('input', function () { q = search.value.toLowerCase(); paint(); });
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function photoFile(name) {
    if (!name) return null;
    var fs = (ctx.input('photos').files || []);
    for (var i = 0; i < fs.length; i++) { var n = fs[i].name.split('/').pop(); if (n === name) return fs[i]; }
    return null;
  }
  var LABEL = { finding: 'Finding', kind: 'Kind', part: 'Part', true_defect: 'Defect', confidence: 'Confidence', size_m: 'Size (m)', time_s: 'Time (s)' };
  var SHOW = ['finding', 'kind', 'part', 'true_defect', 'confidence', 'size_m', 'time_s'];
  function paint() {
    var list = q ? rows.filter(function (r) { return cols.some(function (c) { return String(r[c]).toLowerCase().indexOf(q) >= 0; }); }) : rows.slice();
    if (sortKey) list.sort(function (a, b) { var x = a[sortKey], y = b[sortKey]; return (typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y))) * dir; });
    var show = SHOW.filter(function (c) { return cols.indexOf(c) >= 0; });
    box.innerHTML = '<table class="viz-t"><thead><tr><th>Photo</th>' + show.map(function (c) { return '<th data-k="' + c + '" style="cursor:pointer">' + esc(LABEL[c] || c) + (sortKey === c ? (dir > 0 ? ' ▲' : ' ▼') : '') + '</th>'; }).join('')
      + '</tr></thead><tbody>' + list.map(function (r) {
        var f = photoFile(r.photo);
        return '<tr><td style="width:168px">' + (f ? '<img data-p="' + esc(r.photo) + '" alt="' + esc(r.photo) + '" style="width:160px;height:90px;object-fit:cover;border-radius:6px;cursor:zoom-in;background:var(--panel-2);display:block">' : '<span class="viz-muted">' + esc(r.photo || '–') + '</span>') + '</td>'
          + show.map(function (c) { var v = r[c]; return '<td class="' + (typeof v === 'number' ? 'num' : '') + '">' + esc(typeof v === 'number' ? (c === 'confidence' ? Math.round(v * 100) + ' %' : +v.toFixed(2)) : v) + '</td>'; }).join('') + '</tr>';
      }).join('') + '</tbody></table>';
    cnt.textContent = list.length + ' finding' + (list.length === 1 ? '' : 's');
    box.querySelectorAll('th[data-k]').forEach(function (th) { th.addEventListener('click', function () { var k = th.getAttribute('data-k'); dir = sortKey === k ? -dir : 1; sortKey = k; paint(); }); });
    box.querySelectorAll('img[data-p]').forEach(function (img) {
      var name = img.getAttribute('data-p'), f = photoFile(name);
      img.onclick = function () { open(name); };
      if (urls[name]) { img.src = urls[name]; return; }
      ctx.files.url(f).then(function (u) { urls[name] = u; img.src = u; }).catch(function () { img.alt = 'not available'; });
    });
  }
  function open(name) {
    if (big) big.remove();
    big = document.createElement('div');
    big.style.cssText = 'position:absolute;inset:0;z-index:9;background:rgba(6,8,12,.92);display:flex;flex-direction:column;align-items:center;justify-content:center;cursor:zoom-out';
    big.innerHTML = '<img style="max-width:96%;max-height:88%;object-fit:contain;border-radius:8px"><div style="color:#e8ecf4;font-size:12px;margin-top:8px">' + esc(name) + '</div>';
    big.querySelector('img').src = urls[name] || '';
    big.onclick = function () { big.remove(); big = null; };
    if (getComputedStyle(ctx.el).position === 'static') ctx.el.style.position = 'relative';
    ctx.el.appendChild(big);
  }
  function load() {
    ctx.rows('data').then(function (r) {
      rows = (r || []).filter(function (x) { return x && x.finding; });
      cols = Object.keys(rows.reduce(function (a, x) { return Object.assign(a, x); }, {}));
      ctx.status(rows.length ? '' : 'Waiting for the findings…');
      paint();
    });
  }
  ctx.on('update', load);
  load();
}
