/* Where the candidates are.
 *
 * echarts, vendored and served from this origin -- the Content-Security-Policy
 * is script-src 'self' and there is no CDN in this application. world.json is
 * echarts' own map geometry, fetched and handed over already parsed: given a
 * STRING, echarts' geoJSON reader falls back to `new Function` when JSON.parse
 * is missing, and that would need 'unsafe-eval' in the policy. An object never
 * reaches that branch.
 *
 * The server bins the counts before they get here. One mark per candidate is
 * 22,000 marks that overlap into a smear at world zoom and tell you nothing;
 * a bin is also the honest unit for the question the page asks.
 */
(function () {
  function el(id) { return document.getElementById(id); }

  var chart = null;
  var worldReady = null;
  var last = null;

  function tok(name, fallback) {
    return (window.CR && CR.tok) ? CR.tok(name, fallback) : fallback;
  }

  function num(n) { return Number(n || 0).toLocaleString(); }

  function world() {
    if (worldReady) return worldReady;
    // the same versioned url the page was given, so it follows a deploy
    var src = el('m-map').dataset.world;
    worldReady = fetch(src, { credentials: 'same-origin' })
      .then(function (r) {
        if (!r.ok) throw new Error('world.json answered ' + r.status);
        return r.json();                 // an object, never a string: see above
      })
      .then(function (geo) { echarts.registerMap('world', geo); return true; });
    return worldReady;
  }

  function params() {
    var p = new URLSearchParams();
    var show = el('m-show').value;
    if (show === 'cat') { p.set('label', 'cat'); p.set('only_labelled', '1'); }
    else if (show === 'labelled') { p.set('only_labelled', '1'); }
    p.set('queue', el('m-queue').value);
    p.set('bin', el('m-bin').value || '1');
    if (el('m-mine').checked) p.set('mine', '1');
    return p;
  }

  // Area of the mark carries the count, not its radius: a radius that scales
  // with n makes ten look like a hundred.
  function sizeOf(n, max) {
    var s = Math.sqrt(n / Math.max(1, max));
    return 4 + s * 26;
  }

  function draw(j) {
    var showing = el('m-show').value;
    var key = showing === 'cat' ? 'n_cat' : (showing === 'labelled' ? 'n_labelled' : 'n');
    var pts = j.points.filter(function (p) { return p[key] > 0; });
    var max = pts.reduce(function (m, p) { return Math.max(m, p[key]); }, 1);
    var colour = showing === 'cat' ? tok('cat', '#2eaa7b') : tok('acc', '#f0a53a');

    chart.setOption({
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'item',
        backgroundColor: tok('panel', '#20252c'),
        borderColor: tok('line', '#545b66'),
        textStyle: { color: tok('ink', '#e3e8f0'), fontSize: 12 },
        formatter: function (o) {
          var d = o.data && o.data.raw;
          if (!d) return '';
          return '<b>' + d.lat.toFixed(2) + ', ' + d.lon.toFixed(2) + '</b><br>' +
                 num(d.n_cat) + ' cat · ' + num(d.n_labelled) + ' reviewed · ' +
                 num(d.n) + ' candidates';
        }
      },
      geo: {
        map: 'world',
        roam: true,                       // pan and zoom
        center: [0, 10],
        zoom: 1.1,
        itemStyle: {
          areaColor: tok('raised', '#2d323a'),
          borderColor: tok('line', '#545b66'),
          borderWidth: 0.5
        },
        emphasis: { disabled: true },     // countries are the backdrop, not the data
        silent: true
      },
      series: [{
        type: 'scatter',
        coordinateSystem: 'geo',
        data: pts.map(function (p) {
          return { value: [p.lon, p.lat, p[key]], raw: p,
                   symbolSize: sizeOf(p[key], max) };
        }),
        itemStyle: { color: colour, opacity: 0.8,
                     borderColor: tok('panel', '#20252c'), borderWidth: 0.5 },
        large: pts.length > 2000,
        progressive: 4000
      }]
    }, { notMerge: true });

    var total = pts.reduce(function (t, p) { return t + p[key]; }, 0);
    el('m-count').textContent =
      num(total) + ' in ' + num(pts.length) + (pts.length === 1 ? ' bin' : ' bins');

    var cov = j.coverage || {};
    var missing = (cov.n_tasks || 0) - (cov.n_with_coords || 0);
    CR.kv(el('m-stats'), [
      ['bin size', j.bin_deg + '°'],
      ['occupied bins', num(pts.length)],
      ['cats', num(j.points.reduce(function (t, p) { return t + p.n_cat; }, 0))],
      ['reviewed', num(j.points.reduce(function (t, p) { return t + p.n_labelled; }, 0))],
      ['candidates placed', num(cov.n_with_coords)],
      ['without a position', missing ? num(missing) : null]
    ]);
    el('m-note').textContent = missing
      ? (num(missing) + ' candidate(s) have no recorded position and are not on the map. ' +
         'Run `run_dashboard.py backfill-coords` to place them.')
      : '';

    var tb = el('m-countries');
    tb.innerHTML = '';
    (j.countries || []).slice(0, 60).forEach(function (c) {
      var tr = document.createElement('tr');
      [c.iso3, num(c.n_cat), num(c.n_labelled), num(c.n)].forEach(function (v, i) {
        var td = document.createElement('td');
        if (i) td.className = 'num';
        td.textContent = v;                        // textContent, never markup
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  }

  async function load() {
    await world();
    if (!chart) {
      chart = echarts.init(el('m-map'), null, { renderer: 'canvas' });
      window.addEventListener('resize', function () { chart.resize(); });
    }
    var j = await CR.api('/api/map?' + params().toString());
    last = j;
    if (!el('m-bin').options.length) {
      (j.bins || [1]).forEach(function (b) {
        var o = document.createElement('option');
        o.value = String(b); o.textContent = b + '°';
        if (b === j.bin_deg) o.selected = true;
        el('m-bin').appendChild(o);
      });
    }
    draw(j);
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!CR.requires(['m-map', 'm-show', 'm-queue', 'm-bin', 'm-mine',
                      'm-count', 'm-stats', 'm-countries', 'm-note'])) return;
    if (typeof echarts === 'undefined') {
      el('m-note').textContent =
        'The map library did not load, so the map cannot be drawn. Everything ' +
        'else on this dashboard is unaffected.';
      return;
    }
    var reload = CR.watchdog(load, { label: 'the map' });
    ['m-show', 'm-queue', 'm-bin', 'm-mine'].forEach(function (id) {
      el(id).addEventListener('change', function () { reload(); });
    });
    document.addEventListener('catdash:annotator', function () { reload(); });
    reload();
  });
})();
